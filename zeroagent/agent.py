"""Core Agent reasoning-and-tool loop with streaming, hooks, guards, and sub-agent delegation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from typing import Annotated, Any

from .client import ModelProvider
from .memory import MemoryStore, SlidingWindowMemory
from .schema import AgentEvent, AgentResult, Message, ModelReply, StepRecord, ToolCall, Usage
from .tools import Tool, ToolRegistry


@dataclass
class AgentHooks:
    """Optional lifecycle callbacks for logging, guardrails, and human-in-the-loop control."""

    on_step_start: Callable[[int, list[Message]], None] | None = None
    on_model_reply: Callable[[int, ModelReply], None] | None = None
    on_before_tool: Callable[[ToolCall], str | None] | None = None
    on_after_tool: Callable[[ToolCall, str], str | None] | None = None


def _call_signature(call: ToolCall) -> str:
    return f"{call.name}:{json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)}"


class Agent:
    """Minimal, extensible ReAct / tool-calling Agent built from first principles."""

    def __init__(
        self,
        provider: ModelProvider,
        *,
        name: str = "zero-agent",
        system_prompt: str = "You are a helpful AI assistant. Use tools when they help answer accurately.",
        tools: list[Tool | Callable[..., Any]] | ToolRegistry | None = None,
        memory: MemoryStore | None = None,
        max_steps: int = 10,
        max_repeated_calls: int = 3,
        parallel_tool_calls: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        hooks: AgentHooks | None = None,
    ) -> None:
        self.provider = provider
        self.name = name
        self.system_prompt = system_prompt
        self.registry = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools)
        self.memory: MemoryStore = memory if memory is not None else SlidingWindowMemory()
        self.max_steps = max(1, max_steps)
        self.max_repeated_calls = max(1, max_repeated_calls)
        self.parallel_tool_calls = parallel_tool_calls
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.hooks = hooks or AgentHooks()

    def add_tool(self, item: Tool | Callable[..., Any]) -> Tool:
        """Register a new tool on this Agent."""
        return self.registry.register(item)

    def reset_session(self, session_id: str = "default") -> None:
        """Clear stored conversation history for the given session."""
        self.memory.clear(session_id)

    def _prepare_messages(
        self,
        user_input: str | list[Message],
        session_id: str | None,
    ) -> tuple[list[Message], list[Message]]:
        """Assemble the working prompt messages and return (working_messages, newly_added)."""
        incoming = [Message(role="user", content=user_input)] if isinstance(user_input, str) else list(user_input)

        if session_id is None:
            has_system = any(m.role == "system" for m in incoming)
            working: list[Message] = []
            if self.system_prompt and not has_system:
                working.append(Message(role="system", content=self.system_prompt))
            working.extend(incoming)
            return working, incoming

        history = self.memory.get_messages(session_id)
        working = []
        if self.system_prompt and not any(m.role == "system" for m in history):
            working.append(Message(role="system", content=self.system_prompt))
        working.extend(history)
        working.extend(incoming)
        return working, incoming

    def _execute_single_tool(self, call: ToolCall) -> str:
        if self.hooks.on_before_tool is not None:
            blocked_msg = self.hooks.on_before_tool(call)
            if blocked_msg is not None:
                output = str(blocked_msg)
                if self.hooks.on_after_tool is not None:
                    override = self.hooks.on_after_tool(call, output)
                    if override is not None:
                        output = override
                return output

        output = self.registry.execute_call(call)
        if self.hooks.on_after_tool is not None:
            override = self.hooks.on_after_tool(call, output)
            if override is not None:
                output = override
        return output

    def _execute_tool_batch(self, calls: list[ToolCall]) -> list[tuple[ToolCall, str]]:
        if self.parallel_tool_calls and len(calls) > 1:
            with ThreadPoolExecutor(max_workers=min(len(calls), 8)) as pool:
                outputs = list(pool.map(self._execute_single_tool, calls))
            return list(zip(calls, outputs))
        return [(call, self._execute_single_tool(call)) for call in calls]

    def run(
        self,
        user_input: str | list[Message],
        *,
        session_id: str | None = "default",
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AgentResult:
        """Execute the Agent loop synchronously and return the final AgentResult."""
        working, incoming = self._prepare_messages(user_input, session_id)
        new_messages: list[Message] = list(incoming)
        steps: list[StepRecord] = []
        total_usage = Usage()
        tool_specs = self.registry.specs() or None

        eff_temp = self.temperature if temperature is None else temperature
        eff_max_tokens = self.max_tokens if max_tokens is None else max_tokens

        last_sig: str | None = None
        repeat_count = 0
        final_output = ""
        stopped_reason = "completed"

        for step_num in range(1, self.max_steps + 1):
            if self.hooks.on_step_start is not None:
                self.hooks.on_step_start(step_num, list(working))

            reply = self.provider.complete(
                working,
                tools=tool_specs,
                temperature=eff_temp,
                max_tokens=eff_max_tokens,
                extra_body=extra_body,
            )
            total_usage.add(reply.usage)
            if self.hooks.on_model_reply is not None:
                self.hooks.on_model_reply(step_num, reply)

            assistant_msg = reply.message
            working.append(assistant_msg)
            new_messages.append(assistant_msg)

            if not assistant_msg.tool_calls:
                final_output = assistant_msg.content or ""
                steps.append(
                    StepRecord(
                        step=step_num,
                        assistant_content=final_output,
                        usage=reply.usage,
                    )
                )
                stopped_reason = "completed"
                break

            batch_sig = "|".join(_call_signature(c) for c in assistant_msg.tool_calls)
            if batch_sig == last_sig:
                repeat_count += 1
            else:
                last_sig = batch_sig
                repeat_count = 1

            if repeat_count >= self.max_repeated_calls:
                stopped_reason = "loop_detected"
                final_output = (
                    assistant_msg.content
                    or f"Stopped: repeated identical tool call {repeat_count} times ({batch_sig})."
                )
                steps.append(
                    StepRecord(
                        step=step_num,
                        assistant_content=assistant_msg.content or "",
                        tool_calls=list(assistant_msg.tool_calls),
                        usage=reply.usage,
                    )
                )
                # Remove dangling assistant tool_calls turn from persisted memory so history stays valid.
                new_messages.pop()
                working.pop()
                break

            tool_results = self._execute_tool_batch(assistant_msg.tool_calls)
            output_map: dict[str, str] = {}
            for call, output in tool_results:
                output_map[call.id] = output
                tool_msg = Message(
                    role="tool",
                    tool_call_id=call.id,
                    name=call.name,
                    content=output,
                )
                working.append(tool_msg)
                new_messages.append(tool_msg)

            steps.append(
                StepRecord(
                    step=step_num,
                    assistant_content=assistant_msg.content or "",
                    tool_calls=list(assistant_msg.tool_calls),
                    tool_outputs=output_map,
                    usage=reply.usage,
                )
            )
        else:
            stopped_reason = "max_steps"
            final_output = steps[-1].assistant_content if steps else ""
            if not final_output:
                final_output = f"Reached max_steps ({self.max_steps}) without a final answer."

        if session_id is not None:
            self.memory.append(session_id, new_messages)

        return AgentResult(
            output=final_output,
            steps=steps,
            messages=new_messages,
            usage=total_usage,
            stopped_reason=stopped_reason,
        )

    def run_stream(
        self,
        user_input: str | list[Message],
        *,
        session_id: str | None = "default",
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Iterator[AgentEvent]:
        """Execute the Agent loop while streaming text deltas and tool lifecycle events."""
        working, incoming = self._prepare_messages(user_input, session_id)
        new_messages: list[Message] = list(incoming)
        steps: list[StepRecord] = []
        total_usage = Usage()
        tool_specs = self.registry.specs() or None

        eff_temp = self.temperature if temperature is None else temperature
        eff_max_tokens = self.max_tokens if max_tokens is None else max_tokens

        last_sig: str | None = None
        repeat_count = 0
        final_output = ""
        stopped_reason = "completed"

        for step_num in range(1, self.max_steps + 1):
            if self.hooks.on_step_start is not None:
                self.hooks.on_step_start(step_num, list(working))
            yield AgentEvent(kind="step_start", step=step_num)

            reply: ModelReply | None = None
            for chunk in self.provider.stream(
                working,
                tools=tool_specs,
                temperature=eff_temp,
                max_tokens=eff_max_tokens,
                extra_body=extra_body,
            ):
                if chunk.text_delta:
                    yield AgentEvent(kind="text_delta", step=step_num, text=chunk.text_delta)
                if chunk.reply is not None:
                    reply = chunk.reply

            if reply is None:
                reply = ModelReply(message=Message(role="assistant", content=""))

            total_usage.add(reply.usage)
            if self.hooks.on_model_reply is not None:
                self.hooks.on_model_reply(step_num, reply)

            assistant_msg = reply.message
            working.append(assistant_msg)
            new_messages.append(assistant_msg)

            if not assistant_msg.tool_calls:
                final_output = assistant_msg.content or ""
                steps.append(
                    StepRecord(
                        step=step_num,
                        assistant_content=final_output,
                        usage=reply.usage,
                    )
                )
                yield AgentEvent(kind="step_end", step=step_num, text=final_output)
                stopped_reason = "completed"
                break

            batch_sig = "|".join(_call_signature(c) for c in assistant_msg.tool_calls)
            if batch_sig == last_sig:
                repeat_count += 1
            else:
                last_sig = batch_sig
                repeat_count = 1

            if repeat_count >= self.max_repeated_calls:
                stopped_reason = "loop_detected"
                final_output = (
                    assistant_msg.content
                    or f"Stopped: repeated identical tool call {repeat_count} times ({batch_sig})."
                )
                new_messages.pop()
                working.pop()
                yield AgentEvent(kind="error", step=step_num, error=final_output)
                break

            for call in assistant_msg.tool_calls:
                yield AgentEvent(
                    kind="tool_start",
                    step=step_num,
                    tool_name=call.name,
                    tool_call_id=call.id,
                    tool_arguments=dict(call.arguments),
                )

            tool_results = self._execute_tool_batch(assistant_msg.tool_calls)
            output_map: dict[str, str] = {}
            for call, output in tool_results:
                output_map[call.id] = output
                tool_msg = Message(
                    role="tool",
                    tool_call_id=call.id,
                    name=call.name,
                    content=output,
                )
                working.append(tool_msg)
                new_messages.append(tool_msg)
                yield AgentEvent(
                    kind="tool_end",
                    step=step_num,
                    tool_name=call.name,
                    tool_call_id=call.id,
                    tool_output=output,
                )

            steps.append(
                StepRecord(
                    step=step_num,
                    assistant_content=assistant_msg.content or "",
                    tool_calls=list(assistant_msg.tool_calls),
                    tool_outputs=output_map,
                    usage=reply.usage,
                )
            )
            yield AgentEvent(kind="step_end", step=step_num)
        else:
            stopped_reason = "max_steps"
            final_output = steps[-1].assistant_content if steps else ""
            if not final_output:
                final_output = f"Reached max_steps ({self.max_steps}) without a final answer."

        if session_id is not None:
            self.memory.append(session_id, new_messages)

        result = AgentResult(
            output=final_output,
            steps=steps,
            messages=new_messages,
            usage=total_usage,
            stopped_reason=stopped_reason,
        )
        yield AgentEvent(kind="final", text=final_output, result=result)

    def as_tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Tool:
        """Expose this Agent as a callable Tool for parent-agent delegation."""
        tool_name = name or f"delegate_{self.name.replace('-', '_')}"
        tool_desc = description or f"Delegate a focused subtask to specialist agent '{self.name}'."

        def _invoke_subagent(
            task: Annotated[str, "Clear instructions describing what this sub-agent should accomplish"],
        ) -> str:
            res = self.run(task, session_id=None)
            return res.output

        return Tool(_invoke_subagent, name=tool_name, description=tool_desc)
