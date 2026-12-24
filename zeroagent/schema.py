"""Core data models and OpenAI wire-format converters for ZeroAgent."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any


@dataclass(slots=True)
class ToolCall:
    """Represents a single tool invocation requested by the language model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str | None = None
    parse_error: str | None = None

    def to_openai(self) -> dict[str, Any]:
        args_str = (
            self.raw_arguments
            if self.parse_error is not None and self.raw_arguments is not None
            else json.dumps(self.arguments, ensure_ascii=False)
        )
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": args_str,
            },
        }

    @classmethod
    def from_openai(cls, payload: dict[str, Any]) -> ToolCall:
        fn = payload.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        parsed: dict[str, Any] = {}
        parse_error: str | None = None

        if isinstance(raw_args, dict):
            parsed = raw_args
            raw_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            raw_str = str(raw_args) if raw_args is not None else "{}"
            stripped = raw_str.strip() or "{}"
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, dict):
                    parsed = loaded
                else:
                    parse_error = f"Expected JSON object for arguments, got {type(loaded).__name__}"
            except json.JSONDecodeError as exc:
                parse_error = f"Invalid JSON arguments: {exc}"

        return cls(
            id=str(payload.get("id", "")),
            name=str(fn.get("name", "")),
            arguments=parsed,
            raw_arguments=raw_str,
            parse_error=parse_error,
        )


@dataclass(slots=True)
class Message:
    """A conversation message compatible with OpenAI Chat Completions roles."""

    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_openai(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            data["content"] = self.content
        elif self.role != "assistant" or not self.tool_calls:
            data["content"] = ""
        else:
            data["content"] = None

        if self.tool_calls:
            data["tool_calls"] = [tc.to_openai() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            data["name"] = self.name
        return data

    def to_dict(self) -> dict[str, Any]:
        return self.to_openai()

    @classmethod
    def from_openai(cls, payload: dict[str, Any]) -> Message:
        raw_content = payload.get("content")
        if isinstance(raw_content, list):
            # Flatten OpenAI multi-part content blocks into text when present.
            parts: list[str] = []
            for block in raw_content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif isinstance(block, str):
                    parts.append(block)
            content: str | None = "\n".join(parts)
        elif raw_content is None:
            content = None
        else:
            content = str(raw_content)

        raw_calls = payload.get("tool_calls") or []
        tool_calls = [ToolCall.from_openai(tc) for tc in raw_calls if isinstance(tc, dict)]

        return cls(
            role=str(payload.get("role", "user")),
            content=content,
            tool_calls=tool_calls,
            tool_call_id=payload.get("tool_call_id"),
            name=payload.get("name"),
        )


@dataclass(slots=True)
class Usage:
    """Token consumption accounting."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens

    def to_openai(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_openai(cls, payload: dict[str, Any] | None) -> Usage:
        if not isinstance(payload, dict):
            return cls()
        prompt = int(payload.get("prompt_tokens", 0) or 0)
        completion = int(payload.get("completion_tokens", 0) or 0)
        total = int(payload.get("total_tokens", prompt + completion) or (prompt + completion))
        return cls(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


@dataclass(slots=True)
class ToolSpec:
    """Declarative specification of a callable tool exposed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(slots=True)
class ModelReply:
    """Result of a single non-streaming or fully assembled model completion."""

    message: Message
    finish_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StreamChunk:
    """Incremental unit yielded while streaming from a model provider."""

    text_delta: str = ""
    reply: ModelReply | None = None


@dataclass(slots=True)
class StepRecord:
    """Trace record for one reasoning-and-action step inside the Agent loop."""

    step: int
    assistant_content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_outputs: dict[str, str] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)


@dataclass(slots=True)
class AgentResult:
    """Final output returned by Agent.run()."""

    output: str
    steps: list[StepRecord] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    stopped_reason: str = "completed"


@dataclass(slots=True)
class AgentEvent:
    """Structured event emitted during Agent.run_stream()."""

    kind: str
    step: int = 0
    text: str = ""
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_arguments: dict[str, Any] | None = None
    tool_output: str | None = None
    error: str | None = None
    result: AgentResult | None = None
