"""Comprehensive stdlib unittest suite for ZeroAgent."""

from __future__ import annotations

from collections.abc import Iterator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Annotated, Any, Literal
import unittest
from urllib import request as urllib_request

from zeroagent import (
    Agent,
    AgentHooks,
    FileSessionMemory,
    Message,
    ModelReply,
    OpenAIClient,
    OpenAIError,
    OpenAIServer,
    SlidingWindowMemory,
    StreamChunk,
    ToolCall,
    ToolRegistry,
    ToolSpec,
    Usage,
    calculate,
    compact_history,
    get_current_time,
    make_filesystem_tools,
    tool,
)


class ScriptedProvider:
    """Deterministic in-memory ModelProvider for testing Agent behaviors."""

    def __init__(self, replies: list[ModelReply], model: str = "scripted-model") -> None:
        self.model = model
        self._replies = list(replies)
        self.calls: list[list[Message]] = []

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ModelReply:
        self.calls.append(list(messages))
        if not self._replies:
            return ModelReply(message=Message(role="assistant", content="done"), model=self.model)
        return self._replies.pop(0)

    def stream(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        reply = self.complete(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
            extra_body=extra_body,
        )
        text = reply.message.content or ""
        if text:
            mid = max(1, len(text) // 2)
            yield StreamChunk(text_delta=text[:mid])
            if text[mid:]:
                yield StreamChunk(text_delta=text[mid:])
        yield StreamChunk(reply=reply)


class TestToolsAndSchema(unittest.TestCase):
    def test_schema_inference_from_annotations_and_docstrings(self) -> None:
        @tool
        def search_items(
            query: Annotated[str, "Search keywords"],
            limit: int = 5,
            sort_by: Literal["relevance", "date"] = "relevance",
            tags: list[str] | None = None,
        ) -> list[str]:
            """Find matching items in catalog.

            Args:
                limit: Maximum number of results.
            """
            return [query, str(limit), sort_by, str(tags)]

        spec = search_items.spec
        self.assertEqual(spec.name, "search_items")
        self.assertEqual(spec.description, "Find matching items in catalog.")
        props = spec.parameters["properties"]
        self.assertEqual(props["query"]["type"], "string")
        self.assertEqual(props["query"]["description"], "Search keywords")
        self.assertEqual(props["limit"]["type"], "integer")
        self.assertEqual(props["limit"]["default"], 5)
        self.assertEqual(props["limit"]["description"], "Maximum number of results.")
        self.assertEqual(props["sort_by"]["enum"], ["relevance", "date"])
        self.assertEqual(props["tags"]["type"], "array")
        self.assertEqual(spec.parameters["required"], ["query"])

    def test_tool_registry_validation_and_error_handling(self) -> None:
        @tool
        def divide(a: float, b: float) -> float:
            """Divide a by b."""
            return a / b

        reg = ToolRegistry([divide])
        self.assertEqual(reg.execute_call(ToolCall(id="1", name="divide", arguments={"a": 10, "b": 2})), "5.0")
        err = reg.execute_call(ToolCall(id="2", name="divide", arguments={"a": 1, "b": 0}))
        self.assertIn("ZeroDivisionError", err)
        bad_kw = reg.execute_call(ToolCall(id="3", name="divide", arguments={"a": 1, "b": 2, "c": 3}))
        self.assertIn("unexpected argument", bad_kw)
        unknown = reg.execute_call(ToolCall(id="4", name="nope", arguments={}))
        self.assertIn("unknown tool", unknown)

    def test_builtin_calculate_and_time(self) -> None:
        self.assertEqual(calculate.execute({"expression": "2 * (3 + 4) + sqrt(81)"}), "23")
        unsafe = calculate.execute({"expression": "__import__('os').system('echo hi')"})
        self.assertIn("Tool error", unsafe)
        huge = calculate.execute({"expression": "2 ** 5000"})
        self.assertIn("safety limit", huge)
        now = get_current_time.execute({"tz_offset_hours": 8})
        self.assertIn("+08:00", now)

    def test_sandboxed_filesystem_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            list_files, read_file, write_file = make_filesystem_tools(tmp)
            write_msg = write_file.execute({"path": "notes/todo.txt", "content": "hello zeroagent"})
            self.assertIn("Wrote", write_msg)
            self.assertEqual(read_file.execute({"path": "notes/todo.txt"}), "hello zeroagent")
            entries = json.loads(list_files.execute({"subdir": "."}))
            self.assertEqual(entries, ["notes/"])
            escape = read_file.execute({"path": "../outside.txt"})
            self.assertIn("PermissionError", escape)


class TestMemory(unittest.TestCase):
    def test_sliding_window_preserves_system_and_tool_pairs(self) -> None:
        msgs = [
            Message(role="system", content="sys"),
            Message(role="user", content="u1"),
            Message(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="c1", name="calc", arguments={"x": 1})],
            ),
            Message(role="tool", tool_call_id="c1", name="calc", content="2"),
            Message(role="assistant", content="a1"),
            Message(role="user", content="u2"),
            Message(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="c2", name="calc", arguments={"x": 3})],
            ),
            Message(role="tool", tool_call_id="c2", name="calc", content="6"),
            Message(role="assistant", content="a2"),
        ]
        compacted = compact_history(msgs, max_messages=5)
        self.assertEqual(compacted[0].role, "system")
        # Ensure no orphaned tool message exists without its assistant tool_calls right before it.
        for i, m in enumerate(compacted):
            if m.role == "tool":
                self.assertGreater(i, 0)
                self.assertEqual(compacted[i - 1].role, "assistant")
                self.assertTrue(bool(compacted[i - 1].tool_calls))

    def test_file_session_memory_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mem1 = FileSessionMemory(tmp, max_messages=10)
            mem1.append("user/1", [Message(role="user", content="hi"), Message(role="assistant", content="hello")])

            mem2 = FileSessionMemory(tmp, max_messages=10)
            loaded = mem2.get_messages("user/1")
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].content, "hi")
            self.assertEqual(loaded[1].content, "hello")

            mem2.clear("user/1")
            self.assertEqual(mem2.get_messages("user/1"), [])


class TestAgentLoop(unittest.TestCase):
    def test_multi_step_tool_calling_and_streaming(self) -> None:
        provider = ScriptedProvider(
            [
                ModelReply(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="call_1", name="calculate", arguments={"expression": "6 * 7"})],
                    ),
                    usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                ),
                ModelReply(
                    message=Message(role="assistant", content="The answer is 42."),
                    usage=Usage(prompt_tokens=20, completion_tokens=6, total_tokens=26),
                ),
            ]
        )
        agent = Agent(provider, tools=[calculate])
        events = list(agent.run_stream("What is 6 * 7?", session_id="s1"))
        kinds = [e.kind for e in events]
        self.assertIn("tool_start", kinds)
        self.assertIn("tool_end", kinds)
        self.assertIn("text_delta", kinds)
        self.assertEqual(events[-1].kind, "final")
        result = events[-1].result
        assert result is not None
        self.assertEqual(result.output, "The answer is 42.")
        self.assertEqual(result.usage.total_tokens, 41)
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(result.steps[0].tool_outputs["call_1"], "42")

    def test_parallel_tool_calls(self) -> None:
        @tool
        def slow_echo(label: str) -> str:
            """Return label after brief pause."""
            time.sleep(0.05)
            return f"echo:{label}"

        provider = ScriptedProvider(
            [
                ModelReply(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ToolCall(id="t1", name="slow_echo", arguments={"label": "a"}),
                            ToolCall(id="t2", name="slow_echo", arguments={"label": "b"}),
                            ToolCall(id="t3", name="slow_echo", arguments={"label": "c"}),
                        ],
                    )
                ),
                ModelReply(message=Message(role="assistant", content="All done.")),
            ]
        )
        agent = Agent(provider, tools=[slow_echo], parallel_tool_calls=True)
        res = agent.run("run all")
        self.assertEqual(res.output, "All done.")
        self.assertEqual(
            res.steps[0].tool_outputs,
            {"t1": "echo:a", "t2": "echo:b", "t3": "echo:c"},
        )

    def test_loop_guard_and_hooks(self) -> None:
        repeated = ModelReply(
            message=Message(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="c", name="calculate", arguments={"expression": "1+1"})],
            )
        )
        provider = ScriptedProvider([repeated, repeated, repeated, repeated])
        agent = Agent(provider, tools=[calculate], max_steps=6, max_repeated_calls=3)
        res = agent.run("loop", session_id="loop-test")
        self.assertEqual(res.stopped_reason, "loop_detected")
        # Memory must not end with an unmatched assistant tool_calls turn.
        saved = agent.memory.get_messages("loop-test")
        self.assertFalse(any(m.role == "assistant" and m.tool_calls and i == len(saved) - 1 for i, m in enumerate(saved)))

        # Hooks: block a tool call and post-process output.
        hooks = AgentHooks(
            on_before_tool=lambda call: "Blocked by policy" if call.name == "calculate" else None,
            on_after_tool=lambda call, out: f"[audited] {out}",
        )
        provider2 = ScriptedProvider(
            [
                ModelReply(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="c1", name="calculate", arguments={"expression": "2+2"})],
                    )
                ),
                ModelReply(message=Message(role="assistant", content="Understood.")),
            ]
        )
        guarded = Agent(provider2, tools=[calculate], hooks=hooks)
        res2 = guarded.run("try calc")
        self.assertEqual(res2.steps[0].tool_outputs["c1"], "[audited] Blocked by policy")

    def test_sub_agent_delegation(self) -> None:
        math_provider = ScriptedProvider(
            [
                ModelReply(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="m1", name="calculate", arguments={"expression": "12 * 12"})],
                    )
                ),
                ModelReply(message=Message(role="assistant", content="144")),
            ]
        )
        math_agent = Agent(math_provider, name="math-worker", tools=[calculate])

        manager_provider = ScriptedProvider(
            [
                ModelReply(
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[ToolCall(id="d1", name="ask_math", arguments={"task": "Compute 12 * 12"})],
                    )
                ),
                ModelReply(message=Message(role="assistant", content="Math worker reported 144.")),
            ]
        )
        manager = Agent(
            manager_provider,
            name="manager",
            tools=[math_agent.as_tool(name="ask_math", description="Solve math tasks")],
        )
        res = manager.run("What is 12 squared?")
        self.assertEqual(res.output, "Math worker reported 144.")
        self.assertEqual(res.steps[0].tool_outputs["d1"], "144")


class _MockUpstreamOpenAIServer:
    """Real local HTTP server mimicking OpenAI /v1/chat/completions (sync + chunked SSE tool calls)."""

    def __init__(self) -> None:
        self.fail_first_request = False
        self.request_count = 0
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> None:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                outer.request_count += 1
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))

                if outer.fail_first_request and outer.request_count == 1:
                    err = json.dumps({"error": {"message": "temporary overload", "type": "server_error"}}).encode()
                    self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                messages = body.get("messages", [])
                stream = bool(body.get("stream", False))
                has_tool_result = any(m.get("role") == "tool" for m in messages)
                last_tool = next((m.get("content") for m in reversed(messages) if m.get("role") == "tool"), "")
                user_msgs = [m.get("content", "") for m in messages if m.get("role") == "user"]

                if not stream:
                    if not has_tool_result and body.get("tools") and "calc" in (user_msgs[-1] if user_msgs else ""):
                        resp = {
                            "id": "chatcmpl-up-1",
                            "object": "chat.completion",
                            "model": body.get("model", "mock-gpt"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_abc",
                                                "type": "function",
                                                "function": {
                                                    "name": "calculate",
                                                    "arguments": json.dumps({"expression": "15 + 27"}),
                                                },
                                            }
                                        ],
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                        }
                    else:
                        if has_tool_result:
                            reply_text = f"Computed result is {last_tool}."
                        else:
                            reply_text = f"Memory turns={len(user_msgs)}; last={user_msgs[-1] if user_msgs else ''}"
                        resp = {
                            "id": "chatcmpl-up-2",
                            "object": "chat.completion",
                            "model": body.get("model", "mock-gpt"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": reply_text},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22},
                        }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                # SSE Streaming with chunked tool_calls arguments!
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def send_chunk(obj: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if not has_tool_result and body.get("tools"):
                    send_chunk(
                        {
                            "model": "mock-gpt",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_stream_1",
                                                "type": "function",
                                                "function": {"name": "calc", "arguments": '{"expr'},
                                            }
                                        ],
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                    send_chunk(
                        {
                            "model": "mock-gpt",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"name": "ulate", "arguments": 'ession": "9 * 9"}'},
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                        }
                    )
                else:
                    for piece in ["Result: ", f"{last_tool}", "!"]:
                        send_chunk(
                            {
                                "model": "mock-gpt",
                                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                            }
                        )
                    send_chunk(
                        {
                            "model": "mock-gpt",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 14, "completion_tokens": 4, "total_tokens": 18},
                        }
                    )

                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None


class TestOpenAIClientAndServerEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.upstream = _MockUpstreamOpenAIServer()
        self.upstream.start()

    def tearDown(self) -> None:
        self.upstream.stop()

    def test_client_retry_and_end_to_end_agent_server(self) -> None:
        self.upstream.fail_first_request = True
        upstream_client = OpenAIClient(
            model="mock-gpt",
            api_key="upstream-key",
            base_url=self.upstream.base_url,
            max_retries=2,
            retry_backoff=0.02,
        )
        agent = Agent(
            provider=upstream_client,
            name="demo-agent",
            tools=[calculate],
            memory=SlidingWindowMemory(max_messages=20),
        )

        with OpenAIServer({"demo-agent": agent}, host="127.0.0.1", port=0, api_key="secret-token") as srv:
            # 1. Health endpoint works without auth
            health_url = f"http://{srv.address[0]}:{srv.address[1]}/health"
            with urllib_request.urlopen(health_url, timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["agents"], ["demo-agent"])

            # 2. Unauthorized client gets 401
            bad_client = OpenAIClient(model="demo-agent", api_key="wrong", base_url=srv.base_url, max_retries=0)
            with self.assertRaises(OpenAIError) as ctx:
                bad_client.list_models()
            self.assertEqual(ctx.exception.status_code, 401)

            # 3. Authorized client lists models and calls non-streaming Agent completion
            client = OpenAIClient(model="demo-agent", api_key="secret-token", base_url=srv.base_url, max_retries=0)
            models = client.list_models()
            self.assertEqual([m["id"] for m in models], ["demo-agent"])

            reply = client.complete([Message(role="user", content="please calc 15+27")])
            self.assertEqual(reply.message.content, "Computed result is 42.")
            self.assertEqual(reply.usage.total_tokens, 42)
            # First upstream call failed with 503 and retried transparently!
            self.assertGreaterEqual(self.upstream.request_count, 3)

            # 4. Streaming Agent completion (upstream streams chunked tool calls -> agent runs tool -> streams answer)
            streamed_parts: list[str] = []
            final_reply: ModelReply | None = None
            for chunk in client.stream([Message(role="user", content="stream calc")]):
                if chunk.text_delta:
                    streamed_parts.append(chunk.text_delta)
                if chunk.reply is not None:
                    final_reply = chunk.reply

            self.assertEqual("".join(streamed_parts), "Result: 81!")
            assert final_reply is not None
            self.assertEqual(final_reply.message.content, "Result: 81!")
            self.assertEqual(final_reply.usage.total_tokens, 33)

            # 5. Stateful server session via X-Session-Id header
            session_client = OpenAIClient(
                model="demo-agent",
                api_key="secret-token",
                base_url=srv.base_url,
                default_headers={"X-Session-Id": "conv-99"},
                max_retries=0,
            )
            r1 = session_client.complete([Message(role="user", content="hello one")])
            self.assertIn("Memory turns=1", r1.message.content or "")
            r2 = session_client.complete([Message(role="user", content="hello two")])
            self.assertIn("Memory turns=2", r2.message.content or "")


if __name__ == "__main__":
    unittest.main()
