"""Zero-dependency OpenAI-compatible HTTP Server exposing ZeroAgent instances."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any
from urllib.parse import urlparse
import uuid

from .agent import Agent
from .schema import Message


class OpenAIServer:
    """Exposes one or more Agents via OpenAI-compatible /v1/models and /v1/chat/completions."""

    def __init__(
        self,
        agents: dict[str, Agent] | Agent,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        api_key: str | None = None,
        default_agent: str | None = None,
        fallback_to_default: bool = True,
    ) -> None:
        if isinstance(agents, Agent):
            self.agents: dict[str, Agent] = {agents.name: agents}
        else:
            if not agents:
                raise ValueError("At least one Agent must be registered.")
            self.agents = dict(agents)

        self.default_agent = default_agent or next(iter(self.agents))
        if self.default_agent not in self.agents:
            raise ValueError(f"default_agent '{self.default_agent}' not found in agents.")

        self.host = host
        self.port = port
        self.api_key = api_key
        self.fallback_to_default = fallback_to_default
        self._created_ts = int(time.time())
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        if self._httpd is not None:
            host, port = self._httpd.server_address[:2]
            return str(host), int(port)
        return self.host, self.port

    @property
    def base_url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}/v1"

    def _resolve_agent(self, model_name: str | None) -> tuple[str, Agent] | None:
        if model_name and model_name in self.agents:
            return model_name, self.agents[model_name]
        if self.fallback_to_default:
            return self.default_agent, self.agents[self.default_agent]
        return None

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                # Silence noisy default stderr logging; users can hook or wrap if needed.
                return

            def _send_cors_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Session-Id")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _send_error_json(self, status: int, message: str, error_type: str = "invalid_request_error") -> None:
                self._send_json(
                    status,
                    {
                        "error": {
                            "message": message,
                            "type": error_type,
                            "code": status,
                        }
                    },
                )

            def _check_auth(self) -> bool:
                if not owner.api_key:
                    return True
                auth = self.headers.get("Authorization", "")
                if auth == f"Bearer {owner.api_key}":
                    return True
                self._send_error_json(
                    HTTPStatus.UNAUTHORIZED,
                    "Invalid or missing Bearer API key.",
                    error_type="authentication_error",
                )
                return False

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(HTTPStatus.NO_CONTENT)
                self._send_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path.rstrip("/")
                if path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {"status": "ok", "agents": sorted(owner.agents.keys())},
                    )
                    return

                if not self._check_auth():
                    return

                if path == "/v1/models":
                    data = [
                        {
                            "id": name,
                            "object": "model",
                            "created": owner._created_ts,
                            "owned_by": "zeroagent",
                        }
                        for name in owner.agents
                    ]
                    self._send_json(HTTPStatus.OK, {"object": "list", "data": data})
                    return

                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_auth():
                    return

                path = urlparse(self.path).path.rstrip("/")
                if path != "/v1/chat/completions":
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")
                    return

                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header.")
                    return

                raw_body = self.rfile.read(content_length)
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")
                    return

                if not isinstance(body, dict):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object.")
                    return

                raw_messages = body.get("messages")
                if not isinstance(raw_messages, list) or not raw_messages:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, "'messages' must be a non-empty list.")
                    return

                requested_model = body.get("model")
                resolved = owner._resolve_agent(requested_model)
                if resolved is None:
                    self._send_error_json(
                        HTTPStatus.NOT_FOUND,
                        f"Model '{requested_model}' not found.",
                        error_type="model_not_found",
                    )
                    return

                agent_id, agent = resolved
                messages = [Message.from_openai(m) for m in raw_messages if isinstance(m, dict)]
                temperature = body.get("temperature")
                max_tokens = body.get("max_tokens")
                stream = bool(body.get("stream", False))

                # If X-Session-Id is sent, maintain server-side session memory using the latest user message.
                session_id = self.headers.get("X-Session-Id")
                if session_id:
                    last_user = next((m for m in reversed(messages) if m.role == "user"), messages[-1])
                    agent_input: str | list[Message] = last_user.content or ""
                else:
                    agent_input = messages

                completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
                created = int(time.time())

                if not stream:
                    try:
                        result = agent.run(
                            agent_input,
                            session_id=session_id,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    except Exception as exc:
                        self._send_error_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                            f"Agent execution failed: {exc}",
                            error_type="server_error",
                        )
                        return

                    finish_reason = "length" if result.stopped_reason == "max_steps" else "stop"
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "id": completion_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": agent_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": result.output,
                                    },
                                    "finish_reason": finish_reason,
                                }
                            ],
                            "usage": result.usage.to_openai(),
                        },
                    )
                    return

                # SSE Streaming mode (OpenAI chat.completion.chunk protocol)
                self.send_response(HTTPStatus.OK)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def _emit_sse(data_obj: dict[str, Any]) -> None:
                    chunk_str = f"data: {json.dumps(data_obj, ensure_ascii=False)}\n\n"
                    self.wfile.write(chunk_str.encode("utf-8"))
                    self.wfile.flush()

                _emit_sse(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": agent_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }
                )

                final_result = None
                emitted_any_text = False
                try:
                    for event in agent.run_stream(
                        agent_input,
                        session_id=session_id,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ):
                        if event.kind == "text_delta" and event.text:
                            emitted_any_text = True
                            _emit_sse(
                                {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": agent_id,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": event.text},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )
                        elif event.kind == "final":
                            final_result = event.result
                except Exception as exc:
                    _emit_sse(
                        {
                            "error": {
                                "message": f"Agent stream failed: {exc}",
                                "type": "server_error",
                            }
                        }
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                if not emitted_any_text and final_result is not None and final_result.output:
                    _emit_sse(
                        {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": agent_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": final_result.output},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )

                finish_reason = (
                    "length"
                    if final_result is not None and final_result.stopped_reason == "max_steps"
                    else "stop"
                )
                end_chunk: dict[str, Any] = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": agent_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                if final_result is not None:
                    end_chunk["usage"] = final_result.usage.to_openai()
                _emit_sse(end_chunk)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        return Handler

    def start_background(self) -> None:
        """Start the HTTP server in a background daemon thread."""
        if self._httpd is not None:
            return
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler_class())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        """Start the HTTP server and block until KeyboardInterrupt or shutdown()."""
        if self._httpd is None:
            self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler_class())
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            self.shutdown()

    def shutdown(self) -> None:
        """Stop the HTTP server cleanly."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> OpenAIServer:
        self.start_background()
        return self

    def __exit__(self, *args: Any) -> None:
        self.shutdown()
