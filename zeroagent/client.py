"""Zero-dependency OpenAI-compatible HTTP client (sync + SSE streaming)."""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
import time
from typing import Any, Protocol
from urllib import error as urllib_error
from urllib import request as urllib_request

from .schema import Message, ModelReply, StreamChunk, ToolCall, ToolSpec, Usage


class OpenAIError(RuntimeError):
    """Raised when an OpenAI-compatible endpoint returns an error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.body = body


class ModelProvider(Protocol):
    """Minimal interface any LLM backend must implement for ZeroAgent."""

    model: str

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ModelReply: ...

    def stream(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]: ...


_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class OpenAIClient:
    """Pure-stdlib client for any OpenAI Chat Completions compatible API."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_backoff: float = 0.8,
        organization: str | None = None,
        default_headers: dict[str, str] | None = None,
        include_stream_usage: bool = False,
    ) -> None:
        self.model = model
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        raw_base = base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.base_url = raw_base.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.retry_backoff = max(0.0, retry_backoff)
        self.organization = organization
        self.default_headers = dict(default_headers or {})
        self.include_stream_usage = include_stream_usage

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.organization:
            headers["OpenAI-Organization"] = self.organization
        headers.update(self.default_headers)
        return headers

    def _build_payload(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_openai() for m in messages],
            "stream": stream,
        }
        if tools:
            payload["tools"] = [t.to_openai() for t in tools]
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream and self.include_stream_usage:
            payload["stream_options"] = {"include_usage": True}
        if extra_body:
            payload.update(extra_body)
        return payload

    def _open_with_retry(self, req: urllib_request.Request) -> Any:
        attempt = 0
        while True:
            try:
                return urllib_request.urlopen(req, timeout=self.timeout)
            except urllib_error.HTTPError as exc:
                raw_body = ""
                try:
                    raw_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    pass

                if exc.code in _RETRYABLE_STATUS and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = self.retry_backoff * (2**attempt)
                    if retry_after:
                        try:
                            delay = max(delay, float(retry_after))
                        except ValueError:
                            pass
                    time.sleep(delay)
                    attempt += 1
                    continue

                err_msg = f"HTTP {exc.code}: {raw_body or exc.reason}"
                err_type: str | None = None
                try:
                    parsed = json.loads(raw_body)
                    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                        err_obj = parsed["error"]
                        err_msg = str(err_obj.get("message") or err_msg)
                        err_type = err_obj.get("type")
                except json.JSONDecodeError:
                    pass

                raise OpenAIError(
                    err_msg,
                    status_code=exc.code,
                    error_type=err_type,
                    body=raw_body,
                ) from exc
            except urllib_error.URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * (2**attempt))
                    attempt += 1
                    continue
                raise OpenAIError(f"Network error contacting {req.full_url}: {exc.reason}") from exc

    def list_models(self) -> list[dict[str, Any]]:
        """Call GET /models on the configured OpenAI-compatible server."""
        url = f"{self.base_url}/models"
        req = urllib_request.Request(url, headers=self._build_headers(), method="GET")
        with self._open_with_retry(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data")
        return models if isinstance(models, list) else []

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
        """Send a non-streaming POST /chat/completions request."""
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
            extra_body=extra_body,
            stream=False,
        )
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib_request.Request(url, data=body_bytes, headers=self._build_headers(), method="POST")

        with self._open_with_retry(req) as resp:
            raw_data = json.loads(resp.read().decode("utf-8"))

        choices = raw_data.get("choices") or []
        if not choices:
            raise OpenAIError("Model response contained no choices.", body=json.dumps(raw_data))

        first = choices[0]
        message = Message.from_openai(first.get("message") or {"role": "assistant", "content": ""})
        usage = Usage.from_openai(raw_data.get("usage"))
        return ModelReply(
            message=message,
            finish_reason=first.get("finish_reason"),
            usage=usage,
            model=str(raw_data.get("model", self.model)),
            raw=raw_data,
        )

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
        """Send a streaming POST /chat/completions request and parse SSE deltas."""
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
            extra_body=extra_body,
            stream=True,
        )
        headers = self._build_headers()
        headers["Accept"] = "text/event-stream"
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib_request.Request(url, data=body_bytes, headers=headers, method="POST")

        content_parts: list[str] = []
        tool_buffers: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage = Usage()
        model_name = self.model

        with self._open_with_retry(req) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if event.get("model"):
                    model_name = str(event["model"])
                if event.get("usage"):
                    usage = Usage.from_openai(event["usage"])

                choices = event.get("choices") or []
                if not choices:
                    continue

                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])

                delta = choice.get("delta") or {}
                text_piece = delta.get("content")
                if text_piece:
                    content_parts.append(text_piece)
                    yield StreamChunk(text_delta=text_piece)

                for tc_delta in delta.get("tool_calls") or []:
                    idx = int(tc_delta.get("index", 0))
                    buf = tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc_delta.get("id"):
                        buf["id"] = str(tc_delta["id"])
                    fn_delta = tc_delta.get("function") or {}
                    if fn_delta.get("name"):
                        buf["name"] += str(fn_delta["name"])
                    if fn_delta.get("arguments"):
                        buf["arguments"] += str(fn_delta["arguments"])

        assembled_calls: list[ToolCall] = []
        for idx in sorted(tool_buffers):
            buf = tool_buffers[idx]
            assembled_calls.append(
                ToolCall.from_openai(
                    {
                        "id": buf["id"] or f"call_{idx}",
                        "type": "function",
                        "function": {
                            "name": buf["name"],
                            "arguments": buf["arguments"] or "{}",
                        },
                    }
                )
            )

        final_text = "".join(content_parts)
        final_message = Message(
            role="assistant",
            content=final_text if (final_text or not assembled_calls) else None,
            tool_calls=assembled_calls,
        )
        yield StreamChunk(
            reply=ModelReply(
                message=final_message,
                finish_reason=finish_reason,
                usage=usage,
                model=model_name,
            )
        )
