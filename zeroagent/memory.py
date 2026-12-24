"""Conversation memory management with tool-pair-safe sliding window and file persistence."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
from typing import Protocol

from .schema import Message


class MemoryStore(Protocol):
    """Protocol for pluggable conversation memory backends."""

    def get_messages(self, session_id: str) -> list[Message]: ...

    def append(self, session_id: str, messages: list[Message]) -> None: ...

    def replace(self, session_id: str, messages: list[Message]) -> None: ...

    def clear(self, session_id: str) -> None: ...


def _estimate_chars(msg: Message) -> int:
    total = len(msg.content or "")
    for tc in msg.tool_calls:
        total += len(tc.name) + len(tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False))
    return total + 16


def _group_atomic_blocks(messages: list[Message]) -> list[list[Message]]:
    """Group assistant tool_calls with their immediately following tool result messages."""
    blocks: list[list[Message]] = []
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        if msg.role == "assistant" and msg.tool_calls:
            group = [msg]
            idx += 1
            while idx < total and messages[idx].role == "tool":
                group.append(messages[idx])
                idx += 1
            blocks.append(group)
        else:
            blocks.append([msg])
            idx += 1
    return blocks


def compact_history(
    messages: list[Message],
    *,
    max_messages: int | None = None,
    max_chars: int | None = None,
) -> list[Message]:
    """Trim oldest conversation blocks while preserving system prompts and tool-call pairs."""
    if not messages:
        return []

    system_msgs = [m for m in messages if m.role == "system"]
    convo_msgs = [m for m in messages if m.role != "system"]
    blocks = _group_atomic_blocks(convo_msgs)

    def _msg_count(selected: list[list[Message]]) -> int:
        return len(system_msgs) + sum(len(b) for b in selected)

    def _char_count(selected: list[list[Message]]) -> int:
        return sum(_estimate_chars(m) for m in system_msgs) + sum(
            _estimate_chars(m) for b in selected for m in b
        )

    # Always keep at least the latest atomic block if present.
    while len(blocks) > 1:
        over_msgs = max_messages is not None and _msg_count(blocks) > max_messages
        over_chars = max_chars is not None and _char_count(blocks) > max_chars
        if not (over_msgs or over_chars):
            break
        blocks.pop(0)

    flattened = [m for block in blocks for m in block]
    return system_msgs + flattened


class SlidingWindowMemory:
    """Thread-safe in-memory session store with atomic tool-pair windowing."""

    def __init__(
        self,
        *,
        max_messages: int | None = 40,
        max_chars: int | None = None,
    ) -> None:
        self.max_messages = max_messages
        self.max_chars = max_chars
        self._lock = threading.RLock()
        self._sessions: dict[str, list[Message]] = {}

    def get_messages(self, session_id: str) -> list[Message]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def append(self, session_id: str, messages: list[Message]) -> None:
        if not messages:
            return
        with self._lock:
            current = self._sessions.get(session_id, [])
            updated = compact_history(
                current + list(messages),
                max_messages=self.max_messages,
                max_chars=self.max_chars,
            )
            self._sessions[session_id] = updated

    def replace(self, session_id: str, messages: list[Message]) -> None:
        with self._lock:
            self._sessions[session_id] = compact_history(
                list(messages),
                max_messages=self.max_messages,
                max_chars=self.max_chars,
            )

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def list_sessions(self) -> list[str]:
        with self._lock:
            return sorted(self._sessions.keys())


_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]")


class FileSessionMemory(SlidingWindowMemory):
    """JSONL file-backed session memory that survives process restarts."""

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        max_messages: int | None = 60,
        max_chars: int | None = None,
    ) -> None:
        super().__init__(max_messages=max_messages, max_chars=max_chars)
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _session_path(self, session_id: str) -> Path:
        safe_name = _SAFE_ID_RE.sub("_", session_id.strip()) or "default"
        return self.storage_dir / f"{safe_name}.jsonl"

    def _load_if_needed(self, session_id: str) -> list[Message]:
        if session_id in self._sessions:
            return self._sessions[session_id]
        path = self._session_path(session_id)
        loaded: list[Message] = []
        if path.exists():
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    loaded.append(Message.from_openai(json.loads(line)))
                except Exception:
                    continue
        self._sessions[session_id] = loaded
        return loaded

    def _persist(self, session_id: str, messages: list[Message]) -> None:
        path = self._session_path(session_id)
        tmp_path = path.with_suffix(".jsonl.tmp")
        lines = [json.dumps(m.to_openai(), ensure_ascii=False) for m in messages]
        tmp_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        tmp_path.replace(path)

    def get_messages(self, session_id: str) -> list[Message]:
        with self._lock:
            return list(self._load_if_needed(session_id))

    def append(self, session_id: str, messages: list[Message]) -> None:
        if not messages:
            return
        with self._lock:
            current = self._load_if_needed(session_id)
            updated = compact_history(
                current + list(messages),
                max_messages=self.max_messages,
                max_chars=self.max_chars,
            )
            self._sessions[session_id] = updated
            self._persist(session_id, updated)

    def replace(self, session_id: str, messages: list[Message]) -> None:
        with self._lock:
            updated = compact_history(
                list(messages),
                max_messages=self.max_messages,
                max_chars=self.max_chars,
            )
            self._sessions[session_id] = updated
            self._persist(session_id, updated)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            path = self._session_path(session_id)
            if path.exists():
                path.unlink()
