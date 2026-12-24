"""Optional, safe built-in tools implemented with Python's standard library."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import math
import operator
from pathlib import Path
from typing import Annotated, Any

from .tools import Tool, tool

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_math_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent magnitude exceeds safety limit (1000).")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function '{node.func.id}'.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in math expressions.")
        args = [_eval_math_node(arg) for arg in node.args]
        return fn(*args)
    raise ValueError(f"Unsupported syntax in expression: {type(node).__name__}")


@tool
def calculate(
    expression: Annotated[str, "Arithmetic expression such as '2 * (3 + 4)' or 'sqrt(144)'"],
) -> str:
    """Safely evaluate a mathematical expression without using eval()."""
    tree = ast.parse(expression.strip(), mode="eval")
    value = _eval_math_node(tree)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


@tool
def get_current_time(
    tz_offset_hours: Annotated[int, "UTC offset in whole hours, e.g. 8 for Asia/Taipei"] = 0,
) -> str:
    """Return the current date and time in ISO 8601 format."""
    if not -12 <= tz_offset_hours <= 14:
        raise ValueError("tz_offset_hours must be between -12 and 14.")
    tz = timezone(timedelta(hours=tz_offset_hours))
    return datetime.now(tz).isoformat(timespec="seconds")


def make_filesystem_tools(root_dir: str | Path, *, max_read_bytes: int = 32_768) -> list[Tool]:
    """Create sandboxed list/read/write file tools restricted to root_dir."""
    root = Path(root_dir).resolve()

    def _resolve_safe(rel_path: str) -> Path:
        candidate = (root / rel_path).resolve()
        if not candidate.is_relative_to(root):
            raise PermissionError(f"Path escapes sandbox root: {rel_path}")
        return candidate

    @tool
    def list_files(
        subdir: Annotated[str, "Relative subdirectory path inside workspace"] = ".",
    ) -> list[str]:
        """List files and folders inside the workspace directory."""
        target = _resolve_safe(subdir)
        if not target.exists() or not target.is_dir():
            raise FileNotFoundError(f"Directory not found: {subdir}")
        entries = []
        for entry in sorted(target.iterdir()):
            rel = entry.relative_to(root).as_posix()
            entries.append(f"{rel}/" if entry.is_dir() else rel)
        return entries

    @tool
    def read_file(
        path: Annotated[str, "Relative file path to read inside workspace"],
    ) -> str:
        """Read UTF-8 text content from a file inside the workspace."""
        target = _resolve_safe(path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        raw = target.read_bytes()
        if len(raw) > max_read_bytes:
            snippet = raw[:max_read_bytes].decode("utf-8", errors="replace")
            return f"{snippet}\n\n[truncated: file exceeded {max_read_bytes} bytes]"
        return raw.decode("utf-8", errors="replace")

    @tool
    def write_file(
        path: Annotated[str, "Relative file path to write inside workspace"],
        content: Annotated[str, "UTF-8 text content to save"],
    ) -> str:
        """Write UTF-8 text content to a file inside the workspace."""
        target = _resolve_safe(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {target.relative_to(root).as_posix()}"

    return [list_files, read_file, write_file]
