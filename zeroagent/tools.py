"""Tool abstraction, registry, and Python-to-JSON-Schema generator."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
import inspect
import json
import types
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

from .schema import ToolCall, ToolSpec


def _python_type_to_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation into a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}

    origin = get_origin(annotation)
    args = get_args(annotation)

    # Support Annotated[T, "description"]
    if origin is Annotated and args:
        base_schema = _python_type_to_schema(args[0])
        for meta in args[1:]:
            if isinstance(meta, str) and "description" not in base_schema:
                base_schema["description"] = meta
        return base_schema

    # Support Optional[T] / T | None / Union[...]
    if origin in (Union, types.UnionType):
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_schema(non_none[0])
        return {"anyOf": [_python_type_to_schema(arg) for arg in non_none]}

    # Support Literal[...]
    if origin is Literal:
        values = list(args)
        schema: dict[str, Any] = {"enum": values}
        if values and all(isinstance(v, str) for v in values):
            schema["type"] = "string"
        elif values and all(isinstance(v, bool) for v in values):
            schema["type"] = "boolean"
        elif values and all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            schema["type"] = "integer"
        return schema

    # Support list[T] / tuple[T, ...]
    if origin in (list, tuple, set):
        item_schema = _python_type_to_schema(args[0]) if args else {}
        return {"type": "array", "items": item_schema}

    # Support dict[K, V]
    if origin is dict:
        val_schema = _python_type_to_schema(args[1]) if len(args) >= 2 else {}
        schema = {"type": "object"}
        if val_schema:
            schema["additionalProperties"] = val_schema
        return schema

    # Primitives and Enums
    if annotation is str:
        return {"type": "string"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is list:
        return {"type": "array"}
    if annotation is dict:
        return {"type": "object"}
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return {"enum": [member.value for member in annotation]}

    return {"type": "string"}


def _extract_param_docs(docstring: str | None) -> dict[str, str]:
    """Extract parameter descriptions from simple Google/Sphinx docstring blocks."""
    if not docstring:
        return {}
    docs: dict[str, str] = {}
    lines = docstring.splitlines()
    in_args_section = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args_section = True
            continue
        if stripped.lower() in ("returns:", "raises:", "examples:", "notes:"):
            in_args_section = False
            continue
        if stripped.startswith(":param "):
            rest = stripped[len(":param ") :]
            if ":" in rest:
                name_part, desc_part = rest.split(":", 1)
                param_name = name_part.strip().split()[-1]
                docs[param_name] = desc_part.strip()
        elif in_args_section and ":" in stripped:
            name_part, desc_part = stripped.split(":", 1)
            param_name = name_part.strip().split("(")[0].strip()
            if param_name.isidentifier():
                docs[param_name] = desc_part.strip()

    return docs


def build_schema_from_callable(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
) -> ToolSpec:
    """Inspect a Python function and build an OpenAI-compatible ToolSpec."""
    tool_name = name or fn.__name__
    raw_doc = inspect.getdoc(fn) or ""
    if description is not None:
        tool_desc = description
    else:
        # Use the first paragraph of the docstring as the tool description.
        first_para = raw_doc.split("\n\n", 1)[0].strip() if raw_doc else ""
        tool_desc = first_para or f"Invoke tool {tool_name}."

    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}

    param_docs = _extract_param_docs(raw_doc)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(param_name, param.annotation)
        prop_schema = _python_type_to_schema(annotation)
        if param_name in param_docs and "description" not in prop_schema:
            prop_schema["description"] = param_docs[param_name]
        if param.default is not inspect.Parameter.empty and param.default is not None:
            if isinstance(param.default, (str, int, float, bool)):
                prop_schema["default"] = param.default
        else:
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
        properties[param_name] = prop_schema

    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        parameters["required"] = required

    return ToolSpec(name=tool_name, description=tool_desc, parameters=parameters)


def _format_tool_output(value: Any) -> str:
    """Normalize any Python return value into a model-readable string."""
    if value is None:
        return "ok"
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


class Tool:
    """Executable tool wrapping a Python callable and its JSON Schema spec."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self.fn = fn
        inferred = build_schema_from_callable(fn, name=name, description=description)
        self.spec = ToolSpec(
            name=inferred.name,
            description=inferred.description,
            parameters=parameters if parameters is not None else inferred.parameters,
        )
        self._signature = inspect.signature(fn)
        self._accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in self._signature.parameters.values()
        )
        self._valid_param_names = {
            p_name
            for p_name, p in self._signature.parameters.items()
            if p.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }

    @property
    def name(self) -> str:
        return self.spec.name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    def execute(self, arguments: dict[str, Any]) -> str:
        """Validate arguments, invoke the underlying function, and return text."""
        if not isinstance(arguments, dict):
            return f"Tool error ({self.name}): arguments must be a JSON object."

        if not self._accepts_var_kw:
            unexpected = [k for k in arguments if k not in self._valid_param_names]
            if unexpected:
                return (
                    f"Tool error ({self.name}): unexpected argument(s): "
                    f"{', '.join(sorted(unexpected))}."
                )

        try:
            self._signature.bind(**arguments)
        except TypeError as exc:
            return f"Tool error ({self.name}): invalid arguments ({exc})."

        try:
            result = self.fn(**arguments)
            return _format_tool_output(result)
        except Exception as exc:
            return f"Tool error ({self.name}): {type(exc).__name__}: {exc}"


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    parameters: dict[str, Any] | None = None,
) -> Any:
    """Decorator turning a regular Python function into a ZeroAgent Tool."""

    def decorator(target: Callable[..., Any]) -> Tool:
        return Tool(target, name=name, description=description, parameters=parameters)

    if fn is not None:
        return decorator(fn)
    return decorator


class ToolRegistry:
    """Mutable registry managing tools available to an Agent."""

    def __init__(self, tools: list[Tool | Callable[..., Any]] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools or []:
            self.register(item)

    def register(self, item: Tool | Callable[..., Any]) -> Tool:
        wrapped = item if isinstance(item, Tool) else Tool(item)
        self._tools[wrapped.name] = wrapped
        return wrapped

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def execute_call(self, call: ToolCall) -> str:
        if call.parse_error is not None:
            return f"Tool error ({call.name}): {call.parse_error}"
        target = self._tools.get(call.name)
        if target is None:
            available = ", ".join(sorted(self._tools)) or "(none)"
            return f"Tool error: unknown tool '{call.name}'. Available tools: {available}."
        return target.execute(call.arguments)
