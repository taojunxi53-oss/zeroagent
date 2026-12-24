"""ZeroAgent: A zero-dependency, OpenAI-compatible Python Agent framework built from scratch."""

from .agent import Agent, AgentHooks
from .builtin_tools import calculate, get_current_time, make_filesystem_tools
from .client import ModelProvider, OpenAIClient, OpenAIError
from .memory import FileSessionMemory, MemoryStore, SlidingWindowMemory, compact_history
from .schema import (
    AgentEvent,
    AgentResult,
    Message,
    ModelReply,
    StepRecord,
    StreamChunk,
    ToolCall,
    ToolSpec,
    Usage,
)
from .server import OpenAIServer
from .tools import Tool, ToolRegistry, build_schema_from_callable, tool

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentHooks",
    "AgentResult",
    "FileSessionMemory",
    "MemoryStore",
    "Message",
    "ModelProvider",
    "ModelReply",
    "OpenAIClient",
    "OpenAIError",
    "OpenAIServer",
    "SlidingWindowMemory",
    "StepRecord",
    "StreamChunk",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "ToolSpec",
    "Usage",
    "build_schema_from_callable",
    "calculate",
    "compact_history",
    "get_current_time",
    "make_filesystem_tools",
    "tool",
]
