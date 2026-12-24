"""Expose a ZeroAgent as an OpenAI-compatible HTTP Server (/v1/models & /v1/chat/completions)."""

from __future__ import annotations

import os

from zeroagent import Agent, FileSessionMemory, OpenAIClient, OpenAIServer, calculate, get_current_time


def main() -> None:
    provider = OpenAIClient(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )

    assistant = Agent(
        provider=provider,
        name="zero-assistant",
        system_prompt="You are ZeroAgent, a concise and accurate AI assistant.",
        tools=[calculate, get_current_time],
        memory=FileSessionMemory("./.sessions"),
    )

    host = os.getenv("ZEROAGENT_HOST", "127.0.0.1")
    port = int(os.getenv("ZEROAGENT_PORT", "8000"))
    server_api_key = os.getenv("ZEROAGENT_API_KEY") or None

    server = OpenAIServer(
        agents={"zero-assistant": assistant},
        host=host,
        port=port,
        api_key=server_api_key,
    )
    print(f"ZeroAgent OpenAI-compatible server listening on http://{host}:{port}/v1")
    print("Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions")
    server.serve_forever()


if __name__ == "__main__":
    main()
