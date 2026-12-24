"""Basic ZeroAgent example: custom tool + built-in tools + streaming output."""

from __future__ import annotations

import os
from typing import Annotated

from zeroagent import Agent, OpenAIClient, calculate, get_current_time, tool


@tool
def get_weather(
    city: Annotated[str, "City name, e.g. Taipei or Tokyo"],
) -> dict[str, str]:
    """Look up current weather for a city (demo stub)."""
    sample = {
        "taipei": {"condition": "Partly Cloudy", "temp_c": "24"},
        "tokyo": {"condition": "Clear", "temp_c": "18"},
    }
    return sample.get(city.lower(), {"condition": "Sunny", "temp_c": "22"})


def main() -> None:
    # Works with OpenAI, DeepSeek, Ollama, vLLM, OpenRouter, etc.
    client = OpenAIClient(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )
    agent = Agent(
        provider=client,
        name="assistant",
        tools=[calculate, get_current_time, get_weather],
    )

    prompt = "台北現在幾點（UTC+8）？天氣如何？順便幫我算 (18 + 24) / 2。"
    print(f"User: {prompt}\n")

    for event in agent.run_stream(prompt, session_id="demo"):
        if event.kind == "tool_start":
            print(f"[tool -> {event.tool_name}({event.tool_arguments})]")
        elif event.kind == "tool_end":
            print(f"[tool <- {event.tool_output}]")
        elif event.kind == "text_delta":
            print(event.text, end="", flush=True)
        elif event.kind == "final" and event.result is not None:
            print(f"\n\n--- tokens: {event.result.usage.total_tokens}, steps: {len(event.result.steps)} ---")


if __name__ == "__main__":
    main()
