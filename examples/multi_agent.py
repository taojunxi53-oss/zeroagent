"""Multi-agent delegation example using Agent.as_tool()."""

from __future__ import annotations

import os

from zeroagent import Agent, OpenAIClient, calculate, make_filesystem_tools


def main() -> None:
    provider = OpenAIClient(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )

    math_agent = Agent(
        provider=provider,
        name="math-specialist",
        system_prompt="You solve math problems accurately using the calculate tool.",
        tools=[calculate],
    )

    workspace_agent = Agent(
        provider=provider,
        name="file-specialist",
        system_prompt="You inspect and organize files inside the workspace.",
        tools=make_filesystem_tools("."),
    )

    coordinator = Agent(
        provider=provider,
        name="coordinator",
        system_prompt="Break user requests down and delegate to specialist agents when helpful.",
        tools=[
            math_agent.as_tool(name="delegate_math", description="Delegate calculations to the math specialist."),
            workspace_agent.as_tool(name="delegate_files", description="Delegate local file tasks to the file specialist."),
        ],
    )

    result = coordinator.run("請幫我計算 (125 * 8) + sqrt(625)，並列出當前目錄的檔案。")
    print(result.output)


if __name__ == "__main__":
    main()
