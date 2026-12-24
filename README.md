# ZeroAgent

從零開發的極簡 Python Agent 框架：**純 Python 標準庫、零第三方依賴**，同時提供雙向 OpenAI 接口兼容：

- **Outbound（客戶端）**：直接呼叫任何 OpenAI Chat Completions 兼容端點（OpenAI、DeepSeek、Ollama、vLLM、OpenRouter 等），支援同步與 SSE 串流及 Function/Tool Calling。
- **Inbound（服務端）**：將你的 Agent 直接封裝成標準 OpenAI HTTP Server（`GET /v1/models`、`POST /v1/chat/completions`，含 `stream: true` SSE），任何 OpenAI SDK、curl 或前端對話介面皆可直接對接。

## 核心模組結構

| 模組 | 職責 |
| --- | --- |
| `zeroagent/schema.py` | 訊息、ToolCall、Usage、ModelReply、AgentEvent 等核心資料模型與 OpenAI 格式轉換 |
| `zeroagent/tools.py` | `@tool` 裝飾器、`ToolRegistry`、從 Python 型別註解與 Docstring 自動推導 JSON Schema |
| `zeroagent/builtin_tools.py` | 內建安全工具：AST 安全計算器（不用 `eval`）、時區時間、沙盒限制檔案讀寫 |
| `zeroagent/client.py` | 純 `urllib` OpenAI 兼容 HTTP 客戶端（自動重試、SSE 串流與分片 `tool_calls` 重組） |
| `zeroagent/memory.py` | 執行緒安全滑動視窗記憶（保證不拆散 `tool_calls` 與 `tool` 回傳配對）與 JSONL 磁碟持久化 |
| `zeroagent/agent.py` | ReAct 工具迴圈、串流事件、並行工具呼叫、迴圈防呆、`AgentHooks` 攔截器、`as_tool()` 子 Agent 委派 |
| `zeroagent/server.py` | 純 `http.server` OpenAI 兼容服務端（支援 Bearer Auth、CORS、無狀態與 `X-Session-Id` 有狀態對話） |

## 快速開始

### 1. 建立 Agent 並註冊工具

```python
from typing import Annotated
from zeroagent import Agent, OpenAIClient, calculate, tool

@tool
def greet(name: Annotated[str, "User name"]) -> str:
    """Greet someone warmly."""
    return f"Hello, {name}!"

client = OpenAIClient(
    model="gpt-4o-mini",
    api_key="YOUR_API_KEY",
    base_url="https://api.openai.com/v1",  # 也可換成 Ollama / DeepSeek / vLLM
)

agent = Agent(provider=client, tools=[calculate, greet])
result = agent.run("幫我算 18 * 24，然後跟 Alex 打招呼。")
print(result.output)
```

### 2. 啟動 OpenAI 兼容 HTTP Server

```python
from zeroagent import Agent, OpenAIClient, OpenAIServer, calculate

agent = Agent(
    provider=OpenAIClient(model="gpt-4o-mini"),
    name="my-agent",
    tools=[calculate],
)

server = OpenAIServer({"my-agent": agent}, host="127.0.0.1", port=8000, api_key="my-secret")
server.serve_forever()
```

啟動後即可用任意 OpenAI 兼容客戶端呼叫（加上 `X-Session-Id` header 即可啟用服務端多輪記憶）：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer my-secret" \
  -H "Content-Type: application/json" \
  -H "X-Session-Id: session-1" \
  -d '{
    "model": "my-agent",
    "stream": true,
    "messages": [{"role": "user", "content": "請計算 sqrt(256) + 10"}]
  }'
```

### 3. 執行測試

```bash
python3 -m unittest discover -s tests -v
```
