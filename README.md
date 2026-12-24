# ZeroAgent

純 Python 標準庫、零第三方依賴的輕量級 Agent 框架，專注於提供乾淨、可擴展的基礎 Agent 核心能力，並完整支援**雙向 OpenAI Chat Completions 接口兼容**：

- **Outbound（客戶端）**：直接對接 OpenAI、DeepSeek、Ollama、vLLM、OpenRouter 等任何 OpenAI 兼容端點，支援同步回應、SSE 串流與 Function / Tool Calling。
- **Inbound（服務端）**：將 Agent 直接封裝成標準 OpenAI HTTP Server（`GET /v1/models`、`POST /v1/chat/completions`，含 `stream: true` SSE），讓任何 OpenAI SDK、`curl` 或相容對話前端都能直接呼叫。

---

## 核心架構與功能

### 1. 資料模型與協議層（`zeroagent/schema.py`）
- 定義 `Message`、`ToolCall`、`ToolSpec`、`Usage`、`ModelReply`、`AgentResult`、`AgentEvent` 等核心資料結構。
- 內建與 OpenAI Wire Format 的雙向轉換與 Token 用量統計。

### 2. 工具系統與自動 Schema 推導（`zeroagent/tools.py`、`zeroagent/builtin_tools.py`）
- `@tool` 裝飾器與 `build_schema_from_callable()` 會解析 Python 型別註解（支援 `str`、`int`、`float`、`bool`、`Optional`、`Literal`、`list`、`dict`、`Enum`、`Annotated`）與 Docstring，自動產生標準 OpenAI Function JSON Schema。
- `ToolRegistry` 負責參數驗證與例外攔截，將錯誤轉為模型可讀的回饋訊息，避免單次工具失敗導致整個 Agent 迴圈中斷。
- 內建三組安全的標準庫工具：
  - `calculate`：基於 AST 的安全數學運算器（不使用 `eval`）。
  - `get_current_time`：支援時區偏移的 ISO 8601 時間查詢。
  - `make_filesystem_tools`：嚴格限制於指定根目錄的沙盒檔案列舉、讀取與寫入工具（防止路徑穿越）。

### 3. OpenAI 兼容客戶端（`zeroagent/client.py`）
- `OpenAIClient` 以純 `urllib.request` 實作，零外部依賴。
- 支援同步 `complete()`、SSE 串流 `stream()`（含分片 `tool_calls` 參數即時重組）以及 `list_models()`。
- 內建針對 HTTP `408 / 429 / 5xx` 與網路瞬斷的指數退避自動重試機制。

### 4. 對話記憶模組（`zeroagent/memory.py`）
- `SlidingWindowMemory`：執行緒安全的記憶體會話儲存，支援訊息數與字元預算裁切，並透過 `compact_history()` 確保**絕不拆散 `assistant(tool_calls)` 與緊接在後的 `tool` 回傳訊息**。
- `FileSessionMemory`：以 JSONL 格式將多會話記憶持久化至磁碟，重啟後可自動載入。

### 5. Agent 核心引擎（`zeroagent/agent.py`）
- 內建 ReAct 工具呼叫迴圈，提供同步 `run()` 與事件串流 `run_stream()`（發出 `step_start`、`text_delta`、`tool_start`、`tool_end`、`step_end`、`final` 等事件）。
- 支援可選的並行工具呼叫（`parallel_tool_calls=True`）、步數上限（`max_steps`）與重複呼叫迴圈防呆（`max_repeated_calls`）。
- 提供 `AgentHooks` 生命週期掛鉤（`on_step_start`、`on_model_reply`、`on_before_tool`、`on_after_tool`），便於實作日誌記錄、權限審批或輸出脫敏。
- 提供 `agent.as_tool()`，可將任意 Agent 直接封裝成工具，讓主 Agent 輕鬆委派子任務給專職子 Agent。

### 6. OpenAI 兼容 HTTP Server（`zeroagent/server.py`）
- `OpenAIServer` 以標準庫 `ThreadingHTTPServer` 實作，開箱提供：
  - `GET /health`
  - `GET /v1/models`（列出已註冊的 Agent 名稱）
  - `POST /v1/chat/completions`（支援 `stream: false` 與 `stream: true` SSE）
- 內建 Bearer Token 驗證、CORS 支援，以及透過 `X-Session-Id` Header 在無狀態與服務端有狀態記憶之間彈性切換。

---

## 目錄結構

```text
zeroagent/
├── zeroagent/
│   ├── __init__.py       # 對外公開介面匯出
│   ├── schema.py         # 核心資料模型與 OpenAI 協議轉換
│   ├── tools.py          # @tool 裝飾器、JSON Schema 推導與 ToolRegistry
│   ├── builtin_tools.py  # AST 計算器、時間與沙盒檔案工具
│   ├── client.py         # 純標準庫 OpenAI 兼容 HTTP 客戶端
│   ├── memory.py         # 滑動視窗與 JSONL 持久化記憶
│   ├── agent.py          # Agent 迴圈、串流、Hooks 與子 Agent 委派
│   └── server.py         # OpenAI 兼容 HTTP Server
├── examples/
│   ├── basic_agent.py    # 基礎工具與串流範例
│   ├── multi_agent.py    # 多 Agent 委派範例
│   └── run_server.py     # 啟動 OpenAI 兼容服務端範例
├── tests/
│   └── test_zeroagent.py # 單元與端對端整合測試
└── pyproject.toml
```

---

## 快速開始

環境需求：Python 3.11+（無需安裝任何第三方套件）。

### 1. 建立 Agent 並註冊自訂工具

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
    base_url="https://api.openai.com/v1",  # 亦可切換為 DeepSeek / Ollama / vLLM 等端點
)

agent = Agent(provider=client, tools=[calculate, greet])
result = agent.run("幫我算 18 * 24，然後跟 Alex 打招呼。")
print(result.output)
```

### 2. 串流輸出與工具執行事件

```python
for event in agent.run_stream("請計算 sqrt(256) + 10", session_id="demo"):
    if event.kind == "tool_start":
        print(f"[呼叫工具] {event.tool_name}({event.tool_arguments})")
    elif event.kind == "tool_end":
        print(f"[工具結果] {event.tool_output}")
    elif event.kind == "text_delta":
        print(event.text, end="", flush=True)
```

### 3. 子 Agent 委派（Multi-Agent）

```python
math_agent = Agent(provider=client, name="math-specialist", tools=[calculate])
coordinator = Agent(
    provider=client,
    name="coordinator",
    tools=[math_agent.as_tool(name="delegate_math", description="處理數學運算任務")],
)
print(coordinator.run("計算 (125 * 8) + sqrt(625)").output)
```

### 4. 啟動 OpenAI 兼容 HTTP Server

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

啟動後即可使用任意 OpenAI 兼容客戶端呼叫（傳入 `X-Session-Id` 即可啟用服務端多輪記憶）：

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

---

## 執行測試

```bash
python3 -m unittest discover -s tests -v
```
