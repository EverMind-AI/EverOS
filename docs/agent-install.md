# Agent-Assisted EverOS Setup Guide

> This guide is written for AI agents (Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI, DeepSeek Harness, WorkBuddy, and any MCP client) setting up EverOS on a user's machine.

## Rules before running commands

1. **Ask before modifying anything.** Confirm which backend the user wants before installing packages or editing agent configuration files:
   - **Local self-hosted EverOS** (`http://127.0.0.1:8000`) — stores plain Markdown memories on disk in `~/.everos/`. Requires Python 3.12+ and an LLM API key (template defaults to OpenRouter).
   - **EverOS Cloud** (`https://everos.evermind.ai`) — hosted memory service with zero local server setup (supports OAuth MCP at `https://everos-mcp.evermind.ai/mcp` or an API key).
2. **Protect secrets.** Never echo API keys back in chat, never write secrets into project repositories, and keep host credential files private (`0600`). If the user prefers not to paste a key into chat, tell them the exact file path (`~/.everos/everos.toml`) so they can paste it directly.
3. **Detect, do not guess.** Check which agent hosts and runtimes are already installed before running host-specific commands.

---

## Step 1: Set up the EverOS backend

### Option A: Local self-hosted EverOS

Install EverOS (requires Python 3.12+; **`uv tool install`** is strongly preferred on macOS and modern Linux because system `python3` is often older than 3.12 or PEP 668 externally managed):

```bash
uv tool install --python 3.12 everos   # recommended (auto-manages Python 3.12)
# Alternative inside a Python 3.12+ virtualenv:
# pip install everos

everos init                             # creates ~/.everos/everos.toml and ome.toml
```

Ask the user to set `api_key` under `[llm]` in `~/.everos/everos.toml` **before** starting the server — starting with an empty `[llm].api_key` exits immediately with `LLMNotConfiguredError` (optional `[embedding]` and `[rerank]` unlock vector/hybrid search, reflection, and agentic retrieval).

`everos server start` runs **in the foreground** (there is no `--daemon` flag) and cold-starts in ~6–15 s while initializing SQLite/LanceDB. Launch it in the **background** so your shell does not block, then poll `/health`:

```bash
nohup everos server start > ~/.everos/server.log 2>&1 &
for i in $(seq 1 20); do
  curl -fsS http://127.0.0.1:8000/health 2>/dev/null && break
  sleep 1
done
```

Expect `"status":"ok"` from `/health`. If it does not come up within 20 s, inspect `~/.everos/server.log` without echoing any secret values.

### Option B: EverOS Cloud (no local server)

- For OAuth-capable MCP clients (**Claude Web / Desktop / Mobile**, **ChatGPT**, **Raycast**, **Google Antigravity**, or **VS Code** via the Official MCP Registry `io.github.EverMind-AI/everos`), connect directly to `https://everos-mcp.evermind.ai/mcp` and sign in with your EverOS account (see [Cloud MCP guide](https://docs.evermind.ai/cloud/mcp)).
- For API-key clients or the unified multi-agent CLI, have the user create an API key at [everos.evermind.ai](https://everos.evermind.ai).

---

## Step 2: Connect the user's agent(s)

Run the command(s) for each host the user wants connected:

### Official in-repo plugins (`plugins/`)

| Agent host | Connect command / entry |
| :--- | :--- |
| **Claude Code (native hooks + skills)** | `claude plugin marketplace add EverMind-AI/EverOS`<br>`claude plugin install everos@everos --scope user` |
| **Codex (native hooks)** | `codex plugin marketplace add EverMind-AI/EverOS`<br>`codex plugin add everos@everos` |
| **VS Code & GitHub Copilot CLI** | `copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin` |
| **OpenClaw & LobsterAI** | `npx --yes --package @everos-ai/openclaw-plugin everos-setup` |
| **DeepSeek Harness (DSH)** | `dsh plugin --profile web add @everos-ai/dsh-plugin` |
| **Hermes Agent** | `hermes plugins install everos` |
| **NVIDIA NeMo Relay** | See [`plugins/nemo-relay/README.md`](../plugins/nemo-relay/README.md) (`nemo-relay plugins install --user` or Python SDK) |
| **Google Antigravity** | See [`plugins/antigravity/README.md`](../plugins/antigravity/README.md) |
| **Dify (Self-Hosted & Cloud)** | Install from [Dify Marketplace (Self-Hosted)](https://marketplace.dify.ai/plugin/evermind-ai/everos) or [Dify Cloud](https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud) |

### Generic MCP clients (Cursor, Claude Desktop, Claude Code, Codex, and any stdio/HTTP MCP host)

- **PyPI `everos 1.8.0` (current default) & stdio hosts:** ensure [`uv`](https://docs.astral.sh/uv/getting-started/installation/) is installed, then follow [`docs/mcp.md`](mcp.md) to register `uvx everos-mcp` with `EVEROS_BASE_URL` set to `http://127.0.0.1:8000` (or EverOS Cloud).
- **Source checkout (`main` / upcoming `v1.9+`):** Streamable HTTP MCP clients can also connect directly to `http://127.0.0.1:8000/mcp` without launching `everos-mcp` (see [`docs/mcp.md`](mcp.md#direct-http-mcp-built-in-mcp)).
- **Optional reusable Agent Skill:** install `everos-memory` with `npx skills add EverMind-AI/EverOS --skill everos-memory`.

### Unified multi-agent CLI (31 local hosts)

For **WorkBuddy**, **Cursor**, **Devin**, **Kimi Code**, **OpenCode**, **Pi**, **Kilo Code**, **Qwen Code**, **MiniMax Code**, **Cline CLI**, **Qoder CLI**, **Grok Build**, **LangBot**, **CowAgent**, **nanobot**, **oh-my-pi**, **ZeroClaw**, **PicoClaw**, **NanoClaw**, or **Qwen Office**, connect via [EverOS Console](https://everos.evermind.ai) or [`EverMind-AI/EverMe`](https://github.com/EverMind-AI/EverMe):

```bash
npm install -g @everme/cli
```

For **AstrBot**, install `https://github.com/EverMind-AI/astrbot_plugin_everos` in the AstrBot plugin panel.

---

## Step 3: Verify shared recall

1. Tell the user to restart their agent if hooks or MCP settings were added.
2. Have the user share one preference in a session (for example: *"Remember that I prefer pytest for Python tests"*).
3. Start a new session (or switch to a second connected agent) and ask *"What test runner do I prefer?"*
4. If using local self-hosted EverOS, show the user `~/.everos/` so they can inspect the generated Markdown memory files directly (see [`docs/storage_layout.md`](storage_layout.md)).
