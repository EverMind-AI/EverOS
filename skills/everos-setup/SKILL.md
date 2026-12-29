---
name: everos-setup
description: Set up EverOS locally or connect an AI agent to EverOS Cloud memory via MCP or plugins. Use when the user asks to install, configure, or troubleshoot EverOS memory.
---

# EverOS Setup

Follow this workflow when installing or connecting EverOS for an AI agent:

1. **Ask local vs. Cloud first** before modifying any config files:
   - **Local self-hosted EverOS**: real Markdown files in `~/.everos/`. Install
     with `uv tool install --python 3.12 everos` (or `pip install everos` in a
     Python 3.12+ venv), run `everos init`, add an LLM key under `[llm]` in
     `~/.everos/everos.toml`, then start `everos server start` in the background
     (`nohup everos server start > ~/.everos/server.log 2>&1 &`) and poll
     `http://127.0.0.1:8000/health` for up to 20 s.
   - **EverOS Cloud (zero local setup)**: connect OAuth MCP clients (Claude,
     ChatGPT, Raycast, Google Antigravity, or VS Code via Official MCP Registry
     ID `io.github.EverMind-AI/everos`) directly to
     `https://everos-mcp.evermind.ai/mcp`.
2. **Never echo API keys or tokens** back into chat output.
3. **Connect the agent**:
   - PyPI `everos 1.8.0` & stdio MCP clients: run `uvx everos-mcp` with
     `EVEROS_BASE_URL=http://127.0.0.1:8000`.
   - Source checkouts (`main` / upcoming `v1.9+`): Streamable HTTP MCP clients
     can also connect directly to `http://127.0.0.1:8000/mcp` (built into
     `everos server start` — no sidecar process required).
   - Native plugins: see
     https://github.com/EverMind-AI/EverOS/blob/main/docs/agent-install.md or
     https://github.com/EverMind-AI/EverOS/blob/main/plugins/README.md.
4. **Verify**: check `curl -s http://127.0.0.1:8000/health`, save a test note
   with `add_memory`, and verify recall in a fresh session.
