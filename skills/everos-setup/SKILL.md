---
name: everos-setup
description: Set up EverOS locally or connect an AI agent to EverOS Cloud memory via MCP or plugins. Use when the user asks to install, configure, or troubleshoot EverOS memory.
---

# EverOS Setup

Follow this workflow when installing or connecting EverOS for an AI agent:

1. **Ask local vs. Cloud first** before modifying any config files:
   - **Local self-hosted EverOS**: real Markdown files in `~/.everos/`,
     `pip install everos` (or `uv pip install everos`), `everos init`, add an
     LLM key in `~/.everos/everos.toml`, then `everos server start`.
   - **EverOS Cloud (zero local setup)**: connect OAuth MCP clients directly to
     `https://everos-mcp.evermind.ai/mcp` (or Official MCP Registry ID
     `io.github.EverMind-AI/everos`).
2. **Never echo API keys or tokens** back into chat output.
3. **Connect the agent**:
   - Streamable HTTP MCP clients: point directly at `http://127.0.0.1:8000/mcp`
     (built into `everos server start` — no sidecar process required).
   - Stdio MCP clients: run `uvx everos-mcp` with
     `EVEROS_BASE_URL=http://127.0.0.1:8000`.
   - Native plugins: see
     https://github.com/EverMind-AI/EverOS/blob/main/docs/agent-install.md or
     https://github.com/EverMind-AI/EverOS/blob/main/plugins/README.md.
4. **Verify**: check `curl -s http://127.0.0.1:8000/health`, save a test note
   with `add_memory`, and verify recall in a fresh session.
