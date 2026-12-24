# Connect MCP clients

EverOS supports two ways to connect MCP (Model Context Protocol) clients —
Claude Code, Codex, Claude Desktop, Cursor, OpenCode, VS Code, and any other
MCP host:

1. **Built-in Streamable HTTP (`/mcp`)** — served directly by
   `everos server start` at `http://127.0.0.1:8000/mcp` (no separate sidecar
   process required).
2. **Official stdio bridge (`everos-mcp`)** — [PyPI `everos-mcp`](https://pypi.org/project/everos-mcp/) ·
   [source](../plugins/mcp/README.md), for stdio-only hosts or EverOS Cloud
   OAuth.

- [Prerequisites](#prerequisites)
- [Add the server to your client](#add-the-server-to-your-client)
- [Direct HTTP MCP (built-in `/mcp`)](#direct-http-mcp-built-in-mcp)
- [Install reusable Agent Skills](#install-reusable-agent-skills)
- [What the assistant gets](#what-the-assistant-gets)
- [Behaviour on a self-hosted server](#behaviour-on-a-self-hosted-server)
- [Remote hosts](#remote-hosts)

## Prerequisites

1. `everos init` done and the LLM / embedding API keys filled in (`everos.toml`).
2. `everos server start` running — default `http://127.0.0.1:8000`. Start it before the
   host connects, and keep it running.
3. Optional (for stdio hosts only): [`uv`](https://docs.astral.sh/uv/getting-started/installation/) installed so `uvx` can run `everos-mcp`.

No API key is needed when connecting to your own local server.

## Add the server to your client

```bash
# Claude Code
claude mcp add everos -e EVEROS_BASE_URL=http://127.0.0.1:8000 -- uvx everos-mcp

# Codex
codex mcp add everos --env EVEROS_BASE_URL=http://127.0.0.1:8000 -- uvx everos-mcp
```

Claude Desktop, Cursor and other JSON-configured clients:

```json
{
  "mcpServers": {
    "everos": {
      "command": "uvx",
      "args": ["everos-mcp"],
      "env": { "EVEROS_BASE_URL": "http://127.0.0.1:8000" }
    }
  }
}
```

Optional environment variables: `EVEROS_USER_ID` (memory owner, default `default-user`),
`EVEROS_APP_ID` / `EVEROS_PROJECT_ID` (scope, default `default`). The full list is in the
[everos-mcp README](../plugins/mcp/README.md#configuration).

## Direct HTTP MCP (built-in `/mcp`)

Any client that supports Streamable HTTP MCP can connect straight to
`http://127.0.0.1:8000/mcp` without launching `everos-mcp`:

```bash
# Claude Code (Streamable HTTP)
claude mcp add --transport http everos http://127.0.0.1:8000/mcp
```

Optional per-client scope headers: `X-EverOS-User-Id`, `X-EverOS-Agent-Id`,
`X-EverOS-App-Id`, and `X-EverOS-Project-Id`.

## Install reusable Agent Skills

Install the root `skills/` bundle (`everos-memory` and `everos-setup`) into
compatible coding agents with:

```bash
npx skills add EverMind-AI/EverOS
```

## What the assistant gets

Eight tools use EverOS's `/api/v2/memory/*` endpoints. They include `get_profile`,
`add_memory`, `search_memory`, `list_memories`, `record_trajectory`,
`recall_agent_experience`, `delete_session`, and `delete_memories`. Hosts that
follow the server's MCP instructions can read the profile when it helps answer
a request, save new facts, and recall relevant context. See the
[everos-mcp README](../plugins/mcp/README.md#tools) for each tool's purpose.

## Behaviour on a self-hosted server

- **`delete_session` deletes the session's memories and conversation state.** It calls
  [`POST /api/v2/memory/delete`](api.md#post-apiv2memorydelete) with the session ID
  and the configured app and project. If the server returns `SESSION_BUSY`, retry
  after it finishes processing the session's latest saves.
- **`delete_memories` deletes individual episodes.** It calls
  [`POST /api/v2/memory/delete_by_ids`](api.md#post-apiv2memorydelete_by_ids) with up
  to 50 IDs from `list_memories` or `search_memory`, scoped to the configured user,
  app, and project. Both deletion tools require EverOS 1.6.0 or later.
- **New memories become searchable after indexing.** With an active MCP session,
  `add_memory` normally runs extraction in the background. Set `wait=true` to wait
  for extraction. `list_memories` can show extracted entries before the search
  index catches up.
- **Trajectories only become cases when they pass the quality gate.** Short or
  straightforward runs are stored as episodes but produce no reusable case, so
  `recall_agent_experience` stays empty until a substantial task has been recorded.

## Remote hosts

To serve MCP over HTTP instead of stdio (hosts on another machine, or OAuth-only hosts),
run `everos-mcp --transport http` on the machine that can reach your EverOS server and put
it behind your gateway. Configuration is described in the
[everos-mcp README](../plugins/mcp/README.md#configuration).
