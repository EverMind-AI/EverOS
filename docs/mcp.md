# Connect MCP clients

EverOS exposes its memory to MCP (Model Context Protocol) clients — Claude Code, Codex,
Claude Desktop, Cursor and any other MCP host — through the official **everos-mcp**
server: [PyPI `everos-mcp`](https://pypi.org/project/everos-mcp/) ·
[source](https://github.com/EverMind-AI/EverOS-MCP).

`everos-mcp` is a separate process that runs next to your EverOS server. It speaks MCP to
the host over stdio and calls this server's `/api/v2/memory/*` endpoints. It does not start
or stop EverOS for you.

- [Prerequisites](#prerequisites)
- [Add the server to your client](#add-the-server-to-your-client)
- [What the assistant gets](#what-the-assistant-gets)
- [Behaviour on a self-hosted server](#behaviour-on-a-self-hosted-server)
- [Remote hosts](#remote-hosts)

## Prerequisites

1. `everos init` done and the LLM / embedding API keys filled in (`everos.toml`).
2. `everos server start` running — default `http://127.0.0.1:8000`. Start it before the
   host launches the MCP server, and keep it running.
3. [`uv`](https://docs.astral.sh/uv/getting-started/installation/) installed; `uvx` runs
   `everos-mcp` without a manual install.

No API key is needed when `EVEROS_BASE_URL` points at your own server.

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
[everos-mcp README](https://github.com/EverMind-AI/EverOS-MCP#configuration).

## What the assistant gets

Eight tools use EverOS's `/api/v2/memory/*` endpoints. They include `get_profile`,
`add_memory`, `search_memory`, `list_memories`, `record_trajectory`,
`recall_agent_experience`, `delete_session`, and `delete_memories`. Hosts that
follow the server's MCP instructions can read the profile when it helps answer
a request, save new facts, and recall relevant context. See the
[everos-mcp README](https://github.com/EverMind-AI/EverOS-MCP#tools) for each tool's purpose.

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
[everos-mcp README](https://github.com/EverMind-AI/EverOS-MCP#configuration).
