# Connect MCP clients

EverOS supports two ways to connect MCP (Model Context Protocol) clients —
Claude Code, Codex, Claude Desktop, Cursor, OpenCode, VS Code, and any other
MCP host:

1. **Official stdio bridge (`everos-mcp`)** — [PyPI `everos-mcp`](https://pypi.org/project/everos-mcp/) ·
   [source](../plugins/mcp/README.md), works with PyPI `everos 1.8.0`, stdio-only
   hosts, and EverOS Cloud OAuth.
2. **Built-in Streamable HTTP (`/mcp`)** — served directly by
   `everos server start` at `http://127.0.0.1:8000/mcp` (available from source /
   upcoming `v1.9+`; no separate sidecar process required).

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

On source checkouts (`main` / upcoming `v1.9+`), any client that supports
Streamable HTTP MCP can connect straight to `http://127.0.0.1:8000/mcp` without
launching `everos-mcp` (PyPI `everos 1.8.0` users should use `uvx everos-mcp`
above):

```bash
# Claude Code (Streamable HTTP)
claude mcp add --transport http everos http://127.0.0.1:8000/mcp
```

Optional per-client scope headers: `X-EverOS-User-Id`, `X-EverOS-Agent-Id`,
`X-EverOS-App-Id`, and `X-EverOS-Project-Id`. When set by the host or gateway,
these headers pin the scope authoritatively and cannot be overridden by model
tool arguments. Keep built-in `/mcp` bound to localhost or behind an
authenticating reverse proxy — it does not add its own authentication layer.

If you omit `session_id`, a newly initialized MCP connection keeps a separate
conversation for each user. Reconnect after upgrading to get this behavior.
Use the `session_id` returned by `add_memory` to continue from another client.
Explicit IDs and legacy session headers keep their existing behavior. Reusing
one within an app and project can combine different users' messages into a
shared conversation.

## Install reusable Agent Skills

Install the root `skills/` bundle (`everos-memory` and `everos-setup`) into
compatible coding agents with:

```bash
npx skills add EverMind-AI/EverOS --skill everos-memory --skill everos-setup
```

## What the assistant gets

Both transports expose eight memory tools over EverOS's `/api/v2/memory/*` API:

- **Shared across built-in `/mcp` and `everos-mcp` (7 tools):** `get_profile`,
  `add_memory`, `search_memory`, `list_memories`, `recall_agent_experience`,
  `delete_session`, and `delete_memories`.
- **Built-in `/mcp` adds:** `search_knowledge` (shared project wiki search),
  with synchronous `add_memory` (`flush=true` by default, or `async_mode=true`
  to queue).
- **`everos-mcp` (stdio / Cloud) adds:** `record_trajectory` (agent task
  trajectory recording), with background `add_memory` by default (`wait=true`
  to wait for flush).

Hosts that follow the server's MCP instructions can read the profile when it
helps answer a request, save new facts, and recall relevant context. See the
[everos-mcp README](../plugins/mcp/README.md#tools) for full `everos-mcp` tool
details.

## Behaviour on a self-hosted server

- **`delete_session` scope depends on the transport.** Built-in `/mcp` removes
  the selected user's episodes and atomic facts in that app, project and session,
  matching input-log lines and the user's messages in unfinished memcells.
  A log line containing several speakers is removed in full. Completed memcells
  retain raw messages. Other users' memories and buffers remain. Profiles and
  skills are not rebuilt. The bridge uses session-wide deletion, including
  conversation state. See [deletion scopes](api.md#post-apiv2memorydelete).
- **Pause writes before deleting.** On built-in `/mcp`, `SESSION_BUSY` means
  nothing was deleted. Wait for the session's queued saves and active extraction
  to finish, then retry. A separate unflushed-input error means this user's
  messages are still buffered (for example, after `flush=false`). Waiting alone
  won't clear them. If processing the **whole** shared buffer is intended, call
  `POST /api/v2/memory/flush` with the same `app_id`, `project_id` and `session_id`,
  wait for completion, then retry `delete_session`. This may extract messages for
  other participants too. The tool never flushes or discards the buffer itself.
- **`delete_memories` deletes individual episodes.** It calls
  [`POST /api/v2/memory/delete_by_ids`](api.md#post-apiv2memorydelete_by_ids) with up
  to 50 IDs from `list_memories` or `search_memory`, scoped to the configured user,
  app, and project. Both deletion tools require EverOS 1.6.0 or later.
- **New memories become searchable after indexing.** On built-in `/mcp`,
  `add_memory` flushes synchronously by default (`flush=true`, or set
  `async_mode=true` to enqueue). On `everos-mcp`, `add_memory` runs extraction
  in the background by default (`wait=true` to block). `list_memories` can show
  extracted entries before the search index catches up.
- **Check queued tasks before retrying.** Built-in `/mcp` reports `request_id`
  for a queued add and `flush_request_id` for a queued flush. Check each
  with `GET /api/v2/tasks/{id}`. Queued means accepted. A rejected flush has
  no queued task. A queued flush that later fails may have already cut
  a memcell. Check its error before retrying. If the add was accepted, keep
  the session ID and avoid resending the same messages.
- **Trajectories only become cases when they pass the quality gate.** Short or
  straightforward runs are stored as episodes but produce no reusable case, so
  `recall_agent_experience` stays empty until a substantial task has been recorded.

## Remote hosts

Built-in `/mcp` is intended for local loopback (`127.0.0.1`) or deployments
behind your own authenticating reverse proxy — do not expose it directly on a
public interface without auth. To serve MCP over HTTP with built-in bearer /
OAuth protection (hosts on another machine, or OAuth-only hosts), run
`everos-mcp --transport http` on the machine that can reach your EverOS server
and put it behind your gateway. Configuration is described in the
[everos-mcp README](../plugins/mcp/README.md#configuration).
