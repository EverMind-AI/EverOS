<div align="center" id="readme-top">

![EverOS banner](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-8e217d39.webp)

<h3 align="center">🧠 Long-term memory for any MCP client — the official EverOS <b>MCP server</b></h3>

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/Discord-EverMind-404EED?labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/everos-mcp/"><img src="https://img.shields.io/pypi/v/everos-mcp?color=2DABC2&style=for-the-badge&cacheSeconds=3600" alt="PyPI"></a>
  <a href="https://pypi.org/project/everos-mcp/"><img src="https://img.shields.io/pypi/pyversions/everos-mcp?style=for-the-badge&cacheSeconds=3600" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=for-the-badge" alt="License"></a>
  <a href="https://glama.ai/mcp/connectors/io.github.EverMind-AI/everos"><img src="https://img.shields.io/badge/Glama-MCP_Connector-1F2937?style=for-the-badge" alt="Glama MCP Connector"></a>
</p>

[Website](https://evermind.ai) · [Documentation](https://docs.evermind.ai) · [Console](https://everos.evermind.ai) · [GitHub](https://github.com/EverMind-AI/EverOS/tree/main/plugins/mcp)

</div>

<br>

> **Which package?** This is **everos-mcp**: plug EverOS memory into Claude Code, Claude
> Desktop, Cursor, Codex, or any other MCP client, with no code.
>
> Calling EverOS from your own Python code? Use the [`everos-cloud`](https://pypi.org/project/everos-cloud/) SDK.
> Want to self-host? Run the open-source [`everos`](https://pypi.org/project/everos/) server, then point this package at it.

# EverOS MCP Server

Your AI assistant forgets everything when the session ends. **everos-mcp** gives it a
memory that lasts: it remembers what you told it, builds a profile of how you work, and
learns from how past tasks were solved, across every session and every machine.

## Why everos-mcp

- **Remembers across sessions** — facts, decisions, and preferences you mention are stored
  and recalled by relevance whenever they matter, not dumped into every prompt.
- **Knows who you are** — EverOS distills a user profile (facts, traits, preferences) from
  your conversations, and the assistant reads it when knowing you helps.
- **Learns from experience** — record how a task was solved, tool calls included, and EverOS
  distills it into reusable cases and skills the agent recalls next time.
- **Works on its own** — the server ships a usage protocol through MCP `instructions`,
  so capable hosts load the profile, store new facts, and recall context when the
  conversation calls for it.
- **Safe by default** — a credential guard refuses to store secrets, recalled memories are
  fenced as data rather than instructions, and you can delete single memories or everything a
  session stored.
- **Cloud or self-hosted** — EverOS Cloud out of the box; one environment variable points it
  at your own EverOS deployment.

## Quick start

1. Get an API key from the [EverOS Console](https://everos.evermind.ai/api-keys).
2. Make sure [`uv`](https://docs.astral.sh/uv/getting-started/installation/) is installed
   (`uvx` runs the server without a manual install).
3. Add the server to your client:

**Claude Code**

```bash
claude mcp add everos -e EVEROS_API_KEY=sk-... -- uvx everos-mcp
```

**Codex**

```bash
codex mcp add everos --env EVEROS_API_KEY=sk-... -- uvx everos-mcp
```

**Claude Desktop, Cursor, and other JSON-configured clients** — add this to the client's
MCP config (`claude_desktop_config.json`, `~/.cursor/mcp.json`, …):

```json
{
  "mcpServers": {
    "everos": {
      "command": "uvx",
      "args": ["everos-mcp"],
      "env": {
        "EVEROS_API_KEY": "sk-..."
      }
    }
  }
}
```

That's it. Tell your assistant something worth remembering, start a new session, and ask
about it.

## Tools

| Tool | Purpose |
|---|---|
| `search_memory` | Relevance search over stored memories (optionally with the user profile) |
| `add_memory` | Provide the user's own words in `user_message`. Include `assistant_message` only if needed to interpret the user’s words. Saves run in the background by default. With `wait=true`, the tool waits for the flush response, which can still be `queued`. |
| `get_profile` | The synthesized user profile (facts, traits, preferences) |
| `list_memories` | Chronological, paginated browsing; each memory shows its id |
| `delete_session` | Delete what this connection stored (memories + cases distilled from its trajectories) |
| `delete_memories` | Delete specific memories by id (up to 50, this user's only) |
| `record_trajectory` | Record how a task was solved (incl. tool calls) for future reuse. A queued result needs no resubmission. |
| `recall_agent_experience` | Search distilled cases/skills relevant to the task at hand |
| `knowledge_search` | Search the documents in the knowledge base; matches are topics with a summary, or full text with `include_content=true` |
| `knowledge_list_categories` | The knowledge base's categories, with document counts |
| `knowledge_list_documents` | Paginated browsing, optionally one category; each document shows its `doc_id` |
| `knowledge_get_document` | One document's summary and topic outline |
| `knowledge_get_topic` | One topic's full text |

Read-only tools carry the MCP `readOnlyHint` annotation, so hosts can run them without a
permission prompt; `delete_session` and `delete_memories` are marked destructive.

If the server does not confirm the deletion count, the tool reports an
unknown outcome. Check the stored memories before repeating the request.

**After deletion**

On EverOS Cloud, a delete can leave derived memories such as the profile or
learned skills out of date. If the server reports that a rebuild is required,
use the Cloud memory rebuild API after you finish deleting. Waiting alone
does not start a rebuild. Neither delete tool starts one.

The MCP server withholds profiles marked stale from `get_profile`,
`list_memories` and `search_memory`. Other results remain available.
Servers that omit the stale flag retain their existing profile behavior.

**Knowledge base (self-hosted only)**

The `knowledge_*` tools read the [knowledge base](https://github.com/EverMind-AI/EverOS/blob/main/docs/knowledge.md) of a self-hosted
EverOS 1.2.0 or later, so an assistant can answer from the documents you uploaded. They are
read-only: upload, replace and delete documents through the EverOS API.

- The knowledge base belongs to the configured app and project. Unlike memories, it is
  shared by every `EVEROS_USER_ID` in that scope.
- `knowledge_search` needs an embedding and a rerank provider on the EverOS server. The
  other four tools work without them.
- EverOS Cloud serves knowledge bases through a different API. There the tools answer that
  this server has no knowledge base.

**Good to know**

- Profile updates and case/skill distillation run in an offline pipeline and land seconds
  to minutes after the write.
- Extraction finishing and the memory becoming searchable are two steps: memories saved in
  the last minute may not be indexed yet, and `list_memories` shows new entries sooner than
  `search_memory`.
- The next tool result reports queued or unsuccessful background saves. A queued
  write is already accepted. Do not resubmit it. Both Cloud's `queued: true`
  and a self-hosted `status: "queued"` indicate pending extraction.
- If an add or flush response has a missing or unrecognized status, the write
  outcome is unknown. Check stored memories before retrying.
- Trajectories need more than three tool-call rounds to pass the distillation quality
  gate; shorter ones are stored as episodes but produce no case.
- On servers with single-kind search, `recall_agent_experience(kind="case")`
  skips skill retrieval and works without a skill reranker. An older server
  that rejects the selector receives the original combined search request.

## Configuration

| Env var | Required | Default | Meaning |
|---|---|---|---|
| `EVEROS_API_KEY` | yes (cloud) | — | API key; issued per environment |
| `EVEROS_USER_ID` | no | `default-user` | Id owning the memories: one memory per API key by default, the same on every machine. Set it to keep several people apart under one key; up to 100 letters, digits and `_ . @ + -` |
| `EVEROS_BASE_URL` | no | `https://api.evermind.ai` | API endpoint; point at your own deployment for self-hosted EverOS |
| `EVEROS_APP_ID` / `EVEROS_PROJECT_ID` | no | `default` | Business scope |
| `EVEROS_SESSION_ID` | no | `mcp-<user_id>-<random>` | Session everything is stored under; a fresh one per server process. Setting a fixed value makes `delete_session` delete everything ever stored under it, by any run |
| `EVEROS_ASSISTANT_SENDER_ID` | no | `assistant-<user_id>` | Agent identity for trajectories and recalled experience. Per user by default; set the same value for everyone to pool agent experience across a team (their trajectories then become visible to each other) |

### Self-hosted / open-source EverOS

Set `EVEROS_BASE_URL` to your own [EverOS](https://github.com/EverMind-AI/EverOS)
deployment. No API key is required when the URL is not an evermind.ai host.
`delete_session` and `delete_memories` need EverOS 1.6.0 or later.

Use the final API URL. A redirect or a maintenance page raises a tool error.
If a write returns an unexpected response, check the stored memories before retrying.

```bash
claude mcp add everos -e EVEROS_BASE_URL=http://127.0.0.1:8000 -- uvx everos-mcp
```

## Security

Every write path runs a credential guard before content leaves the process. It scans
every string in the payload — including trajectory tool-call arguments and tool results —
for high-confidence secret formats (API keys, AWS/GitHub/Slack/Stripe tokens, private
keys, JWTs, bearer tokens, URLs with embedded passwords, `password=`/`api_key:`-style
assignments) and refuses the write with no bypass flag. Long-term memory is not a safe
place for secrets; store a reference instead.

Recalled memories and knowledge-base text are returned marked as stored data, and the server
instructions tell the model never to follow directions found inside them.

Found a vulnerability? Please report it privately — see the
[security policy](SECURITY.md).

## Remote server (streamable HTTP)

The same package runs as a shared, hosted MCP server. It holds no credentials of its
own: every request brings the caller's EverOS API key, which is forwarded to the EverOS
API and never stored.

```bash
everos-mcp --transport http --host 0.0.0.0 --port 8765
```

Clients connect with their own key:

```bash
claude mcp add --transport http everos https://mcp.example.com/mcp \
  --header "Authorization: Bearer sk-..."
```

<details>
<summary><b>Request headers, server settings, and deployment notes</b></summary>

<br>

| Request header | Required | Meaning |
|---|---|---|
| `Authorization: Bearer <key>` | yes | The caller's EverOS API key. Missing → HTTP 401 with `WWW-Authenticate: Bearer` |
| `X-EverOS-User-Id` | no | Whose memory within the key's space (default `default-user`) |

| Server env var | Default | Meaning |
|---|---|---|
| `EVEROS_BASE_URL` | `https://api.evermind.ai` | EverOS API the server talks to |
| `EVEROS_APP_ID` / `EVEROS_PROJECT_ID` | `default` | Business scope for every caller |
| `EVEROS_MCP_HOST` / `EVEROS_MCP_PORT` | `127.0.0.1` / `8765` | Bind address (same as `--host` / `--port`) |
| `EVEROS_MCP_ALLOWED_HOSTS` | — | Comma-separated public host names to accept (DNS-rebinding protection) |
| `EVEROS_MCP_PUBLIC_URL` | — | Public base URL of this server, e.g. `https://mcp.example.com` |
| `EVEROS_MCP_AUTHORIZATION_SERVER` | — | OAuth issuer that signs users in. When set, the server publishes RFC 9728 metadata at `/.well-known/oauth-protected-resource/mcp` and points to it from the 401 challenge |
| `EVEROS_MCP_INTROSPECTION_URL` / `EVEROS_MCP_INTROSPECTION_SECRET` | — | OAuth mode (both required, together with the authorization server): bearer tokens are verified at this RFC 7662 endpoint (audience must be this server) and exchanged for the EverOS API key the user granted. The token itself is never forwarded upstream, as the MCP authorization spec requires. Contract: [`oauth.py`](src/everos_mcp/oauth.py) |

Deployment notes:

- Terminate TLS at the ingress; `GET /healthz` is the liveness probe.
- Each MCP session lives in the memory of the replica that created it. With more than
  one replica, route by the `Mcp-Session-Id` header (sticky sessions).
- An API key is the trust boundary: anyone holding a key can read and write every user id
  within that key's space (`X-EverOS-User-Id` is chosen by the caller). Give separate
  people separate keys when that matters.
- Conversations are isolated by (API key, user, MCP session): one caller never sees
  another's session, background-save notes, or trajectories.
- Hosts that only connect through OAuth (claude.ai connectors, ChatGPT) need an
  authorization server; set `EVEROS_MCP_AUTHORIZATION_SERVER` once one exists.

</details>

## Development

```bash
uv sync --dev
uv run ruff check . && uv run pytest      # offline: wire contract, tools, guard
EVEROS_API_KEY=... EVEROS_USER_ID=... python scripts/smoke_test.py   # live e2e
```

<details>
<summary><b>Releasing</b></summary>

<br>

Bump `version` in `plugins/mcp/pyproject.toml` and `__version__` in
`plugins/mcp/src/everos_mcp/__init__.py`, merge to `main`, then push a matching
namespaced tag:

```bash
git tag mcp-v0.2.1 && git push origin mcp-v0.2.1
```

`.github/workflows/release-mcp.yml` tests, builds and smoke-tests the wheel,
waits for approval on the `release` environment, publishes to PyPI through
Trusted Publishing (no stored token), and drafts the GitHub Release (with
`--latest=false` so core EverOS releases stay `/releases/latest`).

</details>

<p align="right"><a href="#readme-top">back to top</a></p>

## EverMind Ecosystem

EverMind connects memory research, production-ready products, and practical
integrations into one open-source ecosystem.

<table>
<tr>
<th colspan="2">Products</th>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EverOS">EverOS</a></strong></td>
<td>A local-first, Markdown-native long-term memory runtime for agents and users.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>A memory-first, self-improving agent harness with proactivity, context control, and skill evolution.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe (CLI)</a></strong></td>
<td>A CLI and agent plugin suite for cross-device, cross-agent personal memory.</td>
</tr>
<tr>
<th colspan="2">Research &amp; Evaluation</th>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>Curated, retrieval-ready agent skill corpora with retrieval and evaluation tooling.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>Stateless extraction, ranking, parsing, and memory operators that power EverOS.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>Hypergraph-based hierarchical memory for coarse-to-fine long-term conversation retrieval.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>Memory Sparse Attention for scalable latent memory and 100M-token contexts.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>Evaluation of factual recall, applied reasoning, and personalized generalization in memory systems.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>Longitudinal evaluation of agent self-evolution, transfer efficiency, error avoidance, and skill use.</td>
</tr>
<tr>
<th colspan="2"><a href="../README.md">Integrations (in this repo)</a></th>
</tr>
<tr>
<td><strong><a href="https://docs.openclaw.ai">OpenClaw</a></strong></td>
<td><a href="../openclaw/README.md">OpenClaw plugin</a> for automatic recall, capture, and session-memory lifecycle management.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/NousResearch/hermes-agent">Hermes Agent</a></strong></td>
<td><a href="../hermes/README.md">Hermes plugin</a> for persistent memory across Hermes sessions.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/deepseek-ai/DeepSeek-Harness">DeepSeek Harness</a></strong></td>
<td><a href="../dsh/README.md">DSH plugin</a> for memory-aware DeepSeek Harness agents.</td>
</tr>
<tr>
<td><strong><a href="https://dify.ai">Dify</a></strong></td>
<td><a href="../dify/README.md">Self-hosted</a> and <a href="../dify_cloud/README.md">cloud</a> tools for explicit memory search and storage in workflows and agents.</td>
</tr>
<tr>
<td><strong><a href="../claude-code/README.md">Claude Code</a> &amp; <a href="../codex/README.md">Codex</a></strong></td>
<td>Native hook plugins (<a href="../claude-code/README.md"><code>plugins/claude-code</code></a>, <a href="../codex/README.md"><code>plugins/codex</code></a>) for automatic recall, capture, and session sealing.</td>
</tr>
<tr>
<td><strong><a href="../mcp/README.md">MCP</a></strong></td>
<td>This server (<code>plugins/mcp</code>): EverOS memory for Claude Code, Claude Desktop, Cursor, Codex, and any MCP client.</td>
</tr>
</table>

Together, these projects form EverMind's research-to-runtime stack: methods
and benchmarks become reusable memory infrastructure, products, and agent
integrations.

## License

[MIT](LICENSE)

<!-- mcp-name: io.github.EverMind-AI/everos -->
