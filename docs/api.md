# EverOS HTTP API (v2)

Human-readable reference for the EverOS HTTP API. Schema names, types
and validation constraints mirror the OpenAPI spec served at
`GET /openapi.json` (when the server runs with `ENV=DEV`; see
[OpenAPI spec source](#openapi-spec-source)). This document adds the
business semantics the raw spec does not carry.

## Table of contents

- [Overview](#overview)
  - [Base URL and versioning](#base-url-and-versioning)
  - [Content type](#content-type)
  - [Authentication](#authentication)
  - [Response envelope](#response-envelope)
  - [Eventual consistency](#eventual-consistency)
  - [Conventions](#conventions)
  - [ScopeId: `app_id` and `project_id`](#scopeid-app_id-and-project_id)
- [Errors](#errors)
- [Common types](#common-types)
  - [MessageItem](#messageitem)
  - [ContentItem](#contentitem)
  - [ToolCall](#toolcall)
  - [ToolFunction](#toolfunction)
  - [FilterNode (filter DSL)](#filternode-filter-dsl)
  - [SearchMethod](#searchmethod)
  - [GetMemoryType](#getmemorytype)
- [Endpoints](#endpoints)
  - [POST /api/v2/memory/add](#post-apiv2memoryadd)
  - [POST /api/v2/memory/device/add](#post-apiv2memorydeviceadd)
  - [POST /api/v2/memory/flush](#post-apiv2memoryflush)
  - [Asynchronous mode](#asynchronous-mode)
  - [GET /api/v2/tasks/{task_id}](#get-apiv2taskstask_id)
  - [GET /api/v2/tasks](#get-apiv2tasks)
  - [POST /api/v2/memory/search](#post-apiv2memorysearch)
  - [POST /api/v2/memory/get](#post-apiv2memoryget)
  - [POST /api/v2/memory/delete](#post-apiv2memorydelete)
  - [POST /api/v2/memory/delete_by_ids](#post-apiv2memorydelete_by_ids)
  - [POST /api/v2/memory/purge](#post-apiv2memorypurge)
  - [POST /api/v2/ome/trigger](#post-apiv2ometrigger)
  - [Knowledge endpoints](#knowledge-endpoints)
- [OpenAPI spec source](#openapi-spec-source)

## Overview

### Base URL and versioning

| Setting | Default | Override |
|---|---|---|
| Host | `127.0.0.1` (loopback only) | `EVEROS_API__HOST` env var or `--host` flag |
| Port | `8000` | `EVEROS_API__PORT` env var or `--port` flag |
| Version prefix | `/api/v2` | — |

Business endpoints live under `/api/v2/memory/`, `/api/v2/ome/`, and
`/api/v2/knowledge/`. Knowledge endpoints have their own dedicated
reference at [docs/knowledge.md](knowledge.md) and are cross-referenced
below. The operational endpoints `GET /health`, `GET /metrics` and
`POST /api/v2/cascade/quiesce` exist but are intentionally outside this
reference — they are runtime probes and shutdown hooks for deployment, not
part of the application contract. `quiesce` drains the md → index queue and
stops the watcher; calling it twice is safe, and it returns a bare status body
(`quiesced`, `drained`, `pending_before`, `pending_after`,
`failed_permanent`), see `docs/openapi.json`. One note for anyone keying off
`/health`: `capabilities.embed` reports whether the embedding service
answered a dimension probe **when the process started**, not whether it is
reachable now -- a service that recovers later keeps reading `false` until
the next restart. There is no `capabilities.llm`: the server does not start
without an extraction LLM, so a running server always has one.

`/api/v2` is the canonical prefix, aligned with the EverOS Cloud API. Every
business endpoint is **also** served under `/api/v1`, kept as a legacy
compatibility alias: the two prefixes resolve to the same handlers with
identical request/response contracts, so existing `/api/v1` integrations keep
working today. The alias carries no long-term guarantee — it may be removed in
a future major release, and it will be announced in the changelog with a
deprecation window before that happens. Write new integrations against
`/api/v2`, and migrate existing ones when convenient.

### Content type

All `POST` endpoints require `Content-Type: application/json`. Request
and response bodies are UTF-8 JSON.

### Authentication

EverOS ships **no built-in authentication**. The server binds to
`127.0.0.1` by default; place your own gateway or auth layer in front
before exposing the API on any other interface. See
[../SECURITY.md](../SECURITY.md) for the threat model.

Because a browser on the same machine can reach a loopback server, every
route (including CORS preflights, `/health` and `/metrics`) answers
`403 CROSS_SITE_REFUSED` and does nothing when the request:

- carries an `Origin` that is neither this server's own address nor listed in
  `[api] cors_origins` (a page of another site);
- carries no `Origin` but `Sec-Fetch-Site: cross-site` (an `<img>`,
  `<script>` or navigation from another site);
- arrives under a public domain name in `Host` that is not listed in
  `[api] allowed_hosts` (DNS rebinding). IP addresses, single-label names and
  names under `localhost`, `internal`, `test`, `invalid` and `home.arpa` are
  always accepted;
- has a `Host` or `Origin` header that does not parse.

curl, SDKs, MCP and the plugins send no `Origin` and are not affected. See
[configuration.md](configuration.md) for the two settings.

### Response envelope

Successful responses from the business endpoints (`/memory/*`,
`/knowledge/*`) wrap the payload in the envelope below (`200 OK`, or
`201 Created` for a knowledge document upload). `POST /api/v2/ome/trigger`
and the operational endpoints return their body bare — see each section.

```json
{
  "request_id": "<32-char hex>",
  "data": { /* endpoint-specific payload */ }
}
```

`request_id` is generated server-side (32 lowercase hex chars) and is
echoed by structured logs / tracing / metrics, so a single request can
be correlated end-to-end. Error responses carry their own envelope —
`request_id` at the top level alongside a nested `error` object (not a
bare FastAPI `detail`); see [Errors](#errors).

### Eventual consistency

`/add` and `/flush` write the markdown file (the source of truth)
**synchronously** — when the call returns with `status: "extracted"`,
the new entry exists on disk. The configured vector / BM25 / scalar
index backend is rebuilt by the in-process **cascade coroutine
asynchronously**.

That means `/search` and `/get` may not see a record immediately after
the `/flush` that produced it. Typical sync latency is sub-second, but
under load it can reach ~10–15 seconds. If you need read-your-write
semantics, retry with backoff. The markdown file is durable
regardless; index lag never loses data.

The same applies one level up for everything an OME strategy produces
**after** the extraction call returns: agent cases and skills (agent track),
profiles, atomic facts. `/flush` returns once the episode is on disk; the
`extract_agent_case` strategy then runs its own LLM call, and skill
clustering runs after that, so `/get` with `memory_type: "agent_case"` can
legitimately report `total_count: 0` for tens of seconds after a flush that
returned `"extracted"` (14 s for the case and 32 s for the skill on a
laptop with a hosted LLM). `GET /health`'s `cascade.pending` does **not**
cover this window — it only tracks the md → index queue, which is empty
while the strategy is still thinking. Poll `/get` with a budget instead.
The agent track also has extraction gates of its own, applied before any
LLM call: a trajectory with fewer than three tool-call rounds is rejected as
too simple (`AgentCaseExtractor(min_tool_call_rounds=3)`, the EverOS
default — so a session with no tool use never yields a case), and so is one
that does not end on an assistant text message. Trajectories that pass
those gates can still be dropped by the extractor's own "worth extracting"
LLM filter. EverOS logs the skip as `agent_case_skipped_by_algo` with the
memcell and session ids; the reason itself is on the adjacent everalgo log
line, `skipping memcell (n_items=N): <reason> <detail>`. The same
"seconds later" rule for every OME-produced kind is summarised in
[how-memory-works.md](how-memory-works.md).

### Conventions

#### Timestamps

EverOS runs a **two-zone discipline**: every stored byte is UTC; every
rendered value carries the configured **display timezone**. The
display timezone is set by `EVEROS_MEMORY__TIMEZONE` (env var) or
`[memory] timezone` (TOML); default `"UTC"`.

| Direction | Format | Notes |
|---|---|---|
| **Request** — `messages[].timestamp` (`/add`) | Integer, **Unix epoch milliseconds (ms)** | Server auto-detects `>= 10^12` as ms for backward compat, but the contract is ms |
| **Request** — `filters.timestamp.{gte,lt,…}` (`/search` / `/get`) | Integer, **Unix epoch ms** *or* ISO-8601 string | Same auto-detect; pick whichever you have |
| **Response** — every `timestamp` field | ISO-8601 string with **explicit timezone offset** (`+HH:MM` or `Z`) | Always rendered in the configured display tz; never naive |

With the default `EVEROS_MEMORY__TIMEZONE=UTC` an episode produced
at 11:30 UTC renders as `"2026-05-28T11:30:36Z"` (Pydantic
canonicalises `timezone.utc` to `Z`). Switch to
`EVEROS_MEMORY__TIMEZONE=Asia/Shanghai` and the same UTC instant
renders as `"2026-05-28T19:30:36+08:00"` — bytes on disk are
unchanged.

**Fallback for naive input.** If you submit a `filters.timestamp` ISO
string without an offset (e.g. `"2026-05-28T11:30:00"`), the server
treats it as already display-tz-local before comparing against
storage. This is the same rule users see when reading rendered output:
"if you didn't say a zone, we assume your zone."

**For internal architecture.** The storage / display split lives in
`everos.core.utils.datetime`
(`get_utc_now` / `ensure_utc` / `UtcDatetime` for storage;
`get_now_with_timezone` / `to_display_tz` for display). See
[datetime.md](datetime.md) for the design rationale.

#### Other conventions

- **Server-generated IDs** follow `<owner>_<kind>_<YYYYMMDD>_<NNN>`,
  e.g. `alice_ep_20260528_00000001` for an episode, `alice_af_...`
  for an atomic fact. See
  [storage_layout.md §4](storage_layout.md) for the encoding.
- **All endpoints are POST** for `/api/v2/memory/*` even when the
  semantics look like a read (`/search`, `/get`) — the request bodies
  are too rich (filters, methods, paging) to encode in a query string.

### ScopeId: `app_id` and `project_id`

`app_id` and `project_id` partition memory at the disk layer. Every
write lands under
`~/.everos/<app>/<project>/users/<user_id>/...` (or `.../agents/...`
for the agent track). The default scope materialises on disk as
`default_app` / `default_project` (the `_app` / `_project` suffix is
added only for the literal id `"default"` so the default space stays
visually distinct from user-named scopes).

A `/search` or `/get` query never crosses scopes — different
`(app_id, project_id)` pairs are isolated.

Both fields share the same validation:

| Setting | Value |
|---|---|
| Type | `string` |
| Default | `"default"` |
| Length | 1–128 chars |
| Charset | `^[a-zA-Z0-9_.-]+$` |
| Rejected literals | `"."` and `".."` (path-traversal guard) |

## Errors

Every non-2xx response uses a uniform error envelope — `request_id` at
the top level (mirroring the success envelope) alongside a nested
`error` object. It is **not** a bare FastAPI `detail`:

```json
{
  "request_id": "<32-char hex>",
  "error": {
    "code": "NOT_FOUND",
    "message": "Document 'abc123' not found",
    "timestamp": "2026-06-01T12:24:46+00:00",
    "path": "/api/v2/knowledge/documents/abc123"
  }
}
```

### error.code values

`error.code` is a machine-readable `ErrorCode` enum. Clients can switch
on this value to decide retry / display / routing behaviour without
parsing the human-readable `message` field.

| `error.code` | HTTP | Retryable? | When |
|---|---|---|---|
| `NOT_FOUND` | `404` | No | Requested resource does not exist |
| `CONFLICT` | `409` | No | Operation conflicts with existing state (e.g. duplicate document) |
| `INVALID_INPUT` | `422` | No | Request-body validation failure. Also covers `/search` / `/get` filter-DSL compile errors — the compile reason rides in `message` — and, on `/add` and `/flush`, a session whose buffered messages the model could not segment on three consecutive calls: the buffer is moved to the `quarantine` track of `unprocessed_buffer` so the session can continue, and `message` names the session and the number of messages set aside |
| `EXTRACTION_EMPTY` | `422` | No | Knowledge document parsed but the extractor produced no topics. An empty or whitespace-only upload is rejected earlier as `INVALID_INPUT` (`"Uploaded file has no valid content."`) |
| `BAD_REQUEST` | `400` | No | Path traversal attempt or other malformed input |
| `UNSUPPORTED_FORMAT` | `415` | No | File format or modality not supported (e.g. unsupported `ContentItem` type, missing `ext` for `base64`) |
| `PAYLOAD_TOO_LARGE` | `413` | No | An `async_mode` request body exceeds `memorize.async_queue.max_payload_bytes`; the batch was not accepted |
| `QUEUE_SATURATED` | `429` | Yes | The memorize queue is at its per-session or global cap; the batch was not accepted — retry later or keep it client-side |
| `SESSION_BUSY` | `503` | Yes | `/delete` of a session that is still being memorized (queued work, or an `/add` holding it past `delete_wait_seconds`); nothing was deleted |
| `PURGE_NONCE_INVALID` | `404` | No | `/purge/confirm` with an unknown, expired or used nonce; request a new one |
| `CROSS_SITE_REFUSED` | `403` | No | Any route: sent by a browser page of another site, or under a `Host` that `[api] allowed_hosts` does not accept; nothing was done. See [Authentication](#authentication) |
| `EXTERNAL_SERVICE_UNAVAILABLE` | `503` | **Yes** | An external service (LLM, embedding, rerank) failed or timed out, except upstream 401/403/404 (see `CONFIGURATION_ERROR`) and embedding input rejections (see below). Also covers a local database locked by another writer past `[sqlite] busy_timeout_ms` (message: `"database is busy"`) |
| `CAPABILITY_UNAVAILABLE` | `503` | No | A required server-side capability is missing (e.g. `everos[multimodal]` extra not installed, LibreOffice absent) — requires admin action, not retry |
| `CONFIGURATION_ERROR` | `500` | No | Invalid server configuration, including an upstream LLM, embedding or rerank 401/403/404: the operator must fix credentials, permissions, model or URL before retrying |
| `INTERNAL_ERROR` | `500` | No | Unhandled exception (internal details are logged, never leaked) |

### error object

| Field | Type | Description |
|---|---|---|
| `code` | `string` | One of the `ErrorCode` values listed above |
| `message` | `string` | Human-readable reason. For `INVALID_INPUT` from request validation, **only the first** validation error is surfaced, formatted `"<msg>: <dotted-loc>"` with the leading `body` segment stripped (e.g. `"Field required: messages"`); a model-level validator with no field location surfaces just `"<msg>"` (e.g. `"Value error, exactly one of user_id / agent_id must be provided"`) |
| `timestamp` | `string` | ISO-8601 with timezone offset (display tz) |
| `path` | `string` | Request path, e.g. `/api/v2/memory/add` |
| `upstream` | `object`, optional | Upstream failure detail; absent when no detail is available. Existing `message` text is unchanged |

When present, `error.upstream` contains:

| Field | Type | Description |
|---|---|---|
| `service` | `string` | `llm`, `embedding` or `rerank` |
| `status` | `integer` or `null` | Upstream HTTP status; `null` for timeout, connection failure or no response |
| `message` | `string` | Upstream error text, masked using the provider's configured credentials before being capped at 500 characters |

Upstream 401/403/404 responses map to `500 CONFIGURATION_ERROR` for all
three services. Other statuses retain their existing mapping: embedding
400/413/414/422 returns `422 INVALID_INPUT`; LLM and rerank 400 returns
`503 EXTERNAL_SERVICE_UNAVAILABLE`; 429, 5xx and transport failures also
return `503 EXTERNAL_SERVICE_UNAVAILABLE`. This HTTP mapping does not change
internal exception types or worker/provider retry behavior.

> Unlike FastAPI's default, the full per-field validation array is **not**
> returned — only the first error's message. A client that needs the
> offending field can read the `<loc>` suffix in `message`.

## Common types

### MessageItem

One turn in a `/add` batch. Shape mirrors the OpenAI Chat Completions
message structure plus a stable `sender_id` for indexing.

| Field | Type | Required | Default | Constraints |
|---|---|---|---|---|
| `sender_id` | `string` | yes | — | `minLength=1` |
| `sender_name` | `string \| null` | no | `null` | — |
| `role` | `"user" \| "assistant" \| "tool"` | yes | — | — |
| `timestamp` | `integer` | yes | — | `> 0` — **Unix epoch milliseconds (ms)** per v1 contract |
| `content` | `string \| array<ContentItem>` | yes | — | — |
| `tool_calls` | `array<ToolCall> \| null` | no | `null` | — |
| `tool_call_id` | `string \| null` | no | `null` | — |

**`sender_id`** — Stable identifier of the entity producing this turn.
For `role: "user"`, this is the `user_id` the server will index the
extracted memory under: markdown lands at
`users/<sender_id>/episodes/...`, and `/search` / `/get` queries with
`user_id: "<sender_id>"` reach it. For `role: "assistant"` or
`"tool"`, the field is informational (the LLM sees it during
extraction but it is not used as an indexing key).

**`sender_name`** — Optional human-readable display name. Lets the LLM
use a real name during extraction without changing the indexing key.
For example, set `sender_id: "u_42"` (stable internal id) and
`sender_name: "Alice"` (what the LLM sees). A sender keeps the last
non-blank name it was given in the same `app_id` / `project_id`: a later
message from that `sender_id` without one is stored under that name.
Deleting the whole user or agent forgets it.

**`role`** — Speaker role; one of:
- `"user"` — content originates from a human (or human-acting client).
- `"assistant"` — content from the AI assistant.
- `"tool"` — output of a tool call; pair with `tool_call_id`.

**`timestamp`** — Wall-clock anchor in **Unix epoch milliseconds (ms)**
per the v1 API contract. Used by extraction to anchor the resulting
episode and by the daily-log writer to bucket the entry into the right
file (`episode-<YYYY-MM-DD>.md` etc.).

> Implementation note: the algo layer auto-detects seconds vs ms (values
> `>= 10^12` are treated as ms, smaller as seconds) for backward compat,
> but **clients should send ms** to honour the contract.

**`content`** — The message body.
- A bare **string** is shorthand for a single text content item.
- An **array of `ContentItem`** is for mixed-modality input (text +
  image / pdf / audio / ...); non-text items are parsed by the
  multimodal LLM configured via `EVEROS_MULTIMODAL__*` env vars. See
  [ContentItem](#contentitem).

**`tool_calls`** — When `role: "assistant"`, the tool calls the
assistant emitted in this turn (OpenAI Chat Completions shape).

**`tool_call_id`** — When `role: "tool"`, the `id` of the call this
message is the response to. Required for `role: "tool"`; a tool row
without it is rejected with `422`.

### ContentItem

Mixed-modality message-body element. Carry the payload in exactly one
of `text` / `uri` / `base64`; the others must be `null`. For
`type: "text"` use `text`; for every **non-text** type use `uri`
(`http(s)://`) or `base64` (with `ext`). Non-text items are routed
through the multimodal parser, which needs a fetchable or decodable
payload — a non-text item carrying only `text` returns `415`.

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `type` | `"text" \| "image" \| "audio" \| "doc" \| "pdf" \| "html" \| "email"` | yes | — | — |
| `text` | `string \| null` | no | `null` | Required when `type: "text"` |
| `uri` | `string \| null` | no | `null` | `http(s)://` (fetched server-side) or `file://` (read from the server's local fs, guardrailed) pointer |
| `base64` | `string \| null` | no | `null` | Inline payload, plain base64 (no `data:` prefix) |
| `ext` | `string \| null` | no | `null` | File-extension hint when `uri` lacks one |
| `name` | `string \| null` | no | `null` | Display filename, used in logs |
| `extras` | `object \| null` | no | `null` | Provider-specific metadata, opaque to EverOS |

**`type`** — The content kind. Each non-text type is dispatched to the
multimodal LLM. If the multimodal endpoint cannot handle the supplied
payload, `/add` returns `415 Unsupported Media Type`.

**`text`** — The literal text payload; valid **only** for
`type: "text"`. A non-text type (including `"html"`) is always routed
to the parser and must carry `uri` or `base64`; passing only `text` on
a non-text item returns `415`. To inline HTML as plain text, send it
as `type: "text"`.

**`uri`** — `http(s)://` or `file://` pointer to the asset. An
`http(s)` uri is fetched by the server and dispatched by the response
Content-Type (use it for assets hosted elsewhere — S3 / OSS presigned
URL, http server). The fetch reaches public addresses only: a host that
resolves to a loopback, private, link-local (cloud metadata) or reserved
address is refused with `415`, on every redirect too (at most 5), unless
`EVEROS_MULTIMODAL__URI_ALLOW_HOSTS` lists it (a network that must go
through a proxy sets `EVEROS_MULTIMODAL__URI_PROXY`); bodies over
`EVEROS_MULTIMODAL__URI_MAX_BYTES` (default 50 MiB) are refused. A `file://` uri is read from the **server's** local
filesystem (the path must be reachable by the server process), subject
to these guardrails:

- `file://` is off until `EVEROS_MULTIMODAL__FILE_URI_ALLOW_DIRS` lists at
  least one directory, and the resolved path (symlinks followed) must lie
  within one of them;
- the path must be an existing regular file;
- its size must be ≤ `EVEROS_MULTIMODAL__FILE_URI_MAX_BYTES` (default 50 MiB).

A guardrail violation surfaces as `415`. Mutually exclusive with `base64`.

**`base64`** — Inline binary payload, base64-encoded (no `data:`
prefix). Mutually exclusive with `uri`.

> **Size caution.** base64 inflates the payload ~4/3× on the wire, and
> the encoded blob is held **verbatim in the server's staging buffer
> (SQLite) from `/add` until the session is flushed** — a multi-MB PDF
> becomes multi-MB of SQLite text for the buffer's lifetime. It is *not*
> persisted past extraction (the memory cell and episode store only the
> parsed text, never the raw bytes), but the transient footprint is
> real, and a large inline blob also slows request parsing. **Prefer
> `uri` (`http(s)://`) for large assets**: the buffer then holds only
> the URL plus the parsed text, and the bytes are fetched transiently at
> parse time rather than stored. Reserve `base64` for small assets or
> when no reachable URL exists.

**`ext`** — File-extension hint (`"pdf"`, `"png"`, `"html"`, ...). For
`base64` payloads this drives modality dispatch and is effectively
**required** (without it the server falls back to `mime`, then `415`s
if neither resolves). For `uri` payloads it is optional — the fetched
Content-Type usually suffices.

**`name`** — Filename / human label for logging and traceability.
Does not affect parsing.

**`extras`** — Free-form bag of provider-specific metadata (e.g.
caption, page hints). Opaque to EverOS; passed through to the
multimodal LLM context.

### ToolCall

OpenAI-shaped tool invocation attached to an assistant turn.

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `id` | `string` | yes | — | Stable id; echoed by the paired `role: "tool"` turn via `tool_call_id` |
| `type` | `string` | no | `"function"` | Only `"function"` is meaningful today |
| `function` | [ToolFunction](#toolfunction) | yes | — | The function being called |

### ToolFunction

| Field | Type | Required | Notes |
|---|---|---|---|
| `name` | `string` | yes | Function name as registered with the agent |
| `arguments` | `string` | yes | **JSON-encoded string** (OpenAI convention — not an object) |

### FilterNode (filter DSL)

A recursive boolean tree of predicates. Used by `/search.filters` and
`/get.filters`. The Pydantic envelope only checks the recursive
combinator shape; field-level validity (which scalar fields are
filterable, which operators apply, value coercion) runs when the
node is compiled to a backend-specific filter clause server-side. Compile
errors surface as `422` with the offending field / operator in
`error.message`.

#### Shape

A node is a JSON object whose keys are one of:

| Key | Value | Notes |
|---|---|---|
| `AND` | `array<FilterNode>` | All child nodes must match. Omit if not needed |
| `OR` | `array<FilterNode>` | At least one child node must match. Omit if not needed |
| *<allowed field>* | scalar or operator map | Predicate on that field — see [Allowed fields](#allowed-fields) and [Operators](#operators) |

`AND`, `OR`, and scalar predicates **mix freely at the same level**;
they are implicitly joined with `AND`. A node with only scalar keys is
fine — `AND` / `OR` arrays are not required.

Example — `session_id == "demo-001"` AND (`sender_id` contains `"alice"` OR `"bob"`):

```json
{
  "session_id": "demo-001",
  "OR": [
    { "sender_id": "alice" },
    { "sender_id": "bob" }
  ]
}
```

<a id="filter-allowed-fields"></a>

#### Allowed fields

These are the only field names that may appear as a predicate key.
Anything else returns `422`.

| Field | Column kind | Value type | Notes |
|---|---|---|---|
| `session_id` | string | `string` | Session the row was extracted from |
| `parent_type` | string | `string` | Parent kind, e.g. `"memcell"` |
| `parent_id` | string | `string` | Parent id |
| `timestamp` | timestamp | `integer` (Unix epoch **ms** per v1 contract) or `string` (ISO-8601) | Implementation auto-detects `>= 10^12` as ms / smaller as sec for backward compat, but the contract is ms |
| `sender_id` | array of strings | `string` | Matches via `array_has(sender_ids, <value>)` — checks whether the row's `sender_ids` list contains the given id |

<a id="filter-fields-per-kind"></a>

#### Fields per memory kind

For a memory kind derived from other rows (currently agent skills), a filter
field resolves through those rows: the kind matches when at least one source
row matches, and `timestamp` means the source row's event time, not the
derived row's index update time.

- **Episodes** accept every allowed field.
- **Agent cases** accept every allowed field except `sender_id`: cases have
  no `sender_ids` column. An agent request (`agent_id` set) whose filter
  names `sender_id` returns `422`.
- **Agent skills** have no filter columns of their own, because a skill is
  learned from cases across sessions. A filter on agent skills matches the
  skills learned from at least one agent case that matches it. For example,
  `{"session_id": "demo-001"}` returns the skills learned from cases of that
  session, and a `timestamp` range applies to those cases' timestamps.
  A skill filter may match at most 10,000 agent cases; a filter that matches
  more returns `422`, so narrow it.

The following names are **reserved** and rejected inside `filters`.
They must be set at the top of the request (`/search` or `/get`),
not inside the DSL:

```
owner_id   owner_type   app_id   project_id
```

<a id="filter-operators"></a>

#### Operators

A predicate value may be a **scalar shorthand** (equality) or an
**operator map** (multiple operators in one dict are AND-joined):

| Operator | SQL | Applies to |
|---|---|---|
| `eq` | `=` | string, timestamp; on `sender_id` becomes `array_has(...)` |
| `ne` | `!=` | string, timestamp |
| `gt` | `>` | timestamp |
| `gte` | `>=` | timestamp |
| `lt` | `<` | timestamp |
| `lte` | `<=` | timestamp |
| `in` | `IN (...)` | string (list of values); on `sender_id` becomes `OR` of `array_has` |

Examples:

```json
// Equality shorthand
{ "session_id": "demo-001" }

// Operator map (operators inside one dict are AND-joined)
{ "timestamp": { "gte": 1748390400000, "lt": 1748400000000 } }

// IN list
{ "session_id": { "in": ["demo-001", "demo-002"] } }

// Array-membership on sender_ids
{ "sender_id": "alice" }                       // array_has(sender_ids, 'alice')
{ "sender_id": { "in": ["alice", "bob"] } }    // OR of two array_has
```

### SearchMethod

| Value | Behaviour |
|---|---|
| `"keyword"` | BM25 only — pure lexical match, no embedding cost |
| `"vector"` | Dense vector ANN only — semantic recall, no lexical |
| `"hybrid"` *(default)* | Reciprocal-rank fuse of BM25 + vector (plus an atomic-fact lane for episodes) + optional scalar filter against the configured derived index backend |
| `"agentic"` | Iterative cluster-path retrieval driven by a cross-encoder rerank loop; higher quality at higher latency / cost |
| `"llm_multiround"` | Iterative retrieval over user episodes. Requires `user_id`. Requests using `agent_id` return `422 INVALID_INPUT` |

`"hybrid"` is the default because it balances recall and precision
without requiring the agentic loop. `"agentic"` calls the LLM in a loop
and should be reserved for offline or background workflows.

### GetMemoryType

| Value | Track | Returned in `data.<plural>` |
|---|---|---|
| `"episode"` | user | `data.episodes` — [GetEpisodeItem](#getepisodeitem) |
| `"profile"` | user | `data.profiles` — [GetProfileItem](#getprofileitem) |
| `"agent_case"` | agent | `data.agent_cases` — [GetAgentCaseItem](#getagentcaseitem) |
| `"agent_skill"` | agent | `data.agent_skills` — [GetAgentSkillItem](#getagentskillitem) |

`memory_type` must match the requested owner kind: `"episode"` /
`"profile"` require `user_id`; `"agent_case"` / `"agent_skill"`
require `agent_id`. The mismatching combinations are rejected with
`422`.

## Endpoints

### POST /api/v2/memory/add

Append a batch of messages to a session buffer. The server
accumulates messages until the boundary detector decides the session
is complete (or you force it with `/flush`); on boundary the LLM
extracts a memory cell and the writers persist markdown + index rows.

The response distinguishes "buffered" from "extracted this call" via
the `status` field — see [Response body](#response-body) below.

#### Request body

| Field | Type | Required | Default | Constraints |
|---|---|---|---|---|
| `session_id` | `string` | yes | — | length 1–128; one line: no line breaks or other control characters, no leading or trailing whitespace (stored as one trimmed markdown line; anything else would read back as another id) |
| `app_id` | `string` *(ScopeId)* | no | `"default"` | see [ScopeId](#scopeid-app_id-and-project_id) |
| `project_id` | `string` *(ScopeId)* | no | `"default"` | see [ScopeId](#scopeid-app_id-and-project_id) |
| `messages` | `array<MessageItem>` | yes | — | 1–500 items |
| `defer_extraction` | `boolean` | no | `false` | buffer durably without boundary or extraction LLM calls |
| `async_mode` | `boolean` | no | `false` | queue the batch and return `202` immediately; see [Asynchronous mode](#asynchronous-mode) |

**`session_id`** — Identifies the conversation buffer on the server.
Messages POSTed with the same `(session_id, app_id, project_id)`
accumulate into one extraction batch. Different `session_id`s never
share a buffer, even within the same scope.

**`app_id` / `project_id`** — Scope identifiers; see
[ScopeId](#scopeid-app_id-and-project_id).

**`messages`** — Ordered list of [MessageItem](#messageitem) to
append. Order matters (it is preserved when the buffer is later
extracted). The 1–500 cap is a per-request safety bound, not a
session lifetime cap — you can call `/add` many times for the same
`session_id`.

**`defer_extraction`** — When `true`, `/add` only merges the messages
into the durable SQLite `unprocessed_buffer`. It skips boundary
detection, memcell creation, and all extraction pipelines, so batching
clients can capture every turn cheaply and call `/flush` after an idle
window, a size threshold, or a session switch. A successful deferred
add always reports `status: "accumulated"`.

**`async_mode`** — When `true`, `/add` persists the batch to the durable
memorize queue and returns `202 Accepted` without running boundary
detection or extraction; a background worker delivers queued batches in
arrival order per session, several sessions at a time. See
[Asynchronous mode](#asynchronous-mode) for the `202` body, the ordering
rule and how to poll progress.

#### Response body

`200 OK` returns a SuccessEnvelope wrapping:

| Field | Type | Notes |
|---|---|---|
| `message_count` | `integer` | Number of messages accepted in this call |
| `status` | `"accumulated" \| "extracted"` | What the server did with the batch |

**`message_count`** — Always equal to `len(messages)` on a `200` —
there is no partial accept. The field is present mainly for log
correlation.

**`status`** — Two-state outcome:
- `"accumulated"` — Messages were added to the buffer; the boundary
  detector did **not** trigger this call. The buffer remains open.
- `"extracted"` — During this call the boundary detector tripped; the
  LLM ran extraction and the writers persisted at least one memory
  cell. The buffer is empty after the call returns.

**Resending a batch.** A client that retries `/add` after a timeout may
resend messages the first call already processed. A message's identity is
its session, its `timestamp` and what was said by whom (`sender_id`, `role`,
`content`, `tool_call_id`, `tool_calls`); `sender_name` and its place in the
request are not part of it (a message repeated verbatim within one request
counts as many times as it appears).
A resent message that is still buffered, or already part of a memory cell
of the session whose memories were written or are still being written, is
dropped, and the request answers `200` (`"accumulated"` when it cut nothing
new). Retries may resend the whole batch, split it or regroup it. This
deduplication is best-effort: recovery or a resend after an extraction failure
can extract the input again and create duplicate memories, particularly when
the retry changes the failed cell's message set. Exactly-once extraction is
not guaranteed. Two different messages with one `timestamp` are both kept.
Deletion removes current data and does not block later submissions. Old
content submitted after deletion may be memorized again. In particular,
after a session deletion (`/memory/delete` with its `session_id`), a resend
is memorized again.

`202 Accepted` — only with `async_mode`, or when the session already has
queued batches (see [Asynchronous mode](#asynchronous-mode)) — returns a
SuccessEnvelope wrapping:

| Field | Type | Notes |
|---|---|---|
| `status` | `"queued"` | The batch is persisted; delivery happens in the background |
| `message_count` | `integer` | Number of messages accepted in this call |
| `pending` | `integer` | Unfinished queued batches of this session, this one included |

The envelope's `request_id` is the handle for
[`GET /tasks/{task_id}`](#get-apiv2taskstask_id).

#### cURL example

```bash
TS=$(( $(date +%s) * 1000 ))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add \
  -H 'Content-Type: application/json' \
  -d "{
    \"session_id\": \"demo-002\",
    \"app_id\": \"default\",
    \"project_id\": \"default\",
    \"messages\": [
      {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $TS, \"content\": \"I love climbing in Yosemite every spring.\"},
      {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+10)), \"content\": \"My favorite coffee shop is Blue Bottle in SOMA.\"},
      {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+20)), \"content\": \"I bike to work most days.\"}
    ]
  }"
```

Response (real capture):

```json
{
    "request_id": "ae78d3f689c941eea135893e702fd171",
    "data": {
        "message_count": 3,
        "status": "accumulated"
    }
}
```

### POST /api/v2/memory/device/add

`/memory/add` for a hardware device that several people talk to: each
utterance names the speaker the device recognized, and each person's memory
is kept under their own owner id `<device_id>@<slot>`. The route only builds
the `/memory/add` request (one message per utterance, `role: "user"`); the
pipeline, `202` queueing and errors are `/memory/add`'s. Read, search and
delete a person with that id as `user_id` on the existing routes; the
device's own records (utterances nobody was identified for) are under
`user_id = device_id`. Design and open questions:
[device-assistant.md](device-assistant.md).

#### Request body

| Field | Type | Required | Default | Constraints |
|---|---|---|---|---|
| `device_id` | `string` | yes | — | length 1–128, `^[a-zA-Z0-9_.+-]+$` (no `@`), not `.` / `..` |
| `session_id` | `string` | yes | — | as `/memory/add` |
| `app_id` / `project_id` | `string` *(ScopeId)* | no | `"default"` | as `/memory/add` |
| `utterances` | `array<DeviceUtterance>` | yes | — | 1–500 items, in spoken order |
| `async_mode` | `boolean` | no | `false` | as `/memory/add`: queue the batch and return `202` at once; see [Asynchronous mode](#asynchronous-mode) |

`DeviceUtterance`:

| Field | Type | Required | Notes |
|---|---|---|---|
| `speaker` | `DeviceSpeaker \| null` | no | `null` when nobody was identified: the utterance is filed under the device |
| `text` | `string` | yes | the transcription, non-empty |
| `timestamp` | `integer` | yes | Unix epoch **milliseconds** |

`DeviceSpeaker`:

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `slot` | `string` | yes | — | the device's stable per-person id (voiceprint slot, roster index), `^[a-zA-Z][a-zA-Z0-9_-]{0,62}$` and holding a digit or `_` (`spk_01`). Keep one device's slots from being prefixes of each other (`spk_01` / `spk_10`, not `spk_1` / `spk_10`): a profile picks its episodes by the label as a substring |
| `display_name` | `string \| null` | no | `null` | label only (`sender_name`); without it (or blank) the person keeps the name last stored for them, and only a person never named is labelled by the `slot`. Never selects whose memory |
| `consented` | `boolean` | no | `true` | `false` on any utterance drops all of that slot's utterances in the batch; none is written anywhere |

`device_id` + `@` + `slot` longer than 128 characters is a `422` for the
whole batch.

#### Response body

`200 OK` — as `/memory/add`, plus `owners`:

| Field | Type | Notes |
|---|---|---|
| `message_count` | `integer` | Utterances written (declined ones excluded) |
| `status` | `"accumulated" \| "extracted"` | As `/memory/add` |
| `owners` | `array<string>` | Per-person owner ids this batch wrote to, first-spoken order |

A batch in which every speaker declined writes nothing and returns
`message_count: 0`, `status: "accumulated"`, `owners: []`. This holds with `async_mode` too: nothing is queued, so there is no task to poll.

`202 Accepted` — with `async_mode`, or when the session already has queued
batches — is `/memory/add`'s `202` body (`status: "queued"`, `message_count`,
`pending`) plus the same `owners`; poll
[`GET /tasks/{task_id}`](#get-apiv2taskstask_id) with the `request_id`.

#### cURL example

```bash
TS=$(( $(date +%s) * 1000 ))
curl -X POST http://127.0.0.1:8000/api/v2/memory/device/add \
  -H 'Content-Type: application/json' \
  -d "{
    \"device_id\": \"speaker01\",
    \"session_id\": \"speaker01-2026-11-19\",
    \"utterances\": [
      {\"speaker\": {\"slot\": \"spk_a\", \"display_name\": \"Alice\"}, \"text\": \"Remind me to buy milk.\", \"timestamp\": $TS},
      {\"speaker\": {\"slot\": \"spk_b\"}, \"text\": \"And bread for me.\", \"timestamp\": $((TS+10))},
      {\"text\": \"Who left the lights on?\", \"timestamp\": $((TS+20))}
    ]
  }"
# then: POST /api/v2/memory/search {"user_id": "speaker01@spk_a", "query": "milk"}
```

### POST /api/v2/memory/flush

Force the boundary detector to decide **now** for the given session
buffer. The LLM runs extraction (one call) regardless of whether the
heuristic would have tripped on its own. Useful at the end of a chat
or agent run to make sure pending context becomes durable memory.

#### Request body

| Field | Type | Required | Default | Constraints |
|---|---|---|---|---|
| `session_id` | `string` | yes | — | length 1–128; one line: no line breaks or other control characters, no leading or trailing whitespace (stored as one trimmed markdown line; anything else would read back as another id) |
| `app_id` | `string` *(ScopeId)* | no | `"default"` | — |
| `project_id` | `string` *(ScopeId)* | no | `"default"` | — |

**`session_id`** — Identifies which buffer to flush. Must match the
`session_id` of prior `/add` calls in the same `(app_id, project_id)`
scope.

**`app_id` / `project_id`** — Scope identifiers; see
[ScopeId](#scopeid-app_id-and-project_id).

#### Response body

| Field | Type | Notes |
|---|---|---|
| `status` | `"extracted" \| "no_extraction"` | What happened |

**`status`**:
- `"extracted"` — The buffer had at least one message; extraction ran
  and produced at least one memory cell.
- `"no_extraction"` — The buffer was empty (no prior `/add` calls for
  this `(session_id, app_id, project_id)`, or it was already flushed).

`202 Accepted` with the same body as `/add` (`message_count` is `0`) only
when the session already has queued batches, so the flush runs after them;
`/flush` has no `async_mode` of its own. See
[Asynchronous mode](#asynchronous-mode).

A `200` from `/flush` is synchronous with respect to markdown persistence: by the
time the response returns, the new entry is on disk. Derived index
sync is still asynchronous — see
[Eventual consistency](#eventual-consistency).

#### cURL example

```bash
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-002","app_id":"default","project_id":"default"}'
```

Response (real capture; this call took several seconds because of the
extraction LLM call):

```json
{
    "request_id": "e65bcf4f56c042e39cdf50866810672c",
    "data": {
        "status": "extracted"
    }
}
```

### Asynchronous mode

`async_mode: true` on `/add` turns the call into "accept and return": the
request body is written to the SQLite `memorize_inbox` table in one
transaction and the response is `202 Accepted`. `/flush` has no
`async_mode` (the Cloud API has no asynchronous flush either): it runs
inline, except that a flush on a session with queued batches joins the
queue behind them and answers `202` (see Ordering). An in-process
worker then delivers queued batches to the same code path a synchronous
call uses: each session's batches in the order they were accepted, several
sessions at a time. The field name, the `202` body
(`status: "queued"` plus the envelope's `request_id`) and the status
vocabulary (`queued` / `processing` / `success` / `failed`) match the
EverOS Cloud gateway, so one client can talk to both.

**Ordering.** Batches of one session are delivered strictly in arrival
order, and a `/flush` runs after every `/add` accepted before it. To keep
that true, a synchronous call (`async_mode` omitted or `false`) on a
session that still has queued batches is queued too and answered with
`202` — otherwise it would overtake work the client was already told is
accepted. Clients that never use `async_mode` never see this: their
sessions never have queued batches. Sessions are independent of each
other: up to `max_concurrency` batches (default 4) run at once, never two
from one session, so one slow session does not hold up the others, and
there is no ordering between sessions. Like the Cloud consumer, which runs
groups in parallel and each group in order.

**Backpressure.** The queue is bounded. A batch is rejected before it is
stored when:

| Condition | HTTP | `error.code` | Default limit |
|---|---|---|---|
| Serialised body too large | `413` | `PAYLOAD_TOO_LARGE` | 4 MiB |
| Session has too many unfinished batches | `429` | `QUEUE_SATURATED` | 50 |
| Process has too many unfinished batches | `429` | `QUEUE_SATURATED` | 200 |

The caps are checked before the insert without a lock, so a burst of
concurrent requests can overshoot them by a few rows. A batch rejected with `429 QUEUE_SATURATED` was **not admitted**: retry later
or keep it client-side. It may still have a raw input-log line, because the
log records **validated** requests (validation and purge refusal passed),
before queue admission; see
[configuration.md](configuration.md#memorizeinput_log).
`pending` in every `202` body lets a client slow down before hitting `429`.
Limits are configured under `[memorize.async_queue]`, see
[configuration.md](configuration.md#memorizeasync_queue).

**Failure.** A batch whose delivery raises is marked `failed` and skipped
so its session keeps moving; `GET /tasks/{request_id}` shows `error`.
There is no automatic retry by default (`max_attempts = 1`), because the
memorize pipeline is not atomic: boundary detection writes the memcell and
consumes the session buffer before extraction runs. A failure before that
point (the common one: the boundary LLM call failed) leaves nothing behind,
and re-sending the batch is safe. A failure after it leaves the memcell
without its episode; re-sending then cuts a second memcell, and a `/flush`
finds an empty buffer. `last_error` does not say which step failed. The
server never re-drives a failed batch and deletes its row with the others
after seven days. Synchronous calls have the same property; they just hand
the decision to the client as a 5xx.

**Delivery is at-least-once across a crash.** A row that was in flight
when the process died is delivered again on the next start. If the first
delivery had already written its memcell, an `/add` replay duplicates that
memory; a `/flush` replay finds an empty buffer and does nothing, so a crash
that fell between the memcell write and the episode write leaves that
memcell without its episode. A
normal shutdown waits up to 30 seconds for the rows in flight (up to
`max_concurrency` of them, one per session); a row that takes longer, or a
process manager that kills earlier (`docker stop` sends SIGKILL after 10
seconds by default), is replayed the same way, so one restart can replay
up to `max_concurrency` batches. So is a
batch whose delivery had just failed when the process died before its
`failed` mark was written, and a batch whose status write was lost (see
Stuck rows) if the server restarts before the row is marked. Replays are
bounded: a batch that has been replayed `max_replays` times (default 3)
without ever finishing is marked `failed` with `error_code`
`replays_exhausted` instead of being requeued again, so a batch that kills
the process cannot crash-loop it.

**Operations.** `GET /health` carries a `memorize_queue` block: `healthy`
(the delivery loop is alive), `pending`, `oldest_pending_age_s`, `failed`,
`loop_restarts` and `last_loop_error_at`. The probe only observes: a loop
that dies relaunches itself (with backoff) and is relaunched by the next
`/add`, and `loop_restarts` counts those. Alert on `healthy` and on
`loop_restarts` changing; a growing `oldest_pending_age_s` with a live loop
means delivery is slower than arrival.

**Retention.** Every queue row, whatever its status, is deleted seven days
(`row_retention_hours`) after it was created. `GET /tasks/{task_id}` returns `404`
after that. A delivered row drops its request body at once. A `failed` row
keeps its body (in `memorize_inbox.payload_json`, found by `request_id`)
for re-sending, but only the newest failed bodies up to
`max_failed_payload_bytes` (64 MiB) in total: an outage in which every batch
fails empties the older bodies within one sweep, and their rows stay with
`last_error`. SQLite reuses the freed pages but does not shrink `system.db`. A row that ages out
while still `queued` was never delivered; the purge logs a warning when that
happens.

**Stuck rows.** A row left `processing` because its status write was lost
(SQLite busy past its timeout, disk full) is marked `failed` before the
worker claims its next batch, or at its next scheduling pass if that write
fails too, so a session's `pending` does not stay non-zero because of it;
batches the worker is still running are never swept. Its `last_error`
reads `status write lost; outcome unknown`:
the batch may well have been delivered in full (the lost write is usually
the `success` one), so check the session's memories before re-sending it.
If the server restarts before that mark lands, the row is replayed like a
crash (see above).

Setting `[memorize.async_queue] enabled = false` closes the door:
`async_mode` is accepted but ignored and new calls run synchronously unless
their session still has queued rows. Rows accepted while it was on are still
delivered by the worker, and a session that still has such rows still queues
its synchronous calls behind them, so no drain is needed before switching.
Downgrading to a release without `async_mode` is different: queued rows are
neither delivered nor deleted there. Set `enabled = false` and restart first,
so `async_mode` requests stop adding rows (a synchronous call still queues
behind its session's backlog until it drains); wait until
`select count(*) from memorize_inbox where status in ('queued', 'processing')`
on `system.db` is 0; then stop and downgrade.

### GET /api/v2/tasks/{task_id}

The outcome of one accepted request. The path and the body are the EverOS
Cloud gateway's (`GET /api/v2/tasks/{task_id}`), so a client polls both the
same way; `task_id` is the `request_id` a `202` carried.

`200 OK`, or `404 NOT_FOUND` when the row never existed or has aged out of
`row_retention_hours`.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | The request id |
| `status` | `"queued" \| "processing" \| "success" \| "failed"` | Where the batch is. Cloud can also report `pending`; this build never does |
| `task_type` | `"memory_add" \| "memory_flush"` | — |
| `error` | `string \| null` | Summary of the failure, if any |
| `error_code` | `string \| null` | `status_write_lost` for a row the sweep failed, `replays_exhausted` for one replayed `max_replays` times without finishing, otherwise the exception type that failed the batch |
| `created_at` | `string` (ISO 8601) | Accepted at |
| `finished_at` | `string \| null` | Set once `status` is `success` or `failed` |

### GET /api/v2/tasks

Accepted requests, newest first, one page at a time. Mirrors the Cloud
gateway's listing.

#### Query parameters

| Parameter | Type | Required | Default | Notes |
|---|---|---|---|---|
| `session_id` | `string` | no | — | Only this session's requests |
| `app_id` / `project_id` | `string` | no | `"default"` | Scope for `session_id` |
| `status` | `string` | no | — | One of the four statuses; anything else is `422 INVALID_INPUT` |
| `page` | `integer` | no | `1` | `≥ 1` |
| `page_size` | `integer` | no | `20` | `1..100`, larger values are capped |

#### Response body

| Field | Type | Notes |
|---|---|---|
| `total` | `integer` | Rows matching the filters, all pages |
| `page` / `page_size` | `integer` | As requested (`page_size` after capping) |
| `items` | `array<TaskItem>` | The page, newest first; fields as in `GET /tasks/{task_id}` |

Drain a session before exiting by polling `?session_id=X&status=queued` and
`?session_id=X&status=processing` until both `total` are `0`. That means
every batch reached the memorize pipeline (unless rows aged out before
delivery, see Retention); it does not mean every message is an episode yet:
messages still in the session buffer wait for the boundary detector or the
next `/flush`.

### POST /api/v2/memory/search

Hybrid retrieval over the memory store. Combines BM25, dense vector
ANN, optional scalar filtering, optional cross-encoder rerank, and
optional final LLM rerank. Returns ranked items grouped by kind.

#### Request body

| Field | Type | Required | Default | Constraints |
|---|---|---|---|---|
| `user_id` | `string \| null` | XOR with `agent_id` | `null` | `minLength=1` if set |
| `agent_id` | `string \| null` | XOR with `user_id` | `null` | `minLength=1` if set |
| `agent_memory_type` | `string \| null` | no | `null` | `"agent_case"` or `"agent_skill"`; requires `agent_id` if set |
| `app_id` | `string` *(ScopeId)* | no | `"default"` | — |
| `project_id` | `string` *(ScopeId)* | no | `"default"` | — |
| `query` | `string` | yes | — | `minLength=1` |
| `method` | [SearchMethod](#searchmethod) | no | `"hybrid"` | — |
| `top_k` | `integer` | no | `-1` | `-1` or `1..100` |
| `radius` | `number \| null` | no | `null` | `0.0 ≤ x ≤ 1.0` if set |
| `min_score` | `number \| null` | no | `null` | `0.0 ≤ x ≤ 1.0` if set |
| `include_profile` | `boolean` | no | `false` | — |
| `enable_llm_rerank` | `boolean` | no | `false` | — |
| `filters` | [FilterNode](#filternode-filter-dsl) `\| null` | no | `null` | — |

**`user_id` / `agent_id`** — **Exactly one** must be set. Determines
which track is searched: `user_id` → user-memory (episodes /
profiles); `agent_id` → agent-memory (cases / skills).

**`agent_memory_type`** — Selects a single agent memory kind. Omit it
or pass `null` to search both kinds. `"agent_case"` skips skill search
and the skill lineage lookup. `"agent_skill"` applies filters through
source cases. Hybrid search with LLM reranking also ranks cases to
find related skills, and returns only the skills. The session buffer
uses the existing `filters.session_id` rule for either selection.

**`app_id` / `project_id`** — Scope identifiers; results never cross
scopes.

**`query`** — The retrieval query. The same string is fed to BM25
tokenization and to the embedding model, then the two recall lists
are fused.

**`method`** — Retrieval method; see [SearchMethod](#searchmethod).
Default `"hybrid"` is the recommended starting point.

**`top_k`** — Maximum number of items to return per kind. Two modes:
- `-1` (default) — "Use server defaults." Recall falls back to a
  fixed internal cap, and a server-side `radius` default kicks in if
  the caller did not pass one (see `radius` below). Use for "give me
  whatever you find worth returning."
- `1..100` — Explicit cap. Recall is sized as `top_k × multiplier`
  and **no** default `radius` is applied unless you set it yourself.

Values of `0` or outside `-1` / `1..100` are rejected with `422`.
For episodes `top_k` counts episodes; the atomic facts nested under them do
not count.

**`radius`** — Optional **cosine-similarity threshold** in `[0.0, 1.0]`,
applied to the **dense (vector) recall before fusion or rerank**:
candidates whose raw cosine is below it never enter the pool. Every
method's vector route honours it (`vector`, `hybrid`, `agentic`, `llm_multiround`);
`keyword` has no cosine and ignores it. Use it to cut a long tail of
weak matches. Three-level fallback for the effective radius:

1. Caller-supplied `radius` (including the literal `0.0`) always wins.
2. With `top_k=-1` and no caller-supplied `radius`, a server-side
   default radius kicks in.
3. With `top_k>0` and no caller-supplied `radius`, no threshold is
   applied (`null`).

**`min_score`** — Optional **post-fusion relevance floor** in
`[0.0, 1.0]`. Results below this score are evicted after fusion,
independent of `radius` (which is a per-recall cosine threshold).

**`include_profile`** — When `user_id` is set, also fetch the user's
profile and include it in `data.profiles`. The profile is not
ranked; `score` is `null`. Ignored when `agent_id` is set.

By default only the requested project is read. To allow a cold project
to inherit a profile, add an explicit rule to the server's `everos.toml`:

```toml
[[profile.shared_fallbacks]]
app_id = "default"
user_id = "u_alice"
project_id = "beta"
source_project_id = "personal"
```

This rule authorizes the **entire** `personal` profile for this user in
`beta`. Use a dedicated source containing only information intended for
sharing. The local profile wins when present. Otherwise search reads the
named source once, returning its original `project_id`. There is no
chaining, copying, automatic promotion or cross-project episode search.
Only configure rules for authorized users and destinations. Remove the
rule and restart the server to revoke the fallback.

**`enable_llm_rerank`** — Opt-in LLM rerank pass for
`method: "hybrid"`. Applies to `agent_case` and `agent_skill` fusion
only; the episode hybrid path ranks with its own LR-calibrated
scoring and ignores this flag. Ignored by
`keyword` / `vector` (no fusion to rerank) and `agentic` (uses its
own cross-encoder loop).

**`filters`** — Optional filter-DSL node; see
[FilterNode](#filternode-filter-dsl). Applied **before** ranking, so
it does not perturb the ranker.

#### Response body

`200 OK` returns a SuccessEnvelope wrapping `SearchData`. All five
arrays are always present so client code can iterate without
branching on owner type. Arrays outside the requested owner or agent
memory selection stay as `[]`.

| Field | Type | Notes |
|---|---|---|
| `episodes` | `array<SearchEpisodeItem>` | Populated when `user_id` is set |
| `profiles` | `array<SearchProfileItem>` | Populated when `user_id` is set **and** `include_profile=true` |
| `agent_cases` | `array<SearchAgentCaseItem>` | Populated when `agent_id` is set and cases are selected |
| `agent_skills` | `array<SearchAgentSkillItem>` | Populated when `agent_id` is set and skills are selected |
| `unprocessed_messages` | `array<UnprocessedMessageDTO>` | Populated **only** when `filters.session_id` is a top-level eq scalar; otherwise stays `[]`. Independent of `user_id` / `agent_id` (buffer rows have no owner attribution — boundary detection runs before owner inference) |

#### SearchEpisodeItem

User-track conversation episode hit. `score` is the fused retrieval
score. Under `hybrid`, `atomic_facts` holds the single-sentence fact the
episode's score came from, when that fact matched the query better than
the episode text itself (already nested, no separate call needed); the
fact carries the episode's score.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | `<user_id>_ep_<YYYYMMDD>_<NNN>` |
| `user_id` | `string \| null` | Owner of this episode |
| `app_id` | `string` | Scope where the episode lives |
| `project_id` | `string` | Scope where the episode lives |
| `session_id` | `string` | The `session_id` whose messages produced this episode |
| `timestamp` | `string` | ISO-8601 with timezone offset; default `UTC` renders as `Z`, non-UTC defaults render as `±HH:MM` — see [Conventions](#conventions) |
| `sender_ids` | `array<string>` | Distinct `sender_id`s in the underlying messages |
| `summary` | `string` | Short display summary (1-3 sentences), suitable for list-view rendering. A new episode starts with its own opening, cut at a word boundary to a width of 120 (a CJK character counts as two) and closed with `…`, or the whole episode when it is shorter. Shortly after, a model-written preview of the episode, in the episode's language, replaces it; a summary edited in the meantime is kept |
| `subject` | `string` | One-line subject / title |
| `episode` | `string` | Full extracted narrative |
| `type` | `"Conversation"` | Reserved; today only conversation-derived episodes ship |
| `score` | `number` | Fused retrieval score for this episode |
| `atomic_facts` | `array<SearchAtomicFactItem>` | `hybrid` only: at most one fact from this episode, the one its score came from; empty otherwise |

> **`id` is unique within `(app_id, project_id)`.** The same `id` can appear
> under two projects (each project keeps its own daily files and sequence);
> address a row globally by `(app_id, project_id, id)`. Within one response
> ids never repeat, because a request is always scoped to one project.

#### SearchAtomicFactItem

A single-sentence fact pulled out of an episode during extraction.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | `<user_id>_af_<YYYYMMDD>_<NNN>` |
| `content` | `string` | The fact as a single sentence |
| `score` | `number` | Same score scale as the parent episode |

#### SearchProfileItem

User profile. Only populated when `include_profile=true` and
`user_id` is set.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | Profile id |
| `user_id` | `string \| null` | Owner |
| `app_id` | `string` | Scope |
| `project_id` | `string` | Scope |
| `profile_data` | `object` | Free-form structured profile fields produced by extraction (schema is profile-specific) |
| `score` | `number \| null` | `null` for direct fetches (no query-aware profile ranking yet) |

#### SearchAgentCaseItem

Agent-track case hit. Returned only when the request uses `agent_id`.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | `<agent_id>_ac_<YYYYMMDD>_<NNN>` |
| `entry_id` | `string` | `ac_<YYYYMMDD>_<NNN>`; the id a skill's `source_case_ids` refers to |
| `agent_id` | `string` | Owner |
| `app_id` | `string` | Scope |
| `project_id` | `string` | Scope |
| `session_id` | `string` | The agent run this case came from |
| `task_intent` | `string` | What the agent was trying to do (one-sentence framing) |
| `approach` | `string` | How the agent went about it |
| `quality_score` | `number` | Quality assessed at extraction time, in `[0, 1]` |
| `key_insight` | `string \| null` | One-line takeaway; `null` if extraction did not produce one |
| `timestamp` | `string` | ISO-8601 UTC of when the run happened |
| `score` | `number` | Fused retrieval score for this case |

#### SearchAgentSkillItem

Agent-track skill hit — a named procedural memory produced by
clustering related cases.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | `<agent_id>_sk_<YYYYMMDD>_<NNN>` |
| `agent_id` | `string` | Owner |
| `app_id` | `string` | Scope |
| `project_id` | `string` | Scope |
| `name` | `string` | Skill name (a stable, human-meaningful slug) |
| `description` | `string` | One-line description |
| `content` | `string` | Full skill body (procedure / playbook text) |
| `confidence` | `number` | Extraction confidence in `[0, 1]` |
| `maturity_score` | `number` | Maturity assessed at clustering time, in `[0, 1]` |
| `source_case_ids` | `array<string>` | `entry_id` values of the `agent_case` items that contributed to this skill |
| `score` | `number` | Fused retrieval score for this skill |

#### UnprocessedMessageDTO

A raw message still sitting in the boundary-detection buffer — sent to
`/add` but not yet carved into an episode / case. Returned **only**
when the request's `filters` contains `session_id` as a top-level eq
scalar (`{"session_id": "<sid>"}`); compound shapes (`AND` / `OR`
combinators, operator maps such as `{"eq": ...}` / `{"in": ...}`) do
not trigger the lookup because there is no defensible buffer-scope
mapping for them. Buffer rows have no `user_id` / `agent_id`
attribution, so `session_id` is the only meaningful query dimension.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | Original `message_id` from `/add` |
| `app_id` | `string` | Scope where the buffered message lives |
| `project_id` | `string` | Scope where the buffered message lives |
| `session_id` | `string` | Matches the requested `filters.session_id` |
| `sender_id` | `string` | Original sender id from `/add` |
| `sender_name` | `string \| null` | Sender name as stored: the one sent, else the sender's last known name; `null` if it was never given |
| `role` | `"user" \| "assistant" \| "tool"` | Original role |
| `content` | `string \| array<object>` | `string` for the single-text shorthand, `array` of opaque content items for the original multimodal payload (mirrors [MessageItem.content](#messageitem)) |
| `timestamp` | `string` | ISO-8601 with timezone offset — see [Conventions](#conventions) |
| `tool_calls` | `array<object> \| null` | Original tool_calls payload if any |
| `tool_call_id` | `string \| null` | Original tool_call_id if any |

#### cURL example

```bash
curl -X POST http://127.0.0.1:8000/api/v2/memory/search \
  -H 'Content-Type: application/json' \
  -d '{
    "user_id": "alice",
    "app_id": "default",
    "project_id": "default",
    "query": "Where do I like to climb?",
    "top_k": 5
  }'
```

Response (real capture):

```json
{
    "request_id": "3a8ad3dcd2484fe4a05ccbd89d438704",
    "data": {
        "episodes": [
            {
                "id": "alice_ep_20260528_00000001",
                "user_id": "alice",
                "app_id": "default",
                "project_id": "default",
                "session_id": "demo-002",
                "timestamp": "2026-05-28T11:30:36Z",
                "sender_ids": ["alice"],
                "summary": "On May 28, 2026 at 11:30 AM UTC, Alice shared that she loves climbing in Yosemite every spring...",
                "subject": "Alice's Outdoor Activities and Daily Routine on May 28, 2026: Climbing, Coffee, and Biking",
                "episode": "On May 28, 2026 at 11:30 AM UTC, Alice shared that she loves climbing in Yosemite every spring, highlighting a recurring seasonal activity. She also mentioned that her favorite coffee shop is Blue Bottle located in SOMA, indicating a preferred local spot. Additionally, Alice stated that she bikes to work most days, describing a habitual mode of transportation.",
                "type": "Conversation",
                "score": 0.6298899054527283,
                "atomic_facts": [
                    {
                        "id": "alice_af_20260528_00000001",
                        "content": "Alice said she loves climbing in Yosemite every spring.",
                        "score": 0.6298899054527283
                    }
                ]
            }
        ],
        "profiles": [],
        "agent_cases": [],
        "agent_skills": [],
        "unprocessed_messages": []
    }
}
```

### POST /api/v2/memory/get

Paginated listing of memory records of a given kind for a single
owner. No ranking — ordering is `sort_by` × `sort_order` only. Used
for UI browsing, exports, or filtered scans.

#### Request body

| Field | Type | Required | Default | Constraints |
|---|---|---|---|---|
| `user_id` | `string \| null` | XOR with `agent_id` | `null` | `minLength=1` if set |
| `agent_id` | `string \| null` | XOR with `user_id` | `null` | `minLength=1` if set |
| `app_id` | `string` *(ScopeId)* | no | `"default"` | — |
| `project_id` | `string` *(ScopeId)* | no | `"default"` | — |
| `memory_type` | [GetMemoryType](#getmemorytype) | yes | — | — |
| `page` | `integer` | no | `1` | `≥ 1` |
| `page_size` | `integer` | no | `20` | `1..100` |
| `sort_by` | `"timestamp" \| "updated_at"` | no | `"timestamp"` | — |
| `sort_order` | `"asc" \| "desc"` | no | `"desc"` | — |
| `filters` | [FilterNode](#filternode-filter-dsl) `\| null` | no | `null` | — |

**`user_id` / `agent_id`** — **Exactly one** must be set, and it must
match the track implied by `memory_type` (`"episode"` / `"profile"`
require `user_id`; `"agent_case"` / `"agent_skill"` require
`agent_id`).

**`app_id` / `project_id`** — Scope identifiers.

**`memory_type`** — Which item kind to list; see
[GetMemoryType](#getmemorytype). The route populates exactly one of
the four arrays in `data` based on this value.

> `"profile"` is a single-row lookup, not a list: an owner has at most
> one profile. `page`, `page_size`, `filters`, `sort_by` and
> `sort_order` are accepted for it but have no effect — the response
> carries that one profile (or an empty array), with `total_count` in
> `{0, 1}` whatever page was requested.

**`page`** — 1-indexed page number. Together with `page_size`
determines the window. The response's `total_count` reports how many
items match the request before paging.

**`page_size`** — Items per page, in `1..100`. Default 20.

**`sort_by`** — Column to sort by. Note: for `memory_type` values
where `"timestamp"` does not apply (e.g. `"profile"` has no
timestamp, `"agent_skill"` is a named entity), the server silently
falls back to `"updated_at"`.

**`sort_order`** — `"desc"` (newest first, default) or `"asc"`.

**`filters`** — Optional [FilterNode](#filternode-filter-dsl) for
predicate-based filtering before pagination.

#### Response body

`200 OK` returns a SuccessEnvelope wrapping `GetData`. The four
arrays are always present so client code can iterate without
branching on `memory_type`; exactly one is populated.

| Field | Type | Notes |
|---|---|---|
| `episodes` | `array<GetEpisodeItem>` | Populated when `memory_type="episode"` |
| `profiles` | `array<GetProfileItem>` | Populated when `memory_type="profile"` |
| `agent_cases` | `array<GetAgentCaseItem>` | Populated when `memory_type="agent_case"` |
| `agent_skills` | `array<GetAgentSkillItem>` | Populated when `memory_type="agent_skill"` |
| `total_count` | `integer` | Total matching records **before** paging |
| `count` | `integer` | Number of items in **this page** (`len(items)`) |

#### GetEpisodeItem

Same shape as [SearchEpisodeItem](#searchepisodeitem) **minus**
`score` and `atomic_facts` (listing is unranked and does not nest
sub-facts).

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | `<user_id>_ep_<YYYYMMDD>_<NNN>` |
| `user_id` | `string \| null` | Owner |
| `app_id` | `string` | Scope |
| `project_id` | `string` | Scope |
| `session_id` | `string \| null` | Originating session; `null` for an episode Reflection merged from several sessions |
| `timestamp` | `string` | ISO-8601 with timezone offset, identical to `/search` (both go through the same `from_iso_format` path) — see [Conventions](#conventions) |
| `sender_ids` | `array<string>` | Distinct `sender_id`s in the underlying messages |
| `summary` | `string` | Short display summary; starts as the episode's opening and is then replaced by a model-written preview, as in [SearchEpisodeItem](#searchepisodeitem) |
| `subject` | `string` | One-line subject |
| `episode` | `string` | Full extracted narrative |
| `type` | `"Conversation"` | — |

> **`id` is unique within `(app_id, project_id)`.** The same `id` can appear
> under two projects (each project keeps its own daily files and sequence);
> address a row globally by `(app_id, project_id, id)`. Within one response
> ids never repeat, because a request is always scoped to one project.

#### GetProfileItem

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | Profile id |
| `user_id` | `string \| null` | Owner |
| `app_id` | `string` | Scope |
| `project_id` | `string` | Scope |
| `profile_data` | `object` | Free-form structured profile fields |

#### GetAgentCaseItem

Same shape as [SearchAgentCaseItem](#searchagentcaseitem) **minus**
`score`.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | `<agent_id>_ac_<YYYYMMDD>_<NNN>` |
| `entry_id` | `string` | `ac_<YYYYMMDD>_<NNN>`; the id a skill's `source_case_ids` refers to |
| `agent_id` | `string` | Owner |
| `app_id` | `string` | Scope |
| `project_id` | `string` | Scope |
| `session_id` | `string` | Originating run |
| `task_intent` | `string` | What the agent was trying to do |
| `approach` | `string` | How it went about it |
| `quality_score` | `number` | Quality assessed at extraction time |
| `key_insight` | `string \| null` | One-line takeaway, if any |
| `timestamp` | `string` | ISO-8601 UTC |

#### GetAgentSkillItem

Same shape as [SearchAgentSkillItem](#searchagentskillitem) **minus**
`score`.

| Field | Type | Notes |
|---|---|---|
| `id` | `string` | `<agent_id>_sk_<YYYYMMDD>_<NNN>` |
| `agent_id` | `string` | Owner |
| `app_id` | `string` | Scope |
| `project_id` | `string` | Scope |
| `name` | `string` | Skill name |
| `description` | `string` | One-line description |
| `content` | `string` | Full skill body |
| `confidence` | `number` | Extraction confidence in `[0, 1]` |
| `maturity_score` | `number` | Maturity assessed at clustering, in `[0, 1]` |
| `source_case_ids` | `array<string>` | `entry_id` values of the `agent_case` items that contributed to this skill |

#### cURL example

```bash
curl -X POST http://127.0.0.1:8000/api/v2/memory/get \
  -H 'Content-Type: application/json' \
  -d '{
    "user_id": "alice",
    "app_id": "default",
    "project_id": "default",
    "memory_type": "episode"
  }'
```

Response (real capture):

```json
{
    "request_id": "b8ba1255440147a684885f2084f6a25d",
    "data": {
        "episodes": [
            {
                "id": "alice_ep_20260528_00000001",
                "user_id": "alice",
                "app_id": "default",
                "project_id": "default",
                "session_id": "demo-002",
                "timestamp": "2026-05-28T11:30:36Z",
                "sender_ids": ["alice"],
                "summary": "On May 28, 2026 at 11:30 AM UTC, Alice shared that she loves climbing in Yosemite every spring...",
                "subject": "Alice's Outdoor Activities and Daily Routine on May 28, 2026: Climbing, Coffee, and Biking",
                "episode": "On May 28, 2026 at 11:30 AM UTC, Alice shared that she loves climbing in Yosemite every spring, highlighting a recurring seasonal activity. She also mentioned that her favorite coffee shop is Blue Bottle located in SOMA, indicating a preferred local spot. Additionally, Alice stated that she bikes to work most days, describing a habitual mode of transportation.",
                "type": "Conversation"
            }
        ],
        "profiles": [],
        "agent_cases": [],
        "agent_skills": [],
        "total_count": 1,
        "count": 1
    }
}
```

### POST /api/v2/memory/delete

Deletes memories by owner, by session, or one owner's memories of a
session. The endpoint is aligned with EverOS Cloud. The `delete_session`
MCP tool sends `session_id` along with the configured `app_id` and
`project_id`.

#### Request body

| Field | Type | Required | Default | Constraints |
|---|---|---|---|---|
| `app_id` | `string` *(ScopeId)* | no | `"default"` | — |
| `project_id` | `string` *(ScopeId)* | no | `"default"` | — |
| `user_id` | `string \| null` | see below | `null` | path-safe (same rule as `sender_id`) |
| `agent_id` | `string \| null` | see below | `null` | path-safe; not together with `user_id` |
| `session_id` | `string \| null` | see below | `null` | same rule as on `/add` |

At least one of `user_id`, `agent_id`, `session_id` must be set, and
`user_id` and `agent_id` are mutually exclusive; anything else (including
an unknown field) is `422`.

#### What each scope deletes

| Request sets | Memories deleted | Input log | Conversation state (buffers, memcells, session status) | Clusters, Reflection reports |
|---|---|---|---|---|
| `session_id` | every owner's episodes, atomic facts and agent cases of the session | every line of the session | deleted; a `failed` queued request of the session keeps its row with an empty body | kept |
| `user_id` | everything of the user, `user.md` included | every line that contains the user's messages | kept | the user's clusters and reports deleted |
| `user_id` + `session_id` | the user's episodes and atomic facts of the session | every line of the session that contains the user's messages | kept | kept |
| `agent_id` | every case and skill of the agent | every line that contains the agent's messages | kept | the agent's case clusters deleted |
| `agent_id` + `session_id` | the agent's cases of the session | every line of the session that contains the agent's messages | kept | kept |

An owner deletion removes matching input-log lines, but the owner's raw
messages remain in memcells and the boundary buffer. Use a `session_id`
deletion to remove a conversation's raw messages everywhere.

#### Response

```json
{
  "request_id": "<32-char hex>",
  "data": { "filters": ["session_id"], "count": 7 }
}
```

`filters` names the scope fields the request set. `count` is the number
of memories removed from markdown: daily-log entries, plus one per skill
and one for `user.md` when a whole owner is deleted. Sending the same
request again answers `count: 0`.

#### Errors specific to this endpoint

| Status | `error.code` | When | What the client does |
|---|---|---|---|
| `503` | `SESSION_BUSY` | Only `session_id` was set and the session still has queued or running `async_mode` work, or an `/add` held the session for longer than `[memorize] delete_wait_seconds` (default 10 s). Message: `"... nothing was deleted, retry later"` | retry later |
| `500` | `INTERNAL_ERROR` | The deletion failed after it had started (disk full, a file it could not rewrite). Message: `"deletion incomplete; retry the same request"` | send the same request again; it finishes the job |

#### Guarantees, and what is not guaranteed

- **A deleted memory does not come back** from work that was already in
  flight when the request was sent -- an extraction, a fact extraction, a
  Reflection merge -- for a deletion by `session_id` alone and for
  `delete_by_ids`. With an owner in the request (`user_id` /
  `agent_id`, with or without `session_id`) it does not hold for work the
  owner already has in flight: an extraction, a profile update, a skill
  clustering or skill update that started before the request can write the
  owner's files again after the `200` -- after a whole-owner deletion,
  `user.md`, a skill or a cluster can reappear. Stop sending `/add` for
  the owner and let its extraction settle before deleting with an owner.
- **The index follows the markdown.** Index rows are removed before the
  `200`, and the cascade is kept from writing them back. One window
  remains: a projection that read the file before the deletion can write
  a row back and delete it again right after (usually milliseconds; up
  to the 15 s write-lock bound and one retry when the table is busy).
  When an index table cannot be reached, the deletion still answers
  `200` (the markdown is the truth), logs
  `memory_delete_index_erase_failed`, and queues the files again; the
  cascade removes the rows when the backend is back, within its retry
  budget. After a longer outage, `everos cascade rebuild` restores the
  index from markdown.
- **Not guaranteed:** totals and summaries already derived from deleted
  memories (a profile, a cluster's preview, a skill) are not rewritten by
  a session deletion; bytes of a deleted file may remain on disk until
  the filesystem reuses them; a Reflection-merged episode belongs to no
  session, so a session deletion keeps it even when its sources go
  (`delete_by_ids` on it removes it with its sources); the conversation
  text of an OME run that is still queued, failed, was dead-lettered or
  was cut off by a crash (the restart re-runs it as a new run),
  and of any run recorded before this version, stays in `ome.db` until
  the run ages out (each strategy keeps its last 1000 runs by default);
  older LanceDB table versions keep deleted rows until the next prune
  (`cascade.optimize_prune_interval_seconds`, 5 minutes by default);
  SQLite keeps deleted rows' bytes in free pages until the database is
  vacuumed; with `observability.capture_content` on, a trace backend keeps
  what it was sent. A markdown file open in an editor during the deletion
  writes the deleted entries back if it is saved afterwards -- close
  editors first. After a whole-owner deletion, setting the system clock
  back (or changing the time zone) can give a new entry the id a deleted
  one had.
- **Known gap.** A `session_id`-only deletion that fails after deleting
  the session's memcells (`500`, or a crash), followed by a new `/add` on
  the same session before the resend, can leave entries of the earlier
  memcells' other owners in place; deleting with `user_id` +
  `session_id` for those owners removes them.

### POST /api/v2/memory/delete_by_ids

Deletes single episodes by memory id, with everything made from them.
Aligned with the Cloud endpoint.

#### Request body

| Field | Type | Required | Default | Constraints |
|---|---|---|---|---|
| `memory_type` | `"episode"` | yes | — | only episodes |
| `memory_ids` | `string[]` | yes | — | `1..50` ids `<owner_id>_ep_<YYYYMMDD>_<n>`; path-safe owner of 1..128 characters; a real date |
| `user_id` | `string` \| `null` | no | `null` | Optional owner guard; path-safe id of 1..128 characters. Only this user's episodes are affected. |
| `reason` | `{ "code", "note" }` \| `null` | no | `null` | `code` ∈ `hallucination`, `outdated`, `wrong_subject`, `wrong_time`, `redundant`, `missing`, `privacy`, `style`, `other`; `note` ≤ 256 chars |
| `app_id` | `string` *(ScopeId)* | no | `"default"` | EverOS addition |
| `project_id` | `string` *(ScopeId)* | no | `"default"` | EverOS addition |

One malformed id rejects the whole request (`422`, nothing deleted).
Duplicate ids are deleted once; ids that match nothing are skipped (no
`404`); sending the same request again is harmless. Ids are looked up in
the request's `app_id` / `project_id` only: the id of a memory in another
app or project is skipped like one that matches nothing.

When `user_id` is set, another user's id is also skipped like an absent id.
Omitting it or passing `null` retains id-only deletion across owners within
the requested app/project.

#### What it deletes

For each id: the episode; every episode Reflection merged into it,
transitively; the atomic facts of all of those; their membership in their
cluster (the cluster's count, latest timestamp and preview follow the
remaining members; a cluster left empty is deleted); and their index rows.
Deleting one source of a merged episode keeps the merged episode.

#### Response

```json
{
  "request_id": "<32-char hex>",
  "data": { "memory_type": "episode", "success": true, "deleted": 1 }
}
```

`deleted` counts requested episodes actually removed, once per id. It excludes
absent, already-deleted, out-of-scope and owner-mismatched ids, and excludes
additional episodes or facts removed by the cascade. A repeated completed
request returns `success: true, deleted: 0`.

The log line `memory_delete_by_ids` records the reason code and which ids
were found and which skipped; it never records `note` or any memory text.
Errors are those of [/delete](#post-apiv2memorydelete) (`422`; `500`
"deletion incomplete; retry the same request").

### POST /api/v2/memory/purge

Clears a whole range of memory while the server keeps serving: the
`space` (the **entire memory root**: every app and project), one `app`,
or one `project` of one app. A purge is **irreversible**: the markdown
files, the SQLite rows and the index rows of the range are deleted, not
hidden. Path, request body and response shape follow the Cloud endpoint.

It takes two calls and a poll:

1. `POST /api/v2/memory/purge` counts what the range holds and returns a
   one-time `nonce`. Nothing is deleted.
2. `POST /api/v2/memory/purge/confirm` with that nonce starts the job
   (`202`) and returns its `job_id`.
3. `GET /api/v2/memory/purge/{job_id}` until `status` is `succeeded` or
   `failed`.

```bash
curl -s -X POST http://127.0.0.1:$PORT/api/v2/memory/purge \
  -H 'content-type: application/json' \
  -d '{"scope": "project", "app_id": "a1", "project_id": "p1"}'
# -> data.nonce, data.summary (what will be deleted)

curl -s -X POST http://127.0.0.1:$PORT/api/v2/memory/purge/confirm \
  -H 'content-type: application/json' \
  -d '{"nonce": "<NONCE>"}'
# -> 202, data.job_id

curl -s http://127.0.0.1:$PORT/api/v2/memory/purge/<JOB_ID>
# -> data.status: queued | running | succeeded | failed
```

#### Request body (`/purge`)

| Field | Type | Required | Constraints |
|---|---|---|---|
| `scope` | `"space" \| "app" \| "project"` | yes | — |
| `app_id` | `string` *(ScopeId)* | for `app` and `project` | not allowed for `space` |
| `project_id` | `string` *(ScopeId)* | for `project` | not allowed for `space` and `app` |

Each scope takes exactly its own ids; anything else (an unknown field
included) is `422`. To purge the default range, send `"default"` as the
id: `{"scope": "project", "app_id": "default", "project_id": "default"}`
clears `default_app/default_project/` and the rows stored with
`"default"`.

#### Response (`/purge`)

```json
{
  "request_id": "<32-char hex>",
  "data": {
    "nonce": "…", "expires_at": "…", "scope": "project",
    "app_id": "a1", "project_id": "p1",
    "summary": {
      "markdown": {"episode": 12, "atomic_fact": 30, "…": 0},
      "markdown_total": 42,
      "sqlite": {"memcell": 6, "cluster": 2, "…": 0},
      "sqlite_total": 8,
      "lancedb_total": 42, "milvus_total": null,
      "complete": true, "counted_at": "…", "comment": "…", "error": null
    }
  }
}
```

The summary counts memory entries per kind in the markdown files (not
today's empty counter files, not `.taxonomy.md`), rows per `system.db`
table, and index rows under the backend this server runs (`lancedb_total`
or `milvus_total`; the other is `null`). A count that takes longer than
`[purge] count_timeout_seconds` is `null` and `complete` is `false`; the
request still succeeds. After a purge `succeeded`, requesting the same
range again answers a summary of all `0` (if nothing was written to the
range while the purge ran; see Known gaps).

#### Confirm (`/purge/confirm`)

Body `{"nonce": "<16-64 url-safe characters>"}`. The range comes from
the nonce, never from this body. A nonce can be used **only once** and
expires after `[purge] nonce_ttl_seconds` (5 minutes by default).

- **Only one purge runs at a time per root.** While one runs, confirming
  any nonce returns `202` with the **running** job: compare its `scope`,
  `app_id` and `project_id` with what you asked for, and request again
  after it ends. A purge waits for work that was in flight when it was
  confirmed (see below), so it can run for a while.
- **If the `202` is lost** (a timeout, a dropped connection), the job may
  be running: request a new nonce and confirm it. You get the running
  job's `job_id`; the spent nonce answers `404`.

#### While a purge runs

A purge **does not block** reads, writes to other apps and projects, or
background work: they all proceed. Only a write into the purged range
itself is refused (see below). A purge deletes the range, waits until the work that was in
flight when it was confirmed has ended (a slow `/add`, an extraction, a
knowledge upload, an index projection -- work on input taken in before the
confirm), then deletes again. Background work on input taken in before the
confirm (memory extraction queued behind other work, a replayed run) is
dropped when it would start, so it cannot write the range back. The
range's own `async_mode` requests accepted before the confirm and still
queued are dropped and show `purge_in_progress` in
`GET /api/v2/tasks/{task_id}` -- do not resend them.

A write into the purged range answers `409` `PURGE_IN_PROGRESS` until the
job ends (`succeeded` or `failed`): `POST /memory/add`, `POST /memory/flush`,
and `POST` / `PUT` / `PATCH /knowledge/documents`. Purging a project refuses
writes to that project; an app, to all its projects; the `space`, all
writes. The message names the job: poll `GET /purge/{job_id}` and resend
once it has ended. A refused write wrote nothing. Deletions
(`/memory/delete`, `/memory/delete_by_ids`, `DELETE /knowledge/documents`)
are not refused.

The wait has no limit of its own: a purge ends `failed` once it has run
for `[purge] run_budget_seconds` (2 h of running time, the wait included,
counted across restarts). If purging again still ends `failed`, something
in flight never finishes: restart the server, then purge again.

#### Job (`GET /purge/{job_id}`)

`job_id`, `status` (`queued` / `running` / `succeeded` / `failed`),
`scope`, `app_id`, `project_id`, `created_at`, `started_at`,
`heartbeat_at`, `finished_at` and `steps`: one item per store
(`inbox`, `markdown`, `lancedb` or `milvus`, `sqlite`, `ome`,
`md_change_state`) with `state` (`pending` / `done` / `failed`) and the
rows it `deleted`. A job that `failed` deleted part of the range and
nothing is rolled back: purge the same range again. A server stopped
mid-purge resumes the job when it starts again.

#### Errors specific to these endpoints

| Status | `error.code` | When |
|---|---|---|
| `422` | `INVALID_INPUT` | A scope with the wrong ids, an unknown field, a nonce that is not 16-64 url-safe characters |
| `404` | `PURGE_NONCE_INVALID` | The nonce is unknown, expired or already used; request a new one |
| `503` | `EXTERNAL_SERVICE_UNAVAILABLE` | The job could not be recorded; nothing started and the nonce is still valid |
| `404` | `NOT_FOUND` | `GET` of an unknown `job_id` |
| `403` | `CROSS_SITE_REFUSED` | Sent by a browser page of another site, or under a `Host` that is not accepted, as on every route (see [Authentication](#authentication)); nothing started |
| `409` | `PURGE_IN_PROGRESS` | A write (`/add`, `/flush`, knowledge document upload, replace or patch) into the range a running purge is clearing; resend after the job ends |

The Cloud API spells the same conditions in lower case
(`purge_nonce_invalid`, `purge_in_progress`); a client that matches on
`error.code` and talks to both should accept either spelling. Unlike the
Cloud API, which refuses every write of the tenant while a purge runs, only
writes into the purged range are refused. In `GET /api/v2/tasks/{task_id}`
the code of a dropped queued request is the lower-case `purge_in_progress`.

#### Known gaps

- Background work that names no app or project and starts while the purge
  runs (a Reflection run over every owner, `POST /ome/trigger`) is not
  refused; what it writes into the range may be deleted in some stores and
  kept in others (for example the markdown kept, its SQLite row gone). A
  write accepted before the confirm and still running can fail while the
  range's folder is moved away; its data is purged anyway.
- Work that starts while the purge runs and is not waited for (such as the
  background work above) can
  read data of the range that is not deleted yet, or that older work wrote
  back meanwhile, and leave some of it once the purge ends. Requesting the
  range again shows it (a non-zero summary); purge again to clear it.
- Markdown written straight into the range's folder (by hand or by an
  agent, not through the API) while the purge runs can stay; purge again.
- Do not downgrade EverOS while a purge runs or right after one: an older
  version does not know the purge, and background work queued before it can
  write the range back.
- The OME run history keeps its rows; the stored event of a failed or
  dead-lettered run of the range is replaced by a `{"purged_by": …}`
  marker. Older LanceDB table versions and SQLite free pages keep deleted
  bytes until they are pruned or vacuumed.
- **There is no authentication** on these endpoints. Anyone who can reach
  the port can clear the whole root: when the API is exposed beyond
  `127.0.0.1`, block `/api/*/memory/purge*` at your reverse proxy unless
  the caller is trusted.
- **A browser page of another site cannot purge**, as it cannot call any
  other route: a request or confirm carrying an `Origin` that is neither
  this server's own address nor listed in `[api] cors_origins` answers
  `403` `CROSS_SITE_REFUSED` and starts nothing (see
  [Authentication](#authentication)). An origin you list in `cors_origins`
  can purge like any other caller, so list only web UIs you trust; `"*"` is
  refused at startup. Clients that send no `Origin` (curl, SDKs, MCP, the
  plugins) are not affected, nor is a page this server serves itself
  (`/docs`).
- To reset memory between tests, point each run at a fresh temporary
  memory root (`--root`) instead of purging a shared one: that is the
  deterministic reset.

### POST /api/v2/ome/trigger

Manually trigger a registered OME strategy.

#### Request body

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `name` | `string` | yes | — | Strategy name (e.g. `reflect_episodes`) |
| `timeout` | `float` | no | `120.0` | Max seconds to wait for completion |
| `force` | `bool` | no | `false` | Bypass the `enabled` gate in `ome.toml` |

#### Response body

`200 OK` returns the body below **bare** — no `request_id` / `data`
envelope. This is the one business-prefixed endpoint that behaves like
the operational probes; clients that share a response parser with
`/memory/*` must special-case it.

| Field | Type | Notes |
|---|---|---|
| `status` | `"ok" \| "timeout" \| "not_dispatched"` | `ok` = every dispatched run settled — a dead-lettered run still counts as settled (see `runs[*].error`); `timeout` = at least one run had not settled when `timeout` elapsed; `not_dispatched` = no strategy was dispatched (see below) |
| `name` | `string` | Echoes the requested strategy name |
| `dispatched` | `int` | Number of strategy routes enqueued. `0` iff `status == "not_dispatched"` |
| `runs` | `list[RunSummary]` | One entry per strategy run *attempt*, not per dispatched route: `{run_id: string, status: string, error?: string}`. A strategy that retried before settling contributes multiple entries sharing one `event_id`. `status` is one of `running` / `success` / `failed` / `dead_letter` / `crashed`. Includes dead-lettered runs |

**`not_dispatched`** means every subscriber was rejected by one of the
five dispatch gates (event-class subscription / `_routes_to` / `enabled` /
`applies_to` / `Counter`). The most common cause is forgetting `"force": true` on a
strategy that is `enabled=false` in `ome.toml` — e.g. triggering
`reflect_episodes` without `force` while it is disabled in config
returns `{"status": "not_dispatched", "dispatched": 0, "runs": []}`
instead of an error.

> `status: "ok"` means all dispatched strategy runs settled — including
> runs that dead-lettered (their errors are in `runs[*].error`). It does
> **not** mean the LanceDB index has caught up. Markdown is written
> synchronously; the index syncs asynchronously (see
> [Eventual consistency](#eventual-consistency)).
>
> If you need read-your-write semantics, poll `GET /health`'s
> `cascade.pending` field until it reads `0` on two consecutive samples
> (a single zero can be a false convergence — the watcher-input window
> can briefly report an empty queue between md write and enqueue).

See [docs/openapi.json](openapi.json) for the exact generated schema
(`TriggerResponse` / `RunSummary`) behind this table.

#### Errors

- `404` — strategy name not found in the OME registry.

#### cURL example

```bash
curl -X POST http://127.0.0.1:8000/api/v2/ome/trigger \
  -H 'Content-Type: application/json' \
  -d '{"name": "reflect_episodes", "force": true}'
```

---

### Knowledge endpoints

The knowledge base subsystem (`/api/v2/knowledge/*`) provides document
upload, CRUD, and hybrid search. These endpoints are fully documented
in their own reference: **[docs/knowledge.md](knowledge.md)**.

Summary of available routes:

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v2/knowledge/documents` | Upload and extract a document |
| `GET` | `/api/v2/knowledge/documents` | List documents (paginated) |
| `GET` | `/api/v2/knowledge/documents/{doc_id}` | Get a single document |
| `PUT` | `/api/v2/knowledge/documents/{doc_id}` | Replace a document |
| `PATCH` | `/api/v2/knowledge/documents/{doc_id}` | Partial update |
| `DELETE` | `/api/v2/knowledge/documents/{doc_id}` | Delete a document |
| `GET` | `/api/v2/knowledge/topics/{topic_id}` | Get a single topic |
| `POST` | `/api/v2/knowledge/search` | Hybrid search over topics |
| `GET` | `/api/v2/knowledge/categories` | List taxonomy categories |

---

## OpenAPI spec source

This document mirrors the OpenAPI 3.x spec that FastAPI auto-generates
from the Pydantic DTOs. **The spec is not exposed by default** — the
`/openapi.json`, `/docs` (Swagger UI), and `/redoc` endpoints only
mount when the server starts with `ENV=DEV` set.

```bash
ENV=DEV everos server start
# In another terminal:
curl http://127.0.0.1:8000/openapi.json | python -m json.tool
# Or interactively in a browser:
open http://127.0.0.1:8000/docs
```

This document and the spec are kept in sync by hand. Where they
disagree, the **spec is the structural ground truth** (field names,
required flags, value constraints). This document carries the
**business semantics** the spec cannot — when to use which method,
the eventual-consistency caveat, why a field is shaped the way it is.

---

For higher-level context (cascade design, DDD layering, on-disk
layout), see [architecture.md](architecture.md) and
[storage_layout.md](storage_layout.md).
