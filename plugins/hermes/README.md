# Hermes Memory — EverOS

A native [Hermes Agent](https://github.com/NousResearch/hermes-agent) memory
provider backed by a local [EverOS](https://github.com/EverMind-AI/EverOS)
server: markdown files as the source of truth, hybrid (vector + BM25 + scalar)
recall, and two memory tracks — your profile/episodes and the agent's distilled
cases/skills. Recall is automatic every turn; the model gets **zero** memory
tools to remember to press.

Design details: [`docs/DESIGN_DOC.md`](./docs/DESIGN_DOC.md) · build/test/release:
[`docs/HANDOFF.md`](./docs/HANDOFF.md).

## Install

```bash
hermes plugins install everos                        # curated Hermes catalog (recommended)
# Or install directly from a monorepo branch:
# hermes plugins install EverMind-AI/EverOS/plugins/hermes

hermes memory setup                                  # pick "everos"; answer the prompts
hermes memory status                                 # verify: provider active, EverOS healthy
```

One-time, outside the plugin: EverOS needs `everos init` once and API keys in
`~/.everos/everos.toml`. If EverOS isn't running, the provider starts it
automatically on agent startup (configure `everos_dir` / `start_cmd`).
The auto-started server inherits only essential OS, path, home, temp, and locale
variables (`PATH`, `HOME`, Windows `USERPROFILE`/`HOMEDRIVE`/`HOMEPATH`/`SYSTEMROOT`/
`PATHEXT`/`TEMP`/`TMP`, `TMPDIR`, `LANG`, `LANGUAGE`, `LC_*`) plus `EVEROS_*`
settings, with agent mode and the configured API port enforced. Hermes provider
keys and other unrelated environment variables are not forwarded.

**Updating:** catalog installs update via `hermes plugins update everos` (subfolder installs must re-run `hermes plugins install EverMind-AI/EverOS/plugins/hermes`).

## Configuration (`$HERMES_HOME/everos.json`, written by `hermes memory setup`)

| Key | Default | Purpose |
|---|---|---|
| `base_url` | `http://127.0.0.1:8000` | Where EverOS listens (its port is EverOS config) |
| `user_id` | OS account | Developer identity for the user track |
| `agent_id` | `hermes` | Constant pooled agent identity |
| `query_max_units` | `500` | Weighted recall-query clip (CJK char = 2 units) |
| `flush_timeout_s` | `10` | Synchronous `/flush` HTTP timeout in seconds; finite values in `(0, 300]` only, otherwise `10`. |
| `everos_dir` | — | EverOS checkout, for auto-start from its venv |
| `start_cmd` | `everos server start` | Auto-start command (quote spaced paths) |

Larger flush timeouts can delay session end or compaction. A timeout leaves
the server outcome unknown and does not change capture durability.

## What data leaves the device

By default the provider talks only to your local EverOS endpoint
(`http://127.0.0.1:8000`, configurable via `base_url` in `$HERMES_HOME/everos.json`).
It sends recall queries, completed conversation turns (including inline image
data or image URLs, tool calls, and tool results), built-in memory
additions/replacements, and delegation summaries to that EverOS endpoint. EverOS
then forwards extracted content to **the LLM and embedding providers you
configured in EverOS** (cloud services unless you point EverOS at local models).
Nothing else leaves the machine; the memory store (Markdown/SQLite/LanceDB) is
local.

## License

[Apache-2.0](../../LICENSE)
