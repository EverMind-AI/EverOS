# EverOS Memory Plugin for NVIDIA NeMo Relay

Official [EverOS](https://github.com/EverMind-AI/EverOS) long-term memory plugin for [NVIDIA NeMo Relay](https://github.com/NVIDIA/NeMo-Relay) (`>=1.0.0,<2.0`).

It adds **local-first, Markdown-native persistent memory** to any agent, gateway, or framework running behind NeMo Relay — including **Claude Code**, **Codex CLI**, **Hermes Agent**, **LangChain**, **LangGraph**, **Deep Agents**, and **Google ADK** — without modifying agent code.

## How It Works

1. **Automatic Recall (`llm_request_intercept`)**: Before each managed LLM request leaves Relay, the plugin queries EverOS (`/api/v2/memory/search`, default `hybrid` at 0.27 s median latency) and injects a bounded `<everos-memory>` block.
   - **Prompt-Cache safe by default** (`inject_position = "before_last_user"`): leaves static system prompt prefixes untouched so provider prompt caches and Relay's adaptive cache planner stay hot.
   - **Strict fail-open**: if EverOS is unreachable or exceeds `recall.timeout_ms` (default `2500` ms), the LLM request proceeds untouched and a diagnostic mark (`evermind.everos.recall_skipped`) is emitted.
   - **Multi-provider lossless codecs**: works with OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Gemini `generateContent` via Relay's `AnnotatedLlmRequest` codecs (with raw JSON fallback).
2. **Asynchronous Capture (ATOF Subscriber)**: Subscribes to Relay's canonical ATOF event stream, strips previously injected `<everos-memory>` blocks to prevent echo loops, writes completed turns to `/api/v2/memory/add`, and flushes sessions via `/api/v2/memory/flush` when an agent scope ends or compaction fires.
   - **PII-redaction friendly**: Relay's built-in PII Redaction and event sanitizers run before subscriber delivery, so redacted telemetry stays redacted before entering EverOS.

## Option 1: Discoverable NeMo Relay Worker Plugin (CLI & Daemon)

Install directly from the published `nemo-relay-v0.1.0` GitHub Release (zero clone required; NeMo Relay 1.0+ verifies archive integrity via `--approve-sha256` and creates an isolated Python environment automatically):

```bash
# 1. Start local EverOS (or export EVEROS_BASE_URL + EVEROS_API_KEY for EverOS Cloud)
everos server start

# 2. Preview the release archive SHA-256 for your platform and install
SHA=$(nemo-relay plugins install --user --print-sha256 "github:EverMind-AI/EverOS@nemo-relay-v0.1.0")
echo "$SHA"
nemo-relay plugins install --user --approve-sha256 "$SHA" "github:EverMind-AI/EverOS@nemo-relay-v0.1.0"
```

<details>
<summary>Install from a local EverOS clone (for development)</summary>

```bash
git -c core.autocrlf=false archive --format=tar.gz \
  --prefix=everos-nemo-relay/ HEAD:plugins/nemo-relay \
  -o /tmp/everos-nemo-relay.tar.gz

SHA=$(nemo-relay plugins install --user --print-sha256 file:/tmp/everos-nemo-relay.tar.gz)
nemo-relay plugins install --user --approve-sha256 "$SHA" file:/tmp/everos-nemo-relay.tar.gz
```

</details>

Verify installation with `nemo-relay plugins inspect evermind.everos`. To customize settings, edit your Relay `plugins.toml` (or run `nemo-relay plugins edit`) and add `[plugins.dynamic.config]` under the installed `[[plugins.dynamic]]` entry:

```toml
[[plugins.dynamic]]
managed = true
manifest = "<installed-manifest-path>/relay-plugin.toml"

[plugins.dynamic.config]
base_url = "http://127.0.0.1:8000"
app_id = "default"
project_id = "default"
user_id = "alice"

[plugins.dynamic.config.recall]
method = "hybrid"
top_k = 5
inject_mode = "per_turn"              # or "first_turn"
inject_position = "before_last_user"  # or "instructions"
timeout_ms = 2500

[plugins.dynamic.config.capture]
flush_on_session_end = true
```

Then run your agent through NeMo Relay as usual (`nemo-relay claude`, `nemo-relay codex`, Hermes Agent, or a managed Relay Daemon). Use `nemo-relay plugins disable evermind.everos` or `nemo-relay plugins uninstall --user evermind.everos` anytime to disable or remove it.

### Using EverOS Cloud

Never place API keys inside `plugins.toml`. Export `EVEROS_API_KEY` (forwarded by `relay-plugin.toml`) and set `base_url = "https://api.evermind.ai"`:

```bash
export EVEROS_BASE_URL="https://api.evermind.ai"
export EVEROS_API_KEY="your-everos-cloud-key"
```

## Option 2: In-Process Python SDK (LangChain, LangGraph, Deep Agents, Google ADK)

Install directly from this repository with the `sdk` extra:

```bash
pip install "everos-nemo-relay[sdk] @ git+https://github.com/EverMind-AI/EverOS.git#subdirectory=plugins/nemo-relay"
```

Then attach EverOS directly to your in-process `nemo_relay` runtime:

```python
import nemo_relay
from everos_nemo_relay.sdk import attach_everos_memory

handle = attach_everos_memory({
    "base_url": "http://127.0.0.1:8000",
    "user_id": "alice",
    "recall": {"method": "hybrid", "top_k": 5},
})
try:
    with nemo_relay.scope.scope(
        "agent_run",
        nemo_relay.ScopeType.Agent,
        metadata={"session_id": "sess-001", "user_id": "alice"},
    ) as scope_handle:
        # Run your Relay-instrumented LLM / LangChain / LangGraph / ADK calls here
        ...
finally:
    await handle.aclose()
```

## Configuration Reference

All fields are validated strictly against [`config.schema.json`](config.schema.json):

| Field | Default | Description |
| --- | --- | --- |
| `base_url` | `http://127.0.0.1:8000` | EverOS HTTP API v2 base URL (overridable via `EVEROS_BASE_URL`). |
| `api_key_env` | `EVEROS_API_KEY` | Env var name read for optional Bearer auth (EverOS Cloud). |
| `app_id` / `project_id` | `default` | EverOS namespace partition IDs (`PathSafeId`). |
| `user_id` | `default` | Fallback user identity when scope metadata / headers do not supply one. |
| `recall.enabled` | `true` | Enable automatic memory recall before LLM calls. |
| `recall.method` | `hybrid` | EverOS search method (`hybrid`, `keyword`, `vector`, `agentic`). |
| `recall.top_k` | `5` | Max episodes injected per call (`1..20`). |
| `recall.include_profile` | `true` | Include evolving `user.md` profile in recalled context. |
| `recall.inject_mode` | `per_turn` | Recall on every new user turn (`per_turn`) or once per session (`first_turn`). |
| `recall.inject_position` | `before_last_user` | `before_last_user` (prompt-cache safe) or `instructions` (system prompt). |
| `recall.timeout_ms` | `2500` | Fail-open recall timeout in milliseconds. |
| `capture.enabled` | `true` | Enable async ATOF subscriber ingestion into EverOS. |
| `capture.flush_on_session_end` | `true` | Flush buffered session turns on agent scope end / compaction marks. |
| `capture.flush_every_n_turns` | `0` | Optional periodic flush interval (`0` = flush on session end only). |

## Development & Tests

```bash
cd plugins/nemo-relay
uv sync --dev --locked
uv run ruff check .
uv run pytest -q
```

If you edit `everos_nemo_relay/worker.py`, update the SHA-256 digest in `relay-plugin.toml` (enforced by `tests/test_manifest_and_config.py`).

## License

[Apache-2.0](../../LICENSE)
