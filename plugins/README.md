# EverOS Official Plugins

Official protocol bridges, coding-agent hooks, and workflow integrations maintained in the EverOS monorepo so core API changes, plugins, and community contributions evolve together.

## Included in This Repository

### Protocol Bridges & Local Agent Hosts

| Plugin | Path | Install / Entry | Description |
| :--- | :--- | :--- | :--- |
| **MCP Server (`everos-mcp`)** | [`plugins/mcp`](mcp/README.md) | `uvx everos-mcp` ([PyPI](https://pypi.org/project/everos-mcp/)) | Official Model Context Protocol server for Claude Code, Codex, Claude Desktop, Cursor, and remote HTTP MCP hosts. See [docs/mcp.md](../docs/mcp.md). |
| **Claude Code** | [`plugins/claude-code`](claude-code/README.md) | `claude plugin marketplace add EverMind-AI/EverOS`<br>`claude plugin install everos@everos --scope user` | Native lifecycle hooks for automatic recall, full tool-call trajectory capture, and session sealing against local EverOS. |
| **Codex** | [`plugins/codex`](codex/README.md) | `codex plugin marketplace add EverMind-AI/EverOS`<br>`codex plugin add everos@everos` | Native Codex plugin for automatic recall, capture, and session sealing against local EverOS. |
| **OpenClaw** | [`plugins/openclaw`](openclaw/README.md) | `npx --yes --package @everos-ai/openclaw-plugin everos-setup` | Native OpenClaw memory-slot plugin (`@everos-ai/openclaw-plugin`) with automatic recall, capture, and session-memory lifecycle management. |
| **Hermes Agent** | [`plugins/hermes`](hermes/README.md) | `hermes plugins install EverMind-AI/EverOS/plugins/hermes` | Zero-dependency Python `MemoryProvider` for persistent cross-session memory in Hermes Agent. |
| **DeepSeek Harness (DSH)** | [`plugins/dsh`](dsh/README.md) | `dsh plugin --profile web add @everos-ai/dsh-plugin` | Native Cordis plugin (`@everos-ai/dsh-plugin`) for automatic cross-session memory in DeepSeek Harness. |
| **NVIDIA NeMo Relay** | [`plugins/nemo-relay`](nemo-relay/README.md) | `nemo-relay plugins install --user "github:EverMind-AI/EverOS@nemo-relay-v0.1.0"` ([setup guide](nemo-relay/README.md)) | Official Python gRPC worker + SDK plugin (`evermind.everos`) adding Prompt-Cache-safe recall and ATOF capture to NeMo Relay (`>=1.0,<2.0`). |

### Workflow Platforms

| Plugin | Path | Install / Entry | Description |
| :--- | :--- | :--- | :--- |
| **Dify (Self-Hosted)** | [`plugins/dify`](dify/README.md) | [Dify Marketplace](https://marketplace.dify.ai/plugin/evermind-ai/everos) or package `.difypkg` with the Dify CLI | Explicit `search_memory` and `add_memory` tools backed by a self-hosted EverOS service. |
| **Dify Cloud** | [`plugins/dify_cloud`](dify_cloud/README.md) | [Dify Marketplace](https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud) or package `.difypkg` with the Dify CLI | Explicit `search_memory` and `add_memory` tools backed by EverOS Cloud (API URL + API key). |

### Hosted MCP & App Directory Packages

| Plugin | Path | Host | Description |
| :--- | :--- | :--- | :--- |
| **Codex / ChatGPT Directory** | [`plugins/codex-directory`](codex-directory/README.md) | ChatGPT & Codex app directory | OAuth package connecting to the hosted EverOS MCP server (`https://everos-mcp.evermind.ai/mcp`; see [Cloud MCP docs](https://docs.evermind.ai/cloud/mcp)). |
| **Antigravity** | [`plugins/antigravity`](antigravity/README.md) | Antigravity Plugin Marketplace | OAuth plugin package connecting Google Antigravity to the hosted EverOS MCP server. |
| **Agent Plugin (1.0)** | [`plugins/agent-plugin`](agent-plugin/README.md) | VS Code & GitHub Copilot CLI | [Agent Plugins 1.0](https://agent-plugins.org) package (`copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin`). |

Root-level marketplace and registry manifests wired to this directory:

- [`.claude-plugin/marketplace.json`](../.claude-plugin/marketplace.json) → `./plugins/claude-code`
- [`.agents/plugins/marketplace.json`](../.agents/plugins/marketplace.json) → `./plugins/codex`
- [`server.json`](../server.json) → MCP Registry metadata (`io.github.EverMind-AI/everos`)

## Companion Ecosystem Packages & Integrations

Official plugins, SDKs, platform components, and observability tools maintained in dedicated repositories or in-repo examples:

| Integration | Repository / Path | Install / Entry | Description |
| :--- | :--- | :--- | :--- |
| **Unified Multi-Agent CLI (31 hosts)** | [EverMind-AI/EverMe](https://github.com/EverMind-AI/EverMe) | `npm install -g @everme/cli` · [EverOS Console](https://everos.evermind.ai) | One-command setup covering 31 local hosts—including WorkBuddy, Cursor, Devin, Kimi Code, OpenCode, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build, Pi, oh-my-pi, LobsterAI, LangBot, CowAgent, nanobot, ZeroClaw, PicoClaw, NanoClaw, and Qwen Office. |
| **Convex Component** | [EverMind-AI/EverOS-Convex](https://github.com/EverMind-AI/EverOS-Convex) | `npm install @everos-ai/convex @convex-dev/agent zod` ([Convex Directory](https://www.convex.dev/components/everos-ai/convex)) | Native Convex component (`@everos-ai/convex`) with one-line `@convex-dev/agent` long-term memory. |
| **AstrBot Plugin** | [EverMind-AI/astrbot_plugin_everos](https://github.com/EverMind-AI/astrbot_plugin_everos) | Install via AstrBot plugin panel or Git URL | Official AstrBot memory plugin supporting both self-hosted EverOS and EverOS Cloud. |
| **EverOS Cloud Python SDK** | [EverMind-AI/everos-cloud-sdk-python](https://github.com/EverMind-AI/everos-cloud-sdk-python) | `pip install everos-cloud` ([PyPI](https://pypi.org/project/everos-cloud/)) | Typed Pydantic v2 Python client for the EverOS Cloud Memory API v2. |
| **EverOS Developer Tools** | [EverMind-AI/EverOS-Tools](https://github.com/EverMind-AI/EverOS-Tools) | `npx skills add https://github.com/EverMind-AI/everos-tools` | `everos-sdk-upgrade` skill for scanning and migrating EverOS integrations in Claude Code, Codex, and Cursor. |
| **Langfuse Observability** | [`examples/langfuse`](../examples/langfuse/README.md) | `pip install "everos[otel]"` | Native OpenTelemetry span and recall-score export to Langfuse with no wrapper code. |
| **MemTrace Attribution** | [`examples/memtrace`](../examples/memtrace/README.md) | `uv sync --extra memtrace` | Execution-graph memory diagnostics and failure attribution ([docs](../docs/memtrace-graphs.md)). |

## Architecture & Hygiene Rules

To keep the core `everos` repository lean, fast to clone, and stable as the plugin ecosystem grows, every plugin under `plugins/<name>/` follows four strict boundaries:

1. **Isolated dependencies & packaging**: Each plugin owns its own `pyproject.toml` or `package.json` and lockfile inside `plugins/<name>/`. Never add plugin dependencies to the root `pyproject.toml`. Root `everos` wheels and sdists exclude `plugins/` completely.
2. **Public protocol boundary only**: Plugins communicate with EverOS over HTTP API v2 (or MCP), never by importing internal `src/everos/` Python modules directly.
3. **Strict asset & size discipline**: Do not commit screenshots, GIFs, videos, datasets, or build artifacts (`dist/`, `node_modules/`, `.difypkg`) under `plugins/`. Only manifest-required icon files explicitly listed in `scripts/check_repo_assets.py` are allowed; every PR passes `check_repo_assets.py` and `check_file_sizes.py`.
4. **Independent CI & namespaced releases**: Each plugin defines its own path-filtered workflow (`.github/workflows/plugin-<name>.yml`) and namespaced release tag (`<name>-vX.Y.Z`, e.g. `mcp-v0.2.1`) with `--latest=false` on GitHub Releases so core `EverOS` releases (`vX.Y.Z`) remain `/releases/latest`.

## Contributing a Plugin Change

- Keep PR titles and commits aligned with [Conventional Commits](../CONTRIBUTING.md), e.g. `fix(plugin-mcp): handle retry after 503`.
- Run the plugin's own local test suite from inside its directory before opening a PR (e.g. `cd plugins/claude-code && npm test`, `cd plugins/hermes && pytest -q tests/`, or `cd plugins/mcp && uv sync --dev --locked && uv run pytest -q`).
- Platform ecosystems that require a standalone repository name (such as `astrbot_plugin_*`) or third-party community plugins should stay in their own repositories and link from [docs/use-cases.md](../docs/use-cases.md).
