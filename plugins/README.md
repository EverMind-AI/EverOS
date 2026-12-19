# EverOS Official Plugins

Official protocol bridges, coding-agent hooks, and workflow integrations maintained in the EverOS monorepo so core API changes, plugins, and community contributions evolve together.

> **Using EverOS 2.0 Cloud Preview?** For the hosted EverOS 2.0 Cloud / Team engine (`everos@everos2`), use the dedicated [EverMind-AI/everos2-plugins](https://github.com/EverMind-AI/everos2-plugins) repository ([setup guide](https://github.com/EverMind-AI/everos2-plugins/blob/main/CONNECT.md)), which covers 8 coding agents (Claude Code, Codex, Cursor, Antigravity, OpenCode, Pi, DSH, Hermes).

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

### Workflow Platforms

| Plugin | Path | Install / Entry | Description |
| :--- | :--- | :--- | :--- |
| **Dify (Self-Hosted)** | [`plugins/dify`](dify/README.md) | Package `.difypkg` with the Dify CLI | Explicit `search_memory` and `add_memory` tools backed by a self-hosted EverOS service. |
| **Dify Cloud** | [`plugins/dify_cloud`](dify_cloud/README.md) | Package `.difypkg` with the Dify CLI | Explicit `search_memory` and `add_memory` tools backed by EverOS Cloud (API URL + API key). |

### Hosted MCP & App Directory Packages

| Plugin | Path | Host | Description |
| :--- | :--- | :--- | :--- |
| **Codex / ChatGPT Directory** | [`plugins/codex-directory`](codex-directory/README.md) | ChatGPT & Codex app directory | OAuth package connecting to the hosted EverOS MCP server (`https://everos-mcp.evermind.ai/mcp`). |
| **Antigravity** | [`plugins/antigravity`](antigravity/README.md) | Antigravity Plugin Marketplace | OAuth plugin package connecting Antigravity to the hosted EverOS MCP server. |
| **Agent Plugin (1.0)** | [`plugins/agent-plugin`](agent-plugin/README.md) | VS Code & GitHub Copilot CLI | [Agent Plugins 1.0](https://agent-plugins.org) package (`copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin`). |

Root-level marketplace and registry manifests wired to this directory:

- [`.claude-plugin/marketplace.json`](../.claude-plugin/marketplace.json) → `./plugins/claude-code`
- [`.agents/plugins/marketplace.json`](../.agents/plugins/marketplace.json) → `./plugins/codex`
- [`server.json`](../server.json) → MCP Registry metadata (`io.github.EverMind-AI/everos`)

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
