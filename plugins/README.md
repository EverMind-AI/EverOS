# EverOS Official Plugins

Official protocol bridges and agent integrations maintained in the EverOS monorepo so core API changes, plugins, and community contributions evolve together.

## Included in this repository

| Plugin | Path | Package / Entry | Description |
| :--- | :--- | :--- | :--- |
| **MCP Server (`everos-mcp`)** | [`plugins/mcp`](mcp/) | PyPI [`everos-mcp`](https://pypi.org/project/everos-mcp/) (`uvx everos-mcp`) | Official Model Context Protocol server for Claude Code, Codex, Claude Desktop, Cursor, and remote HTTP MCP hosts. See [docs/mcp.md](../docs/mcp.md). |

> Additional official host plugins (Claude Code, Codex, OpenClaw, DeepSeek Harness, Hermes Agent, Dify, Antigravity) are currently hosted in [EverMind-AI/Plugins](https://github.com/EverMind-AI/Plugins) and are being consolidated into `plugins/` incrementally.

## Architecture & Hygiene Rules

To keep the core `everos` repository lean, fast to clone, and stable as the plugin ecosystem grows, every plugin under `plugins/<name>/` follows four strict boundaries:

1. **Isolated dependencies & packaging**: Each plugin owns its own `pyproject.toml` or `package.json` and lockfile inside `plugins/<name>/`. Never add plugin dependencies to the root `pyproject.toml`. Root `everos` wheels and sdists exclude `plugins/` completely.
2. **Public protocol boundary only**: Plugins communicate with EverOS over HTTP API v2 (or MCP), never by importing internal `src/everos/` Python modules directly.
3. **Strict asset & size discipline**: Do not commit screenshots, GIFs, videos, datasets, or build artifacts (`dist/`, `node_modules/`, `.difypkg`) under `plugins/`. Every PR passes the repository's `check_repo_assets.py` and `check_file_sizes.py` gates.
4. **Independent CI & namespaced releases**: Each plugin defines its own path-filtered workflow (`.github/workflows/plugin-<name>.yml`) and namespaced release tag (`<name>-vX.Y.Z`, e.g. `mcp-v0.2.1`) with `--latest=false` on GitHub Releases so core `EverOS` releases (`vX.Y.Z`) remain `/releases/latest`.

## Contributing a Plugin Change

- Keep PR titles and commits aligned with [Conventional Commits](../CONTRIBUTING.md), e.g. `fix(plugin-mcp): handle retry after 503`.
- Run the plugin's own local test suite from inside its directory (for MCP: `cd plugins/mcp && uv sync --dev --locked && uv run ruff check . && uv run pytest -q`).
- Platform ecosystems that require a standalone repository name (such as `astrbot_plugin_*`) or third-party community plugins should stay in their own repositories and link from [docs/use-cases.md](../docs/use-cases.md).
