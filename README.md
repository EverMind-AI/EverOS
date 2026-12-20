<div align="center">

![EverOS brings persistent memory to AI agents](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">Website</a> · <a href="https://docs.evermind.ai">Documentation</a> · <a href="https://evermind.ai/blogs">Blog</a>
  <br>
  <sub><strong>English</strong> · <a href="README.zh-CN.md">中文</a> · <a href="docs/readme/README.ja.md">日本語</a> · <a href="docs/readme/README.ko.md">한국어</a> · <a href="docs/readme/README.es.md">Español</a> · <a href="docs/readme/README.fr.md">Français</a> · <a href="docs/readme/README.pt.md">Português</a> · <a href="docs/readme/README.tr.md">Türkçe</a> · <a href="docs/readme/README.ru.md">Русский</a> · <a href="docs/readme/README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

</div>

<br>

**Give every AI agent you already use one shared, local-first memory—starting today.**

Claude Code remembers what you decided in Cursor. Codex picks up where OpenClaw left off. Every memory lives on your machine as plain, editable Markdown—backed by **#1 long-term recall**: **94.61%** on LoCoMo (up to **95.78%**) and **94.00%** on LongMemEval.

[Start Today](#use-everos-in-your-agents-today) · [Plain Markdown](#your-memory-plain-markdown-on-your-machine) · [Benchmarks](#benchmarks) · [Build With EverOS](#build-with-everos) · [Use Cases](#use-cases) · [Ecosystem](#open-source-ecosystem) · [Community](#community--contributing)

<br>

## Use EverOS in Your Agents Today

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="One memory for every agent: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, WorkBuddy, Lody, and MiniMax Code share one EverOS memory layer" width="100%">

<br>

One shared memory layer across **30+ coding agents, personal agent hosts, workflow platforms, and observability stacks**—supporting both local open-source EverOS and [EverOS Cloud](https://everos.evermind.ai).

<details open>
<summary><strong>Option 1 · Let your agent set it up for you (recommended)</strong></summary>

<br>

Paste this prompt into **Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI, or DeepSeek Harness**:

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

See the full onboarding instructions in [docs/agent-install.md](docs/agent-install.md).

</details>

<br>

<details>
<summary><strong>Option 2 · Connect directly (1-command plugins or zero-install Cloud MCP)</strong></summary>

<br>

```bash
# Claude Code (native hooks + skills)
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex (native hooks)
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code & GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw & LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor, Claude Desktop, or any stdio MCP host (see docs/mcp.md)
uvx everos-mcp

# WorkBuddy, Devin, Kimi Code, OpenCode, Pi & 31 local hosts (see EverMind-AI/EverMe)
npm install -g @everme/cli
```

Prefer zero local setup? Connect **Claude (Web / Desktop / Mobile)** or **ChatGPT** directly to the hosted OAuth MCP endpoint `https://everos-mcp.evermind.ai/mcp` ([Cloud MCP guide](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Coding Agents &amp; IDEs</strong><br><sub>16 environments</sub></td>
<td><a href="plugins/claude-code/README.md">Claude Code</a> · <a href="plugins/codex/README.md">Codex</a> · <a href="docs/mcp.md">Cursor</a> · <a href="plugins/antigravity/README.md">Google Antigravity</a> · <a href="plugins/agent-plugin/README.md">VS Code &amp; Copilot CLI</a> · <a href="plugins/dsh/README.md">DeepSeek Harness</a><br><sub>Also via <a href="docs/mcp.md">MCP</a> &amp; <a href="https://github.com/EverMind-AI/EverMe">unified CLI</a>: Kimi Code, OpenCode, Pi, Devin, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Personal &amp; Autonomous Agents</strong><br><sub>16 hosts</sub></td>
<td><a href="plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Also compatible via <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> &amp; <a href="https://everos.evermind.ai">EverOS Console</a>: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Workflows, Components &amp; SDKs</strong><br><sub>Live on marketplaces</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify Self-Hosted</a> &amp; <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify Cloud</a> <em>(Dify Marketplace)</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Convex Component</a> <em>(Convex Directory)</em> · <a href="plugins/mcp/README.md"><code>everos-mcp</code></a> <em>(PyPI)</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>(Python SDK)</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Observability &amp; Community</strong><br><sub>Built-in &amp; open source</sub></td>
<td><a href="examples/langfuse/README.md">Langfuse</a> <em>(native OpenTelemetry)</em> · <a href="examples/memtrace/README.md">MemTrace</a> <em>(execution-graph attribution)</em> · <a href="docs/use-cases.md">TEN Framework &amp; 15+ community builds</a></td>
</tr>
</table>

[All plugins &amp; install commands](plugins/README.md) · [Agent setup guide](docs/agent-install.md) · [MCP setup](docs/mcp.md) · [EverOS Console](https://everos.evermind.ai)

<br>

## Your Memory, Plain Markdown on Your Machine

Most agent memory is a black box: text goes in, opaque vectors come out, and you cannot see or fix what your agents remember. EverOS writes real `.md` files directly to `~/.everos/`—inspect them in your editor, browse in Obsidian, or track history in Git while SQLite and LanceDB stay in sync automatically.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # evolving user profile
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # daily conversation memories
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # reusable agent skills
│   └── knowledge/                       # shared knowledge & wiki
└── .index/                              # derived SQLite + LanceDB (rebuildable)
```

- **One memory across every agent.** Switch between coding agents, desktop assistants, and workflow bots without repeating yourself—scoped cleanly by `user_id`, `app_id`, and `project_id`, keeping user preferences separate from agent experience.

- **Markdown as the source of truth.** Profiles, daily episodes, and learned skills live on disk as plain `.md` files. Review diffs, roll back with Git, or edit a stale preference directly.

- **Lightweight local stack.** Markdown + SQLite + LanceDB stay in sync automatically via a file watcher—no MongoDB, Redis, or external vector cluster required. Keyword search works out of the box with a single LLM key.

- **Multimodal & continuously evolving.** Ingest text, images, PDFs, audio, and Office files into the same searchable memory. Background reflection merges related episodes and refines profiles and skills with links back to source evidence.

Memory files and local indexes stay on your machine. When you configure hosted models, only content sent for model processing reaches your configured provider. See [docs/storage_layout.md](docs/storage_layout.md) and [docs/how-memory-works.md](docs/how-memory-works.md).

<br>

## Benchmarks

Everyday cross-agent usability backed by state-of-the-art long-term recall—while keeping hybrid retrieval sub-second on a local stack.

<table>
<thead>
<tr>
<th width="300" align="left">Benchmark</th>
<th width="200" align="left">Questions</th>
<th width="240" align="left">Accuracy</th>
<th width="460" align="left">Answer model</th>
</tr>
</thead>
<tbody>
<tr>
<td><a href="benchmarks/locomo.md">LoCoMo</a></td>
<td>1,540</td>
<td><strong>94.61%</strong>*</td>
<td><code>openai/gpt-4.1-mini</code></td>
</tr>
<tr>
<td>LongMemEval</td>
<td>500</td>
<td><strong>94.00%</strong></td>
<td><code>google/gemini-3.6-flash</code></td>
</tr>
<tr>
<td>EverMemBench</td>
<td>2,400</td>
<td><strong>66.67%</strong></td>
<td><code>google/gemini-3-flash-preview</code></td>
</tr>
<tr>
<td>SubtleMemory</td>
<td>1,522</td>
<td><strong>71.75%</strong></td>
<td><code>openai/gpt-5.4</code></td>
</tr>
</tbody>
</table>

\* **LoCoMo accuracy** is the best of three `agentic` runs with the published `gpt-4.1-mini` configuration, with 99 disputed questions re-judged against audited reference answers; across model configs, `hybrid` reaches **94.94%** and `agentic` reaches **95.78%** ([compare all configs](benchmarks/locomo.md)). Extraction and decider models for LongMemEval, EverMemBench, and SubtleMemory are documented in [benchmarks/README.md](benchmarks/README.md#results).

**Search latency** (measured separately, excluding final answer generation): median **0.27 s** with `hybrid` and **6.7 s** with the `agentic` setup that scored 94.61%.

[Reproduce the benchmarks](benchmarks/README.md) · [Throughput tests](benchmarks/throughput.md)

<br>

## Build With EverOS

Run EverOS locally and integrate long-term memory directly into your own apps, agents, or devices via HTTP API v2 (or use the managed [`everos-cloud`](https://pypi.org/project/everos-cloud/) Python SDK and [Convex component](https://www.convex.dev/components/everos-ai/convex)).

You need **Python 3.12+** and one [OpenRouter API key](https://openrouter.ai/keys).

### 1. Install and configure

```bash
pip install everos        # or: uv pip install everos
everos init               # creates ~/.everos/everos.toml and ome.toml
```

Open `~/.everos/everos.toml` and set `api_key` under `[llm]`. That single key unlocks writes, Markdown storage, and keyword search; all other sections are optional.

| Section | Unlocks | Template default (provider) |
| --- | --- | --- |
| `[llm]` | Add, flush, Markdown storage, keyword search | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(optional)* | Decider for `llm_multiround` search | Inherits `[llm]` unless overridden |
| `+ [embedding]` | Vector/user hybrid search, reflection, skill extraction | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Agentic search, agent hybrid search, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Images, PDFs, audio, and Office documents | `google/gemini-3.8-flash` (OpenRouter) |

- `[embedding]` and `[rerank]` default to DeepInfra in the template, so enabling them requires a DeepInfra key (or pointing `base_url` to another compatible provider).
- Benchmark runs use [dataset-specific model settings](benchmarks/README.md#results); see the [LoCoMo comparison table](benchmarks/locomo.md#results-by-model-and-retrieval-method) for alternatives.
- Use `everos init --root <path>` for a custom memory root, and pass the same `--root` to later commands.

### 2. Start the server

```bash
everos server start
curl http://127.0.0.1:8000/health   # second terminal: look for "status":"ok"
```

`/health` reports which capabilities are active. With only `[llm]` configured, `embed` and `rerank` stay `false`, and endpoints that require them return HTTP 422.

### 3. Add and search your first memory

All active endpoints live under `/api/v2` (see [docs/api.md](docs/api.md) for the full contract; `/api/v1` is a legacy alias).

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. Record a conversation
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. Flush at session end to extract durable Markdown memory
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. Search it back (use "keyword" with LLM-only setup; default is "hybrid")
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

Open `~/.everos` to inspect the generated Markdown files (if the index is still updating, wait a few seconds and rerun the search). See [QUICKSTART.md](QUICKSTART.md) for full response payloads.

<details>
<summary>Prefer curl? Run the same add → flush → search flow from the shell</summary>

<br>

```bash
TS=$(($(date +%s)*1000))

curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d "{
  \"session_id\": \"demo-001\", \"app_id\": \"default\", \"project_id\": \"default\",
  \"messages\": [
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $TS, \"content\": \"I prefer a cabin temperature of 22 degrees Celsius.\"},
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+10000)), \"content\": \"Please remember that temperature for my next drive.\"}
  ]}"

curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'

curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' \
  -d '{"user_id":"alice","app_id":"default","project_id":"default",
       "query":"cabin temperature","method":"keyword","top_k":5}'
```

</details>

<br>

<details>
<summary>Optional: Multimodal files (images, PDFs, audio, and Office documents)</summary>

<br>

```bash
pip install 'everos[multimodal]'             # adds SVG support via cairosvg
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

Then configure `[multimodal]` in `~/.everos/everos.toml`. LibreOffice is only required for Office documents (`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`), which `soffice` converts to PDF first; without it, Office uploads return HTTP 415 while PDF, image, audio, HTML, and email uploads remain unaffected. See [docs/multimodal.md](docs/multimodal.md) for details.

</details>

<br>

## Use Cases

### Enterprise Scenarios

EverOS scales from everyday personal agents to production multi-user hardware and enterprise deployments. Across shared vehicles, wearables, laptops, and embodied robots, a device pairs local identity and sensor context with EverOS so every person keeps their own isolated, persistent memory (see [docs/device-assistant.md](docs/device-assistant.md)).

#### Reference implementation: EverOS Voiceprint + Memory

We have built and open-sourced a full end-to-end **Voiceprint + Memory** reference stack on top of EverOS, with dedicated reference implementations for the remaining hardware tracks to follow. One microphone handles multiple speakers in the same room: local, free 3D-Speaker voiceprints identify who is speaking and bind each turn to their EverOS ID across Windows, macOS, and Linux.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Memory: local speaker identification paired with per-user EverOS memory" width="100%"></a>

[Code](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Live 3D Room](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [Release Handoff](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [Device assistant API](docs/device-assistant.md)

<br>

#### Four target hardware deployments

<table>
<tr>
<td width="50%" valign="top">

[![Smart Cockpit: shared-vehicle voiceprint memory demo](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### Smart Cockpit · "I like it like this."

Pair voiceprint identity with cabin climate state so each driver's preferred temperature is recalled automatically on their next trip.

[Live Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![Wearables & Smart Glasses: parking location voiceprint memory demo](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### Wearables & Smart Glasses · "Remember where I parked."

Pair voice cues with camera frames and location context—save the parking bay and photo, then surface both when the wearer returns.

[Live Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![AI PC & Laptops: slide deck continuation voiceprint memory demo](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### AI PC & Laptops · "Let's pick this up tomorrow."

Pair voice intent with active screen context—save the deck and exact slide number so work resumes seamlessly the next morning.

[Live Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![Embodied AI & Robots: mug placement voiceprint memory demo](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### Embodied AI & Robots · "My mug goes here."

Pair speaker identity with pointing gestures and spatial coordinates—remember each person's preferred spot before placing their mug.

[Live Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[Interactive browser preview](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42-second demo video](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [Device assistant API](docs/device-assistant.md)

*Note: the browser simulations reset on refresh and do not write to EverOS or control hardware.*

<details>
<summary>Test persistent voice memory locally with a microphone</summary>

<br>

Run the [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) reference app locally against EverOS. It matches speakers on-device and skips reads and writes on uncertain matches; production deployments must authenticate users and enforce permissions separately.

</details>

<br>

### Community Projects

Explore open-source apps, workflows, and experiments built by the EverOS community. For the full gallery—including examples packaged in this repository—see [docs/use-cases.md](docs/use-cases.md).

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="AIUI Sports Agents for Smart Glasses" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Smart Glasses</code><br><br>
Sports agents for smart glasses covering running, cycling, and indoor rowing, with an optional EverOS-compatible memory backend contract for post-run summaries.<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Code</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite - Find With EverOS" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>Public Good</code><br><br>
Parents describe what they remember and children describe what they recall; Reunite uses semantic memory to surface potential matches.<br><br>
<a href="https://evermind.ai/usecase_reunite">Learn more</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Coding Agents</code><br><br>
Browser-native hive-mind for CLI coding agents where Claude Code, Codex, Gemini, and OpenCode collaborate as real PTY processes.<br><br>
<a href="https://github.com/tt-a1i/hive">Code</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online Memory Game" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Memory Game</a></strong> &nbsp;<code>Memory Game</code><br><br>
A memory-aware productivity game that turns everyday planning into a living quest log.<br><br>
<a href="https://github.com/xunyud/Earth-Online">Code</a>
</td>
</tr>
</table>

<br>

## Open-Source Ecosystem

EverOS is the core runtime of the **EverMind open-source ecosystem**. Dedicated repositories cover agent plugins, SDKs, platform components, memory algorithms, long-context attention, skill corpora, and longitudinal benchmarks that compose into one end-to-end memory stack.

### EverMind Repositories

<table>
<tr>
<th colspan="2">Memory Runtime, Plugins &amp; SDKs</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>(this repo)</em></td>
<td>Local-first, Markdown-native long-term memory runtime for agents and devices.</td>
</tr>
<tr>
<td width="26%"><strong><a href="plugins/README.md">plugins/</a></strong> <em>(in this repo)</em></td>
<td>Official MCP server (<code>uvx everos-mcp</code>) and 10 host plugins for Claude Code, Codex, OpenClaw, Hermes Agent, DeepSeek Harness, Dify, Antigravity, and VS Code / Copilot CLI.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>Open-source CLI (<code>evercli</code>) and multi-agent plugin suite covering 31 local AI hosts across EverMe and EverOS.</td>
</tr>
<tr>
<td width="26%"><strong>SDKs &amp; Components</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> (PyPI) · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> (<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>) · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>Open-source agent harness exploring memory-first proactivity and skill evolution.</td>
</tr>
<tr>
<th colspan="2">Algorithms, Research &amp; Evaluation</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>Stateless extraction, ranking, parsing, and memory operators that power EverOS.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>Hypergraph-based hierarchical memory for coarse-to-fine long-term conversation retrieval.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>Memory Sparse Attention for scalable latent memory and 100M-token contexts.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>Curated, retrieval-ready agent skill corpora with retrieval and evaluation tooling.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>Evaluation of factual recall, applied reasoning, and personalized generalization in memory systems.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>Longitudinal evaluation of agent self-evolution, transfer efficiency, error avoidance, and skill use.</td>
</tr>
</table>

<br>

### Launch Partners

Official and open-source ecosystem partners pairing with EverMind and EverOS to bring shared, persistent memory to agents and workflows. Click any poster to view the announcement on X.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody: Switch agents. Keep your memory.](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

Switch agents, keep your memory: context now follows you seamlessly across the coding agents in Lody.

[Announcement](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![EverOS memory, ready for OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

Day-zero EverOS memory for OpenClaw 2.0: automatic recall before every reply and capture after every turn.

[Announcement](https://x.com/evermind/status/2094693219695255703) · [Setup guide](plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify: Long-term memory for every Dify workflow](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

Long-term memory for every Dify workflow, available for both self-hosted and cloud deployments.

[Announcement](https://x.com/evermind/status/2092916532045394307) · [Self-hosted plugin](plugins/dify/README.md) · [Cloud plugin](plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code: Kimi Code now has shared memory](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Shared memory for Kimi Code: one-prompt setup lets it reuse the context your other agents already know.

[Announcement](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## Documentation

- [docs/agent-install.md](docs/agent-install.md) — Agent-assisted setup guide for local EverOS and EverOS Cloud
- [plugins/README.md](plugins/README.md) — Official plugins, install commands, and companion ecosystem packages
- [QUICKSTART.md](QUICKSTART.md) — End-to-end walkthrough and sample API responses
- [docs/api.md](docs/api.md) — Complete HTTP API v2 reference
- [docs/storage_layout.md](docs/storage_layout.md) — On-disk Markdown tree, frontmatter, and index layout
- [docs/how-memory-works.md](docs/how-memory-works.md) — Markdown, SQLite, LanceDB, and recall flow
- [docs/mcp.md](docs/mcp.md) — Connect Claude Code, Codex, Claude Desktop, and Cursor via `everos-mcp`
- [docs/multimodal.md](docs/multimodal.md) — Ingest images, PDFs, audio, and Office files
- [docs/device-assistant.md](docs/device-assistant.md) — Multi-user device write path and ownership rules
- [docs/use-cases.md](docs/use-cases.md) — Full use-case gallery and integration examples
- [benchmarks/README.md](benchmarks/README.md) — Reproduce LoCoMo, LongMemEval, EverMemBench, and SubtleMemory results
- [docs/engineering.md](docs/engineering.md) — Contributor engineering reference: build, test, CI, conventions
- [docs/migration-to-1.0.0.md](docs/migration-to-1.0.0.md) — Legacy API migration notes
- [CHANGELOG.md](CHANGELOG.md) — Release notes
- [CONTRIBUTING.md](CONTRIBUTING.md) — How to contribute

<br>

## Community & Contributing

Join the community on [Discord](https://discord.gg/QHQ2YYp7cH), [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67), or [X (@evermind)](https://x.com/evermind). Contributions are welcome across memory methods, benchmarks, integrations, documentation, and bug fixes—browse [Issues](https://github.com/EverMind-AI/EverOS/issues) and read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.

For discussions, collaboration, or sharing what you built with EverOS, connect with maintainer [@ElliotChen](https://x.com/ElliotChen) on X or [@cyfyifanchen](https://github.com/cyfyifanchen) on GitHub.

### Development setup

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # creates ./.venv and installs deps
uv run everos init        # add an OpenRouter key to ~/.everos/everos.toml
uv run everos --help
make test
```

### Contributors

Thank you to everyone who has helped build EverOS—including early contributors recovered from merged PR history prior to our Git history cleanup ([live commit graph](https://github.com/EverMind-AI/EverOS/graphs/contributors)).

<!-- contributors:start -->
<p>
  <a href="https://github.com/cyfyifanchen" title="cyfyifanchen"><img src="https://github.com/cyfyifanchen.png?size=80" width="44" height="44" alt="cyfyifanchen"></a>
  <a href="https://github.com/gloryfromca" title="gloryfromca"><img src="https://github.com/gloryfromca.png?size=80" width="44" height="44" alt="gloryfromca"></a>
  <a href="https://github.com/chuiwenwei" title="chuiwenwei"><img src="https://github.com/chuiwenwei.png?size=80" width="44" height="44" alt="chuiwenwei"></a>
  <a href="https://github.com/Kendrick-Song" title="Kendrick-Song"><img src="https://github.com/Kendrick-Song.png?size=80" width="44" height="44" alt="Kendrick-Song"></a>
  <a href="https://github.com/dani1005" title="dani1005"><img src="https://github.com/dani1005.png?size=80" width="44" height="44" alt="dani1005"></a>
  <a href="https://github.com/gouyu-hou" title="gouyu-hou"><img src="https://github.com/gouyu-hou.png?size=80" width="44" height="44" alt="gouyu-hou"></a>
  <a href="https://github.com/Yangtze-Seventh" title="Yangtze-Seventh"><img src="https://github.com/Yangtze-Seventh.png?size=80" width="44" height="44" alt="Yangtze-Seventh"></a>
  <a href="https://github.com/Zeming-Yuan" title="Zeming-Yuan"><img src="https://github.com/Zeming-Yuan.png?size=80" width="44" height="44" alt="Zeming-Yuan"></a>
  <a href="https://github.com/hylarucoder" title="hylarucoder"><img src="https://github.com/hylarucoder.png?size=80" width="44" height="44" alt="hylarucoder"></a>
  <a href="https://github.com/shallyan" title="shallyan"><img src="https://github.com/shallyan.png?size=80" width="44" height="44" alt="shallyan"></a>
  <a href="https://github.com/feiiiiii5" title="feiiiiii5"><img src="https://github.com/feiiiiii5.png?size=80" width="44" height="44" alt="feiiiiii5"></a>
  <a href="https://github.com/troyhua" title="troyhua"><img src="https://github.com/troyhua.png?size=80" width="44" height="44" alt="troyhua"></a>
  <a href="https://github.com/flyto168" title="flyto168"><img src="https://github.com/flyto168.png?size=80" width="44" height="44" alt="flyto168"></a>
  <a href="https://github.com/ivarunchaudhary" title="ivarunchaudhary"><img src="https://github.com/ivarunchaudhary.png?size=80" width="44" height="44" alt="ivarunchaudhary"></a>
  <a href="https://github.com/LivXue" title="LivXue"><img src="https://github.com/LivXue.png?size=80" width="44" height="44" alt="LivXue"></a>
  <a href="https://github.com/sarankumar1325" title="sarankumar1325"><img src="https://github.com/sarankumar1325.png?size=80" width="44" height="44" alt="sarankumar1325"></a>
  <a href="https://github.com/tonydzi" title="tonydzi"><img src="https://github.com/tonydzi.png?size=80" width="44" height="44" alt="tonydzi"></a>
  <a href="https://github.com/Yin123-ybh" title="Yin123-ybh"><img src="https://github.com/Yin123-ybh.png?size=80" width="44" height="44" alt="Yin123-ybh"></a>
  <a href="https://github.com/1AbdullahButt" title="1AbdullahButt"><img src="https://github.com/1AbdullahButt.png?size=80" width="44" height="44" alt="1AbdullahButt"></a>
  <a href="https://github.com/2030XiaoGe" title="2030XiaoGe"><img src="https://github.com/2030XiaoGe.png?size=80" width="44" height="44" alt="2030XiaoGe"></a>
  <a href="https://github.com/abdelhadi703" title="abdelhadi703"><img src="https://github.com/abdelhadi703.png?size=80" width="44" height="44" alt="abdelhadi703"></a>
  <a href="https://github.com/chuanruihu" title="chuanruihu"><img src="https://github.com/chuanruihu.png?size=80" width="44" height="44" alt="chuanruihu"></a>
  <a href="https://github.com/Fearvox" title="Fearvox"><img src="https://github.com/Fearvox.png?size=80" width="44" height="44" alt="Fearvox"></a>
  <a href="https://github.com/Frank-zhu2000" title="Frank-zhu2000"><img src="https://github.com/Frank-zhu2000.png?size=80" width="44" height="44" alt="Frank-zhu2000"></a>
  <a href="https://github.com/gdshjzm" title="gdshjzm"><img src="https://github.com/gdshjzm.png?size=80" width="44" height="44" alt="gdshjzm"></a>
  <a href="https://github.com/jasperfishy" title="jasperfishy"><img src="https://github.com/jasperfishy.png?size=80" width="44" height="44" alt="jasperfishy"></a>
  <a href="https://github.com/Lumea-art" title="Lumea-art"><img src="https://github.com/Lumea-art.png?size=80" width="44" height="44" alt="Lumea-art"></a>
  <a href="https://github.com/lurmou" title="lurmou"><img src="https://github.com/lurmou.png?size=80" width="44" height="44" alt="lurmou"></a>
  <a href="https://github.com/nurlanmnn" title="nurlanmnn"><img src="https://github.com/nurlanmnn.png?size=80" width="44" height="44" alt="nurlanmnn"></a>
  <a href="https://github.com/nxcjs" title="nxcjs"><img src="https://github.com/nxcjs.png?size=80" width="44" height="44" alt="nxcjs"></a>
  <a href="https://github.com/O1sumitkumar" title="O1sumitkumar"><img src="https://github.com/O1sumitkumar.png?size=80" width="44" height="44" alt="O1sumitkumar"></a>
  <a href="https://github.com/richa-nvidia" title="richa-nvidia"><img src="https://github.com/richa-nvidia.png?size=80" width="44" height="44" alt="richa-nvidia"></a>
  <a href="https://github.com/samuelrojas-dev" title="samuelrojas-dev"><img src="https://github.com/samuelrojas-dev.png?size=80" width="44" height="44" alt="samuelrojas-dev"></a>
  <a href="https://github.com/simplast" title="simplast"><img src="https://github.com/simplast.png?size=80" width="44" height="44" alt="simplast"></a>
  <a href="https://github.com/YueAWu" title="YueAWu"><img src="https://github.com/YueAWu.png?size=80" width="44" height="44" alt="YueAWu"></a>
  <a href="https://github.com/zc277584121" title="zc277584121"><img src="https://github.com/zc277584121.png?size=80" width="44" height="44" alt="zc277584121"></a>
  <a href="https://github.com/AI-J-IN" title="AI-J-IN"><img src="https://github.com/AI-J-IN.png?size=80" width="44" height="44" alt="AI-J-IN"></a>
  <a href="https://github.com/deadpool66" title="deadpool66"><img src="https://github.com/deadpool66.png?size=80" width="44" height="44" alt="deadpool66"></a>
  <a href="https://github.com/fatflowers" title="fatflowers"><img src="https://github.com/fatflowers.png?size=80" width="44" height="44" alt="fatflowers"></a>
  <a href="https://github.com/kellyvv" title="kellyvv"><img src="https://github.com/kellyvv.png?size=80" width="44" height="44" alt="kellyvv"></a>
  <a href="https://github.com/pazyork" title="pazyork"><img src="https://github.com/pazyork.png?size=80" width="44" height="44" alt="pazyork"></a>
  <a href="https://github.com/ww-k" title="ww-k"><img src="https://github.com/ww-k.png?size=80" width="44" height="44" alt="ww-k"></a>
  <a href="https://github.com/0xKT" title="0xKT"><img src="https://github.com/0xKT.png?size=80" width="44" height="44" alt="0xKT"></a>
  <a href="https://github.com/alwaysday1" title="alwaysday1"><img src="https://github.com/alwaysday1.png?size=80" width="44" height="44" alt="alwaysday1"></a>
  <a href="https://github.com/pazyorkcc" title="pazyorkcc"><img src="https://github.com/pazyorkcc.png?size=80" width="44" height="44" alt="pazyorkcc"></a>
</p>
<!-- contributors:end -->

### Star History

If EverOS helps your agent stack, consider starring the repository to support the open-source memory community.

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### License

[Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for third-party attributions.

### Citation

If you use EverOS in research, see [CITATION.md](CITATION.md).
