<div align="center">

![EverOS: shared, local-first Markdown memory for every AI agent](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <sub><strong>English</strong> · <a href="README.zh-CN.md">中文</a> · <a href="docs/readme/README.ja.md">日本語</a> · <a href="docs/readme/README.ko.md">한국어</a> · <a href="docs/readme/README.es.md">Español</a> · <a href="docs/readme/README.fr.md">Français</a> · <a href="docs/readme/README.pt.md">Português</a> · <a href="docs/readme/README.tr.md">Türkçe</a> · <a href="docs/readme/README.ru.md">Русский</a> · <a href="docs/readme/README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

<h2 align="center">Use EverOS in your agents today.</h2>

<p align="center">
  Claude Code remembers what you decided in Codex. OpenClaw picks up where Hermes left off.<br>
  Real Markdown files on your disk — not a database black box, not a virtual filesystem.<br>
  Apache-2.0 · 31 agents + edge hardware · <strong>#1 on LoCoMo (94.61%)</strong> &amp; <strong>LongMemEval (94.00%)</strong>.
</p>

</div>

## Get Started

<details open>
<summary><strong>Option 1 · Let your agent set it up (recommended)</strong></summary>

<br>

Paste this into **Claude Code, Codex, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode, or WorkBuddy**:

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>Option 2 · Connect manually (1-command plugins or zero-install Cloud MCP)</strong></summary>

<br>

```bash
# Claude Code
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# OpenClaw & LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Claude Desktop or any stdio MCP client
uvx everos-mcp
```

**Zero local setup:** connect OAuth MCP clients (Claude, ChatGPT, or VS Code via Official MCP Registry `io.github.EverMind-AI/everos`) directly to `https://everos-mcp.evermind.ai/mcp` ([Cloud MCP guide](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="21%" valign="middle"><strong>Coding Agents</strong></td>
<td><a href="plugins/claude-code/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude Code" width="14" height="14" valign="middle" /> Claude Code</kbd></a> <a href="plugins/codex/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-codex.png" alt="Codex" width="14" height="14" valign="middle" /> Codex</kbd></a> <a href="plugins/dsh/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dsh.png" alt="DeepSeek Harness" width="14" height="14" valign="middle" /> DeepSeek Harness</kbd></a> <a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-opencode.png" alt="OpenCode" width="14" height="14" valign="middle" /> OpenCode</kbd></a> <a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kimi.png" alt="Kimi Code" width="14" height="14" valign="middle" /> Kimi Code</kbd></a> <a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-minimax.png" alt="MiniMax Code" width="14" height="14" valign="middle" /> MiniMax Code</kbd></a><br><a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-devin.png" alt="Devin" width="14" height="14" valign="middle" /> Devin</kbd></a> <a href="plugins/agent-plugin/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-vscode.png" alt="VS Code / Copilot" width="14" height="14" valign="middle" /> VS Code / Copilot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-pi.png" alt="Pi" width="14" height="14" valign="middle" /> Pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kilo.png" alt="Kilo Code" width="14" height="14" valign="middle" /> Kilo Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qwen.png" alt="Qwen Code" width="14" height="14" valign="middle" /> Qwen Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cline.png" alt="Cline" width="14" height="14" valign="middle" /> Cline</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qoder.png" alt="Qoder" width="14" height="14" valign="middle" /> Qoder</kbd></a></td>
</tr>
<tr>
<td width="21%" valign="middle"><strong>Personal &amp; Autonomous</strong></td>
<td><a href="plugins/openclaw/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openclaw.png" alt="OpenClaw" width="14" height="14" valign="middle" /> OpenClaw &amp; LobsterAI</kbd></a> <a href="plugins/hermes/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-hermes.png" alt="Hermes" width="14" height="14" valign="middle" /> Hermes</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-workbuddy.png" alt="WorkBuddy" width="14" height="14" valign="middle" /> WorkBuddy</kbd></a> <a href="https://github.com/EverMind-AI/astrbot_plugin_everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-astrbot.png" alt="AstrBot" width="14" height="14" valign="middle" /> AstrBot</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude" width="14" height="14" valign="middle" /> Claude</kbd></a><br><a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openai.png" alt="ChatGPT" width="14" height="14" valign="middle" /> ChatGPT</kbd></a> <a href="https://github.com/EverMind-AI/Raven"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raven.png" alt="Raven" width="14" height="14" valign="middle" /> Raven</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langbot.png" alt="LangBot" width="14" height="14" valign="middle" /> LangBot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-omp.png" alt="oh-my-pi" width="14" height="14" valign="middle" /> oh-my-pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-everme.png" alt="EverMe CLI" width="14" height="14" valign="middle" /> EverMe CLI</kbd></a></td>
</tr>
<tr>
<td width="21%" valign="middle"><strong>Workflows &amp; SDKs</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify Self-Hosted" width="14" height="14" valign="middle" /> Dify Self-Hosted</kbd></a> <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify Cloud" width="14" height="14" valign="middle" /> Dify Cloud</kbd></a> <a href="https://www.convex.dev/components/everos-ai/convex"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-convex.png" alt="Convex" width="14" height="14" valign="middle" /> Convex</kbd></a> <a href="plugins/nemo-relay/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-nvidia.png" alt="NVIDIA NeMo Relay" width="14" height="14" valign="middle" /> NVIDIA NeMo Relay</kbd></a><br><a href="plugins/mcp/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-mcp.png" alt="everos-mcp" width="14" height="14" valign="middle" /> everos-mcp</kbd></a> <a href="https://pypi.org/project/everos-cloud/"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-python.png" alt="everos-cloud" width="14" height="14" valign="middle" /> everos-cloud</kbd></a> <a href="examples/langfuse/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langfuse.png" alt="Langfuse" width="14" height="14" valign="middle" /> Langfuse</kbd></a> <a href="examples/memtrace/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-memtrace.png" alt="MemTrace" width="14" height="14" valign="middle" /> MemTrace</kbd></a> <a href="docs/mcp.md"><kbd>+ any MCP client</kbd></a></td>
</tr>
</table>

[All plugins →](plugins/README.md) · [Agent setup guide →](docs/agent-install.md) · [MCP setup →](docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## Why EverOS

Most memory tools trap what your agents know inside a vector store, a Postgres database, or a virtual filesystem behind a custom CLI. You cannot open it, diff it, or take it with you.

EverOS stores persisted memory as **real `.md` files in `~/.everos/`** — inspect in VS Code, browse in Obsidian, version with Git, and rebuild the derived search index anytime with `everos cascade rebuild` while preserving SQLite runtime state.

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
└── .index/                              # SQLite state + rebuildable LanceDB index
```

- **Files you actually own** — edit a `.md` file and every connected agent sees the update; zero external database servers (no Postgres, MongoDB, Redis, or Qdrant required).
- **Remembers the user, evolves the agent** — keeps user preferences (`user.md`) cleanly separated from reusable agent skills (`SKILL.md`) and shared knowledge, scoped by `user_id`, `app_id`, and `project_id`.
- **Agents, files, and edge hardware** — works across 31 local agents, multimodal inputs (images, PDFs, audio, Office docs), and shared physical devices (voiceprint rooms, cockpits, smart glasses, AI PCs, robots).

### How EverOS Compares

| | **EverOS** | **OpenViking** | **Hindsight** | **Mem0** |
| :--- | :--- | :--- | :--- | :--- |
| **Source of truth** | **Real `.md` files on disk** (`~/.everos/`, Git &amp; Obsidian native) | Virtual `viking://` FS (AGFS over local FS / S3 + vector index; `ov` CLI / Studio) | PostgreSQL (`pg0` or external Postgres / Oracle) | Vector DB (Qdrant / Chroma, etc.; built-in Graph Memory on Cloud) |
| **License** | **Apache-2.0** | AGPL-3.0 | MIT | Apache-2.0 |
| **What it evolves** | User profile + episodes + **reusable `SKILL.md`** + wiki | Resources + L0/L1/L2 summaries + memories &amp; skills | Facts + observations + mental models | Extracted user / session facts |
| **Modalities &amp; devices** | Text + **images, PDF, audio, Office + voiceprint / edge devices** | Text, docs, repos &amp; VLM resources | Conversations &amp; text | Conversations &amp; app state |
| **Zero-infra local mode** | **Yes** (files + embedded SQLite &amp; LanceDB) | Local server (embedding + VLM required) | Embedded `pg0` or Docker | Embedded lib or Docker / Cloud |

[Storage layout →](docs/storage_layout.md) · [How memory works →](docs/how-memory-works.md)

## Benchmarks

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
<td><a href="https://github.com/snap-research/locomo">LoCoMo</a></td>
<td>1,540</td>
<td><a href="benchmarks/locomo.md"><strong>94.61%</strong></a>*</td>
<td><code>openai/gpt-4.1-mini</code></td>
</tr>
<tr>
<td><a href="https://github.com/xiaowu0162/LongMemEval">LongMemEval</a></td>
<td>500</td>
<td><a href="benchmarks/configs/longmemeval.toml"><strong>94.00%</strong></a></td>
<td><code>google/gemini-3.6-flash</code></td>
</tr>
<tr>
<td><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></td>
<td>2,400</td>
<td><a href="benchmarks/configs/evermembench.toml"><strong>66.67%</strong></a></td>
<td><code>google/gemini-3-flash-preview</code></td>
</tr>
<tr>
<td><a href="https://huggingface.co/datasets/Yummytanmo/SubtleMemory">SubtleMemory</a></td>
<td>1,522</td>
<td><a href="benchmarks/configs/subtlememory.toml"><strong>71.75%</strong></a></td>
<td><code>openai/gpt-5.4</code></td>
</tr>
</tbody>
</table>

<sub>* Best of three <code>agentic</code> runs on <code>gpt-4.1-mini</code> (up to <strong>95.78%</strong> across configs). Local search latency: <strong>0.27 s</strong> median (<code>hybrid</code>), <strong>6.7 s</strong> (<code>agentic</code>).</sub>

[Reproduce benchmarks →](benchmarks/README.md) · [LoCoMo configs →](benchmarks/locomo.md) · [Throughput →](benchmarks/throughput.md)

## Build With EverOS

Self-host locally with **Python 3.12+** and one LLM API key (defaults to [OpenRouter](https://openrouter.ai/keys); supports any OpenAI-compatible provider or Ollama), or use [`everos-cloud`](https://pypi.org/project/everos-cloud/).

```bash
pip install everos && everos init   # add your api_key under [llm] in ~/.everos/everos.toml
everos server start                 # listens on http://127.0.0.1:8000 (/health)
```

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
              "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
              "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

<details>
<summary>Model configuration, curl example &amp; multimodal setup</summary>

<br>

| Section | Unlocks | Template default |
| --- | --- | --- |
| `[llm]` | Writes, Markdown storage, keyword search | `openai/gpt-4.1-mini` (OpenRouter) |
| `+ [embedding]` | Hybrid/vector search, reflection, skills | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Agentic search, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Images, PDFs, audio, Office docs | `google/gemini-3.8-flash` (OpenRouter) |

```bash
TS=$(($(date +%s)*1000))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default","messages":[{"sender_id":"alice","role":"user","timestamp":'"$TS"',"content":"I prefer a cabin temperature of 22 degrees Celsius."}]}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' -d '{"user_id":"alice","app_id":"default","project_id":"default","query":"cabin temperature","method":"keyword","top_k":5}'
```

Multimodal extras: `pip install 'everos[multimodal]'` (plus LibreOffice for Office files; see [docs/multimodal.md](docs/multimodal.md)).

</details>

[Quickstart →](QUICKSTART.md) · [API v2 reference →](docs/api.md) · [Multimodal docs →](docs/multimodal.md) · [Migration guide →](docs/migration-to-1.0.0.md)

## Use Cases

### Enterprise Scenarios

Persistent memory for edge and shared hardware — voiceprint meeting rooms, smart cockpits, egocentric smart glasses, AI PCs, and embodied robots. Our open-source **EverOS Voiceprint + Memory** reference stack pairs local 3D-Speaker voiceprint identification and an optional [**Voice Isolator** (VoxLock)](https://github.com/cyfyifanchen/EverOS-VoicePrint/blob/main/README.en.md#voice-isolator--overlap--target-speaker-isolation) — splitting 0 dB overlapping speech and locking target speakers on a single CPU thread — with first-person visual capture, cross-session workspace context, and isolated EverOS memory.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v7.webp" alt="EverOS Voiceprint + Memory: local speaker identification paired with per-user EverOS memory" width="100%"></picture></a>

[Voiceprint Code →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Voice Isolator A/B →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#release) · [Live 5-Scene Showcase →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Live 3D Room →](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [Device Assistant API →](docs/device-assistant.md)

<table>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v7.webp" alt="Smart Cockpit" width="100%"></picture></a>

**Smart Cockpit** · Local voiceprint + Voice Isolator locks onto each driver through passenger crosstalk and restores cabin climate and navigation automatically.

[Live Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive) · [Voice Isolator A/B](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#drive)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v7.webp" alt="Wearables &amp; Smart Glasses" width="100%"></picture></a>

**Wearables &amp; Smart Glasses** · First-person egocentric video captures parking signs and visual cues, then recalls a 3D AR route hours later.

[Live Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v7.webp" alt="AI PC &amp; Laptops" width="100%"></picture></a>

**AI PC &amp; Laptops** · Cross-session workspace memory resumes your active slide and open action items the next morning.

[Live Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v7.webp" alt="Embodied AI &amp; Robots" width="100%"></picture></a>

**Embodied AI &amp; Robots** · Voiceprint + Voice Isolator and spatial memory identify each engineer in noisy labs and recall their preferred handoff tray and transfer path.

[Live Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
</tr>
</table>

[Interactive 5-scene showcase →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Voice Isolator benchmark →](https://github.com/cyfyifanchen/EverOS-VoicePrint/blob/main/README.en.md#voice-isolator--overlap--target-speaker-isolation) · [Standalone device view →](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42s video →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### Community Projects

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI Sports Agents" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Smart Glasses</code><br>
Running, cycling, and rowing agents for smart glasses with an EverOS memory backend for post-run summaries. <a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Code →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite - Find With EverOS" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>Public Good</code><br>
Semantic memory matching descriptions from parents and children to surface potential matches. <a href="https://evermind.ai/usecase_reunite">Learn more →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Coding Agents</code><br>
Browser-native hive-mind where Claude Code, Codex, Gemini, and OpenCode collaborate as live PTY processes. <a href="https://github.com/tt-a1i/hive">Code →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online Memory Game" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Memory Game</a></strong> &nbsp;<code>Memory Game</code><br>
A memory-aware productivity game turning everyday planning into a living quest log. <a href="https://github.com/xunyud/Earth-Online">Code →</a>
</td>
</tr>
</table>

[Full use-case gallery →](docs/use-cases.md)

## Open-Source Ecosystem

<table>
<tr><th colspan="2">Runtime, Plugins &amp; SDKs</th></tr>
<tr><td width="26%"><strong>EverOS</strong> <em>(this repo)</em></td><td>Local-first, Markdown-native long-term memory runtime for agents and devices.</td></tr>
<tr><td width="26%"><strong><a href="plugins/README.md">plugins/</a></strong> <em>(in this repo)</em></td><td>Official MCP server (<code>uvx everos-mcp</code>) and 11 host plugins for Claude Code, Codex, OpenClaw, Hermes, DSH, NVIDIA NeMo Relay, Dify, Antigravity, and VS Code / Copilot CLI.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>Unified CLI (<code>evercli</code>) and multi-agent plugin suite covering 31 local hosts.</td></tr>
<tr><td width="26%"><strong>SDKs &amp; Components</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>Open-source agent harness exploring memory-first proactivity and skill evolution.</td></tr>
<tr><th colspan="2">Algorithms, Research &amp; Evaluation</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>Stateless extraction, ranking, parsing, and memory operators powering EverOS.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>Hypergraph-based hierarchical memory for coarse-to-fine long-term retrieval.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>Memory Sparse Attention for scalable latent memory and 100M-token contexts.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>Curated, retrieval-ready agent skill corpora and evaluation tooling.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>Longitudinal benchmarks for factual recall, reasoning, and agent self-evolution.</td></tr>
</table>

### Launch Partners

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · Switch agents, keep your memory. ([X](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody))

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · Day-zero automatic recall and capture. ([X](https://x.com/evermind/status/2094693219695255703) · [Setup](plugins/openclaw/README.md))

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · Long-term memory for Dify workflows. ([X](https://x.com/evermind/status/2092916532045394307) · [Self-Hosted](plugins/dify/README.md) · [Cloud](plugins/dify_cloud/README.md))

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · Shared memory across your coding stack. ([X](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code))

</td>
</tr>
</table>

## Community

- **Discord:** [Join the community](https://discord.gg/QHQ2YYp7cH)
- **WeCom:** [EverMind Community Group](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X:** [@evermind](https://x.com/evermind) · Maintainer [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **Docs &amp; Releases:** [docs.evermind.ai](https://docs.evermind.ai) · [Engineering Guide](docs/engineering.md) · [Changelog](CHANGELOG.md)

### Contributors

Thank you to everyone who has contributed to EverOS! Want to get involved? Check out the [Contributing Guide](CONTRIBUTING.md).

<!-- contributors:start -->
<p>
  <a href="https://github.com/cyfyifanchen" title="cyfyifanchen"><img src="https://github.com/cyfyifanchen.png?size=80" width="44" height="44" alt="cyfyifanchen"></a>
  <a href="https://github.com/gloryfromca" title="gloryfromca"><img src="https://github.com/gloryfromca.png?size=80" width="44" height="44" alt="gloryfromca"></a>
  <a href="https://github.com/chuiwenwei" title="chuiwenwei"><img src="https://github.com/chuiwenwei.png?size=80" width="44" height="44" alt="chuiwenwei"></a>
  <a href="https://github.com/gouyu-hou" title="gouyu-hou"><img src="https://github.com/gouyu-hou.png?size=80" width="44" height="44" alt="gouyu-hou"></a>
  <a href="https://github.com/Kendrick-Song" title="Kendrick-Song"><img src="https://github.com/Kendrick-Song.png?size=80" width="44" height="44" alt="Kendrick-Song"></a>
  <a href="https://github.com/dani1005" title="dani1005"><img src="https://github.com/dani1005.png?size=80" width="44" height="44" alt="dani1005"></a>
  <a href="https://github.com/yaxiaodang" title="yaxiaodang"><img src="https://github.com/yaxiaodang.png?size=80" width="44" height="44" alt="yaxiaodang"></a>
  <a href="https://github.com/Yangtze-Seventh" title="Yangtze-Seventh"><img src="https://github.com/Yangtze-Seventh.png?size=80" width="44" height="44" alt="Yangtze-Seventh"></a>
  <a href="https://github.com/Zeming-Yuan" title="Zeming-Yuan"><img src="https://github.com/Zeming-Yuan.png?size=80" width="44" height="44" alt="Zeming-Yuan"></a>
  <a href="https://github.com/hylarucoder" title="hylarucoder"><img src="https://github.com/hylarucoder.png?size=80" width="44" height="44" alt="hylarucoder"></a>
  <a href="https://github.com/shallyan" title="shallyan"><img src="https://github.com/shallyan.png?size=80" width="44" height="44" alt="shallyan"></a>
  <a href="https://github.com/arturict" title="arturict"><img src="https://github.com/arturict.png?size=80" width="44" height="44" alt="arturict"></a>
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
  <a href="https://github.com/DavidGao520" title="DavidGao520"><img src="https://github.com/DavidGao520.png?size=80" width="44" height="44" alt="DavidGao520"></a>
  <a href="https://github.com/Fearvox" title="Fearvox"><img src="https://github.com/Fearvox.png?size=80" width="44" height="44" alt="Fearvox"></a>
  <a href="https://github.com/Frank-zhu2000" title="Frank-zhu2000"><img src="https://github.com/Frank-zhu2000.png?size=80" width="44" height="44" alt="Frank-zhu2000"></a>
  <a href="https://github.com/gauravch-code" title="gauravch-code"><img src="https://github.com/gauravch-code.png?size=80" width="44" height="44" alt="gauravch-code"></a>
  <a href="https://github.com/gdshjzm" title="gdshjzm"><img src="https://github.com/gdshjzm.png?size=80" width="44" height="44" alt="gdshjzm"></a>
  <a href="https://github.com/huarunkai" title="huarunkai"><img src="https://github.com/huarunkai.png?size=80" width="44" height="44" alt="huarunkai"></a>
  <a href="https://github.com/jasperfishy" title="jasperfishy"><img src="https://github.com/jasperfishy.png?size=80" width="44" height="44" alt="jasperfishy"></a>
  <a href="https://github.com/kiqicc" title="kiqicc"><img src="https://github.com/kiqicc.png?size=80" width="44" height="44" alt="kiqicc"></a>
  <a href="https://github.com/Lumea-art" title="Lumea-art"><img src="https://github.com/Lumea-art.png?size=80" width="44" height="44" alt="Lumea-art"></a>
  <a href="https://github.com/lurmou" title="lurmou"><img src="https://github.com/lurmou.png?size=80" width="44" height="44" alt="lurmou"></a>
  <a href="https://github.com/nurlanmnn" title="nurlanmnn"><img src="https://github.com/nurlanmnn.png?size=80" width="44" height="44" alt="nurlanmnn"></a>
  <a href="https://github.com/nxcjs" title="nxcjs"><img src="https://github.com/nxcjs.png?size=80" width="44" height="44" alt="nxcjs"></a>
  <a href="https://github.com/O1sumitkumar" title="O1sumitkumar"><img src="https://github.com/O1sumitkumar.png?size=80" width="44" height="44" alt="O1sumitkumar"></a>
  <a href="https://github.com/richa-nvidia" title="richa-nvidia"><img src="https://github.com/richa-nvidia.png?size=80" width="44" height="44" alt="richa-nvidia"></a>
  <a href="https://github.com/samuelrojas-dev" title="samuelrojas-dev"><img src="https://github.com/samuelrojas-dev.png?size=80" width="44" height="44" alt="samuelrojas-dev"></a>
  <a href="https://github.com/shadansari" title="shadansari"><img src="https://github.com/shadansari.png?size=80" width="44" height="44" alt="shadansari"></a>
  <a href="https://github.com/simplast" title="simplast"><img src="https://github.com/simplast.png?size=80" width="44" height="44" alt="simplast"></a>
  <a href="https://github.com/whoashish115" title="whoashish115"><img src="https://github.com/whoashish115.png?size=80" width="44" height="44" alt="whoashish115"></a>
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

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### License

Apache 2.0 — see [LICENSE](LICENSE).

<details>
<summary>Citation (BibTeX)</summary>

```bibtex
@misc{everos2026,
  title={EverOS: The Self-Evolving Memory OS for AI Agents},
  author={EverMind AI},
  year={2026},
  url={https://github.com/EverMind-AI/EverOS}
}
```

</details>
