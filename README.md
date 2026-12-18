<div align="center">

![EverOS brings persistent memory to AI agents](https://github.com/user-attachments/assets/cd7583ae-af6a-4347-b6c4-47848e136a9b)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
</p>

[Website](https://evermind.ai) · [Documentation](https://docs.evermind.ai) · [Blog](https://evermind.ai/blogs) · [中文](README.zh-CN.md) <!-- cjk-allow: language switcher -->

</div>

**EverOS is an open-source, local-first memory runtime for AI agents and devices.**

Store and retrieve conversations, files, and agent trajectories across sessions through one HTTP API. Everything stays readable, editable, and versionable on disk as plain Markdown.

[Quick Start](#quick-start) · [Benchmarks (94.61% LoCoMo)](#benchmarks) · [Ecosystem](#ecosystem) · [Use Cases](#use-cases)

<br>

<details>
  <summary><kbd>Table of Contents</kbd></summary>

<br>

- [Why EverOS](#why-everos)
- [Quick Start](#quick-start)
- [Benchmarks](#benchmarks)
- [Ecosystem](#ecosystem)
  - [Works With Your Agents](#works-with-your-agents)
  - [Launch Partners](#launch-partners)
- [Use Cases](#use-cases)
  - [Multi-user Device Scenarios](#multi-user-device-scenarios)
- [Documentation](#documentation)
- [More from EverMind](#more-from-evermind)
- [Contributing](#contributing)

<br>

</details>

## Why EverOS

- **Markdown as the source of truth.** EverOS turns conversations, files, and agent traces into plain `.md` files. Review diffs, track history in Git, or edit a stale preference directly in your editor.
- **Local-first retrieval.** A lightweight stack (Markdown + SQLite + LanceDB) keeps local indexes in sync as files change. Keyword search works out of the box with no embedding model or external database.
- **User preferences and agent experience, separated.** Retrieve what a user prefers or how an agent solved a similar task, cleanly scoped by `app_id` and `project_id`.
- **Background consolidation with provenance.** Reflection merges related episodes and refines profiles and skills between sessions, while knowledge pages link back to their sources.

Memory files and indexes stay on your machine. When you configure hosted models, only content sent for model processing reaches your configured provider.

## Quick Start

Want a guided preview with no API key? Install `everos` and run `everos demo --plain`. To store and search your own memories locally, you need Python 3.12+ and one [OpenRouter API key](https://openrouter.ai/keys).

### 1. Install and configure

```bash
pip install everos        # or: uv pip install everos
everos init               # creates ~/.everos/everos.toml and ome.toml
# Optional: run `everos demo --plain` to try the scripted preview without a key
```

Open `~/.everos/everos.toml` and set `api_key` under `[llm]`. That single key is enough for the keyword search below; the remaining sections are optional.

| Section | Unlocks | Template default (provider) |
| --- | --- | --- |
| `[llm]` | Add, flush, Markdown storage, keyword search | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(optional)* | Decider for `llm_multiround` search | Inherits `[llm]` unless overridden |
| `+ [embedding]` | Vector/user hybrid search, reflection, skill extraction | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Agentic search, agent hybrid search, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Images, PDFs, audio, and Office documents | `google/gemini-3.8-flash` (OpenRouter) |

Note that `[embedding]` and `[rerank]` default to DeepInfra in the template, so enabling them requires a DeepInfra key (or pointing `base_url` to another compatible provider). Benchmark runs use [dataset-specific model settings](benchmarks/README.md#results); see the [LoCoMo comparison table](benchmarks/locomo.md#results-by-model-and-retrieval-method) for alternatives. Use `everos init --root <path>` for a custom memory root, and pass the same `--root` to later commands.

### 2. Start the server

```bash
everos server start
curl http://127.0.0.1:8000/health   # second terminal: look for "status":"ok"
```

`/health` reports which capabilities are active. With only `[llm]` configured, `embed` and `rerank` remain `false`, and endpoints that require them return HTTP 422.

### 3. Add and search your first memory

All active endpoints live under `/api/v2` (`/api/v1` is a legacy alias that may be removed).

```bash
TS=$(($(date +%s)*1000))

# 1. Add a short conversation
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d "{
  \"session_id\": \"demo-001\", \"app_id\": \"default\", \"project_id\": \"default\",
  \"messages\": [
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $TS, \"content\": \"I prefer a cabin temperature of 22 degrees Celsius.\"},
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+10000)), \"content\": \"Please remember that temperature for my next drive.\"}
  ]}"

# 2. Flush at the end of the session to process pending messages
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'

# 3. Search it back (use keyword here; the default hybrid method requires [embedding])
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' \
  -d '{"user_id":"alice","app_id":"default","project_id":"default",
       "query":"cabin temperature","method":"keyword","top_k":5}'
```

Look for Alice's 22°C cabin preference in the results (if the index is still updating, wait a few seconds and retry). Open `~/.everos` to inspect the generated Markdown files, or see [QUICKSTART.md](QUICKSTART.md) for full responses.

<details>
<summary>Optional: Multimodal files (images, PDFs, audio, and Office documents)</summary>

```bash
pip install 'everos[multimodal]'             # adds SVG support via cairosvg
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

Then configure `[multimodal]` in `~/.everos/everos.toml`. LibreOffice is only required for Office documents (`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`), which `soffice` converts to PDF first; without it, Office uploads return HTTP 415 while PDF, image, audio, HTML, and email uploads remain unaffected. See [docs/multimodal.md](docs/multimodal.md) for details.

</details>

## Benchmarks

| Benchmark | Questions | Accuracy | Answer model |
| --- | --- | --- | --- |
| [LoCoMo](benchmarks/locomo.md) | 1,540 | **94.61%**\* | `openai/gpt-4.1-mini` |
| LongMemEval | 500 | **94.00%** | `google/gemini-3.6-flash` |
| EverMemBench | 2,400 | **66.67%** | `google/gemini-3-flash-preview` |
| SubtleMemory | 1,522 | **71.75%** | `openai/gpt-5.4` |

\* **LoCoMo accuracy** is the best of three `agentic` runs with the published `gpt-4.1-mini` configuration, with 99 disputed questions re-judged against audited reference answers ([compare model configurations](benchmarks/locomo.md)). Extraction and decider models for LongMemEval, EverMemBench, and SubtleMemory are documented in [benchmarks/README.md](benchmarks/README.md#results).

**Search latency** (measured separately, excluding final answer generation): median **0.27 s** with `hybrid` and **6.7 s** with the `agentic` setup that scored 94.61%.

[Reproduce the benchmarks](benchmarks/README.md) · [Throughput tests](benchmarks/throughput.md)

## Ecosystem

### Works With Your Agents

<img src="https://github.com/user-attachments/assets/b8ce998a-b3ef-4fc9-a788-b69f956f212e" alt="One memory for every agent: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, Raven, WorkBuddy, Lody, and MiniMax Code share one EverOS memory layer" width="100%">

EverOS connects to coding agents, MCP hosts, and workflow platforms—and ships built into [Raven](https://github.com/EverMind-AI/Raven). Pick an integration below or browse [EverMind-AI/plugins](https://github.com/EverMind-AI/plugins).

<table>
<tr>
<td><strong>MCP Clients</strong><br><sub>Claude Code, Codex, Claude Desktop, Cursor</sub></td>
<td>Official <a href="https://github.com/EverMind-AI/EverOS-MCP"><code>everos-mcp</code></a> server over stdio (<code>uvx everos-mcp</code>). See the <a href="docs/mcp.md">MCP setup guide</a>.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/deepseek-ai/DeepSeek-Harness">DeepSeek Harness</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/dsh">DSH plugin</a> for memory-aware DeepSeek Harness agents.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/NousResearch/hermes-agent">Hermes Agent</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/hermes">Hermes plugin</a> for persistent memory across Hermes sessions.</td>
</tr>
<tr>
<td><strong><a href="https://docs.openclaw.ai">OpenClaw</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/openclaw">OpenClaw plugin</a> for automatic recall, capture, and session-memory lifecycle management.</td>
</tr>
<tr>
<td><strong><a href="https://dify.ai">Dify</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/dify">Self-hosted</a> and <a href="https://github.com/EverMind-AI/plugins/tree/main/dify_cloud">cloud</a> tools for explicit memory search and storage in workflows and agents.</td>
</tr>
</table>

### Launch Partners

Co-launches across EverOS and [Raven](https://github.com/EverMind-AI/Raven) (our memory-first agent harness powered by EverOS). Click any poster to view the announcement on X.

<table>
<tr>
<td width="33%" valign="top">

[![EverMind × Lody: Switch agents. Keep your memory.](https://github.com/user-attachments/assets/c63caf2b-128b-4025-9f8a-2977e0bb1d47)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody**

Carry context seamlessly across coding agents in Lody.

[Post](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="33%" valign="top">

[![EverOS memory, ready for OpenClaw 2.0](https://github.com/user-attachments/assets/a0a654c9-8cdd-46a7-80a5-6eaf3fd580b6)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0**

Day-zero recall before every reply and capture after every turn.

[Post](https://x.com/evermind/status/2094693219695255703) · [Setup](https://github.com/EverMind-AI/plugins/tree/main/openclaw)

</td>
<td width="33%" valign="top">

[![EverMind × Dify: Long-term memory for every Dify workflow](https://github.com/user-attachments/assets/df85be9a-bdc5-4a0c-9c05-a1c39a9f0c72)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify**

Long-term memory for self-hosted and cloud Dify workflows.

[Post](https://x.com/evermind/status/2092916532045394307) · [Self-hosted](https://github.com/EverMind-AI/plugins/tree/main/dify) · [Cloud](https://github.com/EverMind-AI/plugins/tree/main/dify_cloud)

</td>
</tr>
<tr>
<td width="33%" valign="top">

[![EverMind × Kimi Code: Kimi Code now has shared memory](https://github.com/user-attachments/assets/fbb6dc12-8010-48d6-afc6-fae778b0b06c)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code**

One-prompt setup so Kimi Code reuses context from your other agents.

[Post](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
<td width="33%" valign="top">

[![Raven × MiroMind: What it learns, it keeps. What it doesn't know, it pursues.](https://github.com/user-attachments/assets/7f07c24b-c506-4683-bb05-3803b816d576)](https://x.com/evermind/status/2079915753260888445)

**Raven × MiroMind**

Pairs EverOS memory inside Raven with MiroThinker deep research.

[Post](https://x.com/evermind/status/2079915753260888445) · [Raven](https://github.com/EverMind-AI/Raven)

</td>
<td width="33%" valign="top">

[![Raven × MiniMax: MiniMax powers the model, Raven remembers and improves](https://github.com/user-attachments/assets/8628cccf-ff9e-4978-9822-d2ee1893708d)](https://x.com/evermind/status/2078090621123002384)

**Raven × MiniMax**

MiniMax M3 running in Raven for long-horizon agent workflows.

[Post](https://x.com/evermind/status/2078090621123002384) · [Raven](https://github.com/EverMind-AI/Raven)

</td>
</tr>
</table>

## Use Cases

Explore what developers and community builders are shipping with EverOS. For the full gallery—including examples packaged in this repository—see [docs/use-cases.md](docs/use-cases.md).

<table>
<tr>
<td width="50%" valign="top">

[![AIUI Sports Agents for Smart Glasses](https://github.com/user-attachments/assets/7a8e6bca-6a12-4284-aa57-2f59fed7a6a2)](https://github.com/EasonZhu1997/AIUI-Sports-Agents)

#### AIUI Sports Agents

Sports agents for smart glasses covering running, cycling, and indoor rowing, with an optional memory-backend contract for post-run summaries.

[Code](https://github.com/EasonZhu1997/AIUI-Sports-Agents)

</td>
<td width="50%" valign="top">

[![Reunite - Find With EverOS](https://github.com/user-attachments/assets/840470d7-a838-4c05-8685-dd797d4e9cdf)](https://evermind.ai/usecase_reunite)

#### Reunite - Find With EverOS

Parents describe what they remember and children describe what they recall; Reunite uses semantic memory to surface potential matches.

[Learn more](https://evermind.ai/usecase_reunite)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![Hive Orchestrator](https://github.com/user-attachments/assets/7282b38b-56bf-4356-aa7b-06a845e7683d)](https://github.com/tt-a1i/hive)

#### Hive Orchestrator

Browser-native hive-mind for CLI coding agents where Claude Code, Codex, Gemini, and OpenCode collaborate as real PTY processes.

[Code](https://github.com/tt-a1i/hive)

</td>
<td width="50%" valign="top">

[![Earth Online Memory Game](https://github.com/user-attachments/assets/f30617a1-adc0-4271-bc0e-c3a0b28cb903)](https://github.com/xunyud/Earth-Online)

#### Earth Online Memory Game

A memory-aware productivity game that turns everyday planning into a living quest log.

[Code](https://github.com/xunyud/Earth-Online)

</td>
</tr>
</table>

### Multi-user Device Scenarios

**One device, multiple users.** When a shared device matches a speaker via voiceprint and provides local context, EverOS stores and recalls memories per person (see [docs/device-assistant.md](docs/device-assistant.md) for the device write contract).

<table>
<tr>
<td width="28%"><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-cockpit.png" alt="Shared vehicles" width="100%"></a></td>
<td valign="middle"><p><strong>Shared vehicles</strong> · "That feels right."</p>
Save the driver's 22°C cabin setting; ask whether to apply it again on their next trip.</td>
</tr>
<tr>
<td width="28%"><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-glasses.png" alt="Smart glasses" width="100%"></a></td>
<td valign="middle"><p><strong>Smart glasses</strong> · "Remember where I parked."</p>
Save the parking bay and photo, then surface both when the wearer returns.</td>
</tr>
<tr>
<td width="28%"><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-pc.png" alt="Laptops" width="100%"></a></td>
<td valign="middle"><p><strong>Laptops</strong> · "Let's pick up here tomorrow."</p>
Save the active deck and slide number so the presenter can resume the next morning.</td>
</tr>
<tr>
<td width="28%"><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-robot.png" alt="Desktop robots" width="100%"></a></td>
<td valign="middle"><p><strong>Desktop robots</strong> · "Put my cup here."</p>
Save the spot the user points to and preview it before setting down the cup.</td>
</tr>
</table>

[Interactive browser preview](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42-second demo video](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [Device assistant API](docs/device-assistant.md)

*Note: the browser simulations reset on refresh and do not write to EverOS or control hardware.*

<details>
<summary>Test persistent voice memory locally with a microphone</summary>

Run the [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) reference app locally against EverOS. It matches speakers on-device and skips reads and writes on uncertain matches; production deployments must authenticate users and enforce permissions separately.

</details>

## Documentation

- [QUICKSTART.md](QUICKSTART.md) — End-to-end walkthrough and sample API responses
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

## More from EverMind

EverMind connects memory research, benchmarks, and production-ready runtimes into one open-source stack.

<table>
<tr>
<th colspan="2">Products</th>
</tr>
<tr>
<td><strong>EverOS</strong> <em>(this repo)</em></td>
<td>A local-first, Markdown-native long-term memory runtime for agents and devices.</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>A memory-first, self-improving agent harness with proactivity, context control, and skill evolution.</td>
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
</table>

## Contributing

Contributions are welcome across memory methods, benchmarks, integrations, documentation, and bug fixes. Browse [Issues](https://github.com/EverMind-AI/EverOS/issues) to find a good entry point and check [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.

### Development setup

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # creates ./.venv and installs deps
uv run everos init        # add an OpenRouter key to ~/.everos/everos.toml
uv run everos --help
make test
```

For discussions, collaboration, or sharing what you built with EverOS, connect with maintainer [@ElliotChen](https://x.com/ElliotChen) on X or [@cyfyifanchen](https://github.com/cyfyifanchen) on GitHub.

### Code Contributors

[![EverOS Contributors](https://contrib.rocks/image?repo=EverMind-AI/EverOS)](https://github.com/EverMind-AI/EverOS/graphs/contributors)

### License

[Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for third-party attributions.

### Citation

If you use EverOS in research, see [CITATION.md](CITATION.md).
