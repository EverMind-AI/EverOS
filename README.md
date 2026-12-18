<div align="center" id="readme-top">

![EverOS brings persistent memory to AI agents](https://github.com/user-attachments/assets/cd7583ae-af6a-4347-b6c4-47848e136a9b)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
</p>

[Website](https://evermind.ai) · [Documentation](https://docs.evermind.ai) · [Blog](https://evermind.ai/blogs) · [中文](README.zh-CN.md) <!-- cjk-allow: language switcher -->

<br>

<a href="#launch-partners"><img src="https://github.com/user-attachments/assets/ff0f2591-0e65-4244-b7b2-a65843ecf346" alt="Launch partners: Lody, OpenClaw, Dify, MiroMind, MiniMax, and Kimi Code" width="100%"></a>

</div>

**EverOS is open-source memory for AI agents and devices.**

A driver sets the cabin to 22°C and says, “That feels right.” Next time, the assistant can ask, “Would you like 22°C again?” When someone else takes the wheel, it can look up their preferences instead.

Use one API to store and retrieve memories across sessions. Inspect, edit, and move them as local Markdown files.

[Quick Start](#quick-start) · [Enterprise scenarios](#enterprise-scenarios) · [94.61% on LoCoMo · re-judged](#benchmarks)

<br>

<details>
  <summary><kbd>Table of Contents</kbd></summary>

<br>

- [Enterprise scenarios](#enterprise-scenarios)
- [Developer experience](#developer-experience)
- [Quick Start](#quick-start)
- [Benchmarks](#benchmarks)
- [Ecosystem](#ecosystem)
  - [Works With Your Agents](#works-with-your-agents)
  - [Launch Partners](#launch-partners)
- [Use Cases](#use-cases)
- [Documentation](#documentation)
- [More from EverMind](#more-from-evermind)
- [Contributing](#contributing)

<br>

</details>


## Enterprise scenarios

### Voice, voiceprints, and EverOS

“Here” might mean a spot on a desk or a slide in a deck. **Voice** conveys intent, a **voiceprint** helps identify the speaker, and the **device** supplies the context. Your application combines them into a memory that **EverOS** can store and retrieve by user ID.

[Try all four devices](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Watch the 42-second demo](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

<table>
<tr>
<td width="50%" valign="top">
<strong>Robotics · desktop arm</strong><br>
<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-robot.png" alt="Robotics · desktop arm" width="100%"></a><br>
<em>“Put my cup here.”</em> Pair the gesture with a desk zone. Preview the preferred spot before the next placement.
</td>
<td width="50%" valign="top">
<strong>Wearables · smart glasses</strong><br>
<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-glasses.png" alt="Wearables · smart glasses" width="100%"></a><br>
<em>“Remember where I parked.”</em> Save the level, bay number, and an optional photo. Retrieve them together on the way back.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<strong>Automotive · shared cockpit</strong><br>
<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-cockpit.png" alt="Automotive · shared cockpit" width="100%"></a><br>
<em>“That feels right.”</em> Capture the temperature at that moment. On the next trip, look up the driver’s preference and ask before applying it.
</td>
<td width="50%" valign="top">
<strong>Laptops · work assistants</strong><br>
<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-pc.png" alt="Laptops · work assistants" width="100%"></a><br>
<em>“Let’s pick up here tomorrow.”</em> Save the presentation name and slide number. The next morning, tell the user which deck and slide to reopen.
</td>
</tr>
</table>

The four simulations keep state in the browser tab until refresh. They do not write to EverOS or control hardware. To test persistent storage, run [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) locally against EverOS. This reference app matches speakers locally and skips reads and writes on uncertain matches. Production applications must authenticate users and enforce access permissions separately.

## Developer experience

Start with a known user ID. Test storage and recall before adding speech recognition or hardware. The example below starts after the cabin app has associated Alice with a 22°C setting.

1. **Write** the conversation to `/api/v2/memory/add` with the speaker’s `sender_id` and the temperature.
2. **End the session** with `/api/v2/memory/flush` to process pending messages.
3. **Recall** the preference with `/api/v2/memory/search`. Pass the same ID as `user_id` and keep the app and project scope consistent.

### Local development and debugging

- **Inspect and edit memories.** EverOS turns conversations, files, and agent traces into Markdown. Review diffs, track changes in Git, or correct a stale preference in your editor.
- **Search locally.** A file watcher keeps SQLite and LanceDB indexes in sync with edits. Keyword search works without an embedding model.
- **Separate user preferences from agent experience.** Retrieve what a user prefers or how an agent solved a similar task, scoped to the project.
- **Consolidate between sessions.** Background reflection can merge related episodes and refine profiles and skills. Knowledge pages link back to their sources.

Memory files and indexes stay on your machine. The quick start uses hosted models, so content sent for model processing goes to the configured provider.

## Quick Start

After installing EverOS, run `everos demo --plain` for a guided example without an API key. To store and retrieve your own messages, follow the steps below.

You need Python 3.12+ and one [OpenRouter API key](https://openrouter.ai/keys).

### 1. Install and configure

```bash
pip install everos        # or: uv pip install everos
everos init               # creates ~/.everos/everos.toml and ome.toml
```

Open `~/.everos/everos.toml` and set `api_key` under `[llm]`. That is all you need for the keyword search below. The other sections are optional for this example.

| Section | Unlocks | Template default |
| --- | --- | --- |
| `[llm]` | Add, flush, Markdown storage, keyword search | `openai/gpt-4.1-mini` |
| `[llm.decider]` *(optional)* | Decider for `llm_multiround` search | Inherits `[llm]` unless overridden |
| `+ [embedding]` | Vector/user hybrid search, reflection, skill extraction | `Qwen/Qwen3-Embedding-4B` |
| `+ [rerank]` | Agentic search, agent hybrid search, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` |
| `+ [multimodal]` | Image, PDF, audio, and office files ([below](#multimodal-files)) | `google/gemini-3.8-flash` |

Benchmark runs use [dataset-specific model settings](benchmarks/README.md#results). The [LoCoMo table](benchmarks/locomo.md#results-by-model-and-retrieval-method) compares
others. Use `everos init --root <path>` for a different memory root, and pass the
same `--root` to later commands.

### 2. Start the server

```bash
everos server start
curl http://127.0.0.1:8000/health   # second terminal: look for "status":"ok"
```

`/health` lists what is configured; with one key, `embed` and `rerank` stay
`false`, and a request that needs them returns HTTP 422.

### 3. Add and search your first memory

Endpoints live under `/api/v2`; `/api/v1` is a legacy alias that may be removed.

```bash
TS=$(($(date +%s)*1000))

# add a tiny conversation
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d "{
  \"session_id\": \"demo-001\", \"app_id\": \"default\", \"project_id\": \"default\",
  \"messages\": [
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $TS, \"content\": \"I prefer a cabin temperature of 22 degrees Celsius.\"},
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+10000)), \"content\": \"Please remember that temperature for my next drive.\"}
  ]}"

# flush at the end of the session
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'

# search it back; keyword, because the default hybrid search needs [embedding]
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' \
  -d '{"user_id":"alice","app_id":"default","project_id":"default",
       "query":"cabin temperature","method":"keyword","top_k":5}'
```

Look for Alice’s 22-degree cabin preference in the results. If the index is still updating, wait a few seconds and repeat the search. Open `~/.everos` to inspect the Markdown files. See the [full walkthrough](QUICKSTART.md) for example responses.

### Multimodal files

```bash
pip install 'everos[multimodal]'             # adds SVG support via cairosvg
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

Then configure `[multimodal]`. LibreOffice is only for office files: `soffice`
converts `.doc` / `.docx` / `.ppt` / `.pptx` / `.xls` / `.xlsx` to PDF first.
Without it, office uploads return HTTP 415; PDF, image, audio, HTML, and email are
unaffected.

### For Contributors

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # creates ./.venv and installs deps
uv run everos init        # add one OpenRouter key to ~/.everos/everos.toml
uv run everos --help
make test
```

<br>
<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>

## Benchmarks

| Benchmark | Questions | Accuracy | Answer model |
|---|---|---|---|
| [LoCoMo](benchmarks/locomo.md) | 1,540 | **94.61%**\* | `openai/gpt-4.1-mini` |
| LongMemEval | 500 | **94.00%** | `google/gemini-3.6-flash` |
| EverMemBench | 2,400 | **66.67%** | `google/gemini-3-flash-preview` |
| SubtleMemory | 1,522 | **71.75%** | `openai/gpt-5.4` |

\* **LoCoMo accuracy** is the best of three `agentic` runs with the published `gpt-4.1-mini` configuration. The 99 disputed questions were re-judged against corrected reference answers. [Compare model configurations](benchmarks/locomo.md).

**Search latency** was measured separately. Median retrieval took **0.27 s** with `hybrid` and **6.7 s** with the `agentic` configuration that scored 94.61%. Both timings exclude final answer generation.

[Reproduce the benchmarks](benchmarks/README.md) · [Throughput tests](benchmarks/throughput.md)

## Ecosystem

### Works With Your Agents

<img src="https://github.com/user-attachments/assets/b8ce998a-b3ef-4fc9-a788-b69f956f212e" alt="One memory for every agent: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Raven, WorkBuddy, Lody, and MiniMax Code share one EverOS memory layer" width="100%">

EverOS adds durable memory to the agent and workflow platforms below—and comes
built into [Raven](https://github.com/EverMind-AI/Raven). Choose an integration to open its
setup guide.

<table>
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

EverOS and Raven have launched with these partners on X. Click a poster to
open the announcement.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody: Switch agents. Keep your memory.](https://github.com/user-attachments/assets/c63caf2b-128b-4025-9f8a-2977e0bb1d47)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

Switch agents, keep your memory: context now follows you across the coding agents in Lody.

[Announcement](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![EverOS memory, ready for OpenClaw 2.0](https://github.com/user-attachments/assets/a0a654c9-8cdd-46a7-80a5-6eaf3fd580b6)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

Day-zero EverOS memory for OpenClaw 2.0: recall before every reply, capture after every turn.

[Announcement](https://x.com/evermind/status/2094693219695255703) · [Setup guide](https://github.com/EverMind-AI/plugins/tree/main/openclaw)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify: Long-term memory for every Dify workflow](https://github.com/user-attachments/assets/df85be9a-bdc5-4a0c-9c05-a1c39a9f0c72)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

Long-term memory for every Dify workflow, self-hosted or in the cloud.

[Announcement](https://x.com/evermind/status/2092916532045394307) · [Self-hosted plugin](https://github.com/EverMind-AI/plugins/tree/main/dify) · [Cloud plugin](https://github.com/EverMind-AI/plugins/tree/main/dify_cloud)

</td>
<td width="50%" valign="top">

[![Raven × MiroMind: What it learns, it keeps. What it doesn't know, it pursues.](https://github.com/user-attachments/assets/7f07c24b-c506-4683-bb05-3803b816d576)](https://x.com/evermind/status/2079915753260888445)

#### Raven × MiroMind

Raven pairs EverOS persistent memory with MiroThinker deep research.

[Announcement](https://x.com/evermind/status/2079915753260888445) · [Raven](https://github.com/EverMind-AI/Raven)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![Raven × MiniMax: MiniMax powers the model, Raven remembers and improves](https://github.com/user-attachments/assets/8628cccf-ff9e-4978-9822-d2ee1893708d)](https://x.com/evermind/status/2078090621123002384)

#### Raven × MiniMax

MiniMax M3 now runs in Raven for long-horizon agent work.

[Announcement](https://x.com/evermind/status/2078090621123002384) · [Raven](https://github.com/EverMind-AI/Raven)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code: Kimi Code now has shared memory](https://github.com/user-attachments/assets/fbb6dc12-8010-48d6-afc6-fae778b0b06c)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Kimi Code now has shared memory: one prompt sets it up, then it reuses the context your other agents already know.

[Announcement](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## Use Cases

Now that you have had your first successful EverOS moment, explore what people
are building with persistent memory across agents, apps, and community
integrations.

<table>
<tr>
<td width="50%" valign="top">

[![AIUI Sports Agents for Smart Glasses](https://github.com/user-attachments/assets/7a8e6bca-6a12-4284-aa57-2f59fed7a6a2)](https://github.com/EasonZhu1997/AIUI-Sports-Agents)

#### AIUI Sports Agents

Sports agents for smart glasses, covering running, cycling, and indoor rowing. AISmartRun includes an optional memory-backend contract for post-run summaries; connecting it to EverOS requires a separately configured backend.

[Code](https://github.com/EasonZhu1997/AIUI-Sports-Agents)

</td>
<td width="50%" valign="top">

[![banner-gif](https://github.com/user-attachments/assets/840470d7-a838-4c05-8685-dd797d4e9cdf)](https://evermind.ai/usecase_reunite)

#### Reunite - Find With EverOS

Parents describe what they remember. Children describe what they recall. Reunite uses semantic memory to surface the connections.

[Learn more](https://evermind.ai/usecase_reunite)

</td>
</tr>

<tr>
<td width="50%" valign="top">

![banner-gif](https://github.com/user-attachments/assets/650b901b-c9ba-4001-bac7-626b009df830)

#### Rokid AI Assistant With EverOS

Connect to EverOS within Rokid Glasses enabling long-term memory for all of your smart activities.

Coming soon

</td>
<td width="50%" valign="top">

[![banner-gif](https://github.com/user-attachments/assets/f30617a1-adc0-4271-bc0e-c3a0b28cb903)](https://github.com/xunyud/Earth-Online)

#### Earth Online Memory Game

Earth Online is a memory-aware productivity game that turns everyday planning into a living quest log.

[Code](https://github.com/xunyud/Earth-Online)

</td>
</tr>
</table>

More use cases, including the examples packaged in this repository, are in
[docs/use-cases.md](docs/use-cases.md).

<br>
<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>

## Documentation

- [docs/how-memory-works.md](docs/how-memory-works.md) — Markdown, SQLite, LanceDB, and recall flow
- [docs/use-cases.md](docs/use-cases.md) — Full use-case gallery and integration examples
- [benchmarks/README.md](benchmarks/README.md) — Run LoCoMo, LongMemEval, EverMemBench and SubtleMemory: data, keys, smoke test, published results
- [docs/engineering.md](docs/engineering.md) — Contributor engineering reference: build, test, CI, conventions
- [docs/migration-to-1.0.0.md](docs/migration-to-1.0.0.md) — Legacy API migration notes
- [CHANGELOG.md](CHANGELOG.md) — Release notes
- [CONTRIBUTING.md](CONTRIBUTING.md) — How to contribute

<br>
<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>

## More from EverMind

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

Together, these projects form EverMind's research-to-runtime stack: methods
and benchmarks become reusable memory infrastructure, products, and agent
integrations.

<br>
<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>

<br>

## Contributing

Contributions are welcome across the whole repository: memory methods, benchmark coverage, use-case examples, documentation, and bug fixes. Browse [Issues](https://github.com/EverMind-AI/EverOS/issues) to find a good entry point, then open a PR when you are ready.

<br>

> [!TIP]
>
> **Welcome all kinds of contributions** 🎉
>
> Help make EverOS better. Code, documentation, benchmark reports, use-case write-ups, and integration examples are all valuable. Share your projects on social media to inspire others.
>
> Connect with one of the EverOS maintainers [@ElliotChen](https://x.com/ElliotChen) on 𝕏 or [@cyfyifanchen](https://github.com/cyfyifanchen) on GitHub for project updates, discussions, and collaboration opportunities.

![divider](https://github.com/user-attachments/assets/2e2bbcc6-e6d8-4227-83c6-0620fc96f761#gh-light-mode-only)
![divider](https://github.com/user-attachments/assets/d57fad08-4f49-4a1c-bdfc-f659a5d86150#gh-dark-mode-only)

### Code Contributors

[![EverOS Contributors](https://contrib.rocks/image?repo=EverMind-AI/EverOS)](https://github.com/EverMind-AI/EverOS/graphs/contributors)

![divider](https://github.com/user-attachments/assets/2e2bbcc6-e6d8-4227-83c6-0620fc96f761#gh-light-mode-only)
![divider](https://github.com/user-attachments/assets/d57fad08-4f49-4a1c-bdfc-f659a5d86150#gh-dark-mode-only)

### License

[Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for third-party attributions.

### Citation

If you use EverOS in research, see [CITATION.md](CITATION.md).

<br>

<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>
