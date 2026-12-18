<div align="center" id="readme-top">

![EverOS](docs/everos-banner.svg)

**Give your agent a memory you can edit.**

[Quick Start](#quick-start) &nbsp; · &nbsp; [Enterprise scenarios](#enterprise-scenarios) &nbsp; · &nbsp; [Benchmarks](#benchmarks) &nbsp; · &nbsp; [Integrations](#integrations) &nbsp; · &nbsp; [中文](README.zh-CN.md) <!-- cjk-allow: language switcher -->

</div>

EverOS stores conversations and agent experience as local Markdown. Search across sessions with a single API, or open the files directly in your editor.

**[94.61% on LoCoMo](#benchmarks)** · 1,540 questions · Best of three runs with corrected references

## Quick Start

Try the local demo with Python 3.12+. No API key is required.

```bash
pip install everos
everos demo --plain
```

Ready to save a real preference? Follow the [setup guide](QUICKSTART.md) or try the cabin example below.

<details>
<summary>Run the API example · remember a driver’s preferred temperature</summary>

You need Python 3.12+ and one [OpenRouter API key](https://openrouter.ai/keys).

#### 1. Configure your model

```bash
everos init               # creates ~/.everos/everos.toml and ome.toml
```

Open `~/.everos/everos.toml` and set `api_key` under `[llm]`. That is all you need for the keyword search below. The other sections are optional for this example.

#### 2. Start the server

```bash
everos server start
curl http://127.0.0.1:8000/health   # second terminal: look for "status":"ok"
```

`/health` lists what is configured; with one key, `embed` and `rerank` stay
`false`, and a request that needs them returns HTTP 422.

#### 3. Add and search your first memory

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

</details>

## Enterprise scenarios

A driver sets the cabin to **22°C** and says, “That feels right.” The device supplies the temperature, a voiceprint helps match the speaker, and EverOS stores the preference under that user’s ID. Next time the assistant can ask, “Would you like 22°C again?”

<table>
<tr>
<td width="50%" valign="top" align="center">
<p><strong>Robotics</strong></p>
<p><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-robot.png" alt="Robotics · desktop arm" width="100%"></a></p>
Teach a robot arm where to place your cup.
</td>
<td width="50%" valign="top" align="center">
<p><strong>Wearables</strong></p>
<p><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-glasses.png" alt="Wearables · smart glasses" width="100%"></a></p>
Recall a parking spot through smart glasses.
</td>
</tr>
<tr>
<td width="50%" valign="top" align="center">
<p><strong>Automotive</strong></p>
<p><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-cockpit.png" alt="Automotive · shared cockpit" width="100%"></a></p>
Recall each driver’s temperature.
</td>
<td width="50%" valign="top" align="center">
<p><strong>Laptops</strong></p>
<p><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-pc.png" alt="Laptops · work assistants" width="100%"></a></p>
Resume at the right slide.
</td>
</tr>
</table>

[Try all four devices](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Watch the 42-second demo](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

These browser simulations reset on refresh. They do not control hardware or write to EverOS.

## Developer experience

**Write → Flush → Recall.** Send a conversation to `/memory/add`, finish the session with `/memory/flush`, then call `/memory/search` using the same speaker ID. All three endpoints use the `/api/v2` prefix.

**Inspect the result.** Edit the Markdown files locally. A watcher updates the SQLite and LanceDB indexes. Hosted models receive the content they process.

**Connect a microphone.** [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) matches speakers locally and skips memory access on uncertain matches. Use separate authentication and authorization in production.

<details>
<summary>Models, multimodal files and local development</summary>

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

</details>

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

## Integrations

[Raven](https://github.com/EverMind-AI/Raven) includes EverOS. For other platforms, choose a plugin below.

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

<details>
<summary>Launch partners · 6 announcements</summary>

- **EverMind × Lody** · [Announcement](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)
- **EverOS × OpenClaw 2.0** · [Announcement](https://x.com/evermind/status/2094693219695255703) · [Setup guide](https://github.com/EverMind-AI/plugins/tree/main/openclaw)
- **EverMind × Dify** · [Announcement](https://x.com/evermind/status/2092916532045394307) · [Self-hosted plugin](https://github.com/EverMind-AI/plugins/tree/main/dify) · [Cloud plugin](https://github.com/EverMind-AI/plugins/tree/main/dify_cloud)
- **Raven × MiroMind** · [Announcement](https://x.com/evermind/status/2079915753260888445) · [Raven](https://github.com/EverMind-AI/Raven)
- **Raven × MiniMax** · [Announcement](https://x.com/evermind/status/2078090621123002384) · [Raven](https://github.com/EverMind-AI/Raven)
- **EverMind × Kimi Code** · [Announcement](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</details>

## Use Cases

<details>
<summary>Community projects · four examples</summary>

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

[Gallery](docs/use-cases.md)

</details>

## Documentation

- [docs/how-memory-works.md](docs/how-memory-works.md) — Markdown, SQLite, LanceDB, and recall flow
- [docs/use-cases.md](docs/use-cases.md) — Full use-case gallery and integration examples
- [benchmarks/README.md](benchmarks/README.md) — Run LoCoMo, LongMemEval, EverMemBench and SubtleMemory: data, keys, smoke test, published results
- [docs/engineering.md](docs/engineering.md) — Contributor engineering reference: build, test, CI, conventions
- [docs/migration-to-1.0.0.md](docs/migration-to-1.0.0.md) — Legacy API migration notes
- [CHANGELOG.md](CHANGELOG.md) — Release notes
- [CONTRIBUTING.md](CONTRIBUTING.md) — How to contribute

<details>
<summary>More from EverMind</summary>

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

</details>

## Contributing

Browse [open issues](https://github.com/EverMind-AI/EverOS/issues) or contribute an integration, benchmark report, or documentation fix.

### Code Contributors

[![EverOS Contributors](https://contrib.rocks/image?repo=EverMind-AI/EverOS)](https://github.com/EverMind-AI/EverOS/graphs/contributors)

### License

[Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for third-party attributions.

### Citation

If you use EverOS in research, see [CITATION.md](CITATION.md).

[Website](https://evermind.ai) · [Docs](https://docs.evermind.ai) · [Blog](https://evermind.ai/blogs) · [X](https://x.com/evermind) · [Discord](https://discord.gg/QHQ2YYp7cH) · [Hugging Face](https://huggingface.co/EverMind-AI) · [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67)
