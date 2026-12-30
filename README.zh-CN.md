<div align="center">

![EverOS：面向所有 AI Agent 的共享、本地优先 Markdown 记忆](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a>
  <br>
  <sub><a href="README.md">English</a> · <strong>中文</strong> · <a href="docs/readme/README.ja.md">日本語</a> · <a href="docs/readme/README.ko.md">한국어</a> · <a href="docs/readme/README.es.md">Español</a> · <a href="docs/readme/README.fr.md">Français</a> · <a href="docs/readme/README.pt.md">Português</a> · <a href="docs/readme/README.tr.md">Türkçe</a> · <a href="docs/readme/README.ru.md">Русский</a> · <a href="docs/readme/README.uk.md">Українська</a></sub>
</p>

<h2 align="center">从今天开始，在你所有的 Agent 里用上 EverOS。</h2>

<p align="center">
  Claude Code 记得你在 Codex 里定下的方案，OpenClaw 接着 Hermes 的进度继续干。<br>
  真正的本机 Markdown 文件 —— 不是数据库黑盒，也不是虚拟文件系统。<br>
  Apache-2.0 · 覆盖 31 个 Agent 与端侧硬件 · <strong>LoCoMo 94.61%</strong> 与 <strong>LongMemEval 94.00%</strong> 第一。
</p>

</div>

## 快速开始

<details open>
<summary><strong>方式一 · 直接让你的 Agent 帮你装好（推荐）</strong></summary>

<br>

把下面这段话直接发给 **Claude Code、Codex、Cursor、OpenClaw、Hermes、DeepSeek Harness、Kimi Code、OpenCode 或 WorkBuddy**：

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>方式二 · 手动接入（一行插件命令，或零部署云端 MCP）</strong></summary>

<br>

```bash
# Claude Code
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# OpenClaw 与 LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent（官方插件目录）
hermes plugins install everos

# VS Code 与 GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# Claude Desktop 或任意 stdio MCP 客户端
uvx everos-mcp
```

**本地 MCP 与 Skill：** PyPI `1.8.0` 本地版请通过 `uvx everos-mcp` 连接 `everos server start`；源码主分支 / `v1.9+` 可直连内置 Streamable HTTP `http://127.0.0.1:8000/mcp`（[MCP 接入](docs/mcp.md) · [`everos-memory` Skill](skills/everos-memory/SKILL.md)）。<br>
**零本地部署：** 支持 OAuth MCP 的客户端（Claude、ChatGPT、Raycast，以及通过官方 MCP Registry `io.github.EverMind-AI/everos` 接入的 VS Code）可直接连接托管地址 `https://everos-mcp.evermind.ai/mcp`（[云端 MCP 指南](https://docs.evermind.ai/cloud/mcp)）。

</details>

<details>
<summary><strong>方式三 · 使用 HTTP API 或 Python SDK 接入你的应用</strong></summary>

<br>

需要 **Python 3.12+** 和一个 LLM API Key（国内推荐[阿里云百炼 DashScope](https://bailian.console.aliyun.com/)，也支持 OpenRouter / OpenAI / DeepSeek / Ollama），或直接使用 [`everos-cloud`](https://pypi.org/project/everos-cloud/)。

```bash
pip install everos && everos init   # 初始化 ~/.everos/everos.toml 与 ome.toml
everos server start                 # 监听 http://127.0.0.1:8000（/health）
```

```python
import time
import httpx

API = "http://127.0.0.1:8000/api/v2/memory"
scope = {"session_id": "demo-001", "app_id": "default", "project_id": "default"}

with httpx.Client(timeout=60) as client:
    client.post(f"{API}/add", json={
        **scope,
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": int(time.time() * 1000),
             "content": "我习惯把车内空调设到 22 度。"},
        ],
    }).raise_for_status()
    client.post(f"{API}/flush", json=scope).raise_for_status()
    res = client.post(f"{API}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "空调温度", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

如需使用高层 Python SDK（`from everos import EverOS`），请按 [源码安装步骤 →](QUICKSTART.md#1-install) 安装主分支版本。

在 `~/.everos/everos.toml` 中填入百炼 `[llm]` 即可跑通写入、Markdown 存储与关键词检索：

```toml
[llm]
model = "qwen-plus"
api_key = "<DASHSCOPE_API_KEY>"
base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
```

进阶：补全百炼 `[embedding]` 与 `[rerank]` 解锁混合检索与知识库：

```toml
[embedding]
model = "text-embedding-v4"
api_key = "<DASHSCOPE_API_KEY>"
base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
dimensions = 1024

[rerank]
provider = "dashscope"
model = "gte-rerank-v2"
api_key = "<DASHSCOPE_API_KEY>"
base_url = "https://dashscope.aliyuncs.com"
```

[快速上手 →](QUICKSTART.md) · [配置说明 →](docs/configuration.md) · [API v2 文档 →](docs/api.md) · [多模态（`everos[multimodal]`）→](docs/multimodal.md) · [1.0 迁移指南 →](docs/migration-to-1.0.0.md)

</details>

<br>

<table>
<tr>
<td width="19%" valign="middle"><strong>编程 Agent</strong></td>
<td><a href="plugins/claude-code/README_zh.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude Code" width="14" height="14" valign="middle" /> Claude Code</kbd></a> <a href="plugins/codex/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-codex.png" alt="Codex" width="14" height="14" valign="middle" /> Codex</kbd></a> <a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cursor.png" alt="Cursor" width="14" height="14" valign="middle" /> Cursor</kbd></a> <a href="plugins/dsh/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dsh.png" alt="DeepSeek Harness" width="14" height="14" valign="middle" /> DeepSeek Harness</kbd></a> <a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-opencode.png" alt="OpenCode" width="14" height="14" valign="middle" /> OpenCode</kbd></a> <a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kimi.png" alt="Kimi Code" width="14" height="14" valign="middle" /> Kimi Code</kbd></a> <a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-devin.png" alt="Devin" width="14" height="14" valign="middle" /> Devin</kbd></a><br><a href="plugins/agent-plugin/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-vscode.png" alt="VS Code/Copilot" width="14" height="14" valign="middle" /> VS Code/Copilot</kbd></a> <a href="docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-minimax.png" alt="MiniMax Code" width="14" height="14" valign="middle" /> MiniMax Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kilo.png" alt="Kilo Code" width="14" height="14" valign="middle" /> Kilo Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qwen.png" alt="Qwen Code" width="14" height="14" valign="middle" /> Qwen Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cline.png" alt="Cline" width="14" height="14" valign="middle" /> Cline</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qoder.png" alt="Qoder" width="14" height="14" valign="middle" /> Qoder</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-pi.png" alt="Pi" width="14" height="14" valign="middle" /> Pi</kbd></a></td>
</tr>
<tr>
<td width="19%" valign="middle"><strong>个人与自治 Agent</strong></td>
<td><a href="plugins/openclaw/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openclaw.png" alt="OpenClaw" width="14" height="14" valign="middle" /> OpenClaw &amp; LobsterAI</kbd></a> <a href="plugins/hermes/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-hermes.png" alt="Hermes" width="14" height="14" valign="middle" /> Hermes</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raycast.png" alt="Raycast" width="14" height="14" valign="middle" /> Raycast</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-workbuddy.png" alt="WorkBuddy" width="14" height="14" valign="middle" /> WorkBuddy</kbd></a> <a href="https://github.com/EverMind-AI/astrbot_plugin_everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-astrbot.png" alt="AstrBot" width="14" height="14" valign="middle" /> AstrBot</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude" width="14" height="14" valign="middle" /> Claude</kbd></a><br><a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openai.png" alt="ChatGPT" width="14" height="14" valign="middle" /> ChatGPT</kbd></a> <a href="https://github.com/EverMind-AI/Raven"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raven.png" alt="Raven" width="14" height="14" valign="middle" /> Raven</kbd></a> <a href="https://github.com/LodyAI/Lody"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-lody.png" alt="Lody" width="14" height="14" valign="middle" /> Lody</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langbot.png" alt="LangBot" width="14" height="14" valign="middle" /> LangBot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-omp.png" alt="oh-my-pi" width="14" height="14" valign="middle" /> oh-my-pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-everme.png" alt="EverMe CLI" width="14" height="14" valign="middle" /> EverMe CLI</kbd></a></td>
</tr>
<tr>
<td width="19%" valign="middle"><strong>工作流与 SDK</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify 自托管" width="14" height="14" valign="middle" /> Dify 自托管</kbd></a> <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify 云端版" width="14" height="14" valign="middle" /> Dify 云端版</kbd></a> <a href="https://www.convex.dev/components/everos-ai/convex"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-convex.png" alt="Convex" width="14" height="14" valign="middle" /> Convex</kbd></a> <a href="plugins/nemo-relay/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-nvidia.png" alt="NVIDIA NeMo Relay" width="14" height="14" valign="middle" /> NVIDIA NeMo Relay</kbd></a><br><a href="plugins/mcp/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-mcp.png" alt="everos-mcp" width="14" height="14" valign="middle" /> everos-mcp</kbd></a> <a href="https://pypi.org/project/everos-cloud/"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-python.png" alt="everos-cloud" width="14" height="14" valign="middle" /> everos-cloud</kbd></a> <a href="examples/langfuse/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langfuse.png" alt="Langfuse" width="14" height="14" valign="middle" /> Langfuse</kbd></a> <a href="examples/memtrace/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-memtrace.png" alt="MemTrace" width="14" height="14" valign="middle" /> MemTrace</kbd></a> <a href="docs/mcp.md"><kbd>+ 任意 MCP 客户端</kbd></a></td>
</tr>
</table>

[全部插件 →](plugins/README.md) · [Agent 自动安装指南 →](docs/agent-install.md) · [MCP 接入 →](docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## 为什么选 EverOS

`~/.everos/` 下的真实 `.md` 文件 —— 不是向量库黑盒，也不是虚拟文件系统。用 VS Code 直接编辑、用 Obsidian 浏览、用 Git 管理版本；随时可用 `everos cascade rebuild` 重建派生检索索引并保留 SQLite 运行状态。

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/        # user.md 画像 + episodes/*.md 日常记忆
│   ├── agents/<agent_id>/      # 可复用的 skills/*/SKILL.md
│   └── knowledge/              # 共享知识库与 Wiki
└── .index/                     # SQLite 状态 + 可重建的 LanceDB 索引
```

<table>
<thead>
<tr>
<th width="9%" align="left"></th>
<th width="31%" align="left">EverOS</th>
<th width="21%" align="left">OpenViking</th>
<th width="20%" align="left">Hindsight</th>
<th width="19%" align="left">Mem0</th>
</tr>
</thead>
<tbody>
<tr>
<td><strong>存储</strong></td>
<td><strong>磁盘真实 <code>.md</code> 文件</strong>（<code>~/.everos/</code>，Git / Obsidian 原生）</td>
<td>虚拟 <code>viking://</code> FS（<code>ov</code> CLI / Studio）</td>
<td>PostgreSQL（<code>pg0</code> / 外置 Postgres）</td>
<td>向量库（Qdrant / Chroma；云端 Graph）</td>
</tr>
<tr>
<td><strong>沉淀</strong></td>
<td>用户画像 + 情景记忆 + <strong><code>SKILL.md</code></strong> + 知识库</td>
<td>资源 + L0/L1/L2 摘要 + 技能</td>
<td>事实 + 观察结论 + 认知模型</td>
<td>用户 / 会话事实</td>
</tr>
<tr>
<td><strong>模态</strong></td>
<td>文本 + <strong>图片 / PDF / 音频 / Office + 声纹与端侧硬件</strong></td>
<td>文本、文档、代码库与 VLM</td>
<td>对话与文本</td>
<td>对话与应用状态</td>
</tr>
<tr>
<td><strong>部署</strong></td>
<td><strong>本地零中间件</strong>（SQLite + LanceDB）· <strong>Apache-2.0</strong></td>
<td>本地服务（需配 Embedding + VLM）· AGPL-3.0</td>
<td>内嵌 <code>pg0</code> / Docker · MIT</td>
<td>内嵌库 / Docker · Apache-2.0</td>
</tr>
</tbody>
</table>

[存储结构 →](docs/storage_layout.md) · [记忆机制 →](docs/how-memory-works.md)

## 评测表现

<table>
<thead>
<tr>
<th width="300" align="left">基准测试</th>
<th width="200" align="left">题目数量</th>
<th width="240" align="left">准确率</th>
<th width="460" align="left">答题模型</th>
</tr>
</thead>
<tbody>
<tr>
<td><a href="https://github.com/snap-research/locomo">LoCoMo</a></td>
<td>1,540</td>
<td><a href="benchmarks/locomo.zh.md"><strong>94.61%</strong></a>*</td>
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

<sub>* 为 <code>gpt-4.1-mini</code> 三次 <code>agentic</code> 运行最佳成绩（多模型配置最高达 <strong>95.78%</strong>）。本地检索中位耗时：<code>hybrid</code> <strong>0.27 秒</strong>，<code>agentic</code> <strong>6.7 秒</strong>。</sub>

[评测复现 →](benchmarks/README.zh.md) · [LoCoMo 配置对比 →](benchmarks/locomo.zh.md) · [吞吐量测试 →](benchmarks/throughput.zh.md)

## 应用场景

### EverMind 官方打造

由 EverMind 团队亲手打磨与维护的 6 个端到端参考实现——涵盖开源 **EverOS 声纹识别 + 记忆** 参考栈的五大端侧场景（本地 3D-Speaker 声纹 + 可选 [**Voice Isolator（VoxLock 抗叠音与目标人声隔离）**](https://github.com/cyfyifanchen/EverOS-VoicePrint#voice-isolator--抗叠音与目标人声隔离)，单核 CPU 即可拆分 0 dB 重叠人声），以及基于 EverOS 活体关系记忆打造的开源乙女陪伴游戏 **EverOS Companion**。

<table>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#release"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-zh-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-zh-v9.webp" alt="声纹会议室" width="100%"></picture></a>

**声纹会议室** · 本地 3D-Speaker 声纹结合 Voice Isolator，在一支共享麦克风下识别每位发言者并隔离归档各自的 EverOS 记忆。

[在线演示](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#release) · [3D 在线房间](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [源码](https://github.com/cyfyifanchen/EverOS-VoicePrint)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#drive"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-zh-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-zh-v9.webp" alt="智能座舱" width="100%"></picture></a>

**智能座舱** · 本地声纹结合 Voice Isolator，在副驾插话串音中精准锁定驾驶者，开口自动恢复空调、座椅与导航偏好。

[在线演示](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#drive) · [座舱抗串音实听](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?voxlock=1#drive)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#glasses"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-zh-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-zh-v9.webp" alt="穿戴与智能眼镜" width="100%"></picture></a>

**穿戴与智能眼镜** · 第一视角视频自动捕获车位牌与电梯标识，数小时后跨模态召回并投射 3D 路线。

[在线演示](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#glasses)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#pc"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-zh-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-zh-v9.webp" alt="AI PC 与游戏战备搭档" width="100%"></picture></a>

**AI PC 与笔记本** · 跨天游戏 AI 战备记忆自动记录昨夜 Boss 阶段破绽与有效配装，次日上线直接投射弱点锁定与侧闪破防 HUD。

[在线演示](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#pc)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#robot"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-zh-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-zh-v9.webp" alt="具身智能与机器人" width="100%"></picture></a>

**具身智能与机器人** · 声纹辨人、Voice Isolator 抗噪隔离结合空间记忆，在嘈杂工位按每位工程师习惯自动规划样件交接区与轨迹。

[在线演示](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html#robot)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-Companion/"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-companion-zh-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-companion-zh-v9.webp" alt="EverOS Companion 乙女陪伴与活体关系记忆" width="100%"></picture></a>

**乙女陪伴游戏（EverOS Companion）** · 四位原生语音男主与活体萌宠全屏陪伴，实现多角色 `project_id` 严格隔离、OME 偏好演化防 OOC（`deprecated_by`）与 `~260ms` 千人千面召回。

[在线体验](https://cyfyifanchen.github.io/EverOS-Companion/) · [记忆透视台](https://cyfyifanchen.github.io/EverOS-Companion/?char=guhuai&open=memory,story) · [源码](https://github.com/cyfyifanchen/EverOS-Companion)

</td>
</tr>
</table>

[声纹项目源码 →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [乙女陪伴源码 →](https://github.com/cyfyifanchen/EverOS-Companion) · [Voice Isolator 实听对比 →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?voxlock=1#release) · [设备助手接口 →](docs/device-assistant.md) · [42 秒演示视频 →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### 社区项目

由 EverOS 社区开发者独立构建与分享的开源项目与实验。

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI 运动智能眼镜 Agent" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>智能眼镜</code><br>
覆盖跑步、骑行与室内划船的智能眼镜运动 Agent，接入 EverOS 记忆后端生成运动总结。<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">源码 →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite - Find With EverOS" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>公益项目</code><br>
通过语义记忆匹配父母与走失儿童双方的回忆线索，发掘潜在关联。<a href="https://evermind.ai/usecase_reunite">了解更多 →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>编程 Agent</code><br>
浏览器原生的 CLI 编程 Agent 蜂群编排器，让 Claude Code、Codex、Gemini 与 OpenCode 以真实 PTY 协同工作。<a href="https://github.com/tt-a1i/hive">源码 →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online Memory Game" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Memory Game</a></strong> &nbsp;<code>记忆游戏</code><br>
把日常计划变成持续演化的任务日志的记忆驱动效率游戏。<a href="https://github.com/xunyud/Earth-Online">源码 →</a>
</td>
</tr>
</table>

[查看全部案例 →](docs/use-cases.md)

## 开源生态

<table>
<tr><th colspan="2">记忆运行时、插件与 SDK</th></tr>
<tr><td width="26%"><strong>EverOS</strong><em>（本仓库）</em></td><td>本地优先、Markdown 原生的 AI Agent 与硬件长期记忆运行时。</td></tr>
<tr><td width="26%"><strong><a href="plugins/README.md">plugins/</a></strong><em>（本仓库内）</em></td><td>官方 MCP 服务（<code>uvx everos-mcp</code>）与 11 套官方插件，覆盖 Claude Code、Codex、OpenClaw、Hermes、DSH、NVIDIA NeMo Relay、Dify、Antigravity 与 VS Code / Copilot CLI。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>统一多端命令行（<code>evercli</code>）与插件套件，覆盖 31 款本地宿主。</td></tr>
<tr><td width="26%"><strong>SDK 与平台组件</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>探索记忆驱动主动性与技能演化的开源 Agent Harness。</td></tr>
<tr><th colspan="2">算法、研究与基准评测</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>驱动 EverOS 的无状态抽取、排序、解析与记忆算子库。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>基于超图的分层长期对话记忆与由粗到细检索框架。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>面向 1 亿 Token 上下文与可扩展隐式记忆的 Memory Sparse Attention。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>面向检索就绪的 Agent 技能语料库与评测工具链。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>覆盖事实召回、推理与 Agent 自我演化的长周期基准测试。</td></tr>
</table>

### 联合发布伙伴

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · 切换 Agent，记忆不丢。([X 发布](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody))

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · 首发原生自动召回与记忆采集。([X 发布](https://x.com/evermind/status/2094693219695255703) · [接入指南](plugins/openclaw/README.md))

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · 为 Dify 工作流注入长期记忆。([X 发布](https://x.com/evermind/status/2092916532045394307) · [自托管](plugins/dify/README.md) · [云端版](plugins/dify_cloud/README.md))

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · 跨编程栈共享同一份记忆。([X 发布](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code))

</td>
</tr>
</table>

## 社区

- **Discord：** [加入社区](https://discord.gg/QHQ2YYp7cH)
- **企业微信：** [EverMind 社区群](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X：** [@evermind](https://x.com/evermind) · 维护者 [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **文档与发布：** [docs.evermind.ai](https://docs.evermind.ai) · [工程规范](docs/engineering.md) · [更新日志](CHANGELOG.md)

### 贡献者

感谢每一位为 EverOS 做出贡献的伙伴！如果你想参与贡献，欢迎查看 [贡献指南](CONTRIBUTING.md)。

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

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### 开源协议

基于 Apache 2.0 协议开源，详见 [LICENSE](LICENSE)。

<details>
<summary>引用（BibTeX）</summary>

```bibtex
@misc{everos2026,
  title={EverOS: The Self-Evolving Memory OS for AI Agents},
  author={EverMind AI},
  year={2026},
  url={https://github.com/EverMind-AI/EverOS}
}
```

</details>
