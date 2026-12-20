<div align="center">

![EverOS 让 AI Agent 跨会话保留记忆](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a>
  <br>
  <a href="https://evermind.ai">官网</a> · <a href="https://docs.evermind.ai">文档</a> · <a href="https://evermind.ai/blogs">博客</a>
  <br>
  <sub><a href="README.md">English</a> · <strong>中文</strong> · <a href="docs/readme/README.ja.md">日本語</a> · <a href="docs/readme/README.ko.md">한국어</a> · <a href="docs/readme/README.es.md">Español</a> · <a href="docs/readme/README.fr.md">Français</a> · <a href="docs/readme/README.pt.md">Português</a> · <a href="docs/readme/README.tr.md">Türkçe</a> · <a href="docs/readme/README.ru.md">Русский</a> · <a href="docs/readme/README.uk.md">Українська</a></sub>
</p>

</div>

<br>

**从今天开始，让你已经在用的所有 AI Agent 共享同一份本地长期记忆。**

Claude Code 记得你在 Cursor 里做过的决定，Codex 接着 OpenClaw 留下的上下文继续工作。每一条记忆都以纯文本、可编辑的 Markdown 保存在你的本机硬盘上——并由全网领先的长期记忆召回能力驱动：LoCoMo **94.61%**（多模型配置最高 **95.78%**）、LongMemEval **94.00%**。

[今天就开始用](#从今天开始在你的-agent-里用-everos) · [本地 Markdown](#你的记忆就在本机-markdown-里) · [评测成绩](#评测成绩) · [接入你的应用](#接入你的应用) · [使用场景](#使用场景) · [开源生态](#开源生态) · [社区与贡献](#社区与贡献)

<br>

## 从今天开始，在你的 Agent 里用 EverOS

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="一份记忆，接入所有 Agent：Claude Code、Claude Desktop、Codex、Cursor、Devin、OpenCode、Kimi Code、DeepSeek Harness、Hermes、OpenClaw、Dify、WorkBuddy、Lody、MiniMax Code 共享同一个 EverOS 记忆层" width="100%">

<br>

一套共享记忆层，原生覆盖 **30+ 编程 Agent、个人自治 Agent 宿主、工作流平台与可观测栈**——同时支持本地开源 EverOS 与 [EverOS Cloud](https://everos.evermind.ai)。

<details open>
<summary><strong>方式一 · 让你的 Agent 自己帮你装好并接入（推荐）</strong></summary>

<br>

把下面这段话直接发给 **Claude Code、Codex、Cursor、OpenClaw、Hermes、Antigravity、Copilot CLI 或 DeepSeek Harness**：

```text
请按照 https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
帮我安装 EverOS，并将当前 Agent 接入共享长期记忆。

修改任何配置前，先向我确认要使用本地自托管 EverOS 还是 EverOS Cloud。
不要在对话中回显 API Key；完成后告诉我如何在新会话里验证跨会话召回。
```

完整引导文档见 [docs/agent-install.md](docs/agent-install.md)。

</details>

<br>

<details>
<summary><strong>方式二 · 直接接入（一行插件命令或零安装云端 OAuth MCP）</strong></summary>

<br>

```bash
# Claude Code（原生 Hook + 技能）
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex（原生 Hook）
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code & GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw & LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor、Claude Desktop 或任意 stdio MCP 客户端（详见 docs/mcp.md）
uvx everos-mcp

# WorkBuddy、Devin、Kimi Code、OpenCode、Pi 等 31 个本机宿主（详见 EverMind-AI/EverMe）
npm install -g @everme/cli
```

不想部署本地服务？在 **Claude（网页 / 桌面 / 移动端）** 或 **ChatGPT** 中直接添加托管 OAuth MCP 连接器 `https://everos-mcp.evermind.ai/mcp` 即可开箱使用（见[云端 MCP 指南](https://docs.evermind.ai/cloud/mcp)）。

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>编程 Agent 与 IDE</strong><br><sub>16 个开发环境</sub></td>
<td><a href="plugins/claude-code/README.md">Claude Code</a> · <a href="plugins/codex/README.md">Codex</a> · <a href="docs/mcp.md">Cursor</a> · <a href="plugins/antigravity/README.md">Google Antigravity</a> · <a href="plugins/agent-plugin/README.md">VS Code &amp; Copilot CLI</a> · <a href="plugins/dsh/README.md">DeepSeek Harness</a><br><sub>另通过 <a href="docs/mcp.md">MCP</a> 与 <a href="https://github.com/EverMind-AI/EverMe">统一 CLI</a> 支持：Kimi Code、OpenCode、Pi、Devin、Kilo Code、Qwen Code、MiniMax Code、Cline CLI、Qoder CLI、Grok Build。</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>个人与自治 Agent 宿主</strong><br><sub>16 个宿主</sub></td>
<td><a href="plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT（OAuth MCP）</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>另通过 <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> 与 <a href="https://everos.evermind.ai">EverOS 控制台</a> 兼容：LangBot、CowAgent、nanobot、oh-my-pi、ZeroClaw、PicoClaw、NanoClaw、千问办公。</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>工作流、云组件与 SDK</strong><br><sub>已上线主流市场</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify 自建版</a>与<a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">云端版</a><em>（Dify Marketplace）</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Convex 组件</a><em>（Convex 目录）</em> · <a href="plugins/mcp/README.md"><code>everos-mcp</code></a><em>（PyPI）</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a><em>（Python SDK）</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>可观测性与社区生态</strong><br><sub>内置能力与开源集成</sub></td>
<td><a href="examples/langfuse/README.md">Langfuse</a><em>（原生 OpenTelemetry）</em> · <a href="examples/memtrace/README.md">MemTrace</a><em>（执行图记忆归因）</em> · <a href="docs/use-cases.md">TEN Framework 与 15+ 社区项目</a></td>
</tr>
</table>

[查看全部插件与安装命令](plugins/README.md) · [Agent 自动安装指南](docs/agent-install.md) · [MCP 接入指南](docs/mcp.md) · [EverOS 控制台](https://everos.evermind.ai)

<br>

## 你的记忆，就在本机 Markdown 里

大多数 Agent 记忆是黑盒：对话进去、向量出来，你看不见也改不了 Agent 到底记住了什么。EverOS 直接把记忆写成 `~/.everos/` 下的真实 `.md` 文件——用编辑器、Obsidian 或 Git 随时查看、修正与回滚，SQLite 与 LanceDB 索引自动保持同步。

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # 持续演进的用户画像
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # 按天沉淀的对话记忆
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # 可复用的 Agent 技能
│   └── knowledge/                       # 共享知识与 Wiki
└── .index/                              # 衍生 SQLite + LanceDB（可随时重建）
```

- **一套记忆，跨 Agent 互通。** 在编程 Agent、桌面助手与工作流机器人之间切换无需重复自我介绍——按 `user_id`、`app_id` 与 `project_id` 清晰隔离范围，同时区分用户偏好与 Agent 实战经验。

- **Markdown 即真相源。** 用户画像、按天记忆与学到的技能均以纯文本 `.md` 落盘。直接看 diff、用 Git 管版本，或在编辑器里顺手改掉过时信息。

- **轻量本地栈，零外部数据库依赖。** Markdown + SQLite + LanceDB 通过文件监听器自动同步，无需 MongoDB、Redis 或独立向量集群；配一个 LLM Key 即可开箱使用关键词检索。

- **多模态接入与后台持续整理。** 图片、PDF、音频与 Office 文档均可进入同一套可检索记忆；后台反思任务在会话间隙合并相关经历、提炼画像和技能，并保留原始来源链接。

记忆文件和本地索引均保存在本机。配置云端模型时，仅需模型处理的内容会发送到你所配置的模型服务商。详见 [docs/storage_layout.md](docs/storage_layout.md) 与 [docs/how-memory-works.md](docs/how-memory-works.md)。

<br>

## 评测成绩

日常跨 Agent 开箱即用的背后，是多项公开长期记忆评测的领先准确率与本地亚秒级混合检索。

<table>
<thead>
<tr>
<th width="300" align="left">评测</th>
<th width="200" align="left">题量</th>
<th width="240" align="left">准确率</th>
<th width="460" align="left">答题模型</th>
</tr>
</thead>
<tbody>
<tr>
<td><a href="benchmarks/locomo.zh.md">LoCoMo</a></td>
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

\* **LoCoMo 准确率**为已发表 `gpt-4.1-mini` 配置下三次 `agentic` 运行的最佳成绩，其中审计确认存在争议的 99 道题按修正后的参考答案重新判分；在多模型配置对比中，`hybrid` 最高达 **94.94%**，`agentic` 最高达 **95.78%**（[查看全部配置对比](benchmarks/locomo.zh.md)）。LongMemEval、EverMemBench 与 SubtleMemory 使用的抽取和决策模型配置见 [benchmarks/README.zh.md](benchmarks/README.zh.md)。

**检索耗时**（单独测量，不含最终答题生成时间）：`hybrid` 中位耗时 **0.27 秒**，表中 94.61% 对应的 `agentic` 配置中位耗时 **6.7 秒**。

[评测复现指南](benchmarks/README.zh.md) · [吞吐量测试](benchmarks/throughput.zh.md)

<br>

## 接入你的应用

在本地自托管 EverOS 并通过 HTTP API v2 接入你自己的应用、Agent 或硬件设备（如需托管服务，可直接使用 [`everos-cloud`](https://pypi.org/project/everos-cloud/) Python SDK 或 [Convex 组件](https://www.convex.dev/components/everos-ai/convex)）。

需要 **Python 3.12+** 和一个[阿里云百炼 DashScope API Key](https://bailian.console.aliyun.com/)（华北 2 北京地域）。

### 1. 安装与配置

```bash
pip install everos        # 或：uv pip install everos
everos init               # 创建 ~/.everos/everos.toml 和 ome.toml
```

在 `~/.everos/everos.toml` 中配置 `[llm]` 即可跑通下方的写入、Markdown 存储与关键词检索：

```toml
[llm]
model = "qwen-plus"
api_key = "<DASHSCOPE_API_KEY>"
base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
```

<details>
<summary>进阶：补全百炼 <code>[embedding]</code> 与 <code>[rerank]</code>（解锁 hybrid 混合检索与知识库）</summary>

<br>

把同一个百炼 API Key 填进下面两段即可启用完整检索能力（共享 DashScope Host 对应北京地域 Key，生产环境可替换为对应地域与业务空间的专属 Host）：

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

</details>

<br>

下表列出各配置段解锁的能力（百炼方案与初始化模板为两套可选配置）：

| 配置段 | 解锁能力 | 百炼推荐 | 模板默认值（服务商） |
| --- | --- | --- | --- |
| `[llm]` | 写入、flush、Markdown 存储、keyword 检索 | `qwen-plus` | `openai/gpt-4.1-mini`（OpenRouter） |
| `[llm.decider]`（可选） | `llm_multiround` 检索的决策模型 | 留空继承 `[llm]` | 默认未单独配置，继承 `[llm]` |
| `+ [embedding]` | vector / user-hybrid 检索、反思、技能抽取 | `text-embedding-v4` | `Qwen/Qwen3-Embedding-4B`（DeepInfra） |
| `+ [rerank]` | agentic 检索、agent-hybrid 检索、知识库 | `gte-rerank-v2` | `Qwen/Qwen3-Reranker-4B`（DeepInfra） |
| `+ [multimodal]` | 图片、PDF、音频与 Office 文件 | — | `google/gemini-3.8-flash`（OpenRouter） |

- 评测使用独立的模型配置，详见[评测配置](benchmarks/README.zh.md)与 [LoCoMo 结果总表](benchmarks/locomo.zh.md#各模型和检索方式的分数与耗时)。
- 如需更换记忆根目录，使用 `everos init --root <path>`，并在后续命令中传入同一个 `--root`。

### 2. 启动服务

```bash
everos server start
curl http://127.0.0.1:8000/health   # 在第二个终端执行，确认返回 "status":"ok"
```

`/health` 会列出当前已启用的能力。仅配置 `[llm]` 时，`embed` 与 `rerank` 为 `false`，请求需要它们的能力会返回 HTTP 422；补全上方百炼三段配置后，三项均为可用。

### 3. 写入并检索第一条记忆

业务接口位于 `/api/v2`（完整接口说明见 [docs/api.md](docs/api.md)；`/api/v1` 为兼容旧路径）。

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. 写入一段简短对话
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "我习惯把车内空调调到 22 度。"},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "请记住这个温度，下次开车提醒我。"},
        ],
    }).raise_for_status()

    # 2. 会话结束时 flush，抽取并落盘为 Markdown 记忆
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. 检索记忆（仅配 [llm] 时用 keyword；配齐 [embedding] 可改用默认的 hybrid）
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "空调温度", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

打开 `~/.everos` 可以直接查看生成的 Markdown 文件（若索引仍在后台更新，稍等几秒重试检索即可）。完整接口响应示例见 [QUICKSTART.md](QUICKSTART.md)（英文）。

<details>
<summary>更习惯使用 curl？在终端运行同一套写入、flush 与检索流程</summary>

<br>

```bash
TS=$(($(date +%s)*1000))

curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d "{
  \"session_id\": \"demo-001\", \"app_id\": \"default\", \"project_id\": \"default\",
  \"messages\": [
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $TS, \"content\": \"我习惯把车内空调调到 22 度。\"},
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+10000)), \"content\": \"请记住这个温度，下次开车提醒我。\"}
  ]}"

curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'

curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' \
  -d '{"user_id":"alice","app_id":"default","project_id":"default",
       "query":"空调温度","method":"keyword","top_k":5}'
```

</details>

<br>

<details>
<summary>可选：处理多模态文件（图片、PDF、音频与 Office 文档）</summary>

<br>

```bash
pip install 'everos[multimodal]'             # 通过 cairosvg 增加 SVG 支持
brew install --cask libreoffice              # macOS；Debian/Ubuntu：sudo apt-get install -y libreoffice
```

然后在 `~/.everos/everos.toml` 中配置 `[multimodal]`。LibreOffice 仅用于 Office 文档（`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`），`soffice` 会先将其转为 PDF；未安装时上传 Office 文件会返回 HTTP 415，PDF、图片、音频、HTML 与邮件不受影响。详见 [docs/multimodal.md](docs/multimodal.md)（英文）。

</details>

<br>

## 使用场景

### 企业级落地场景

EverOS 既能即插即用服务日常个人 Agent，也能平滑扩展到企业级多用户硬件与生产环境落地。在智能座舱、可穿戴设备、笔记本电脑与具身机器人等共享终端上，设备将本地身份识别与环境上下文结合，通过 EverOS 为每位用户维护独立、可持续演进的长期记忆（端侧写入协议见 [docs/device-assistant.md](docs/device-assistant.md)）。

#### 端到端参考实现：EverOS Voiceprint + Memory

我们已基于 EverOS 完成并开源了端到端的**声纹识别 + 长期记忆**参考实现，其余硬件方向的完整参考实现也将陆续推出。一支麦克风应对同一空间内的多位说话人：端侧免费的 3D-Speaker 声纹在本地识别说话人并绑定 EverOS User ID，支持 Windows、macOS 与 Linux。

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-zh-v2.webp" alt="EverOS Voiceprint + Memory：本地声纹识别结合 EverOS 按人隔离记忆" width="100%"></a>

[代码](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [在线 3D 体验](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [多人发布交接](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [端侧助手写入规范](docs/device-assistant.md)

<br>

#### 四大重点端侧落地方向

<table>
<tr>
<td width="50%" valign="top">

[![智能座舱：多人声纹与空调记忆演示](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### 智能座舱 · “这样就挺舒服。”

声纹身份结合座舱空调状态，记住每位驾驶员偏好的温度，下次上车自动询问是否沿用。

[在线体验](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![智能穿戴与眼镜：停车位置与照片记忆演示](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### 智能穿戴与眼镜 · “车停这儿。”

语音指令结合相机画面与位置上下文，保存车位号与照片，返回车库找车时一并调出。

[在线体验](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![AI PC 与笔记本电脑：演示文稿续读记忆演示](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### AI PC 与笔记本电脑 · “明天接着看。”

语音意图结合当前屏幕上下文，记住正在浏览的演示文稿与页码，次日从原处无缝继续。

[在线体验](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![具身智能与桌面机械臂：水杯落点记忆演示](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### 具身智能与桌面机械臂 · “杯子放这儿。”

说话人身份结合手势指向与空间坐标，记住每个人的习惯落点，放杯子前自动预览位置。

[在线体验](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[浏览器交互体验](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [观看 42 秒演示](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [端侧助手写入规范](docs/device-assistant.md)

*注：浏览器演示刷新即重置，不会向 EverOS 写入数据，也不会控制真实硬件。*

<details>
<summary>在本地接麦克风测试真实的语音持久化记忆</summary>

<br>

可在本地运行参考应用 [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) 并连接 EverOS 进行持久化读写测试。该应用在本地完成声纹匹配，并在匹配不明确时跳过读写；生产环境仍需独立完成身份认证与权限控制。

</details>

<br>

### 社区案例

看看开源社区正在用 EverOS 构建哪些应用、工作流与创意项目。完整案例列表及仓库内置示例见 [docs/use-cases.md](docs/use-cases.md)。

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="面向智能眼镜的 AIUI 运动助手" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>智能眼镜</code><br><br>
面向智能眼镜的运动助手，覆盖跑步、骑行与室内划船，并提供面向 EverOS 的可选记忆后端接口用于跑后总结。<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">代码</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite：用 EverOS 寻找失散亲人线索" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite —— 用 EverOS 找回连接</a></strong> &nbsp;<code>公益寻亲</code><br><br>
父母描述记忆中的线索，孩子描述残留的回忆；Reunite 利用语义记忆发掘跨时空关联。<br><br>
<a href="https://evermind.ai/usecase_reunite">了解更多</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>编程 Agent</code><br><br>
面向命令行编程 Agent 的浏览器原生编排平台，让 Claude Code、Codex、Gemini 与 OpenCode 以真实 PTY 进程协作。<br><br>
<a href="https://github.com/tt-a1i/hive">代码</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online 记忆游戏" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online 记忆游戏</a></strong> &nbsp;<code>记忆游戏</code><br><br>
具备长期记忆的效率游戏，将日常计划转化为持续成长的任务日志。<br><br>
<a href="https://github.com/xunyud/Earth-Online">代码</a>
</td>
</tr>
</table>

<br>

## 开源生态

EverOS 是 **EverMind 开源记忆生态** 的核心运行时。多个职责清晰的开源仓库覆盖 Agent 插件、云端 SDK、平台组件、记忆算子、超长上下文注意力、技能语料与长期评测基准，共同构成从研究到生产落地的完整开源基础设施。

### EverMind 开源仓库矩阵

<table>
<tr>
<th colspan="2">记忆运行时、插件与 SDK</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong>（本仓库）</td>
<td>本地优先、Markdown 原生的 Agent 与设备长期记忆运行时。</td>
</tr>
<tr>
<td width="26%"><strong><a href="plugins/README.md">plugins/</a></strong>（本仓库）</td>
<td>官方 MCP 服务（<code>uvx everos-mcp</code>）及 10 个宿主插件，覆盖 Claude Code、Codex、OpenClaw、Hermes Agent、DeepSeek Harness、Dify、Antigravity 与 VS Code / Copilot CLI。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>开源 CLI（<code>evercli</code>）与多宿主插件套件，面向 EverMe 与 EverOS 覆盖 31 个本机 AI Agent。</td>
</tr>
<tr>
<td width="26%"><strong>SDK 与平台组件</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a>（PyPI）· <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a>（<a href="https://www.convex.dev/components/everos-ai/convex">Convex 目录</a>）· <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>探索记忆优先主动性与技能进化的开源 Agent Harness。</td>
</tr>
<tr>
<th colspan="2">算法、研究与评测基准</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>为 EverOS 提供无状态的提取、排序、解析与记忆算法。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>基于超图的分层记忆架构，用于由粗到细的长期对话检索。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>面向可扩展潜在记忆与一亿 Token 上下文的 Memory Sparse Attention。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>将分散的 Agent Skill 整理为可检索语料库，并提供检索与评测工具。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>从事实召回、应用推理和个性化泛化三个层面评测记忆系统。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>纵向评测 Agent 自进化、迁移效率、错误规避和技能使用能力。</td>
</tr>
</table>

<br>

### 发布伙伴

与 EverMind、EverOS 打配合的官方与开源生态伙伴，共同为 Agent 与工作流带来跨会话持久记忆。点击海报查看 X 发布公告。

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody：换 Agent，记忆不丢](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

换 Agent，记忆不丢：在 Lody 中切换不同编程 Agent，上下文始终无缝跟随。

[发布公告](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![EverOS 记忆已支持 OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

OpenClaw 2.0 首日接入 EverOS 记忆：每次回复前自动召回，每轮对话后自动写入。

[发布公告](https://x.com/evermind/status/2094693219695255703) · [安装指南](plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify：为每个 Dify 工作流提供长期记忆](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

为每个 Dify 工作流提供长期记忆，同时支持自托管与云端部署。

[发布公告](https://x.com/evermind/status/2092916532045394307) · [自托管插件](plugins/dify/README.md) · [云端插件](plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code：Kimi Code 有了共享记忆](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Kimi Code 有了共享记忆：一句提示词完成接入，直接复用其他 Agent 已经掌握的上下文。

[发布公告](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## 文档

- [docs/agent-install.md](docs/agent-install.md) — 面向 AI Agent 的自动安装与接入指南（英文）
- [plugins/README.md](plugins/README.md) — 官方插件全量清单、安装命令与配套生态组件
- [QUICKSTART.md](QUICKSTART.md) — 完整快速入门与响应示例（英文）
- [docs/api.md](docs/api.md) — HTTP API v2 完整接口参考
- [docs/storage_layout.md](docs/storage_layout.md) — 本机 Markdown 存储目录树与索引结构
- [docs/how-memory-works.md](docs/how-memory-works.md) — Markdown、SQLite、LanceDB 与检索链路
- [docs/mcp.md](docs/mcp.md) — 通过 `everos-mcp` 接入 Claude Code、Codex、Claude Desktop 与 Cursor
- [docs/multimodal.md](docs/multimodal.md) — 图片、PDF、音频与 Office 文档解析配置
- [docs/device-assistant.md](docs/device-assistant.md) — 多用户端侧设备记忆写入规范
- [docs/use-cases.md](docs/use-cases.md) — 完整使用场景与集成示例
- [benchmarks/README.zh.md](benchmarks/README.zh.md) — 复现 LoCoMo、LongMemEval、EverMemBench 与 SubtleMemory 评测
- [docs/engineering.md](docs/engineering.md) — 贡献者工程参考：构建、测试、CI 与规范
- [docs/migration-to-1.0.0.md](docs/migration-to-1.0.0.md) — 旧版 API 迁移说明
- [CHANGELOG.md](CHANGELOG.md) — 版本发布记录
- [CONTRIBUTING.md](CONTRIBUTING.md) — 如何参与贡献

<br>

## 社区与贡献

欢迎加入 [Discord](https://discord.gg/QHQ2YYp7cH)、[企微社区](https://github.com/EverMind-AI/EverOS/discussions/67) 或关注 [X (@evermind)](https://x.com/evermind)。我们欢迎记忆算法、评测覆盖、生态集成、文档与问题修复等各类贡献——可先浏览 [Issues](https://github.com/EverMind-AI/EverOS/issues) 寻找切入点，提交 PR 前请查阅 [CONTRIBUTING.md](CONTRIBUTING.md)。

如需交流项目动态、开展合作或分享基于 EverOS 构建的作品，可在 X 上联系维护者 [@ElliotChen](https://x.com/ElliotChen)，或在 GitHub 上联系 [@cyfyifanchen](https://github.com/cyfyifanchen)。

### 本地开发

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # 创建 ./.venv 并安装依赖
uv run everos init        # 在 ~/.everos/everos.toml 中配置百炼 DashScope API Key
uv run everos --help
make test
```

### 贡献者

感谢每一位参与建设 EverOS 的贡献者，包括从历史已合并 PR 记录中还原的早期贡献者（[GitHub 实时提交记录](https://github.com/EverMind-AI/EverOS/graphs/contributors)）。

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

如果 EverOS 对你的 Agent 系统有帮助，欢迎点一颗 Star 支持开源记忆生态持续演进。

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### 许可证

[Apache License 2.0](LICENSE) — 第三方归属说明见 [NOTICE](NOTICE)。

### 引用

如果在研究中使用了 EverOS，请参考 [CITATION.md](CITATION.md)。
