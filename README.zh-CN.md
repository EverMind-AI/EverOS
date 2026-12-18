<div align="center">

![EverOS 让 AI Agent 跨会话保留记忆](https://github.com/user-attachments/assets/cd7583ae-af6a-4347-b6c4-47848e136a9b)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a>
</p>

[官网](https://evermind.ai) · [文档](https://docs.evermind.ai) · [博客](https://evermind.ai/blogs) · [English](README.md)

</div>

**EverOS 是面向 AI Agent 与智能设备的开源本地优先记忆运行时。**

通过统一的 HTTP API 跨会话写入和检索对话、文件与 Agent 轨迹；所有记忆以可读的 Markdown 文件保存在本地，可直接查看、编辑并用 Git 管理版本。

[快速开始](#快速开始) · [评测（LoCoMo 94.61%）](#评测) · [生态](#生态) · [使用场景](#使用场景)

<br>

<details>
  <summary><kbd>目录</kbd></summary>

<br>

- [为什么选择 EverOS](#为什么选择-everos)
- [快速开始](#快速开始)
- [评测](#评测)
- [生态](#生态)
  - [接入你的 Agent](#接入你的-agent)
  - [发布伙伴](#发布伙伴)
- [使用场景](#使用场景)
  - [端侧多用户场景](#端侧多用户场景)
- [文档](#文档)
- [EverMind 更多项目](#evermind-更多项目)
- [参与贡献](#参与贡献)

<br>

</details>

## 为什么选择 EverOS

- **Markdown 即真相源。** EverOS 将对话、文件和 Agent 执行轨迹整理成纯文本 `.md` 文件。你可以查看 diff、用 Git 管理历史，或直接在编辑器里修正过时的记忆。
- **本地优先检索。** 基于 Markdown + SQLite + LanceDB 的轻量三件套，文件监听器会在你修改文件后自动同步索引；仅配置 LLM 即可使用关键词检索，无需部署外部数据库或嵌入服务。
- **区分用户偏好与 Agent 经验。** 按 `app_id` 与 `project_id` 隔离范围，分别检索用户个人偏好和 Agent 解决同类任务的经验。
- **后台持续整理且可追溯。** 反思任务会在会话间隙合并相关经历、提炼用户画像和技能，知识库页面保留原始来源链接。

记忆文件和索引均保存在本机。配置云端模型时，仅需模型处理的内容会发送到你所配置的模型服务商。

## 快速开始

想先不填 API Key 体验？安装后直接运行 `everos demo --plain` 即可查看本地引导示例。要写入并检索自己的记忆，需要 Python 3.12+ 和一个[阿里云百炼 DashScope API Key](https://bailian.console.aliyun.com/)（华北 2 北京地域）。

### 1. 安装与配置

```bash
pip install everos        # 或：uv pip install everos
everos init               # 创建 ~/.everos/everos.toml 和 ome.toml
# 可选：运行 `everos demo --plain` 无需 API Key 即可体验脚本演示
```

在 `~/.everos/everos.toml` 中配置 `[llm]` 即可跑通下方的写入与关键词检索：

```toml
[llm]
model = "qwen-plus"
api_key = "<DASHSCOPE_API_KEY>"
base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
```

<details>
<summary>进阶：补全百炼 <code>[embedding]</code> 与 <code>[rerank]</code>（解锁 hybrid 混合检索与知识库）</summary>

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

下表列出各配置段解锁的能力（百炼方案与初始化模板为两套可选配置）：

| 配置段 | 解锁能力 | 百炼推荐 | 模板默认值（服务商） |
| --- | --- | --- | --- |
| `[llm]` | 写入、flush、Markdown 存储、keyword 检索 | `qwen-plus` | `openai/gpt-4.1-mini`（OpenRouter） |
| `[llm.decider]`（可选） | `llm_multiround` 检索的决策模型 | 留空继承 `[llm]` | 默认未单独配置，继承 `[llm]` |
| `+ [embedding]` | vector / user-hybrid 检索、反思、技能抽取 | `text-embedding-v4` | `Qwen/Qwen3-Embedding-4B`（DeepInfra） |
| `+ [rerank]` | agentic 检索、agent-hybrid 检索、知识库 | `gte-rerank-v2` | `Qwen/Qwen3-Reranker-4B`（DeepInfra） |
| `+ [multimodal]` | 图片、PDF、音频与 Office 文件 | — | `google/gemini-3.8-flash`（OpenRouter） |

评测使用独立的模型配置，详见[评测配置](benchmarks/README.zh.md)与 [LoCoMo 结果总表](benchmarks/locomo.zh.md#各模型和检索方式的分数与耗时)。如需更换记忆根目录，使用 `everos init --root <path>` 并在后续命令中传入同一个 `--root`。

### 2. 启动服务

```bash
everos server start
curl http://127.0.0.1:8000/health   # 在第二个终端执行，确认返回 "status":"ok"
```

`/health` 会列出当前已启用的能力。仅配置 `[llm]` 时，`embed` 与 `rerank` 为 `false`，请求需要它们的能力会返回 HTTP 422；补全上方百炼三段配置后，三项均为可用。

### 3. 写入并检索第一条记忆

业务接口位于 `/api/v2`（`/api/v1` 为兼容旧路径，后续可能移除）。

```bash
TS=$(($(date +%s)*1000))

# 1. 写入一段简短对话
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d "{
  \"session_id\": \"demo-001\", \"app_id\": \"default\", \"project_id\": \"default\",
  \"messages\": [
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $TS, \"content\": \"我习惯把车内空调调到 22 度。\"},
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+10000)), \"content\": \"请记住这个温度，下次开车提醒我。\"}
  ]}"

# 2. 会话结束时 flush，处理待抽取消息
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'

# 3. 检索记忆（仅配 [llm] 时用 keyword；已配置 [embedding] 可改用默认的 hybrid）
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' \
  -d '{"user_id":"alice","app_id":"default","project_id":"default",
       "query":"空调温度","method":"keyword","top_k":5}'
```

返回结果应包含 Alice 偏好 22°C 空调温度的记忆（若索引仍在后台更新，稍等几秒重试即可）。打开 `~/.everos` 可以直接查看生成的 Markdown 文件；完整响应示例见 [QUICKSTART.md](QUICKSTART.md)（英文）。

<details>
<summary>可选：处理多模态文件（图片、PDF、音频与 Office 文档）</summary>

```bash
pip install 'everos[multimodal]'             # 通过 cairosvg 增加 SVG 支持
brew install --cask libreoffice              # macOS；Debian/Ubuntu：sudo apt-get install -y libreoffice
```

然后在 `~/.everos/everos.toml` 中配置 `[multimodal]`。LibreOffice 仅用于 Office 文档（`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`），`soffice` 会先将其转为 PDF；未安装时上传 Office 文件会返回 HTTP 415，PDF、图片、音频、HTML 与邮件不受影响。详见 [docs/multimodal.md](docs/multimodal.md)（英文）。

</details>

## 评测

| 评测 | 题量 | 准确率 | 答题模型 |
| --- | --- | --- | --- |
| [LoCoMo](benchmarks/locomo.zh.md) | 1,540 | **94.61%**\* | `openai/gpt-4.1-mini` |
| LongMemEval | 500 | **94.00%** | `google/gemini-3.6-flash` |
| EverMemBench | 2,400 | **66.67%** | `google/gemini-3-flash-preview` |
| SubtleMemory | 1,522 | **71.75%** | `openai/gpt-5.4` |

\* **LoCoMo 准确率**为已发表 `gpt-4.1-mini` 配置下三次 `agentic` 运行的最佳成绩，其中审计确认存在争议的 99 道题按修正后的参考答案重新判分（[查看各模型配置对比](benchmarks/locomo.zh.md)）。LongMemEval、EverMemBench 与 SubtleMemory 使用的抽取和决策模型配置见 [benchmarks/README.zh.md](benchmarks/README.zh.md)。

**检索耗时**（单独测量，不含最终答题生成时间）：`hybrid` 中位耗时 **0.27 秒**，表中 94.61% 对应的 `agentic` 配置中位耗时 **6.7 秒**。

[评测复现指南](benchmarks/README.zh.md) · [吞吐量测试](benchmarks/throughput.zh.md)

## 生态

### 接入你的 Agent

<img src="https://github.com/user-attachments/assets/b8ce998a-b3ef-4fc9-a788-b69f956f212e" alt="一份记忆，接入所有 Agent：Claude Code、Claude Desktop、Codex、Cursor、Devin、OpenCode、Kimi Code、DeepSeek Harness、Hermes、OpenClaw、Dify、Raven、WorkBuddy、Lody、MiniMax Code 共享同一个 EverOS 记忆层" width="100%">

EverOS 可接入主流编程 Agent、MCP 客户端与工作流平台，并已内置于 [Raven](https://github.com/EverMind-AI/Raven)。从下方选择集成指南，或浏览 [EverMind-AI/plugins](https://github.com/EverMind-AI/plugins)。

<table>
<tr>
<td><strong>MCP 客户端</strong><br><sub>Claude Code、Codex、Claude Desktop、Cursor</sub></td>
<td>官方 <a href="https://github.com/EverMind-AI/EverOS-MCP"><code>everos-mcp</code></a> 服务（通过 <code>uvx everos-mcp</code> 以 stdio 接入）。详见 <a href="docs/mcp.md">MCP 接入指南</a>。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/deepseek-ai/DeepSeek-Harness">DeepSeek Harness</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/dsh">DSH 插件</a>，让 DeepSeek Harness Agent 具备长期记忆能力。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/NousResearch/hermes-agent">Hermes Agent</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/hermes">Hermes 插件</a>，为 Hermes 会话提供跨轮次持久记忆。</td>
</tr>
<tr>
<td><strong><a href="https://docs.openclaw.ai">OpenClaw</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/openclaw">OpenClaw 插件</a>，自动管理召回、写入与会话记忆生命周期。</td>
</tr>
<tr>
<td><strong><a href="https://dify.ai">Dify</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/dify">自托管版</a>与<a href="https://github.com/EverMind-AI/plugins/tree/main/dify_cloud">云端版</a>工具，在工作流和 Agent 中显式检索与写入记忆。</td>
</tr>
</table>

### 发布伙伴

EverOS 与内置 EverOS 记忆的 Agent Harness [Raven](https://github.com/EverMind-AI/Raven) 已与以下伙伴在 X 联合发布。点击海报查看发布公告。

<table>
<tr>
<td width="33%" valign="top">

[![EverMind × Lody：换 Agent，记忆不丢](https://github.com/user-attachments/assets/c63caf2b-128b-4025-9f8a-2977e0bb1d47)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody**

在 Lody 中切换不同编程 Agent，上下文始终跟随。

[公告](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="33%" valign="top">

[![EverOS 记忆已支持 OpenClaw 2.0](https://github.com/user-attachments/assets/a0a654c9-8cdd-46a7-80a5-6eaf3fd580b6)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0**

首日支持：每次回复前自动召回，每轮对话后自动写入。

[公告](https://x.com/evermind/status/2094693219695255703) · [安装指南](https://github.com/EverMind-AI/plugins/tree/main/openclaw)

</td>
<td width="33%" valign="top">

[![EverMind × Dify：为每个 Dify 工作流提供长期记忆](https://github.com/user-attachments/assets/df85be9a-bdc5-4a0c-9c05-a1c39a9f0c72)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify**

为自托管与云端 Dify 工作流提供长期记忆。

[公告](https://x.com/evermind/status/2092916532045394307) · [自托管](https://github.com/EverMind-AI/plugins/tree/main/dify) · [云端](https://github.com/EverMind-AI/plugins/tree/main/dify_cloud)

</td>
</tr>
<tr>
<td width="33%" valign="top">

[![EverMind × Kimi Code：Kimi Code 有了共享记忆](https://github.com/user-attachments/assets/fbb6dc12-8010-48d6-afc6-fae778b0b06c)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code**

一句提示词完成接入，直接复用其他 Agent 沉淀的上下文。

[公告](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
<td width="33%" valign="top">

[![Raven × MiroMind：学到的会记住，不知道的会去追问](https://github.com/user-attachments/assets/7f07c24b-c506-4683-bb05-3803b816d576)](https://x.com/evermind/status/2079915753260888445)

**Raven × MiroMind**

在 Raven 中结合 EverOS 持久记忆与 MiroThinker 深度研究。

[公告](https://x.com/evermind/status/2079915753260888445) · [Raven](https://github.com/EverMind-AI/Raven)

</td>
<td width="33%" valign="top">

[![Raven × MiniMax：MiniMax 提供模型能力，Raven 负责记忆与进化](https://github.com/user-attachments/assets/8628cccf-ff9e-4978-9822-d2ee1893708d)](https://x.com/evermind/status/2078090621123002384)

**Raven × MiniMax**

MiniMax M3 已接入 Raven，面向长程 Agent 任务。

[公告](https://x.com/evermind/status/2078090621123002384) · [Raven](https://github.com/EverMind-AI/Raven)

</td>
</tr>
</table>

## 使用场景

看看开发者与社区正在用 EverOS 构建哪些应用与工作流。完整案例列表及仓库内置示例见 [docs/use-cases.md](docs/use-cases.md)。

<table>
<tr>
<td width="50%" valign="top">

[![面向智能眼镜的 AIUI 运动助手](https://github.com/user-attachments/assets/7a8e6bca-6a12-4284-aa57-2f59fed7a6a2)](https://github.com/EasonZhu1997/AIUI-Sports-Agents)

#### AIUI Sports Agents

面向智能眼镜的运动助手，覆盖跑步、骑行与室内划船，并提供用于运动总结的可选记忆后端接口。

[代码](https://github.com/EasonZhu1997/AIUI-Sports-Agents)

</td>
<td width="50%" valign="top">

[![Reunite：用 EverOS 寻找失散亲人线索](https://github.com/user-attachments/assets/840470d7-a838-4c05-8685-dd797d4e9cdf)](https://evermind.ai/usecase_reunite)

#### Reunite —— 用 EverOS 找回连接

父母描述记忆中的线索，孩子描述残留的回忆；Reunite 利用语义记忆发掘跨时空关联。

[了解更多](https://evermind.ai/usecase_reunite)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![Hive Orchestrator](https://github.com/user-attachments/assets/7282b38b-56bf-4356-aa7b-06a845e7683d)](https://github.com/tt-a1i/hive)

#### Hive Orchestrator

面向命令行编程 Agent 的浏览器原生编排平台，让 Claude Code、Codex、Gemini 与 OpenCode 以真实 PTY 进程协作。

[代码](https://github.com/tt-a1i/hive)

</td>
<td width="50%" valign="top">

[![Earth Online 记忆游戏](https://github.com/user-attachments/assets/f30617a1-adc0-4271-bc0e-c3a0b28cb903)](https://github.com/xunyud/Earth-Online)

#### Earth Online 记忆游戏

具备长期记忆的效率游戏，将日常计划转化为持续成长的任务日志。

[代码](https://github.com/xunyud/Earth-Online)

</td>
</tr>
</table>

### 端侧多用户场景

**一台设备，多位用户。** 当共享设备通过声纹区分说话人并补充环境上下文时，EverOS 可按用户隔离保存与召回记忆（端侧写入协议见 [docs/device-assistant.md](docs/device-assistant.md)）。

<table>
<tr>
<td width="28%"><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-cockpit.png" alt="智能座舱" width="100%"></a></td>
<td valign="middle"><p><strong>智能座舱</strong> · “这样就挺舒服。”</p>
记住这位驾驶员刚调好的 22°C 空调温度，下次上车时询问是否沿用。</td>
</tr>
<tr>
<td width="28%"><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-glasses.png" alt="智能眼镜" width="100%"></a></td>
<td valign="middle"><p><strong>智能眼镜</strong> · “车停这儿。”</p>
保存车位号与照片，返回找车时一并调出。</td>
</tr>
<tr>
<td width="28%"><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-pc.png" alt="笔记本电脑" width="100%"></a></td>
<td valign="middle"><p><strong>笔记本电脑</strong> · “明天接着看。”</p>
记住正在浏览的演示文稿与页码，次日提示从原处继续。</td>
</tr>
<tr>
<td width="28%"><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-robot.png" alt="桌面机械臂" width="100%"></a></td>
<td valign="middle"><p><strong>桌面机械臂</strong> · “杯子放这儿。”</p>
记住手指所指的位置，下次放杯子前先预览落点。</td>
</tr>
</table>

[浏览器交互体验](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [观看 42 秒演示](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [端侧助手写入规范](docs/device-assistant.md)

*注：浏览器演示刷新即重置，不会向 EverOS 写入数据，也不会控制真实硬件。*

<details>
<summary>在本地接麦克风测试真实的语音持久化记忆</summary>

可在本地运行参考应用 [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) 并连接 EverOS 进行持久化读写测试。该应用在本地完成声纹匹配，并在匹配不明确时跳过读写；生产环境仍需独立完成身份认证与权限控制。

</details>

## 文档

- [QUICKSTART.md](QUICKSTART.md) — 完整快速入门与响应示例（英文）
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

## EverMind 更多项目

EverMind 将记忆研究、评测基准与生产级运行时连接为完整的开源技术栈。

<table>
<tr>
<th colspan="2">产品</th>
</tr>
<tr>
<td><strong>EverOS</strong>（本仓库）</td>
<td>本地优先、Markdown 原生的 Agent 与设备长期记忆运行时。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>以记忆为核心的自进化 Agent Harness，具备主动性、上下文控制与技能进化能力。</td>
</tr>
<tr>
<th colspan="2">研究与评测</th>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>将分散的 Agent Skill 整理为可检索语料库，并提供检索与评测工具。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>为 EverOS 提供无状态的提取、排序、解析与记忆算法。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>基于超图的分层记忆架构，用于由粗到细的长期对话检索。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>面向可扩展潜在记忆与一亿 Token 上下文的 Memory Sparse Attention。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>从事实召回、应用推理和个性化泛化三个层面评测记忆系统。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>纵向评测 Agent 自进化、迁移效率、错误规避和技能使用能力。</td>
</tr>
</table>

## 参与贡献

欢迎参与记忆算法、评测覆盖、生态集成、文档与问题修复等各类贡献。可先浏览 [Issues](https://github.com/EverMind-AI/EverOS/issues) 寻找切入点，提交 PR 前请查阅 [CONTRIBUTING.md](CONTRIBUTING.md)。

### 本地开发

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # 创建 ./.venv 并安装依赖
uv run everos init        # 在 ~/.everos/everos.toml 中配置百炼 DashScope API Key
uv run everos --help
make test
```

如需交流项目动态、开展合作或分享基于 EverOS 构建的作品，可在 X 上联系维护者 [@ElliotChen](https://x.com/ElliotChen)，或在 GitHub 上联系 [@cyfyifanchen](https://github.com/cyfyifanchen)。

### 代码贡献者

[![EverOS Contributors](https://contrib.rocks/image?repo=EverMind-AI/EverOS)](https://github.com/EverMind-AI/EverOS/graphs/contributors)

### 许可证

[Apache License 2.0](LICENSE) — 第三方归属说明见 [NOTICE](NOTICE)。

### 引用

如果在研究中使用了 EverOS，请参考 [CITATION.md](CITATION.md)。
