<div align="center" id="readme-top">

![EverOS 让 AI Agent 跨会话保留记忆](https://github.com/user-attachments/assets/cd7583ae-af6a-4347-b6c4-47848e136a9b)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a>
</p>

[官网](https://evermind.ai) · [文档](https://docs.evermind.ai) · [博客](https://evermind.ai/blogs) · [English](README.md)

<br>

<a href="#发布伙伴"><img src="https://github.com/user-attachments/assets/ff0f2591-0e65-4244-b7b2-a65843ecf346" alt="发布伙伴：Lody、OpenClaw、Dify、MiroMind、MiniMax、Kimi Code" width="100%"></a>

</div>

**EverOS 是面向 AI Agent 和智能设备的开源记忆系统。**

驾驶员把空调调到 22°C，说了句“这样就挺舒服”。下次他上车，助手可以问“还调到 22°C 吗？”换个人开车，助手就查另一份偏好。

开发者可以通过同一套 API 写入和检索记忆，在本地用 Markdown 查看、纠正和迁移数据。

[快速开始](#快速开始) · [企业场景](#企业场景) · [LoCoMo 94.61% · 重判](#评测)

<br>

<details>
  <summary><kbd>目录</kbd></summary>

<br>

- [企业场景](#企业场景)
- [开发者体验](#开发者体验)
- [快速开始](#快速开始)
- [评测](#评测)
- [生态](#生态)
  - [接入你的 Agent](#接入你的-agent)
  - [发布伙伴](#发布伙伴)
- [使用场景](#使用场景)
- [文档](#文档)
- [EverMind 更多项目](#evermind-更多项目)
- [参与贡献](#参与贡献)

<br>

</details>


## 企业场景

### 语音、声纹与 EverOS

“这里”可能是桌面上的位置，也可能是文稿中的某一页。**语音**表达意图，**声纹**帮助区分说话人，**设备**提供当时的状态。应用把这些信息整理成一条带用户 ID 的记忆，交给 **EverOS** 保存，下一次再按用户检索。

[体验四种设备](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [观看 42 秒演示](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

<table>
<tr>
<td width="50%" valign="top">
<strong>具身智能 · 桌面机械臂</strong><br>
<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-robot.png" alt="具身智能 · 桌面机械臂" width="100%"></a><br>
<em>“我的杯子放这儿。”</em> 把手指指向的桌面区域和说话人关联。下次放杯子前，先预览这个人选的位置。
</td>
<td width="50%" valign="top">
<strong>穿戴设备 · 智能眼镜</strong><br>
<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-glasses.png" alt="穿戴设备 · 智能眼镜" width="100%"></a><br>
<em>“记一下车停在哪儿。”</em> 保存楼层、车位号和可选照片。回来找车时，一起调出位置和现场照片。
</td>
</tr>
<tr>
<td width="50%" valign="top">
<strong>智能座舱</strong><br>
<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-cockpit.png" alt="智能座舱" width="100%"></a><br>
<em>“这样就挺舒服。”</em> 读取这句话说出口时的空调设定值。下次按驾驶员查找偏好，再确认是否调温。
</td>
<td width="50%" valign="top">
<strong>笔记本电脑</strong><br>
<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-pc.png" alt="笔记本电脑" width="100%"></a><br>
<em>“明天从这儿接着看。”</em> 记录当前演示文稿和页码。第二天打开电脑时，提示从哪份文件的哪一页继续。
</td>
</tr>
</table>

四个设备演示在浏览器标签页内模拟记忆，刷新后清空，不写入 EverOS，也不控制硬件。要验证真实读写，可在本机运行 [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) 并连接 EverOS。这个参考应用在本地匹配声纹，无法确定说话人时跳过读写。企业接入时还需独立完成身份认证和访问授权。

## 开发者体验

先用一个已知用户 ID 验证记忆读写，再接入语音和设备。下面的示例从座舱应用已经知道 Alice 偏好 22°C 开始。

1. **写入**。用 `sender_id` 标记发言人，调用 `/api/v2/memory/add` 写入带温度的对话。
2. **结束会话**。调用 `/api/v2/memory/flush` 处理剩余消息。
3. **跨会话检索**。调用 `/api/v2/memory/search`，把同一 ID 传给 `user_id`，保持应用和项目范围一致。

### 本地开发与调试

- **看得见，也能改。** EverOS 将对话、文件和 Agent 执行记录整理成 Markdown。你可以查看差异、用 Git 管理版本，或直接修正过时的信息。
- **本地检索。** EverOS 用 SQLite 和 LanceDB 维护索引。修改文件后，后台监听器会同步索引。关键词搜索无需配置嵌入模型。
- **区分个人偏好和任务经验。** 应用可以分别检索用户偏好和 Agent 过去的操作经验，并按项目限定检索范围。
- **持续整理。** 后台反思任务可以合并相关经历、更新用户画像和技能。知识库页面保留来源，方便追溯。

记忆文件和索引保存在本机。下方示例使用云端模型，处理内容时会向配置的模型服务发送数据。

## 快速开始

安装后可先运行 `everos demo --plain` 体验示例，无需 API Key。要写入和检索自己的消息，请按下面的步骤配置模型。

需要 Python 3.12+ 和一个[阿里云百炼 DashScope API Key](https://bailian.console.aliyun.com/)（华北 2 北京地域）。

### 1. 安装与配置

```bash
pip install everos        # 或：uv pip install everos
everos init               # 创建 ~/.everos/everos.toml 和 ome.toml
```

在 `~/.everos/everos.toml` 里把同一个百炼 Key 填进下列三个配置段：

```toml
[llm]
model = "qwen-plus"
api_key = "<DASHSCOPE_API_KEY>"
base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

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

下表列出各配置段的用途。百炼配置和初始化模板是两套可选方案。

| 配置段 | 解锁能力 | 百炼推荐 | 初始化默认值 |
| --- | --- | --- | --- |
| `[llm]` | 写入、flush、Markdown 存储、keyword 检索 | `qwen-plus` | `openai/gpt-4.1-mini` |
| `[llm.decider]`（可选） | `llm_multiround` 检索的决策模型；留空时由 `[llm]` 决策 | — | 默认未启用独立配置，继承 `[llm]` |
| `+ [embedding]` | vector / user-hybrid 检索、reflection、skill extraction | `text-embedding-v4` | `Qwen/Qwen3-Embedding-4B` |
| `+ [rerank]` | agentic search、agent-hybrid 检索、Knowledge Wiki | `gte-rerank-v2` | `Qwen/Qwen3-Reranker-4B` |
| `+ [multimodal]` | 图片、PDF、音频、Office 文件（见[下文](#多模态文件)） | — | `google/gemini-3.8-flash` |

评测使用独立的配置文件。各数据集使用的抽取、决策和回答模型见[评测配置](benchmarks/README.zh.md)。

[LoCoMo 结果总表](benchmarks/locomo.zh.md#各模型和检索方式的分数与耗时)对比了其他模型。共享
DashScope host 支持北京地域的 Key，生产环境可换成对应地域与业务空间的专属 host。更换 memory root 用
`everos init --root <path>`，后续命令传入同一个 `--root`。

### 2. 启动服务

```bash
everos server start
curl http://127.0.0.1:8000/health   # 在第二个 terminal 执行，确认 "status":"ok"
```

`/health` 会列出已配置的能力，上面的百炼配置下 `llm`、`embed`、`rerank` 都可用；请求未配置的能力会返回 HTTP 422。

### 3. 写入并搜索第一条记忆

业务接口位于 `/api/v2`；`/api/v1` 是兼容用的 legacy alias，未来可能移除。

```bash
TS=$(($(date +%s)*1000))

# 写入一段很小的 conversation
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d "{
  \"session_id\": \"demo-001\", \"app_id\": \"default\", \"project_id\": \"default\",
  \"messages\": [
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $TS, \"content\": \"I prefer a cabin temperature of 22 degrees Celsius.\"},
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+10000)), \"content\": \"Please remember that temperature for my next drive.\"}
  ]}"

# session 结束时 flush
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'

# 搜索回来；完整百炼配置可直接用 hybrid（也是默认值）
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' \
  -d '{"user_id":"alice","app_id":"default","project_id":"default",
       "query":"cabin temperature","method":"hybrid","top_k":5}'
```

搜索结果应提到 Alice 偏好的座舱温度为 22°C。如果索引尚未更新，请稍等几秒再搜索。打开 `~/.everos` 可以查看生成的 Markdown 文件。详见[快速入门](QUICKSTART.md)。

### 多模态文件

```bash
pip install 'everos[multimodal]'             # 增加通过 cairosvg 的 SVG 支持
brew install --cask libreoffice              # macOS；Debian/Ubuntu：sudo apt-get install -y libreoffice
```

然后配置 `[multimodal]`。LibreOffice 只用于 Office 文件：`soffice` 会先把 `.doc` / `.docx` /
`.ppt` / `.pptx` / `.xls` / `.xlsx` 转成 PDF。没有它时 Office 上传返回 HTTP 415，PDF、图片、音频、
HTML、email 不受影响。

### 贡献者开发

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # creates ./.venv and installs deps
uv run everos init        # 把一个百炼 DashScope Key 配置到 ~/.everos/everos.toml
uv run everos --help
make test
```

<br>
<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>

## 评测

| 评测 | 题量 | 准确率 | 答题模型 |
|---|---|---|---|
| [LoCoMo](benchmarks/locomo.zh.md) | 1,540 | **94.61%**\* | `openai/gpt-4.1-mini` |
| LongMemEval | 500 | **94.00%** | `google/gemini-3.6-flash` |
| EverMemBench | 2,400 | **66.67%** | `google/gemini-3-flash-preview` |
| SubtleMemory | 1,522 | **71.75%** | `openai/gpt-5.4` |

\* **LoCoMo 准确率**采用 `gpt-4.1-mini` 配置下三次 `agentic` 运行的最佳成绩。审计发现的 99 道争议题按修正后的参考答案重新判分。不同模型组合的结果见[逐项结果](benchmarks/locomo.zh.md)。

**检索耗时**单独测量。`hybrid` 检索的中位耗时为 **0.27 秒**，表中 94.61% 对应的 `agentic` 检索中位耗时为 **6.7 秒**。两者均不含生成最终答案的时间。

[评测复现指南](benchmarks/README.zh.md) · [吞吐量测试](benchmarks/throughput.zh.md)

## 生态

### 接入你的 Agent

<img src="https://github.com/user-attachments/assets/b8ce998a-b3ef-4fc9-a788-b69f956f212e" alt="一份记忆，接入所有 Agent：Claude Code、Claude Desktop、Codex、Cursor、Devin、OpenCode、Kimi Code、DeepSeek Harness、Hermes、OpenClaw、Raven、WorkBuddy、Lody、MiniMax Code 共享同一个 EverOS 记忆层" width="100%">

EverOS 为下列 Agent 与工作流平台提供持久记忆，并已内置于 [Raven](https://github.com/EverMind-AI/Raven)。选择一个
集成即可查看安装指南。

<table>
<tr>
<td><strong><a href="https://github.com/deepseek-ai/DeepSeek-Harness">DeepSeek Harness</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/dsh">DSH 插件</a>，让 DeepSeek Harness Agent 使用长期记忆。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/NousResearch/hermes-agent">Hermes Agent</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/hermes">Hermes 插件</a>，为 Hermes 会话提供持久记忆。</td>
</tr>
<tr>
<td><strong><a href="https://docs.openclaw.ai">OpenClaw</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/openclaw">OpenClaw 插件</a>，自动管理召回、写入与会话记忆生命周期。</td>
</tr>
<tr>
<td><strong><a href="https://dify.ai">Dify</a></strong></td>
<td><a href="https://github.com/EverMind-AI/plugins/tree/main/dify">本地版</a>与<a href="https://github.com/EverMind-AI/plugins/tree/main/dify_cloud">云端版</a>工具，在工作流和 Agent 中显式搜索与写入记忆。</td>
</tr>
</table>

### 发布伙伴

EverOS 与 Raven 已和下列伙伴在 X 上联合发布。点击海报即可查看发布推文。

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody：换 Agent，记忆不丢](https://github.com/user-attachments/assets/c63caf2b-128b-4025-9f8a-2977e0bb1d47)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

换 Agent，记忆不丢：在 Lody 里切换不同编程 Agent，上下文一直跟着你。

[发布推文](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![EverOS 记忆已支持 OpenClaw 2.0](https://github.com/user-attachments/assets/a0a654c9-8cdd-46a7-80a5-6eaf3fd580b6)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

OpenClaw 2.0 首日即可接入 EverOS 记忆：每次回复前召回，每轮对话后写入。

[发布推文](https://x.com/evermind/status/2094693219695255703) · [安装指南](https://github.com/EverMind-AI/plugins/tree/main/openclaw)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify：为每个 Dify 工作流提供长期记忆](https://github.com/user-attachments/assets/df85be9a-bdc5-4a0c-9c05-a1c39a9f0c72)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

为每个 Dify 工作流提供长期记忆，支持自托管和云端。

[发布推文](https://x.com/evermind/status/2092916532045394307) · [自托管插件](https://github.com/EverMind-AI/plugins/tree/main/dify) · [云端插件](https://github.com/EverMind-AI/plugins/tree/main/dify_cloud)

</td>
<td width="50%" valign="top">

[![Raven × MiroMind：学到的会记住，不知道的会去追问](https://github.com/user-attachments/assets/7f07c24b-c506-4683-bb05-3803b816d576)](https://x.com/evermind/status/2079915753260888445)

#### Raven × MiroMind

Raven 把 EverOS 持久记忆与 MiroThinker 深度研究结合在一起。

[发布推文](https://x.com/evermind/status/2079915753260888445) · [Raven](https://github.com/EverMind-AI/Raven)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![Raven × MiniMax：MiniMax 提供模型能力，Raven 负责记忆与进化](https://github.com/user-attachments/assets/8628cccf-ff9e-4978-9822-d2ee1893708d)](https://x.com/evermind/status/2078090621123002384)

#### Raven × MiniMax

MiniMax M3 已可在 Raven 中运行，面向长程 Agent 任务。

[发布推文](https://x.com/evermind/status/2078090621123002384) · [Raven](https://github.com/EverMind-AI/Raven)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code：Kimi Code 有了共享记忆](https://github.com/user-attachments/assets/fbb6dc12-8010-48d6-afc6-fae778b0b06c)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Kimi Code 有了共享记忆：一句提示词完成配置，就能复用其他 Agent 已经掌握的上下文。

[发布推文](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## 使用场景

现在你已经完成了第一个成功的 EverOS moment，可以继续看看大家如何把持久记忆
用在 agents、apps 和社区集成里。

<table>
<tr>
<td width="50%" valign="top">

[![AIUI Sports Agents for Smart Glasses](https://github.com/user-attachments/assets/7a8e6bca-6a12-4284-aa57-2f59fed7a6a2)](https://github.com/EasonZhu1997/AIUI-Sports-Agents)

#### AIUI Sports Agents

面向智能眼镜的运动 agents，覆盖跑步、骑行和室内划船。AISmartRun 提供用于跑后总结的可选记忆后端接口；接入 EverOS 需要单独配置后端服务。

[代码](https://github.com/EasonZhu1997/AIUI-Sports-Agents)

</td>
<td width="50%" valign="top">

[![banner-gif](https://github.com/user-attachments/assets/840470d7-a838-4c05-8685-dd797d4e9cdf)](https://evermind.ai/usecase_reunite)

#### Reunite - 用 EverOS 找回连接

父母描述他们记得的线索，孩子描述他们残留的回忆。Reunite 使用语义记忆来浮现这些连接。

[了解更多](https://evermind.ai/usecase_reunite)

</td>
</tr>

<tr>
<td width="50%" valign="top">

![banner-gif](https://github.com/user-attachments/assets/650b901b-c9ba-4001-bac7-626b009df830)

#### 接入 EverOS 的 Rokid AI 助手

在 Rokid Glasses 中连接 EverOS，为你的智能活动启用长期记忆。

即将推出

</td>
<td width="50%" valign="top">

[![banner-gif](https://github.com/user-attachments/assets/f30617a1-adc0-4271-bc0e-c3a0b28cb903)](https://github.com/xunyud/Earth-Online)

#### Earth Online 记忆游戏

Earth Online 是一款 memory-aware productivity game，把日常计划变成一个持续生长的 quest log。

[代码](https://github.com/xunyud/Earth-Online)

</td>
</tr>
</table>

更多使用场景（包括本仓库内置的示例）见 [docs/use-cases.md](docs/use-cases.md)。

<br>
<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>

## 文档

- [docs/how-memory-works.md](docs/how-memory-works.md) - Markdown、SQLite、LanceDB 与 recall flow
- [docs/use-cases.md](docs/use-cases.md) - 完整使用场景 gallery 和集成示例
- [benchmarks/README.zh.md](benchmarks/README.zh.md) - 运行 LoCoMo、LongMemEval、EverMemBench 和 SubtleMemory：数据、key、冒烟测试、已发表结果
- [docs/engineering.md](docs/engineering.md) - 贡献者工程参考:构建、测试、CI 与规范
- [docs/migration-to-1.0.0.md](docs/migration-to-1.0.0.md) - Legacy API 迁移说明
- [CHANGELOG.md](CHANGELOG.md) - 发布记录
- [CONTRIBUTING.md](CONTRIBUTING.md) - 如何贡献

<br>
<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>

## EverMind 更多项目

EverMind 将记忆研究、可直接使用的产品与实际集成连接为一个开源生态。

<table>
<tr>
<th colspan="2">产品</th>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/EverOS">EverOS</a></strong></td>
<td>本地优先、Markdown 原生的 Agent 与用户长期记忆运行时。</td>
</tr>
<tr>
<td><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>以记忆为核心的自进化 Agent Harness，具备主动性、上下文控制与 Skill 进化能力。</td>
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
<td>纵向评测 Agent 自进化、迁移效率、错误规避和 Skill 使用能力。</td>
</tr>
</table>

这些项目共同构成 EverMind 从研究到运行时的完整链路：将方法与评测转化为
可复用的记忆基础设施、产品和 Agent 集成。

<br>
<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>

<br>

## 参与贡献

欢迎为整个仓库贡献：架构方法、benchmark coverage、use-case examples、文档和 bug fixes。
浏览 [Issues](https://github.com/EverMind-AI/EverOS/issues) 找到适合的切入点，
准备好后即可提交 PR。

<br>

> [!TIP]
>
> **欢迎各种形式的贡献** 🎉
>
> 一起让 EverOS 变得更好。代码、文档、benchmark reports、use-case write-ups
> 和 integration examples 都很有价值。也欢迎在社交媒体上分享你的项目，启发更多人。
>
> 你可以在 𝕏 上联系 EverOS maintainer [@ElliotChen](https://x.com/ElliotChen)，
> 或在 GitHub 上联系 [@cyfyifanchen](https://github.com/cyfyifanchen)，获取项目更新、
> 讨论和协作机会。

![divider](https://github.com/user-attachments/assets/2e2bbcc6-e6d8-4227-83c6-0620fc96f761#gh-light-mode-only)
![divider](https://github.com/user-attachments/assets/d57fad08-4f49-4a1c-bdfc-f659a5d86150#gh-dark-mode-only)

### 代码贡献者

[![EverOS Contributors](https://contrib.rocks/image?repo=EverMind-AI/EverOS)](https://github.com/EverMind-AI/EverOS/graphs/contributors)

![divider](https://github.com/user-attachments/assets/2e2bbcc6-e6d8-4227-83c6-0620fc96f761#gh-light-mode-only)
![divider](https://github.com/user-attachments/assets/d57fad08-4f49-4a1c-bdfc-f659a5d86150#gh-dark-mode-only)

### 许可证

[Apache License 2.0](LICENSE) - 第三方归属说明请见 [NOTICE](NOTICE)。

### 引用

如果你在研究中使用 EverOS，请参考 [CITATION.md](CITATION.md)。

<br>

<div align="right">

[![](https://img.shields.io/badge/-Back_to_top-gray?style=flat-square)](#readme-top)

</div>
