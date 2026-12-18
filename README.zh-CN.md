<div align="center" id="readme-top">

![EverOS](docs/everos-banner.svg)

**让 AI 助手记住上次的对话。**

[快速开始](#快速开始) &nbsp; · &nbsp; [企业场景](#企业场景) &nbsp; · &nbsp; [评测](#评测) &nbsp; · &nbsp; [集成](#集成) &nbsp; · &nbsp; [English](README.md)

</div>

EverOS 把对话和任务经验保存为本地 Markdown 文件。你可以通过 API 跨会话检索，也可以直接用编辑器打开文件。

**[LoCoMo 准确率 94.61%](#评测)** · 1,540 道题 · 按修正后的参考答案重判，三次取最佳

## 快速开始

使用 Python 3.12 或更高版本体验本地演示，无需 API Key。

```bash
pip install everos
everos demo --plain
```

要保存自己的记忆，可以阅读[完整安装指南](QUICKSTART.md)，或运行下面的座舱示例。

<details>
<summary>运行 API 示例 · 记住驾驶员偏好的温度</summary>

需要 Python 3.12+ 和一个[阿里云百炼 DashScope API Key](https://bailian.console.aliyun.com/)（华北 2 北京地域）。

#### 1. 配置模型

```bash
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

#### 2. 启动服务

```bash
everos server start
curl http://127.0.0.1:8000/health   # 在第二个 terminal 执行，确认 "status":"ok"
```

`/health` 会列出已配置的能力，上面的百炼配置下 `llm`、`embed`、`rerank` 都可用；请求未配置的能力会返回 HTTP 422。

#### 3. 写入并搜索第一条记忆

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

</details>

## 企业场景

驾驶员把空调调到 **22°C**，说了句“这样就挺舒服”。座舱读取温度，声纹帮助识别说话人，EverOS 按用户 ID 保存偏好。下次上车，助手就能问：“还调到 22°C 吗？”

<table>
<tr>
<td width="50%" valign="top" align="center">
<p><strong>具身智能</strong></p>
<p><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-robot.png" alt="具身智能 · 桌面机械臂" width="100%"></a></p>
机械臂按手势记住杯子的位置。
</td>
<td width="50%" valign="top" align="center">
<p><strong>穿戴设备</strong></p>
<p><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-glasses.png" alt="穿戴设备 · 智能眼镜" width="100%"></a></p>
用智能眼镜找回车位号和照片。
</td>
</tr>
<tr>
<td width="50%" valign="top" align="center">
<p><strong>智能座舱</strong></p>
<p><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-cockpit.png" alt="智能座舱" width="100%"></a></p>
按驾驶员调出温度偏好。
</td>
<td width="50%" valign="top" align="center">
<p><strong>笔记本电脑</strong></p>
<p><a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/device-pc.png" alt="笔记本电脑" width="100%"></a></p>
接着上次的页码看演示文稿。
</td>
</tr>
</table>

[体验四种设备](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [观看 42 秒演示](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

以上为浏览器模拟演示，刷新后重置，不控制硬件或写入 EverOS。

## 开发者体验

**写入、结束会话、检索。** 先用 `/memory/add` 写入对话，结束时调用 `/memory/flush`，下次用同一说话人的 ID 调用 `/memory/search`。三个接口都以 `/api/v2` 开头。

**检查记忆。** 在本机编辑 Markdown 文件，文件监听器会同步更新 SQLite 和 LanceDB 索引。使用托管模型时，待处理内容会发送给相应服务商。

**接入麦克风。** [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) 在本地匹配声纹，匹配不明确时跳过记忆读写。生产环境还需独立认证和授权。

<details>
<summary>模型配置、多模态文件与本地开发</summary>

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

</details>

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

## 集成

[Raven](https://github.com/EverMind-AI/Raven) 已内置 EverOS。其他平台可按下表选择插件。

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

<details>
<summary>发布伙伴 · 六组联合公告</summary>

- **EverMind × Lody** · [发布推文](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)
- **EverOS × OpenClaw 2.0** · [发布推文](https://x.com/evermind/status/2094693219695255703) · [安装指南](https://github.com/EverMind-AI/plugins/tree/main/openclaw)
- **EverMind × Dify** · [发布推文](https://x.com/evermind/status/2092916532045394307) · [自托管插件](https://github.com/EverMind-AI/plugins/tree/main/dify) · [云端插件](https://github.com/EverMind-AI/plugins/tree/main/dify_cloud)
- **Raven × MiroMind** · [发布推文](https://x.com/evermind/status/2079915753260888445) · [Raven](https://github.com/EverMind-AI/Raven)
- **Raven × MiniMax** · [发布推文](https://x.com/evermind/status/2078090621123002384) · [Raven](https://github.com/EverMind-AI/Raven)
- **EverMind × Kimi Code** · [发布推文](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</details>

## 使用场景

<details>
<summary>社区项目 · 四个案例</summary>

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

[Gallery](docs/use-cases.md)

</details>

## 文档

- [docs/how-memory-works.md](docs/how-memory-works.md) - Markdown、SQLite、LanceDB 与 recall flow
- [docs/use-cases.md](docs/use-cases.md) - 完整使用场景 gallery 和集成示例
- [benchmarks/README.zh.md](benchmarks/README.zh.md) - 运行 LoCoMo、LongMemEval、EverMemBench 和 SubtleMemory：数据、key、冒烟测试、已发表结果
- [docs/engineering.md](docs/engineering.md) - 贡献者工程参考:构建、测试、CI 与规范
- [docs/migration-to-1.0.0.md](docs/migration-to-1.0.0.md) - Legacy API 迁移说明
- [CHANGELOG.md](CHANGELOG.md) - 发布记录
- [CONTRIBUTING.md](CONTRIBUTING.md) - 如何贡献

<details>
<summary>EverMind 更多项目</summary>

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

</details>

## 参与贡献

从 [Issues](https://github.com/EverMind-AI/EverOS/issues) 选择一个问题，或提交新的集成示例、评测报告和文档改进。

### 代码贡献者

[![EverOS Contributors](https://contrib.rocks/image?repo=EverMind-AI/EverOS)](https://github.com/EverMind-AI/EverOS/graphs/contributors)

### 许可证

[Apache License 2.0](LICENSE) - 第三方归属说明请见 [NOTICE](NOTICE)。

### 引用

如果你在研究中使用 EverOS，请参考 [CITATION.md](CITATION.md)。

[Website](https://evermind.ai) · [Docs](https://docs.evermind.ai) · [Blog](https://evermind.ai/blogs) · [X](https://x.com/evermind) · [Discord](https://discord.gg/QHQ2YYp7cH) · [Hugging Face](https://huggingface.co/EverMind-AI) · [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67)
