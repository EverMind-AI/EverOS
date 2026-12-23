<div align="center">

![EverOS: 모든 AI 에이전트를 위한 공유·로컬 우선 Markdown 메모리](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <strong>한국어</strong> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub>
</p>

<h2 align="center">오늘 바로 내 에이전트에서 EverOS를 사용하세요.</h2>

<p align="center">
  Claude Code는 Codex에서 내린 결정을 기억하고, OpenClaw는 Hermes의 맥락에서 그대로 이어갑니다.<br>
  내 머신의 일반 편집 가능한 Markdown — <strong>LoCoMo (94.61%)</strong> 및 <strong>LongMemEval (94.00%) #1</strong>.
</p>

</div>

## 시작하기

<details open>
<summary><strong>방법 1 · 에이전트에게 설치 맡기기 (추천)</strong></summary>

<br>

**Claude Code, Codex, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode, WorkBuddy**에 그대로 붙여 넣으세요:

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>방법 2 · 수동 연결 (원커맨드 플러그인 또는 무설치 Cloud MCP)</strong></summary>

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

# Claude Desktop 또는 모든 stdio MCP 클라이언트
uvx everos-mcp
```

**로컬 설치 불필요:** OAuth MCP 클라이언트(Claude, ChatGPT)를 `https://everos-mcp.evermind.ai/mcp`에 바로 연결하세요([Cloud MCP 가이드](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>코딩 에이전트 &amp; IDE</strong></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a> · <a href="../../docs/mcp.md">OpenCode</a> · <a href="../../docs/mcp.md">Kimi Code</a> · <a href="../../docs/mcp.md">MiniMax Code</a> · <a href="../../docs/mcp.md">Devin</a><br><sub><a href="../../docs/mcp.md">MCP</a> 및 <a href="https://github.com/EverMind-AI/EverMe">통합 CLI</a> 지원: Pi, Kilo Code, Qwen Code, Cline CLI, Qoder CLI.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>상시 실행 &amp; 개인용 에이전트</strong></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub><a href="https://everos.evermind.ai">EverOS Cloud</a> 및 <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> 호환: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>워크플로우, SDK &amp; 트레이싱</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify 셀프 호스팅</a> &amp; <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">클라우드</a> · <a href="https://www.convex.dev/components/everos-ai/convex">Convex 컴포넌트</a> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> · <a href="../../examples/langfuse/README.md">Langfuse</a> · <a href="../../examples/memtrace/README.md">MemTrace</a> · <a href="../../plugins/nemo-relay/README.md">NVIDIA NeMo Relay</a></td>
</tr>
</table>

[모든 플러그인 →](../../plugins/README.md) · [에이전트 설정 가이드 →](../../docs/agent-install.md) · [MCP 설정 →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## 내 머신의 일반 Markdown

모든 기억은 읽기 쉬운 `.md` 파일로 `~/.everos/`에 저장됩니다 — 에디터에서 살펴보고, Obsidian에서 탐색하고, Git으로 버전을 관리하는 동안 로컬 SQLite와 LanceDB가 자동으로 동기화됩니다.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # 지속적으로 발전하는 사용자 프로필
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # 일별 대화 기억
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # 재사용 가능한 에이전트 스킬
│   └── knowledge/                       # 공유 지식 및 위키
└── .index/                              # 파생 SQLite + LanceDB (재구축 가능)
```

- **에이전트 간 공유** — `user_id`, `app_id`, `project_id`로 범위를 깔끔하게 격리해 사용자 선호도와 에이전트 스킬을 분리합니다.
- **별도 인프라 불필요** — 디스크상의 Markdown + SQLite + LanceDB만으로 동작하며, MongoDB·Redis·외부 벡터 DB가 필요 없습니다.
- **멀티모달 및 자기 진화** — 텍스트, 이미지, PDF, 오디오, Office 파일을 수집하고, 백그라운드 리플렉션이 시간이 지남에 따라 프로필과 스킬을 정교화합니다.

[스토리지 구조 →](../../docs/storage_layout.md) · [메모리 동작 원리 →](../../docs/how-memory-works.md)

## 벤치마크

<table>
<thead>
<tr>
<th width="300" align="left">벤치마크</th>
<th width="200" align="left">문항 수</th>
<th width="240" align="left">정확도</th>
<th width="460" align="left">응답 모델</th>
</tr>
</thead>
<tbody>
<tr>
<td><a href="https://github.com/snap-research/locomo">LoCoMo</a></td>
<td>1,540</td>
<td><a href="../../benchmarks/locomo.md"><strong>94.61%</strong></a>*</td>
<td><code>openai/gpt-4.1-mini</code></td>
</tr>
<tr>
<td><a href="https://github.com/xiaowu0162/LongMemEval">LongMemEval</a></td>
<td>500</td>
<td><a href="../../benchmarks/configs/longmemeval.toml"><strong>94.00%</strong></a></td>
<td><code>google/gemini-3.6-flash</code></td>
</tr>
<tr>
<td><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></td>
<td>2,400</td>
<td><a href="../../benchmarks/configs/evermembench.toml"><strong>66.67%</strong></a></td>
<td><code>google/gemini-3-flash-preview</code></td>
</tr>
<tr>
<td><a href="https://huggingface.co/datasets/Yummytanmo/SubtleMemory">SubtleMemory</a></td>
<td>1,522</td>
<td><a href="../../benchmarks/configs/subtlememory.toml"><strong>71.75%</strong></a></td>
<td><code>openai/gpt-5.4</code></td>
</tr>
</tbody>
</table>

<sub>* <code>gpt-4.1-mini</code> 기준 <code>agentic</code> 3회 실행 중 최고 점수(전체 구성 기준 최대 <strong>95.78%</strong>). 로컬 검색 지연 시간: 중앙값 <strong>0.27 s</strong>(<code>hybrid</code>), <strong>6.7 s</strong>(<code>agentic</code>).</sub>

[벤치마크 재현 →](../../benchmarks/README.md) · [LoCoMo 구성 비교 →](../../benchmarks/locomo.md) · [처리량 →](../../benchmarks/throughput.md)

## EverOS로 구축하기

**Python 3.12+**와 LLM API 키 하나로 로컬에서 셀프 호스팅하거나(기본값은 [OpenRouter](https://openrouter.ai/keys), 모든 OpenAI 호환 제공자 및 Ollama 지원), [`everos-cloud`](https://pypi.org/project/everos-cloud/)를 사용하세요.

```bash
pip install everos && everos init   # ~/.everos/everos.toml의 [llm] 아래에 api_key 입력
everos server start                 # http://127.0.0.1:8000 (/health)에서 수신 대기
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
<summary>모델 설정, curl 예제 및 멀티모달 설치</summary>

<br>

| 섹션 | 활성화되는 기능 | 템플릿 기본값 |
| --- | --- | --- |
| `[llm]` | 쓰기, Markdown 저장, 키워드 검색 | `openai/gpt-4.1-mini` (OpenRouter) |
| `+ [embedding]` | 하이브리드/벡터 검색, 리플렉션, 스킬 | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Agentic 검색, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | 이미지, PDF, 오디오, Office 문서 | `google/gemini-3.8-flash` (OpenRouter) |

```bash
TS=$(($(date +%s)*1000))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default","messages":[{"sender_id":"alice","role":"user","timestamp":'"$TS"',"content":"I prefer a cabin temperature of 22 degrees Celsius."}]}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' -d '{"user_id":"alice","app_id":"default","project_id":"default","query":"cabin temperature","method":"keyword","top_k":5}'
```

멀티모달 추가 패키지: `pip install 'everos[multimodal]'`(Office 파일에는 LibreOffice 필요, [docs/multimodal.md](../../docs/multimodal.md) 참고).

</details>

[빠른 시작 →](../../QUICKSTART.md) · [API v2 레퍼런스 →](../../docs/api.md) · [멀티모달 문서 →](../../docs/multimodal.md) · [마이그레이션 가이드 →](../../docs/migration-to-1.0.0.md)

## 활용 사례

### 엔터프라이즈 시나리오

성문 회의실, 스마트 콕핏, 1인칭 스마트 글래스, AI PC, 임바디드 로봇을 위한 엣지 영구 기억. 오픈소스 **EverOS Voiceprint + Memory** 레퍼런스 스택은 로컬 3D-Speaker 화자 식별, 1인칭 시각 캡처, 세션 간 워크스페이스 컨텍스트를 격리된 EverOS 메모리와 연결합니다.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v6.webp" alt="EverOS Voiceprint + Memory: 로컬 화자 식별과 사용자별 EverOS 메모리 연동" width="100%"></a>

[Voiceprint 코드 →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [5개 장면 라이브 쇼케이스 →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [라이브 3D 룸 →](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [디바이스 어시스턴트 API →](../../docs/device-assistant.md)

<table>
<tr>
<td width="50%" valign="top">

[![스마트 콕핏](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

**스마트 콕핏** · 로컬 성문으로 운전자를 식별해 공조와 내비게이션 설정을 자동으로 복원합니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

</td>
<td width="50%" valign="top">

[![웨어러블 & 스마트 글래스](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

**웨어러블 &amp; 스마트 글래스** · 1인칭 영상으로 주차 표지판과 시각적 단서를 포착하고 몇 시간 뒤 3D AR 경로를 불러옵니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![AI PC & 노트북](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

**AI PC &amp; 노트북** · 세션 간 워크스페이스 메모리가 다음 날 아침 보던 슬라이드와 열린 할 일을 그대로 이어줍니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
<td width="50%" valign="top">

[![임바디드 AI & 로봇](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

**임바디드 AI &amp; 로봇** · 성문 식별과 공간 메모리로 각 엔지니어가 선호하는 전달 트레이와 이동 경로를 재현합니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
</tr>
</table>

[5개 장면 인터랙티브 쇼케이스 →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [독립 디바이스 보기 →](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42초 영상 →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### 커뮤니티 프로젝트

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI Sports Agents" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>스마트 글래스</code><br>
운동 후 요약을 위한 EverOS 메모리 백엔드를 갖춘 러닝·사이클링·로잉 스마트 글래스 에이전트. <a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">코드 →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite - Find With EverOS" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>공익</code><br>
부모와 자녀의 기억 단서를 시맨틱 메모리로 대조해 일치 가능성을 찾아냅니다. <a href="https://evermind.ai/usecase_reunite">자세히 보기 →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>코딩 에이전트</code><br>
Claude Code, Codex, Gemini, OpenCode가 실제 PTY 프로세스로 협업하는 브라우저 네이티브 하이브 마인드. <a href="https://github.com/tt-a1i/hive">코드 →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online Memory Game" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Memory Game</a></strong> &nbsp;<code>메모리 게임</code><br>
일상의 계획을 살아 움직이는 퀘스트 로그로 바꾸는 기억 기반 생산성 게임. <a href="https://github.com/xunyud/Earth-Online">코드 →</a>
</td>
</tr>
</table>

[전체 활용 사례 갤러리 →](../../docs/use-cases.md)

## 오픈소스 생태계

<table>
<tr><th colspan="2">런타임, 플러그인 및 SDK</th></tr>
<tr><td width="26%"><strong>EverOS</strong> <em>(현재 리포지토리)</em></td><td>에이전트와 디바이스를 위한 로컬 우선·Markdown 네이티브 장기 기억 런타임.</td></tr>
<tr><td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(현재 리포지토리 내)</em></td><td>공식 MCP 서버(<code>uvx everos-mcp</code>) 및 Claude Code, Codex, OpenClaw, Hermes, DSH, NVIDIA NeMo Relay, Dify, Antigravity, VS Code / Copilot CLI용 호스트 플러그인 11종.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>31개 로컬 호스트를 지원하는 통합 CLI(<code>evercli</code>) 및 멀티 에이전트 플러그인 스위트.</td></tr>
<tr><td width="26%"><strong>SDK 및 컴포넌트</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>메모리 우선 능동성과 스킬 진화를 탐구하는 오픈소스 에이전트 하네스.</td></tr>
<tr><th colspan="2">알고리즘, 연구 및 평가</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>EverOS를 구동하는 무상태 추출, 랭킹, 파싱 및 메모리 연산자.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>장기 대화의 coarse-to-fine 검색을 위한 하이퍼그래프 기반 계층형 메모리.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>확장 가능한 잠재 메모리와 1억 토큰 컨텍스트를 위한 Memory Sparse Attention.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>즉시 검색 가능한 큐레이션 에이전트 스킬 코퍼스 및 평가 도구.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>사실 회상, 추론 및 에이전트 자기 진화를 위한 종단 벤치마크.</td></tr>
</table>

### 런칭 파트너

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · 에이전트는 바꿔도 기억은 그대로. ([X](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody))

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · 출시 첫날부터 자동 회상 및 캡처 지원. ([X](https://x.com/evermind/status/2094693219695255703) · [설정](../../plugins/openclaw/README.md))

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · Dify 워크플로우를 위한 장기 기억. ([X](https://x.com/evermind/status/2092916532045394307) · [셀프 호스팅](../../plugins/dify/README.md) · [클라우드](../../plugins/dify_cloud/README.md))

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · 코딩 스택 전반의 공유 메모리. ([X](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code))

</td>
</tr>
</table>

## 커뮤니티

- **Discord:** [커뮤니티 참여하기](https://discord.gg/QHQ2YYp7cH)
- **WeCom:** [EverMind 커뮤니티 그룹](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X:** [@evermind](https://x.com/evermind) · 메인테이너 [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **문서 및 릴리스:** [docs.evermind.ai](https://docs.evermind.ai) · [엔지니어링 가이드](../../docs/engineering.md) · [변경 이력](../../CHANGELOG.md)

### 기여자

EverOS에 기여해 주신 모든 분께 감사드립니다! 참여하고 싶으시다면 [기여 가이드](../../CONTRIBUTING.md)를 확인해 주세요.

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

### 스타 히스토리

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="스타 히스토리 차트" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### 라이선스

Apache 2.0 — 자세한 내용은 [LICENSE](../../LICENSE)를 참고하세요.

<details>
<summary>인용 (BibTeX)</summary>

```bibtex
@misc{everos2026,
  title={EverOS: The Self-Evolving Memory OS for AI Agents},
  author={EverMind AI},
  year={2026},
  url={https://github.com/EverMind-AI/EverOS}
}
```

</details>
