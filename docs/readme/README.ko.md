<div align="center">

![AI 에이전트에 영구적인 기억을 제공하는 EverOS](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">웹사이트</a> · <a href="https://docs.evermind.ai">문서</a> · <a href="https://evermind.ai/blogs">블로그</a>
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <strong>한국어</strong> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub>
</p>

</div>

<br>

**지금 사용 중인 모든 AI 에이전트에 하나의 공유된 로컬 우선 기억을 — 오늘 바로 시작하세요.**

Claude Code는 Cursor에서 내린 결정을 기억하고, Codex는 OpenClaw가 남긴 맥락에서 그대로 이어갑니다. 모든 기억은 내 머신에 일반 텍스트로 편집 가능한 Markdown 파일로 저장되며, **#1 장기 기억 회상 성능**(LoCoMo **94.61%**, 최대 **95.78%** · LongMemEval **94.00%**)으로 뒷받침됩니다.

[오늘 시작하기](#use-everos-in-your-agents-today) · [일반 Markdown](#your-memory-plain-markdown-on-your-machine) · [벤치마크](#benchmarks) · [EverOS로 구축하기](#build-with-everos) · [활용 사례](#use-cases) · [생태계](#open-source-ecosystem) · [커뮤니티](#community--contributing)

<br>

<a id="use-everos-in-your-agents-today"></a>
## 오늘 바로 내 에이전트에서 EverOS 사용하기

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="모든 에이전트를 위한 하나의 기억: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, WorkBuddy, Lody, MiniMax Code가 하나의 EverOS 메모리 레이어를 공유" width="100%">

<br>

**30개 이상의 코딩 에이전트, 개인용 에이전트 호스트, 워크플로우 플랫폼, 관측성(Observability) 스택**을 아우르는 하나의 공유 메모리 레이어로, 로컬 오픈소스 EverOS와 [EverOS Cloud](https://everos.evermind.ai)를 모두 지원합니다.

<details open>
<summary><strong>방법 1 · 에이전트에게 직접 설치와 연동 맡기기 (추천)</strong></summary>

<br>

아래 프롬프트를 **Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI 또는 DeepSeek Harness**에 그대로 붙여 넣으세요:

```text
https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
의 안내에 따라 EverOS를 설치하고 이 에이전트를 공유 장기 기억에 연결해 주세요.

설정을 변경하기 전에 로컬 셀프 호스팅 EverOS와 EverOS Cloud 중 어떤 방식을 쓸지 먼저 확인해 주세요.
API 키는 채팅에 절대 출력하지 마세요. 완료되면 새 세션에서 기억 회상을 검증하는 방법을 알려 주세요.
```

전체 온보딩 안내는 [docs/agent-install.md](../agent-install.md)에서 확인할 수 있습니다.

</details>

<br>

<details>
<summary><strong>방법 2 · 직접 연결하기 (원커맨드 플러그인 또는 무설치 Cloud MCP)</strong></summary>

<br>

```bash
# Claude Code (네이티브 훅 + 스킬)
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex (네이티브 훅)
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code & GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw & LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor, Claude Desktop 또는 기타 stdio MCP 호스트 (docs/mcp.md 참고)
uvx everos-mcp

# WorkBuddy, Devin, Kimi Code, OpenCode, Pi 외 31개 로컬 호스트 (EverMind-AI/EverMe 참고)
npm install -g @everme/cli
```

로컬 설치 없이 바로 쓰고 싶다면 **Claude (Web / Desktop / Mobile)** 또는 **ChatGPT**를 호스팅 OAuth MCP 엔드포인트 `https://everos-mcp.evermind.ai/mcp`에 직접 연결하세요([Cloud MCP 가이드](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>코딩 에이전트 &amp; IDE</strong><br><sub>16개 환경</sub></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../mcp.md">Cursor</a> · <a href="../../plugins/antigravity/README.md">Google Antigravity</a> · <a href="../../plugins/agent-plugin/README.md">VS Code &amp; Copilot CLI</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a><br><sub><a href="../mcp.md">MCP</a> 및 <a href="https://github.com/EverMind-AI/EverMe">통합 CLI</a>로도 지원: Kimi Code, OpenCode, Pi, Devin, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>개인용 &amp; 자율 에이전트</strong><br><sub>16개 호스트</sub></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub><a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> 및 <a href="https://everos.evermind.ai">EverOS 콘솔</a>로도 호환: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>워크플로우, 컴포넌트 &amp; SDK</strong><br><sub>마켓플레이스 정식 등록</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify 셀프 호스팅</a> &amp; <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify 클라우드</a> <em>(Dify Marketplace)</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Convex 컴포넌트</a> <em>(Convex Directory)</em> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> <em>(PyPI)</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>(Python SDK)</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>관측성 &amp; 커뮤니티</strong><br><sub>기본 제공 &amp; 오픈소스</sub></td>
<td><a href="../../examples/langfuse/README.md">Langfuse</a> <em>(네이티브 OpenTelemetry)</em> · <a href="../../examples/memtrace/README.md">MemTrace</a> <em>(실행 그래프 메모리 귀속 추적)</em> · <a href="../use-cases.md">TEN Framework 및 15+ 커뮤니티 프로젝트</a></td>
</tr>
</table>

[전체 플러그인 및 설치 명령어](../../plugins/README.md) · [에이전트 설정 가이드](../agent-install.md) · [MCP 설정](../mcp.md) · [EverOS 콘솔](https://everos.evermind.ai)

<br>

<a id="your-memory-plain-markdown-on-your-machine"></a>
## 내 머신의 일반 Markdown으로 보관되는 기억

대부분의 에이전트 메모리는 블랙박스입니다. 텍스트가 들어가고 불투명한 벡터만 남기 때문에 에이전트가 무엇을 기억하는지 확인하거나 고칠 수 없습니다. EverOS는 실제 `.md` 파일을 `~/.everos/`에 직접 기록합니다. 에디터에서 살펴보고, Obsidian에서 탐색하고, Git으로 이력을 관리하는 동안 SQLite와 LanceDB 인덱스는 자동으로 동기화됩니다.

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

- **모든 에이전트에 걸친 하나의 기억.** 코딩 에이전트, 데스크톱 어시스턴트, 워크플로우 봇을 오가면서도 같은 내용을 반복 설명할 필요가 없습니다. `user_id`, `app_id`, `project_id`로 범위를 깔끔하게 격리해 사용자 선호도와 에이전트 경험을 분리해 유지합니다.

- **Markdown을 단일 진실 공급원(Source of Truth)으로.** 프로필, 일별 에피소드, 학습한 스킬은 모두 일반 `.md` 파일로 디스크에 저장됩니다. diff를 확인하고, Git으로 되돌리거나, 오래된 선호 사항을 직접 수정할 수 있습니다.

- **가벼운 로컬 스택.** Markdown + SQLite + LanceDB가 파일 감시기를 통해 자동으로 동기화되므로 MongoDB, Redis 또는 별도의 외부 벡터 클러스터가 필요하지 않습니다. LLM API 키 하나만 설정하면 키워드 검색을 즉시 사용할 수 있습니다.

- **멀티모달 지원과 지속적인 진화.** 텍스트, 이미지, PDF, 오디오, Office 파일을 하나의 검색 가능한 기억 공간으로 수집할 수 있습니다. 백그라운드 리플렉션 작업이 관련 에피소드를 병합하고, 원본 근거 링크를 유지한 채 프로필과 스킬을 정교화합니다.

기억 파일과 로컬 인덱스는 모두 사용자 머신에 저장됩니다. 호스팅 모델을 설정한 경우에도 모델 처리가 필요한 콘텐츠만 지정한 제공자에게 전송됩니다. 자세한 내용은 [docs/storage_layout.md](../storage_layout.md)와 [docs/how-memory-works.md](../how-memory-works.md)를 참고하세요.

<br>

<a id="benchmarks"></a>
## 벤치마크

일상적인 크로스 에이전트 활용성을 최첨단 장기 기억 회상 성능으로 뒷받침하며, 로컬 스택에서도 1초 미만의 하이브리드 검색을 유지합니다.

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
<td><a href="../../benchmarks/locomo.md">LoCoMo</a></td>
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

\* **LoCoMo 정확도**는 공개된 `gpt-4.1-mini` 구성으로 `agentic` 모드를 3회 실행한 결과 중 최고 점수이며, 쟁점이 있는 99개 문항은 검수된 기준 정답에 따라 재채점했습니다. 전체 모델 구성 기준으로는 `hybrid`가 최대 **94.94%**, `agentic`이 최대 **95.78%** 정확도를 기록합니다([전체 구성 비교](../../benchmarks/locomo.md)). LongMemEval, EverMemBench, SubtleMemory에 사용된 추출 및 결정 모델은 [benchmarks/README.md](../../benchmarks/README.md#results)에 정리되어 있습니다.

**검색 지연 시간**(최종 응답 생성 시간 제외, 별도 측정): `hybrid` 기준 중앙값 **0.27 s**, 94.61%를 기록한 `agentic` 구성 기준 중앙값 **6.7 s**.

[벤치마크 재현 가이드](../../benchmarks/README.md) · [처리량 테스트](../../benchmarks/throughput.md)

<br>

<a id="build-with-everos"></a>
## EverOS로 구축하기

EverOS를 로컬에서 실행하고 HTTP API v2를 통해 나만의 앱, 에이전트, 디바이스에 장기 기억을 직접 통합하세요(관리형 환경에서는 [`everos-cloud`](https://pypi.org/project/everos-cloud/) Python SDK와 [Convex 컴포넌트](https://www.convex.dev/components/everos-ai/convex)도 사용할 수 있습니다).

**Python 3.12+** 및 [OpenRouter API 키](https://openrouter.ai/keys) 하나만 있으면 시작할 수 있습니다.

### 1. 설치 및 설정

```bash
pip install everos        # 또는: uv pip install everos
everos init               # ~/.everos/everos.toml 및 ome.toml 생성
```

`~/.everos/everos.toml`을 열고 `[llm]` 아래에 `api_key`를 입력하세요. 이 키 하나만으로 기억 쓰기, Markdown 저장, 키워드 검색이 활성화되며, 나머지 섹션은 모두 선택 사항입니다.

| 섹션 | 활성화되는 기능 | 템플릿 기본값(제공자) |
| --- | --- | --- |
| `[llm]` | 기억 추가, 플러시(flush), Markdown 저장, 키워드 검색 | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(선택)* | `llm_multiround` 검색용 결정 모델(Decider) | 별도 지정이 없으면 `[llm]` 상속 |
| `+ [embedding]` | 벡터/사용자 하이브리드 검색, 리플렉션, 스킬 추출 | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Agentic 검색, 에이전트 하이브리드 검색, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | 이미지, PDF, 오디오, Office 문서 | `google/gemini-3.8-flash` (OpenRouter) |

- 템플릿에서 `[embedding]`과 `[rerank]`의 기본 제공자는 DeepInfra로 설정되어 있으므로, 해당 기능을 활성화하려면 DeepInfra 키가 필요합니다(또는 `base_url`을 호환되는 다른 제공자로 지정할 수 있습니다).
- 벤치마크 실행 시에는 [데이터셋별 모델 설정](../../benchmarks/README.md#results)을 사용합니다. 대안 구성은 [LoCoMo 비교표](../../benchmarks/locomo.md#results-by-model-and-retrieval-method)를 참고하세요.
- 메모리 저장 경로를 직접 지정하려면 `everos init --root <path>`를 실행하고, 이후 명령에도 동일한 `--root` 옵션을 전달하세요.

### 2. 서버 시작

```bash
everos server start
curl http://127.0.0.1:8000/health   # 두 번째 터미널에서 실행: "status":"ok" 확인
```

`/health`는 현재 활성화된 기능 상태를 반환합니다. `[llm]`만 설정한 경우 `embed`와 `rerank`는 `false`로 유지되며, 해당 기능이 필요한 엔드포인트는 HTTP 422를 반환합니다.

### 3. 첫 번째 기억 추가 및 검색

현재 활성화된 모든 엔드포인트는 `/api/v2` 아래에 있습니다(전체 API 명세는 [docs/api.md](../api.md) 참고, `/api/v1`은 레거시 별칭입니다).

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. 대화 기록 추가
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. 세션 종료 시 flush를 호출하여 영구 Markdown 기억 추출
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. 저장된 기억 검색 (LLM 전용 구성에서는 "keyword" 사용, 기본값은 "hybrid")
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

`~/.everos` 디렉터리를 열어 생성된 Markdown 파일을 직접 확인해 보세요(인덱스가 아직 갱신 중이라면 몇 초 뒤 검색을 다시 실행하세요). 전체 응답 페이로드 예시는 [QUICKSTART.md](../../QUICKSTART.md)에서 확인할 수 있습니다.

<details>
<summary>curl을 선호하시나요? 셸에서 동일한 add → flush → search 흐름 실행하기</summary>

<br>

```bash
TS=$(($(date +%s)*1000))

curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d "{
  \"session_id\": \"demo-001\", \"app_id\": \"default\", \"project_id\": \"default\",
  \"messages\": [
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $TS, \"content\": \"I prefer a cabin temperature of 22 degrees Celsius.\"},
    {\"sender_id\": \"alice\", \"role\": \"user\", \"timestamp\": $((TS+10000)), \"content\": \"Please remember that temperature for my next drive.\"}
  ]}"

curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'

curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' \
  -d '{"user_id":"alice","app_id":"default","project_id":"default",
       "query":"cabin temperature","method":"keyword","top_k":5}'
```

</details>

<br>

<details>
<summary>선택 사항: 멀티모달 파일(이미지, PDF, 오디오, Office 문서)</summary>

<br>

```bash
pip install 'everos[multimodal]'             # cairosvg를 통한 SVG 지원 추가
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

그런 다음 `~/.everos/everos.toml`에서 `[multimodal]`을 설정하세요. LibreOffice는 Office 문서(`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`)를 `soffice`로 먼저 PDF로 변환할 때만 필요하며, 설치되어 있지 않아도 Office 업로드만 HTTP 415를 반환할 뿐 PDF, 이미지, 오디오, HTML, 이메일 업로드는 정상 동작합니다. 자세한 내용은 [docs/multimodal.md](../multimodal.md)를 참고하세요.

</details>

<br>

<a id="use-cases"></a>
## 활용 사례

### 엔터프라이즈 시나리오

EverOS는 일상적인 개인용 에이전트부터 프로덕션 환경의 멀티유저 하드웨어와 엔터프라이즈 배포까지 폭넓게 확장됩니다. 공유 차량, 웨어러블, 노트북, 임바디드 로봇 전반에서 디바이스의 로컬 신원 인식 및 센서 컨텍스트를 EverOS와 결합하여 각 사용자가 독립된 영구 기억을 유지할 수 있습니다([docs/device-assistant.md](../device-assistant.md) 참고).

#### 레퍼런스 구현: EverOS Voiceprint + Memory

EverOS 기반의 엔드투엔드 **Voiceprint + Memory** 레퍼런스 스택을 구축해 오픈소스로 공개했으며, 나머지 하드웨어 트랙별 레퍼런스 구현도 순차적으로 공개할 예정입니다. 같은 공간에 여러 화자가 있더라도 마이크 하나로 로컬 무료 3D-Speaker 성문(voiceprint) 인식이 발화자를 식별하고, Windows, macOS, Linux 환경에서 각 발화 턴을 해당 사용자의 EverOS ID에 바인딩합니다.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Memory: 로컬 화자 식별과 사용자별 EverOS 메모리 연동" width="100%"></a>

[코드](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [라이브 3D 룸](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [릴리스 인수인계 가이드](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [디바이스 어시스턴트 API](../device-assistant.md)

<br>

#### 4가지 주요 하드웨어 배포 시나리오

<table>
<tr>
<td width="50%" valign="top">

[![스마트 콕핏: 공유 차량 성문 메모리 데모](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### 스마트 콕핏 · "딱 이 온도가 좋아요."

성문 기반 사용자 식별과 차량 실내 공조 상태를 연동해, 다음 탑승 시 운전자마다 선호하는 온도를 자동으로 불러옵니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![웨어러블 & 스마트 글래스: 주차 위치 성문 메모리 데모](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### 웨어러블 & 스마트 글래스 · "어디에 주차했는지 기억해 줘."

음성 명령을 카메라 프레임 및 위치 컨텍스트와 결합해 주차 구역과 사진을 함께 저장하고, 사용자가 돌아왔을 때 둘 다 바로 띄워 줍니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![AI PC & 노트북: 슬라이드 작업 이어가기 성문 메모리 데모](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### AI PC & 노트북 · "내일 여기서부터 이어서 하자."

음성 의도와 활성 화면 컨텍스트를 연결해 프레젠테이션 파일과 정확한 슬라이드 번호를 기억하고, 다음 날 아침 매끄럽게 작업을 이어갈 수 있게 합니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![임바디드 AI & 로봇: 머그컵 위치 성문 메모리 데모](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### 임바디드 AI & 로봇 · "내 머그컵은 여기 두는 거야."

화자 식별과 가리키는 제스처, 공간 좌표를 결합해 사람마다 선호하는 지정 위치를 기억한 뒤 머그컵을 제자리에 놓습니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[인터랙티브 브라우저 미리보기](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42초 데모 영상](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [디바이스 어시스턴트 API](../device-assistant.md)

*참고: 브라우저 시뮬레이션은 페이지를 새로고침하면 초기화되며, EverOS에 데이터를 기록하거나 실제 하드웨어를 제어하지 않습니다.*

<details>
<summary>마이크로 로컬에서 영구 음성 메모리 테스트하기</summary>

<br>

[EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) 레퍼런스 앱을 로컬에서 실행해 EverOS와 직접 연동해 볼 수 있습니다. 온디바이스에서 화자를 대조하며 일치 여부가 불확실할 때는 읽기·쓰기를 건너뜁니다. 프로덕션 환경에서는 별도의 사용자 인증과 권한 제어를 반드시 구현해야 합니다.

</details>

<br>

### 커뮤니티 프로젝트

EverOS 커뮤니티가 만든 오픈소스 앱, 워크플로우, 실험적 프로젝트를 살펴보세요. 이 리포지토리에 포함된 예제를 포함한 전체 갤러리는 [docs/use-cases.md](../use-cases.md)에서 확인할 수 있습니다.

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="스마트 글래스용 AIUI Sports Agents" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>스마트 글래스</code><br><br>
러닝, 사이클링, 실내 로잉을 지원하는 스마트 글래스용 스포츠 에이전트입니다. 운동 후 요약을 위한 EverOS 호환 메모리 백엔드 규격을 선택적으로 지원합니다.<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">코드</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite - Find With EverOS" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>공익</code><br><br>
부모와 자녀가 각자 기억하는 단서를 서술하면, Reunite가 시맨틱 메모리를 활용해 일치 가능성이 높은 후보를 찾아 연결해 줍니다.<br><br>
<a href="https://evermind.ai/usecase_reunite">자세히 보기</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>코딩 에이전트</code><br><br>
Claude Code, Codex, Gemini, OpenCode가 실제 PTY 프로세스로 협업하는 브라우저 네이티브 CLI 코딩 에이전트용 하이브 마인드 오케스트레이터입니다.<br><br>
<a href="https://github.com/tt-a1i/hive">코드</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online Memory Game" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Memory Game</a></strong> &nbsp;<code>메모리 게임</code><br><br>
일상의 계획 세우기를 살아 움직이는 퀘스트 로그로 바꿔 주는 기억 기반 생산성 게임입니다.<br><br>
<a href="https://github.com/xunyud/Earth-Online">코드</a>
</td>
</tr>
</table>

<br>

<a id="open-source-ecosystem"></a>
## 오픈소스 생태계

EverOS는 **EverMind 오픈소스 생태계**의 핵심 런타임입니다. 에이전트 플러그인, SDK, 플랫폼 컴포넌트, 메모리 알고리즘, 초장문 컨텍스트 어텐션, 스킬 코퍼스, 종단 평가 벤치마크가 각각의 전문 리포지토리로 구성되어 하나의 엔드투엔드 메모리 스택을 이룹니다.

### EverMind 리포지토리

<table>
<tr>
<th colspan="2">메모리 런타임, 플러그인 및 SDK</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>(현재 리포지토리)</em></td>
<td>에이전트와 디바이스를 위한 로컬 우선·Markdown 네이티브 장기 기억 런타임.</td>
</tr>
<tr>
<td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(현재 리포지토리 내)</em></td>
<td>공식 MCP 서버(<code>uvx everos-mcp</code>) 및 Claude Code, Codex, OpenClaw, Hermes Agent, DeepSeek Harness, Dify, Antigravity, VS Code / Copilot CLI용 호스트 플러그인 10종.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>EverMe와 EverOS 전반에서 31개 로컬 AI 호스트를 지원하는 오픈소스 CLI(<code>evercli</code>) 및 멀티 에이전트 플러그인 스위트.</td>
</tr>
<tr>
<td width="26%"><strong>SDK 및 컴포넌트</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> (PyPI) · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> (<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>) · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>메모리 우선 능동성(proactivity)과 스킬 진화를 탐구하는 오픈소스 에이전트 하네스.</td>
</tr>
<tr>
<th colspan="2">알고리즘, 연구 및 평가</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>EverOS를 구동하는 무상태(stateless) 추출, 랭킹, 파싱 및 메모리 연산자 모음.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>장기 대화의 coarse-to-fine 검색을 지원하는 하이퍼그래프 기반 계층형 메모리.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>확장 가능한 잠재 메모리와 1억 토큰 컨텍스트를 위한 Memory Sparse Attention.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>검색 및 평가 도구가 함께 제공되는, 즉시 검색 가능한 큐레이션 에이전트 스킬 코퍼스.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>메모리 시스템의 사실 회상, 응용 추론, 개인화 일반화 성능을 평가하는 벤치마크.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>에이전트의 자기 진화, 전이 효율, 오류 회피, 스킬 활용 능력을 종단적으로 평가하는 벤치마크.</td>
</tr>
</table>

<br>

### 런칭 파트너

EverMind 및 EverOS와 협력하여 에이전트와 워크플로우에 공유 가능한 영구 기억을 제공하는 공식·오픈소스 생태계 파트너입니다. 각 포스터를 클릭하면 X의 발표 게시물로 이동합니다.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody: 에이전트는 바꿔도, 기억은 그대로.](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

에이전트는 바꿔도 기억은 그대로. 이제 Lody 안의 여러 코딩 에이전트를 오가도 컨텍스트가 끊김 없이 이어집니다.

[발표 게시물](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![OpenClaw 2.0을 위한 EverOS 메모리 지원](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

OpenClaw 2.0 출시 첫날부터 EverOS 메모리 기본 지원: 매 응답 전 자동 회상, 매 턴 이후 자동 캡처를 제공합니다.

[발표 게시물](https://x.com/evermind/status/2094693219695255703) · [설정 가이드](../../plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify: 모든 Dify 워크플로우에 장기 기억을](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

모든 Dify 워크플로우에 장기 기억을 더합니다. 셀프 호스팅과 클라우드 배포를 모두 지원합니다.

[발표 게시물](https://x.com/evermind/status/2092916532045394307) · [셀프 호스팅 플러그인](../../plugins/dify/README.md) · [클라우드 플러그인](../../plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code: 이제 Kimi Code에서도 공유 메모리를](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Kimi Code를 위한 공유 메모리: 프롬프트 한 번의 설정만으로 다른 에이전트가 이미 알고 있는 컨텍스트를 그대로 재사용할 수 있습니다.

[발표 게시물](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## 문서

- [docs/agent-install.md](../agent-install.md) — 로컬 EverOS 및 EverOS Cloud용 에이전트 지원 설정 가이드
- [plugins/README.md](../../plugins/README.md) — 공식 플러그인, 설치 명령어 및 연동 생태계 패키지
- [QUICKSTART.md](../../QUICKSTART.md) — 엔드투엔드 튜토리얼 및 샘플 API 응답
- [docs/api.md](../api.md) — HTTP API v2 전체 레퍼런스
- [docs/storage_layout.md](../storage_layout.md) — 디스크상의 Markdown 트리, 프론트매터 및 인덱스 구조
- [docs/how-memory-works.md](../how-memory-works.md) — Markdown, SQLite, LanceDB 및 회상(recall) 흐름
- [docs/mcp.md](../mcp.md) — `everos-mcp`로 Claude Code, Codex, Claude Desktop, Cursor 연결하기
- [docs/multimodal.md](../multimodal.md) — 이미지, PDF, 오디오, Office 파일 수집 가이드
- [docs/device-assistant.md](../device-assistant.md) — 멀티유저 디바이스 쓰기 경로 및 소유권 규칙
- [docs/use-cases.md](../use-cases.md) — 전체 활용 사례 갤러리 및 연동 예제
- [benchmarks/README.md](../../benchmarks/README.md) — LoCoMo, LongMemEval, EverMemBench, SubtleMemory 결과 재현 가이드
- [docs/engineering.md](../engineering.md) — 기여자용 엔지니어링 레퍼런스: 빌드, 테스트, CI, 컨벤션
- [docs/migration-to-1.0.0.md](../migration-to-1.0.0.md) — 레거시 API 마이그레이션 안내
- [CHANGELOG.md](../../CHANGELOG.md) — 릴리스 노트
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — 기여 방법

<br>

<a id="community--contributing"></a>
## 커뮤니티 및 기여

[Discord](https://discord.gg/QHQ2YYp7cH), [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67), 또는 [X (@evermind)](https://x.com/evermind)에서 커뮤니티에 참여하세요. 메모리 기법, 벤치마크, 연동 통합, 문서화, 버그 수정 등 모든 분야의 기여를 환영합니다. PR을 열기 전에 [Issues](https://github.com/EverMind-AI/EverOS/issues)와 [CONTRIBUTING.md](../../CONTRIBUTING.md)를 확인해 주세요.

논의, 협업 또는 EverOS로 만든 결과물을 공유하고 싶다면 메인테이너 [@ElliotChen](https://x.com/ElliotChen)(X) 또는 [@cyfyifanchen](https://github.com/cyfyifanchen)(GitHub)으로 편하게 연락해 주세요.

### 개발 환경 설정

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # ./.venv 생성 및 의존성 설치
uv run everos init        # ~/.everos/everos.toml에 OpenRouter 키 추가
uv run everos --help
make test
```

### 기여자

EverOS를 함께 만들어 주신 모든 분께 감사드립니다(Git 히스토리 정리 이전의 병합된 PR 이력에서 복원된 초기 기여자분들도 포함됩니다. [실시간 커밋 그래프](https://github.com/EverMind-AI/EverOS/graphs/contributors)).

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

EverOS가 여러분의 에이전트 스택에 도움이 되었다면, 오픈소스 메모리 커뮤니티를 응원하는 의미로 스타를 눌러 주세요.

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="스타 히스토리 차트" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### 라이선스

[Apache License 2.0](../../LICENSE) — 서드파티 라이선스 고지는 [NOTICE](../../NOTICE)를 참고하세요.

### 인용

연구에 EverOS를 활용하는 경우 [CITATION.md](../../CITATION.md)를 참고하세요.
