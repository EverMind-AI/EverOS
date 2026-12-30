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
  디스크 위의 실제 Markdown 파일 — 데이터베이스 블랙박스도, 가상 파일시스템도 아닙니다.<br>
  Apache-2.0 · 31개 에이전트 + 엣지 하드웨어 · <strong>LoCoMo (94.61%)</strong> 및 <strong>LongMemEval (94.00%) #1</strong>.
</p>

</div>

## 시작하기

<details open>
<summary><strong>방법 1 · 에이전트에게 설치 맡기기 (추천)</strong></summary>

<br>

**Claude Code, Codex, Cursor, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode, WorkBuddy**에 그대로 붙여 넣으세요:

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

# Hermes Agent (공식 카탈로그)
hermes plugins install everos

# VS Code & GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# Claude Desktop 또는 모든 stdio MCP 클라이언트
uvx everos-mcp
```

**로컬 MCP 및 스킬:** PyPI `1.8.0`에서는 `everos server start`에 `uvx everos-mcp`로 연결하고, 소스 버전 / `v1.9+`에서는 내장 Streamable HTTP `http://127.0.0.1:8000/mcp`에 직접 연결할 수 있습니다([MCP 설정](../../docs/mcp.md) · [`everos-memory` 스킬](../../skills/everos-memory/SKILL.md)).<br>
**로컬 설치 불필요:** OAuth MCP 클라이언트(Claude, ChatGPT, Raycast 또는 공식 MCP Registry `io.github.EverMind-AI/everos`를 통한 VS Code)를 `https://everos-mcp.evermind.ai/mcp`에 바로 연결하세요([Cloud MCP 가이드](https://docs.evermind.ai/cloud/mcp)).

</details>

<details>
<summary><strong>방법 3 · HTTP API 또는 Python SDK로 구축하기</strong></summary>

<br>

**Python 3.12+**와 LLM API 키 하나로 로컬에서 셀프 호스팅하거나(기본값은 [OpenRouter](https://openrouter.ai/keys), 모든 OpenAI 호환 제공자 및 Ollama 지원), [`everos-cloud`](https://pypi.org/project/everos-cloud/)를 사용하세요.

```bash
pip install everos && everos init   # ~/.everos/everos.toml의 [llm] 아래에 api_key 입력
everos server start                 # http://127.0.0.1:8000 (/health)에서 수신 대기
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
             "content": "I prefer a cabin temperature of 22°C."},
        ],
    }).raise_for_status()
    client.post(f"{API}/flush", json=scope).raise_for_status()
    res = client.post(f"{API}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

고수준 Python SDK(`from everos import EverOS`)를 사용하려면 소스에서 설치하세요([빠른 시작 →](../../QUICKSTART.md#1-install)).

[빠른 시작 →](../../QUICKSTART.md) · [설정 가이드 →](../../docs/configuration.md) · [API v2 레퍼런스 →](../../docs/api.md) · [멀티모달(`everos[multimodal]`) →](../../docs/multimodal.md) · [마이그레이션 가이드 →](../../docs/migration-to-1.0.0.md)

</details>

<br>

<table>
<tr>
<td width="19%" valign="middle"><strong>코딩 에이전트</strong></td>
<td><a href="../../plugins/claude-code/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude Code" width="14" height="14" valign="middle" /> Claude Code</kbd></a> <a href="../../plugins/codex/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-codex.png" alt="Codex" width="14" height="14" valign="middle" /> Codex</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cursor.png" alt="Cursor" width="14" height="14" valign="middle" /> Cursor</kbd></a> <a href="../../plugins/dsh/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dsh.png" alt="DeepSeek Harness" width="14" height="14" valign="middle" /> DeepSeek Harness</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-opencode.png" alt="OpenCode" width="14" height="14" valign="middle" /> OpenCode</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kimi.png" alt="Kimi Code" width="14" height="14" valign="middle" /> Kimi Code</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-devin.png" alt="Devin" width="14" height="14" valign="middle" /> Devin</kbd></a><br><a href="../../plugins/agent-plugin/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-vscode.png" alt="VS Code/Copilot" width="14" height="14" valign="middle" /> VS Code/Copilot</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-minimax.png" alt="MiniMax Code" width="14" height="14" valign="middle" /> MiniMax Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kilo.png" alt="Kilo Code" width="14" height="14" valign="middle" /> Kilo Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qwen.png" alt="Qwen Code" width="14" height="14" valign="middle" /> Qwen Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cline.png" alt="Cline" width="14" height="14" valign="middle" /> Cline</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qoder.png" alt="Qoder" width="14" height="14" valign="middle" /> Qoder</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-pi.png" alt="Pi" width="14" height="14" valign="middle" /> Pi</kbd></a></td>
</tr>
<tr>
<td width="19%" valign="middle"><strong>개인용 &amp; 자율 에이전트</strong></td>
<td><a href="../../plugins/openclaw/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openclaw.png" alt="OpenClaw" width="14" height="14" valign="middle" /> OpenClaw &amp; LobsterAI</kbd></a> <a href="../../plugins/hermes/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-hermes.png" alt="Hermes" width="14" height="14" valign="middle" /> Hermes</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raycast.png" alt="Raycast" width="14" height="14" valign="middle" /> Raycast</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-workbuddy.png" alt="WorkBuddy" width="14" height="14" valign="middle" /> WorkBuddy</kbd></a> <a href="https://github.com/EverMind-AI/astrbot_plugin_everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-astrbot.png" alt="AstrBot" width="14" height="14" valign="middle" /> AstrBot</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude" width="14" height="14" valign="middle" /> Claude</kbd></a><br><a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openai.png" alt="ChatGPT" width="14" height="14" valign="middle" /> ChatGPT</kbd></a> <a href="https://github.com/EverMind-AI/Raven"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raven.png" alt="Raven" width="14" height="14" valign="middle" /> Raven</kbd></a> <a href="https://github.com/LodyAI/Lody"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-lody.png" alt="Lody" width="14" height="14" valign="middle" /> Lody</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langbot.png" alt="LangBot" width="14" height="14" valign="middle" /> LangBot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-omp.png" alt="oh-my-pi" width="14" height="14" valign="middle" /> oh-my-pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-everme.png" alt="EverMe CLI" width="14" height="14" valign="middle" /> EverMe CLI</kbd></a></td>
</tr>
<tr>
<td width="19%" valign="middle"><strong>워크플로우 &amp; SDK</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify 셀프 호스팅" width="14" height="14" valign="middle" /> Dify 셀프 호스팅</kbd></a> <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify 클라우드" width="14" height="14" valign="middle" /> Dify 클라우드</kbd></a> <a href="https://www.convex.dev/components/everos-ai/convex"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-convex.png" alt="Convex" width="14" height="14" valign="middle" /> Convex</kbd></a> <a href="../../plugins/nemo-relay/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-nvidia.png" alt="NVIDIA NeMo Relay" width="14" height="14" valign="middle" /> NVIDIA NeMo Relay</kbd></a><br><a href="../../plugins/mcp/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-mcp.png" alt="everos-mcp" width="14" height="14" valign="middle" /> everos-mcp</kbd></a> <a href="https://pypi.org/project/everos-cloud/"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-python.png" alt="everos-cloud" width="14" height="14" valign="middle" /> everos-cloud</kbd></a> <a href="../../examples/langfuse/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langfuse.png" alt="Langfuse" width="14" height="14" valign="middle" /> Langfuse</kbd></a> <a href="../../examples/memtrace/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-memtrace.png" alt="MemTrace" width="14" height="14" valign="middle" /> MemTrace</kbd></a> <a href="../../docs/mcp.md"><kbd>+ 모든 MCP 클라이언트</kbd></a></td>
</tr>
</table>

[모든 플러그인 →](../../plugins/README.md) · [에이전트 설정 가이드 →](../../docs/agent-install.md) · [MCP 설정 →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## 왜 EverOS인가

`~/.everos/` 아래의 실제 `.md` 파일 — 벡터 DB 블랙박스도, 가상 파일시스템도 아닙니다. VS Code에서 편집하고, Obsidian에서 탐색하며, Git으로 버전을 관리하고, SQLite 상태를 유지한 채 언제든 `everos cascade rebuild`로 파생 검색 인덱스를 재구축하세요.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/        # user.md 프로필 + episodes/*.md
│   ├── agents/<agent_id>/      # 재사용 가능한 skills/*/SKILL.md
│   └── knowledge/              # 공유 지식 및 위키
└── .index/                     # SQLite 상태 + 재구축 가능한 LanceDB 인덱스
```

| | **EverOS** | **OpenViking** | **Hindsight** | **Mem0** |
| :--- | :--- | :--- | :--- | :--- |
| **원본 저장소** | **디스크 위의 실제 `.md` 파일** (`~/.everos/`, Git &amp; Obsidian) | 가상 `viking://` FS (`ov` CLI / Studio) | PostgreSQL (`pg0` / 외부 Postgres) | 벡터 DB (Qdrant / Chroma; Cloud Graph) |
| **진화하는 대상** | 사용자 프로필 + 에피소드 + **`SKILL.md`** + 위키 | 리소스 + L0/L1/L2 요약 + 스킬 | 팩트 + 관찰 기록 + 멘탈 모델 | 사용자 / 세션 팩트 |
| **모달리티 &amp; 엣지** | 텍스트 + **이미지, PDF, 오디오, Office + 성문 / 엣지 디바이스** | 텍스트, 문서, 저장소 &amp; VLM | 대화 &amp; 텍스트 | 대화 &amp; 앱 상태 |
| **로컬 &amp; 라이선스** | **무인프라 로컬** (SQLite + LanceDB) · **Apache-2.0** | 로컬 서버 (Embedding + VLM) · AGPL-3.0 | 내장 `pg0` / Docker · MIT | 내장 / Docker · Apache-2.0 |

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

## 활용 사례

### EverMind 공식 레퍼런스

EverMind 팀이 직접 구축하고 유지보수하는 6가지 엔드투엔드 레퍼런스 데모 — 오픈소스 **EverOS Voiceprint + Memory** 스택 기반 5가지 멀티모달 엣지 시나리오(로컬 3D-Speaker 화자 식별 + 단일 CPU 스레드에서 0 dB 중첩 발화를 분리하는 선택형 [**Voice Isolator**(VoxLock)](https://github.com/cyfyifanchen/EverOS-VoicePrint/blob/main/README.en.md#voice-isolator--overlap--target-speaker-isolation))와 EverOS Relationship Memory로 구동되는 오픈소스 리빙 오토메 컴패니언 **EverOS Companion**을 제공합니다.

<table>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v9.webp" alt="성문 회의실" width="100%"></picture></a>

**성문 회의실** · 로컬 3D-Speaker 성문과 Voice Isolator가 공유 마이크의 각 화자를 식별하고 참여자별 EverOS 메모리를 안전하게 격리합니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [3D 라이브 룸](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [코드](https://github.com/cyfyifanchen/EverOS-VoicePrint)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v9.webp" alt="스마트 콕핏" width="100%"></picture></a>

**스마트 콕핏** · 로컬 성문과 Voice Isolator가 동승자 혼선 속에서도 운전자를 정확히 고정해 공조와 내비게이션 설정을 자동으로 복원합니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive) · [Voice Isolator A/B](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#drive)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v9.webp" alt="웨어러블 &amp; 스마트 글래스" width="100%"></picture></a>

**웨어러블 &amp; 스마트 글래스** · 1인칭 영상으로 주차 표지판과 시각적 단서를 포착하고 몇 시간 뒤 3D AR 경로를 불러옵니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v9.webp" alt="AI PC &amp; 게이밍 코파일럿" width="100%"></picture></a>

**AI PC &amp; 노트북** · 며칠에 걸친 게이밍 AI 코파일럿 메모리가 어젯밤 보스 2페이즈 패턴과 유효 세팅을 기억해, 다시 접속하는 순간 약점 조준과 측면 회피 HUD 가이드를 띄워줍니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v9.webp" alt="임바디드 AI &amp; 로봇" width="100%"></picture></a>

**임바디드 AI &amp; 로봇** · 성문 식별, Voice Isolator 및 공간 메모리로 소음이 많은 작업실에서도 각 엔지니어를 구분해 선호하는 전달 트레이와 이동 경로를 재현합니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-Companion/?lang=en"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-companion-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-companion-en-v9.webp" alt="EverOS Companion: 리빙 오토메 게임 및 관계 메모리" width="100%"></picture></a>

**AI 컴패니언 &amp; 오토메 게임** · 풀스크린 2.5D 리빙 컴패니언(음성 4인방 + 애니메이션 펫) — 캐릭터별 `project_id` 격리, OME 선호도 진화(`deprecated_by`), ~260ms 분기 챕터 리콜을 시연합니다.

[라이브 데모](https://cyfyifanchen.github.io/EverOS-Companion/?lang=en) · [메모리 볼트](https://cyfyifanchen.github.io/EverOS-Companion/?lang=en&char=guhuai&open=memory,story) · [코드](https://github.com/cyfyifanchen/EverOS-Companion)

</td>
</tr>
</table>

[Voiceprint 코드 →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Companion 코드 →](https://github.com/cyfyifanchen/EverOS-Companion) · [Voice Isolator A/B →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#release) · [디바이스 어시스턴트 API →](../../docs/device-assistant.md) · [42초 영상 →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### 커뮤니티 제작 프로젝트

EverOS 커뮤니티 개발자들이 직접 만들고 공유한 오픈소스 앱과 실험 프로젝트입니다.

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
