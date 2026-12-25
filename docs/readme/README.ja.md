<div align="center">

![EverOS：あらゆる AI エージェントのための共有・ローカルファースト Markdown メモリ](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <strong>日本語</strong> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub>
</p>

<h2 align="center">今日から、あなたのエージェントで EverOS を。</h2>

<p align="center">
  Claude Code が Codex での判断を覚え、OpenClaw が Hermes の続きから引き継ぎます。<br>
  ディスク上の本物の Markdown ファイル — データベースのブラックボックスでも、仮想ファイルシステムでもありません。<br>
  Apache-2.0 · 31 エージェント + エッジハードウェア · <strong>LoCoMo（94.61%）</strong>＆<strong>LongMemEval（94.00%）で No.1</strong>。
</p>

</div>

## はじめる

<details open>
<summary><strong>方法 1 · エージェントにセットアップを任せる（推奨）</strong></summary>

<br>

これを **Claude Code、Codex、OpenClaw、Hermes、DeepSeek Harness、Kimi Code、OpenCode、WorkBuddy** に貼り付けてください：

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>方法 2 · 手動で接続する（1 コマンドプラグインまたはインストール不要の Cloud MCP）</strong></summary>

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

# Claude Desktop または任意の stdio MCP クライアント
uvx everos-mcp
```

**ローカル設定不要：** OAuth MCP クライアント（Claude、ChatGPT、または公式 MCP Registry `io.github.EverMind-AI/everos` 経由の VS Code）から `https://everos-mcp.evermind.ai/mcp` に直接接続できます（[Cloud MCP ガイド](https://docs.evermind.ai/cloud/mcp)）。

</details>

<br>

<table>
<tr>
<td width="21%" valign="middle"><strong>コーディングエージェント</strong></td>
<td><a href="../../plugins/claude-code/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude Code" width="14" height="14" valign="middle" /> Claude Code</kbd></a> <a href="../../plugins/codex/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-codex.png" alt="Codex" width="14" height="14" valign="middle" /> Codex</kbd></a> <a href="../../plugins/dsh/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dsh.png" alt="DeepSeek Harness" width="14" height="14" valign="middle" /> DeepSeek Harness</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-opencode.png" alt="OpenCode" width="14" height="14" valign="middle" /> OpenCode</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kimi.png" alt="Kimi Code" width="14" height="14" valign="middle" /> Kimi Code</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-minimax.png" alt="MiniMax Code" width="14" height="14" valign="middle" /> MiniMax Code</kbd></a><br><a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-devin.png" alt="Devin" width="14" height="14" valign="middle" /> Devin</kbd></a> <a href="../../plugins/agent-plugin/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-vscode.png" alt="VS Code / Copilot" width="14" height="14" valign="middle" /> VS Code / Copilot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-pi.png" alt="Pi" width="14" height="14" valign="middle" /> Pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kilo.png" alt="Kilo Code" width="14" height="14" valign="middle" /> Kilo Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qwen.png" alt="Qwen Code" width="14" height="14" valign="middle" /> Qwen Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cline.png" alt="Cline" width="14" height="14" valign="middle" /> Cline</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qoder.png" alt="Qoder" width="14" height="14" valign="middle" /> Qoder</kbd></a></td>
</tr>
<tr>
<td width="21%" valign="middle"><strong>パーソナル＆自律エージェント</strong></td>
<td><a href="../../plugins/openclaw/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openclaw.png" alt="OpenClaw" width="14" height="14" valign="middle" /> OpenClaw &amp; LobsterAI</kbd></a> <a href="../../plugins/hermes/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-hermes.png" alt="Hermes" width="14" height="14" valign="middle" /> Hermes</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-workbuddy.png" alt="WorkBuddy" width="14" height="14" valign="middle" /> WorkBuddy</kbd></a> <a href="https://github.com/EverMind-AI/astrbot_plugin_everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-astrbot.png" alt="AstrBot" width="14" height="14" valign="middle" /> AstrBot</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude" width="14" height="14" valign="middle" /> Claude</kbd></a><br><a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openai.png" alt="ChatGPT" width="14" height="14" valign="middle" /> ChatGPT</kbd></a> <a href="https://github.com/EverMind-AI/Raven"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raven.png" alt="Raven" width="14" height="14" valign="middle" /> Raven</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langbot.png" alt="LangBot" width="14" height="14" valign="middle" /> LangBot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-omp.png" alt="oh-my-pi" width="14" height="14" valign="middle" /> oh-my-pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-everme.png" alt="EverMe CLI" width="14" height="14" valign="middle" /> EverMe CLI</kbd></a></td>
</tr>
<tr>
<td width="21%" valign="middle"><strong>ワークフロー＆SDK</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify セルフホスト版" width="14" height="14" valign="middle" /> Dify セルフホスト版</kbd></a> <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify クラウド版" width="14" height="14" valign="middle" /> Dify クラウド版</kbd></a> <a href="https://www.convex.dev/components/everos-ai/convex"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-convex.png" alt="Convex" width="14" height="14" valign="middle" /> Convex</kbd></a> <a href="../../plugins/nemo-relay/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-nvidia.png" alt="NVIDIA NeMo Relay" width="14" height="14" valign="middle" /> NVIDIA NeMo Relay</kbd></a><br><a href="../../plugins/mcp/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-mcp.png" alt="everos-mcp" width="14" height="14" valign="middle" /> everos-mcp</kbd></a> <a href="https://pypi.org/project/everos-cloud/"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-python.png" alt="everos-cloud" width="14" height="14" valign="middle" /> everos-cloud</kbd></a> <a href="../../examples/langfuse/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langfuse.png" alt="Langfuse" width="14" height="14" valign="middle" /> Langfuse</kbd></a> <a href="../../examples/memtrace/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-memtrace.png" alt="MemTrace" width="14" height="14" valign="middle" /> MemTrace</kbd></a> <a href="../../docs/mcp.md"><kbd>+ 任意の MCP クライアント</kbd></a></td>
</tr>
</table>

[すべてのプラグイン →](../../plugins/README.md) · [エージェントセットアップガイド →](../../docs/agent-install.md) · [MCP セットアップ →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## なぜ EverOS なのか

多くのメモリツールは、エージェントが学んだ内容をベクトルストアや Postgres データベース、あるいは専用 CLI 越しの仮想ファイルシステムに閉じ込めてしまいます。開いて確認することも、差分を見ることも、そのまま持ち出すこともできません。

EverOS は永続メモリを **`~/.everos/` 内の本物の `.md` ファイル**として保存します — VS Code で確認し、Obsidian で閲覧し、Git でバージョン管理できます。派生の検索インデックスは SQLite の実行状態を保持したまま、いつでも `everos cascade rebuild` で再構築できます。

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # 継続的に更新されるユーザープロファイル
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # 日次の会話メモリ
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # 再利用可能なエージェントスキル
│   └── knowledge/                       # 共有ナレッジ＆Wiki
└── .index/                              # SQLite 状態 + 再構築可能な LanceDB インデックス
```

- **本当に自分の手元にあるファイル** — `.md` ファイルを編集すれば、接続されたすべてのエージェントに即座に反映されます。外部データベースサーバーは不要です（Postgres・MongoDB・Redis・Qdrant すべて不要）。
- **ユーザーを覚え、エージェントを進化させる** — `user_id`・`app_id`・`project_id` でスコープを分けつつ、ユーザーの好み（`user.md`）を再利用可能なエージェントスキル（`SKILL.md`）や共有ナレッジからきれいに分離します。
- **エージェント、ファイル、エッジハードウェアまで** — 31 のローカルエージェント、マルチモーダル入力（画像・PDF・音声・Office 文書）、さらに共有の物理デバイス（声紋会議室、コックピット、スマートグラス、AI PC、ロボット）まで横断して動作します。

### EverOS と他ツールの比較

| | **EverOS** | **OpenViking** | **Hindsight** | **Mem0** |
| :--- | :--- | :--- | :--- | :--- |
| **データの正本** | **ディスク上の本物の `.md` ファイル**（`~/.everos/`、Git＆Obsidian ネイティブ） | 仮想 `viking://` FS（ローカル FS / S3 上の AGFS + ベクトルインデックス、`ov` CLI / Studio） | PostgreSQL（`pg0` または外部 Postgres / Oracle） | ベクトル DB（Qdrant / Chroma など、Cloud 版は Graph Memory 内蔵） |
| **ライセンス** | **Apache-2.0** | AGPL-3.0 | MIT | Apache-2.0 |
| **進化・蓄積する対象** | ユーザープロファイル + エピソード + **再利用可能な `SKILL.md`** + Wiki | リソース + L0/L1/L2 要約 + メモリ＆スキル | ファクト + 観察 + メンタルモデル | 抽出したユーザー／セッションのファクト |
| **モダリティ＆デバイス** | テキスト + **画像・PDF・音声・Office + 声紋／エッジデバイス** | テキスト・ドキュメント・リポジトリ＆VLM リソース | 会話＆テキスト | 会話＆アプリ状態 |
| **インフラ不要のローカルモード** | **対応**（ファイル + 組み込み SQLite＆LanceDB） | ローカルサーバー（Embedding + VLM が必要） | 組み込み `pg0` または Docker | 組み込みライブラリまたは Docker / Cloud |

[ストレージ構成 →](../../docs/storage_layout.md) · [メモリの仕組み →](../../docs/how-memory-works.md)

## ベンチマーク

<table>
<thead>
<tr>
<th width="300" align="left">ベンチマーク</th>
<th width="200" align="left">設問数</th>
<th width="240" align="left">正答率</th>
<th width="460" align="left">回答モデル</th>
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

<sub>* <code>gpt-4.1-mini</code> における <code>agentic</code> モード 3 回実行のベストスコア（全構成で最大 <strong>95.78%</strong>）。ローカル検索レイテンシ：中央値 <strong>0.27 s</strong>（<code>hybrid</code>）、<strong>6.7 s</strong>（<code>agentic</code>）。</sub>

[ベンチマークの再現 →](../../benchmarks/README.md) · [LoCoMo 構成比較 →](../../benchmarks/locomo.md) · [スループット →](../../benchmarks/throughput.md)

## EverOS で構築する

**Python 3.12+** と LLM API キー 1 つでローカルにセルフホスト可能（デフォルトは [OpenRouter](https://openrouter.ai/keys)。任意の OpenAI 互換プロバイダーや Ollama にも対応）。マネージド版は [`everos-cloud`](https://pypi.org/project/everos-cloud/) をご利用ください。

```bash
pip install everos && everos init   # ~/.everos/everos.toml の [llm] に api_key を設定
everos server start                 # http://127.0.0.1:8000 (/health) で待機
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
<summary>モデル設定・curl サンプル・マルチモーダルセットアップ</summary>

<br>

| セクション | 有効になる機能 | テンプレートのデフォルト |
| --- | --- | --- |
| `[llm]` | 書き込み、Markdown 保存、キーワード検索 | `openai/gpt-4.1-mini` (OpenRouter) |
| `+ [embedding]` | ハイブリッド／ベクトル検索、リフレクション、スキル | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Agentic 検索、Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | 画像、PDF、音声、Office ドキュメント | `google/gemini-3.8-flash` (OpenRouter) |

```bash
TS=$(($(date +%s)*1000))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default","messages":[{"sender_id":"alice","role":"user","timestamp":'"$TS"',"content":"I prefer a cabin temperature of 22 degrees Celsius."}]}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' -d '{"user_id":"alice","app_id":"default","project_id":"default","query":"cabin temperature","method":"keyword","top_k":5}'
```

マルチモーダル拡張：`pip install 'everos[multimodal]'`（Office ファイルには LibreOffice も必要。詳細は [docs/multimodal.md](../../docs/multimodal.md) を参照）。

</details>

[クイックスタート →](../../QUICKSTART.md) · [API v2 リファレンス →](../../docs/api.md) · [マルチモーダル文書 →](../../docs/multimodal.md) · [移行ガイド →](../../docs/migration-to-1.0.0.md)

## ユースケース

### エンタープライズ向けシナリオ

声紋会議室、スマートコックピット、一人称スマートグラス、AI PC、エンボディードロボット向けのエッジ永続メモリ。オープンソースの **EverOS Voiceprint + Memory** リファレンススタックは、ローカル 3D-Speaker 話者識別とオプションの [**Voice Isolator**（VoxLock）](https://github.com/cyfyifanchen/EverOS-VoicePrint/blob/main/README.en.md#voice-isolator--overlap--target-speaker-isolation)（単一 CPU スレッドで 0 dB 重複発話を分離し対象話者をロック）を、一人称映像キャプチャ・セッション横断ワークスペース文脈・隔離された EverOS メモリと連携させます。

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v7.webp" alt="EverOS Voiceprint + Memory：ローカル話者識別とユーザー別 EverOS メモリの連携" width="100%"></picture></a>

[Voiceprint コード →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Voice Isolator A/B →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#release) · [5 シーン体験デモ →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [ライブ 3D ルーム →](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [デバイスアシスタント API →](../../docs/device-assistant.md)

<table>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v7.webp" alt="スマートコックピット" width="100%"></picture></a>

**スマートコックピット** · ローカル声紋＋Voice Isolator が同乗者の割り込み音声からドライバーを正確にロックし、空調やナビ設定を自動で復元します。

[ライブデモ](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive) · [Voice Isolator A/B](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#drive)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v7.webp" alt="ウェアラブル＆スマートグラス" width="100%"></picture></a>

**ウェアラブル＆スマートグラス** · 一人称映像で駐車標識や視覚的手がかりを記録し、数時間後に 3D AR 経路を想起します。

[ライブデモ](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v7.webp" alt="AI PC＆ノート PC" width="100%"></picture></a>

**AI PC＆ノート PC** · セッション横断ワークスペースメモリで、翌朝も作業中のスライドと未完了タスクを即座に再開します。

[ライブデモ](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v7.webp" alt="エンボディード AI＆ロボット" width="100%"></picture></a>

**エンボディード AI＆ロボット** · 声紋識別・Voice Isolator・空間メモリにより、騒音下の現場でも各エンジニアを識別して好みの受け渡しトレイと動作経路を呼び出します。

[ライブデモ](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
</tr>
</table>

[5 シーン・インタラクティブ体験 →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Voice Isolator ベンチマーク →](https://github.com/cyfyifanchen/EverOS-VoicePrint/blob/main/README.en.md#voice-isolator--overlap--target-speaker-isolation) · [単独デバイスビュー →](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42 秒デモ動画 →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### コミュニティプロジェクト

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI Sports Agents" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>スマートグラス</code><br>
ランニング・サイクリング・ローイング向けのスマートグラス用エージェント。ランニング後のサマリー保存に EverOS メモリバックエンドを採用。 <a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">コード →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite - Find With EverOS" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>公益</code><br>
親と子それぞれの記憶をセマンティックメモリで照合し、一致候補を浮かび上がらせます。 <a href="https://evermind.ai/usecase_reunite">詳しく見る →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>コーディングエージェント</code><br>
Claude Code・Codex・Gemini・OpenCode が実際の PTY プロセスとして協調するブラウザネイティブなハイブマインド基盤。 <a href="https://github.com/tt-a1i/hive">コード →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online Memory Game" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Memory Game</a></strong> &nbsp;<code>メモリゲーム</code><br>
日々の計画を生き生きとしたクエストログに変える、記憶機能を備えた生産性ゲーム。 <a href="https://github.com/xunyud/Earth-Online">コード →</a>
</td>
</tr>
</table>

[ユースケース全ギャラリー →](../../docs/use-cases.md)

## オープンソースエコシステム

<table>
<tr><th colspan="2">ランタイム・プラグイン＆SDK</th></tr>
<tr><td width="26%"><strong>EverOS</strong> <em>（本リポジトリ）</em></td><td>エージェントやデバイス向けのローカルファースト・Markdown ネイティブ長期記憶ランタイム。</td></tr>
<tr><td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>（本リポジトリ内）</em></td><td>公式 MCP サーバー（<code>uvx everos-mcp</code>）および Claude Code・Codex・OpenClaw・Hermes・DSH・NVIDIA NeMo Relay・Dify・Antigravity・VS Code / Copilot CLI 向け 11 個のホストプラグイン。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>31 のローカルホストに対応する統合 CLI（<code>evercli</code>）およびマルチエージェントプラグインスイート。</td></tr>
<tr><td width="26%"><strong>SDK＆コンポーネント</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>メモリファーストの能動性とスキル進化を探求するオープンソースのエージェントハーネス。</td></tr>
<tr><th colspan="2">アルゴリズム・研究・評価</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>EverOS を支えるステートレスな抽出・ランキング・パース・記憶オペレーター群。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>長期会話の粗密（Coarse-to-Fine）検索を実現するハイパーグラフベースの階層型メモリ。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>スケーラブルな潜在記憶と 1 億トークン級コンテキストを実現する Memory Sparse Attention。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>検索・評価ツール付きで整備された、すぐ検索に使えるエージェントスキルコーパス。</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>事実想起・推論・エージェント自己進化を評価する長期ベンチマーク。</td></tr>
</table>

### ローンチパートナー

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · エージェントを切り替えても、記憶はそのまま。（[X](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)）

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · リリース初日から自動リコール＆キャプチャに対応。（[X](https://x.com/evermind/status/2094693219695255703) · [セットアップ](../../plugins/openclaw/README.md)）

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · Dify ワークフローに長期記憶を。（[X](https://x.com/evermind/status/2092916532045394307) · [セルフホスト版](../../plugins/dify/README.md) · [クラウド版](../../plugins/dify_cloud/README.md)）

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · コーディングスタック全体で共有メモリを。（[X](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)）

</td>
</tr>
</table>

## コミュニティ

- **Discord：** [コミュニティに参加](https://discord.gg/QHQ2YYp7cH)
- **WeCom：** [EverMind コミュニティグループ](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X：** [@evermind](https://x.com/evermind) · メンテナー [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **ドキュメント＆リリース：** [docs.evermind.ai](https://docs.evermind.ai) · [開発者ガイド](../../docs/engineering.md) · [変更履歴](../../CHANGELOG.md)

### コントリビューター

EverOS に貢献してくださったすべての皆さまに感謝します。参加をご希望の方は [コントリビューションガイド](../../CONTRIBUTING.md) をご覧ください。

<!-- contributors:start -->
<p>
  <a href="https://github.com/cyfyifanchen" title="cyfyifanchen"><img src="https://github.com/cyfyifanchen.png?size=80" width="44" height="44" alt="cyfyifanchen"></a>
  <a href="https://github.com/gloryfromca" title="gloryfromca"><img src="https://github.com/gloryfromca.png?size=80" width="44" height="44" alt="gloryfromca"></a>
  <a href="https://github.com/chuiwenwei" title="chuiwenwei"><img src="https://github.com/chuiwenwei.png?size=80" width="44" height="44" alt="chuiwenwei"></a>
  <a href="https://github.com/gouyu-hou" title="gouyu-hou"><img src="https://github.com/gouyu-hou.png?size=80" width="44" height="44" alt="gouyu-hou"></a>
  <a href="https://github.com/Kendrick-Song" title="Kendrick-Song"><img src="https://github.com/Kendrick-Song.png?size=80" width="44" height="44" alt="Kendrick-Song"></a>
  <a href="https://github.com/dani1005" title="dani1005"><img src="https://github.com/dani1005.png?size=80" width="44" height="44" alt="dani1005"></a>
  <a href="https://github.com/yaxiaodang" title="yaxiaodang"><img src="https://github.com/yaxiaodang.png?size=80" width="44" height="44" alt="yaxiaodang"></a>
  <a href="https://github.com/Yangtze-Seventh" title="Yangtze-Seventh"><img src="https://github.com/Yangtze-Seventh.png?size=80" width="44" height="44" alt="Yangtze-Seventh"></a>
  <a href="https://github.com/Zeming-Yuan" title="Zeming-Yuan"><img src="https://github.com/Zeming-Yuan.png?size=80" width="44" height="44" alt="Zeming-Yuan"></a>
  <a href="https://github.com/hylarucoder" title="hylarucoder"><img src="https://github.com/hylarucoder.png?size=80" width="44" height="44" alt="hylarucoder"></a>
  <a href="https://github.com/shallyan" title="shallyan"><img src="https://github.com/shallyan.png?size=80" width="44" height="44" alt="shallyan"></a>
  <a href="https://github.com/arturict" title="arturict"><img src="https://github.com/arturict.png?size=80" width="44" height="44" alt="arturict"></a>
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
  <a href="https://github.com/DavidGao520" title="DavidGao520"><img src="https://github.com/DavidGao520.png?size=80" width="44" height="44" alt="DavidGao520"></a>
  <a href="https://github.com/Fearvox" title="Fearvox"><img src="https://github.com/Fearvox.png?size=80" width="44" height="44" alt="Fearvox"></a>
  <a href="https://github.com/Frank-zhu2000" title="Frank-zhu2000"><img src="https://github.com/Frank-zhu2000.png?size=80" width="44" height="44" alt="Frank-zhu2000"></a>
  <a href="https://github.com/gauravch-code" title="gauravch-code"><img src="https://github.com/gauravch-code.png?size=80" width="44" height="44" alt="gauravch-code"></a>
  <a href="https://github.com/gdshjzm" title="gdshjzm"><img src="https://github.com/gdshjzm.png?size=80" width="44" height="44" alt="gdshjzm"></a>
  <a href="https://github.com/huarunkai" title="huarunkai"><img src="https://github.com/huarunkai.png?size=80" width="44" height="44" alt="huarunkai"></a>
  <a href="https://github.com/jasperfishy" title="jasperfishy"><img src="https://github.com/jasperfishy.png?size=80" width="44" height="44" alt="jasperfishy"></a>
  <a href="https://github.com/kiqicc" title="kiqicc"><img src="https://github.com/kiqicc.png?size=80" width="44" height="44" alt="kiqicc"></a>
  <a href="https://github.com/Lumea-art" title="Lumea-art"><img src="https://github.com/Lumea-art.png?size=80" width="44" height="44" alt="Lumea-art"></a>
  <a href="https://github.com/lurmou" title="lurmou"><img src="https://github.com/lurmou.png?size=80" width="44" height="44" alt="lurmou"></a>
  <a href="https://github.com/nurlanmnn" title="nurlanmnn"><img src="https://github.com/nurlanmnn.png?size=80" width="44" height="44" alt="nurlanmnn"></a>
  <a href="https://github.com/nxcjs" title="nxcjs"><img src="https://github.com/nxcjs.png?size=80" width="44" height="44" alt="nxcjs"></a>
  <a href="https://github.com/O1sumitkumar" title="O1sumitkumar"><img src="https://github.com/O1sumitkumar.png?size=80" width="44" height="44" alt="O1sumitkumar"></a>
  <a href="https://github.com/richa-nvidia" title="richa-nvidia"><img src="https://github.com/richa-nvidia.png?size=80" width="44" height="44" alt="richa-nvidia"></a>
  <a href="https://github.com/samuelrojas-dev" title="samuelrojas-dev"><img src="https://github.com/samuelrojas-dev.png?size=80" width="44" height="44" alt="samuelrojas-dev"></a>
  <a href="https://github.com/shadansari" title="shadansari"><img src="https://github.com/shadansari.png?size=80" width="44" height="44" alt="shadansari"></a>
  <a href="https://github.com/simplast" title="simplast"><img src="https://github.com/simplast.png?size=80" width="44" height="44" alt="simplast"></a>
  <a href="https://github.com/whoashish115" title="whoashish115"><img src="https://github.com/whoashish115.png?size=80" width="44" height="44" alt="whoashish115"></a>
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

### スター数の推移

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="スター数の推移チャート" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### ライセンス

Apache 2.0 — 詳細は [LICENSE](../../LICENSE) を参照してください。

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
