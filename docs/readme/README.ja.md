<div align="center">

![AI エージェントに永続的な記憶をもたらす EverOS](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">公式サイト</a> · <a href="https://docs.evermind.ai">ドキュメント</a> · <a href="https://evermind.ai/blogs">ブログ</a>
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <strong>日本語</strong> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub>
</p>

</div>

<br>

**いまお使いのすべての AI エージェントに、1 つの共有・ローカルファーストな記憶を——今日から。**

Claude Code が Cursor での判断を覚えており、Codex が OpenClaw の続きからそのまま作業を引き継ぎます。すべての記憶はプレーンで編集可能な Markdown としてあなたのマシン上に保存され、**No.1 の長期記憶リコール性能**（LoCoMo **94.61%**・最大 **95.78%**、LongMemEval **94.00%**）に支えられています。

[今すぐ始める](#use-everos-in-your-agents-today) · [プレーン Markdown](#your-memory-plain-markdown-on-your-machine) · [ベンチマーク](#benchmarks) · [EverOS で構築する](#build-with-everos) · [ユースケース](#use-cases) · [エコシステム](#open-source-ecosystem) · [コミュニティ](#community--contributing)

<br>

<a id="use-everos-in-your-agents-today"></a>
## 今日からエージェントで EverOS を使う

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="すべてのエージェントに共通の記憶を：Claude Code、Claude Desktop、Codex、Cursor、Devin、OpenCode、Kimi Code、DeepSeek Harness、Hermes、OpenClaw、Dify、WorkBuddy、Lody、MiniMax Code が 1 つの EverOS メモリレイヤーを共有" width="100%">

<br>

**30 以上のコーディングエージェント、パーソナルエージェントホスト、ワークフロープラットフォーム、オブザーバビリティスタック**をまたぐ 1 つの共有メモリレイヤー。ローカルのオープンソース EverOS および [EverOS Cloud](https://everos.evermind.ai) の両方に対応しています。

<details open>
<summary><strong>方法 1 · エージェントにセットアップを任せる（推奨）</strong></summary>

<br>

次のプロンプトを **Claude Code・Codex・Cursor・OpenClaw・Hermes・Antigravity・Copilot CLI・DeepSeek Harness** にそのまま貼り付けてください：

```text
https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
の手順に従って EverOS をセットアップし、このエージェントを共有長期記憶に接続してください。

設定を変更する前に、ローカルのセルフホスト版 EverOS と EverOS Cloud のどちらを使うか確認してください。
API キーはチャットに出力しないでください。完了したら、新しいセッションでリコールを検証する方法を教えてください。
```

オンボーディング手順の詳細は [docs/agent-install.md](../agent-install.md) をご覧ください。

</details>

<br>

<details>
<summary><strong>方法 2 · 直接接続する（1 コマンドプラグインまたはインストール不要の Cloud MCP）</strong></summary>

<br>

```bash
# Claude Code（ネイティブ Hook + スキル）
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex（ネイティブ Hook）
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code & GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw & LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor、Claude Desktop、または任意の stdio MCP ホスト（docs/mcp.md を参照）
uvx everos-mcp

# WorkBuddy、Devin、Kimi Code、OpenCode、Pi ほか 31 のローカルホスト（EverMind-AI/EverMe を参照）
npm install -g @everme/cli
```

ローカル設定なしで始めたい場合は、**Claude（Web / Desktop / Mobile）** または **ChatGPT** からホスト型 OAuth MCP エンドポイント `https://everos-mcp.evermind.ai/mcp` に直接接続できます（[Cloud MCP ガイド](https://docs.evermind.ai/cloud/mcp)）。

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>コーディングエージェント＆IDE</strong><br><sub>16 の開発環境</sub></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../mcp.md">Cursor</a> · <a href="../../plugins/antigravity/README.md">Google Antigravity</a> · <a href="../../plugins/agent-plugin/README.md">VS Code &amp; Copilot CLI</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a><br><sub><a href="../mcp.md">MCP</a> および<a href="https://github.com/EverMind-AI/EverMe">統合 CLI</a> 経由でも対応：Kimi Code、OpenCode、Pi、Devin、Kilo Code、Qwen Code、MiniMax Code、Cline CLI、Qoder CLI、Grok Build。</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>パーソナル＆自律エージェント</strong><br><sub>16 のホスト</sub></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT（OAuth MCP）</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub><a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> および <a href="https://everos.evermind.ai">EverOS コンソール</a>経由でも互換：LangBot、CowAgent、nanobot、oh-my-pi、ZeroClaw、PicoClaw、NanoClaw、Qwen Office。</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>ワークフロー・コンポーネント＆SDK</strong><br><sub>マーケットプレイス公開中</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify セルフホスト版</a>＆<a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify クラウド版</a> <em>（Dify Marketplace）</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Convex コンポーネント</a> <em>（Convex Directory）</em> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> <em>（PyPI）</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>（Python SDK）</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>オブザーバビリティ＆コミュニティ</strong><br><sub>組み込み＆オープンソース</sub></td>
<td><a href="../../examples/langfuse/README.md">Langfuse</a> <em>（ネイティブ OpenTelemetry）</em> · <a href="../../examples/memtrace/README.md">MemTrace</a> <em>（実行グラフ単位の記憶アトリビューション）</em> · <a href="../use-cases.md">TEN Framework＆15 以上のコミュニティ構築事例</a></td>
</tr>
</table>

[全プラグイン＆インストールコマンド](../../plugins/README.md) · [エージェントセットアップガイド](../agent-install.md) · [MCP セットアップ](../mcp.md) · [EverOS コンソール](https://everos.evermind.ai)

<br>

<a id="your-memory-plain-markdown-on-your-machine"></a>
## あなたの記憶を、マシン上のプレーン Markdown で

多くのエージェントメモリはブラックボックスです。テキストを入れると不透明なベクトルに変換され、エージェントが何を記憶しているのか確認も修正もできません。EverOS は `~/.everos/` に本物の `.md` ファイルを直接書き出します。SQLite と LanceDB が自動で同期され続けるため、エディタで中身を確認したり、Obsidian で閲覧したり、Git で履歴を管理したりできます。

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
└── .index/                              # 派生 SQLite + LanceDB（再構築可能）
```

- **すべてのエージェントで 1 つの記憶を共有。** コーディングエージェント・デスクトップアシスタント・ワークフローボットを行き来しても、同じ前提を何度も説明し直す必要はありません。`user_id`・`app_id`・`project_id` でスコープをきれいに分離し、ユーザーの好みとエージェントの経験を明確に分けます。

- **Markdown が唯一の情報源（Source of Truth）。** プロファイル・日次エピソード・学習済みスキルはすべてプレーンな `.md` ファイルとしてディスクに保存されます。diff の確認、Git によるロールバック、古くなった好みの直接編集が可能です。

- **軽量なローカルスタック。** Markdown + SQLite + LanceDB がファイルウォッチャーによって自動的に同期されるため、MongoDB・Redis・外部ベクトルクラスターは一切不要です。LLM の API キーが 1 つあれば、すぐにキーワード検索を使い始められます。

- **マルチモーダル対応と継続的な進化。** テキスト・画像・PDF・音声・Office ファイルを同じ検索可能なメモリへ取り込めます。バックグラウンドのリフレクション処理が関連エピソードを統合し、根拠となるソースへのリンクを保ったままプロファイルやスキルを洗練させます。

記憶ファイルとローカルインデックスはすべてあなたのマシン上に保存されます。クラウドホスト型のモデルを設定した場合でも、外部プロバイダーに送信されるのはモデル処理に必要なコンテンツのみです。詳細は [docs/storage_layout.md](../storage_layout.md) および [docs/how-memory-works.md](../how-memory-works.md) をご覧ください。

<br>

<a id="benchmarks"></a>
## ベンチマーク

日常的なクロスエージェント活用の使いやすさを、最先端の長期記憶リコール性能が支えています。ローカルスタック上でも 1 秒未満のハイブリッド検索を実現します。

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

\* **LoCoMo の正答率**は、公開済みの `gpt-4.1-mini` 構成における `agentic` モード 3 回実行のベストスコアです（精査済みの参照回答に基づき、見解が分かれる 99 問を再判定しています）。他のモデル構成を含めた比較では、`hybrid` が最大 **94.94%**、`agentic` が最大 **95.78%** に達します（[全構成の比較を見る](../../benchmarks/locomo.md)）。LongMemEval・EverMemBench・SubtleMemory で使用した抽出モデルおよび判定モデルについては、[benchmarks/README.md](../../benchmarks/README.md#results) を参照してください。

**検索レイテンシ**（最終回答の生成時間を除き単独計測）：`hybrid` で中央値 **0.27 s**、94.61% を記録した `agentic` 構成で中央値 **6.7 s**。

[ベンチマークの再現手順](../../benchmarks/README.md) · [スループットテスト](../../benchmarks/throughput.md)

<br>

<a id="build-with-everos"></a>
## EverOS で構築する

EverOS をローカルで起動し、HTTP API v2 を通じて自作のアプリ・エージェント・デバイスへ長期記憶を直接組み込めます（マネージド環境では [`everos-cloud`](https://pypi.org/project/everos-cloud/) Python SDK や [Convex コンポーネント](https://www.convex.dev/components/everos-ai/convex) も利用できます）。

必要なものは **Python 3.12+** と [OpenRouter API キー](https://openrouter.ai/keys) 1 つだけです。

### 1. インストールと設定

```bash
pip install everos        # または: uv pip install everos
everos init               # ~/.everos/everos.toml と ome.toml を生成
```

`~/.everos/everos.toml` を開き、`[llm]` セクションの `api_key` を設定します。このキー 1 つで書き込み・Markdown 保存・キーワード検索が利用可能になります。その他のセクションはすべて任意です。

| セクション | 有効になる機能 | テンプレートのデフォルト（プロバイダー） |
| --- | --- | --- |
| `[llm]` | 記憶の追加・フラッシュ、Markdown 保存、キーワード検索 | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *（任意）* | `llm_multiround` 検索用の判定モデル（Decider） | 未指定時は `[llm]` を継承 |
| `+ [embedding]` | ベクトル／ユーザー向けハイブリッド検索、リフレクション、スキル抽出 | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Agentic 検索、エージェント向けハイブリッド検索、Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | 画像、PDF、音声、Office ドキュメント | `google/gemini-3.8-flash` (OpenRouter) |

- テンプレートでは `[embedding]` と `[rerank]` のデフォルトプロバイダーが DeepInfra になっているため、これらを有効にする場合は DeepInfra のキーを設定するか、`base_url` を別の互換プロバイダーに向けてください。
- ベンチマーク実行時には[データセット別のモデル設定](../../benchmarks/README.md#results)を使用しています。代替構成については [LoCoMo 比較表](../../benchmarks/locomo.md#results-by-model-and-retrieval-method)を参照してください。
- メモリの保存先ディレクトリを変更したい場合は `everos init --root <path>` を実行し、以降のコマンドにも同じ `--root` を渡してください。

### 2. サーバーの起動

```bash
everos server start
curl http://127.0.0.1:8000/health   # 別ターミナルで実行："status":"ok" を確認
```

`/health` エンドポイントは有効になっている機能を返します。`[llm]` のみを設定した場合、`embed` と `rerank` は `false` のままとなり、これらを必要とするエンドポイントは HTTP 422 を返します。

### 3. 最初の記憶を追加して検索する

現在アクティブなすべてのエンドポイントは `/api/v2` 配下にあります（完全な仕様は [docs/api.md](../api.md) を参照してください。`/api/v1` はレガシーエイリアスです）。

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. 会話を記録する
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. セッション終了時に flush を呼び出し、永続的な Markdown 記憶を抽出する
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. 記憶を検索する（LLM のみの構成では "keyword" を指定。デフォルトは "hybrid"）
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

`~/.everos` を開いて、生成された Markdown ファイルを確認してみてください（インデックスが更新中の場合は、数秒待ってから検索を再実行してください）。レスポンスペイロードの全文は [QUICKSTART.md](../../QUICKSTART.md) に掲載しています。

<details>
<summary>curl 派の方へ：同じ add → flush → search フローをシェルから実行</summary>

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
<summary>オプション：マルチモーダルファイル（画像・PDF・音声・Office ドキュメント）</summary>

<br>

```bash
pip install 'everos[multimodal]'             # cairosvg による SVG サポートを追加
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

次に `~/.everos/everos.toml` で `[multimodal]` を設定します。LibreOffice が必要なのは Office ドキュメント（`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`）を処理する場合のみです（`soffice` で事前に PDF へ変換します）。LibreOffice がない環境では Office ファイルのアップロードが HTTP 415 を返しますが、PDF・画像・音声・HTML・メールの取り込みには影響ありません。詳しくは [docs/multimodal.md](../multimodal.md) をご覧ください。

</details>

<br>

<a id="use-cases"></a>
## ユースケース

### エンタープライズ向けシナリオ

EverOS は日常的なパーソナルエージェントから、実運用に耐えるマルチユーザー対応ハードウェアやエンタープライズ導入までシームレスにスケールします。共有車両・ウェアラブル・ノート PC・エンボディードロボットといったデバイスにおいて、ローカルの個人識別情報やセンサーコンテキストを EverOS と組み合わせることで、すべての利用者が独立した永続的記憶を保持できます（詳しくは [docs/device-assistant.md](../device-assistant.md) を参照してください）。

#### リファレンス実装：EverOS Voiceprint + Memory

EverOS 上に構築したエンドツーエンドの **Voiceprint + Memory** リファレンススタックをオープンソースで公開しています（他のハードウェア領域向けのリファレンス実装も順次公開予定です）。同じ部屋に複数の話者がいても、1 本のマイクだけでローカル動作・無料の 3D-Speaker 声紋認証が発話者を識別し、Windows・macOS・Linux 上で各ターンを該当する EverOS ID に紐づけます。

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Memory：ローカル話者識別とユーザー別 EverOS メモリの連携" width="100%"></a>

[コード](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [ライブ 3D ルーム](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [リリース引き継ぎガイド](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [デバイスアシスタント API](../device-assistant.md)

<br>

#### 対象となる 4 つのハードウェア展開シーン

<table>
<tr>
<td width="50%" valign="top">

[![スマートコックピット：共有車両向け声紋メモリデモ](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### スマートコックピット · 「この温度がちょうどいい。」

声紋による本人識別と車内空調の状態を紐づけることで、次回の乗車時に各ドライバーが好む設定温度を自動で呼び出します。

[ライブデモ](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![ウェアラブル＆スマートグラス：駐車位置の声紋メモリデモ](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### ウェアラブル＆スマートグラス · 「どこに駐車したか覚えておいて。」

音声による指示をカメラ映像や位置情報と組み合わせて駐車区画と写真を保存し、戻ってきたときに両方を取り出して提示します。

[ライブデモ](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![AI PC＆ノート PC：スライド作業再開の声紋メモリデモ](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### AI PC＆ノート PC · 「続きは明日やろう。」

音声での意図と作業中の画面コンテキストを結びつけ、資料ファイルと正確なスライド番号を記憶することで、翌朝もシームレスに作業を再開できます。

[ライブデモ](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![エンボディード AI＆ロボット：マグカップ定位置の声紋メモリデモ](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### エンボディード AI＆ロボット · 「私のマグカップはここだよ。」

話者識別・指差しジェスチャー・空間座標を組み合わせ、一人ひとりの好みの定位置を記憶したうえでマグカップを置きます。

[ライブデモ](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[インタラクティブなブラウザプレビュー](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42 秒デモ動画](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [デバイスアシスタント API](../device-assistant.md)

*注：ブラウザ上のシミュレーションはページを再読み込みするとリセットされ、EverOS への書き込みや実機ハードウェアの制御は行いません。*

<details>
<summary>マイクを使ってローカルで永続的な音声メモリを試す</summary>

<br>

リファレンスアプリの [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) をローカル環境で起動し、EverOS と連携させて検証できます。オンデバイスで話者を照合し、判定が不確かな場合は読み書きをスキップします。なお、本番環境では別途ユーザー認証と権限管理を実装してください。

</details>

<br>

### コミュニティプロジェクト

EverOS コミュニティによって開発されたオープンソースアプリ・ワークフロー・実験プロジェクトをご紹介します。本リポジトリ同梱のサンプルを含む全ギャラリーは [docs/use-cases.md](../use-cases.md) をご覧ください。

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="スマートグラス向け AIUI Sports Agents" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>スマートグラス</code><br><br>
ランニング・サイクリング・インドアローイングに対応したスマートグラス向けスポーツエージェント。ランニング後のサマリー保存用に EverOS 互換メモリバックエンド契約をオプションでサポートしています。<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">コード</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite - Find With EverOS" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>公益</code><br><br>
親の記憶と子どもの記憶をそれぞれ記述することで、Reunite がセマンティックメモリを活用して一致候補を浮かび上がらせる取り組みです。<br><br>
<a href="https://evermind.ai/usecase_reunite">詳しく見る</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>コーディングエージェント</code><br><br>
Claude Code・Codex・Gemini・OpenCode が実際の PTY プロセスとして協調動作する、ブラウザネイティブな CLI コーディングエージェント向けハイブマインド基盤です。<br><br>
<a href="https://github.com/tt-a1i/hive">コード</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online Memory Game" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Memory Game</a></strong> &nbsp;<code>メモリゲーム</code><br><br>
日々のタスク計画を生き生きとしたクエストログに変える、記憶機能を備えた生産性ゲームです。<br><br>
<a href="https://github.com/xunyud/Earth-Online">コード</a>
</td>
</tr>
</table>

<br>

<a id="open-source-ecosystem"></a>
## オープンソースエコシステム

EverOS は **EverMind オープンソースエコシステム**の中核ランタイムです。エージェントプラグイン、SDK、プラットフォームコンポーネント、記憶アルゴリズム、長文コンテキスト向けアテンション、スキルコーパス、長期評価ベンチマークがそれぞれ専門リポジトリとして整備され、エンドツーエンドの記憶スタックを構成します。

### EverMind リポジトリ一覧

<table>
<tr>
<th colspan="2">メモリランタイム・プラグイン＆SDK</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>（本リポジトリ）</em></td>
<td>エージェントやデバイス向けのローカルファースト・Markdown ネイティブ長期記憶ランタイム。</td>
</tr>
<tr>
<td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>（本リポジトリ内）</em></td>
<td>公式 MCP サーバー（<code>uvx everos-mcp</code>）および Claude Code・Codex・OpenClaw・Hermes Agent・DeepSeek Harness・Dify・Antigravity・VS Code / Copilot CLI 向けの 10 個のホストプラグイン。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>EverMe と EverOS にまたがり、31 のローカル AI ホストに対応するオープンソース CLI（<code>evercli</code>）＆マルチエージェントプラグインスイート。</td>
</tr>
<tr>
<td width="26%"><strong>SDK＆コンポーネント</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a>（PyPI） · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a>（<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>） · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>メモリファーストの能動性（プロアクティビティ）とスキル進化を探求するオープンソースのエージェントハーネス。</td>
</tr>
<tr>
<th colspan="2">アルゴリズム・研究・評価</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>EverOS を支えるステートレスな抽出・ランキング・パース・記憶オペレーター群。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>長期会話の粗密（Coarse-to-Fine）検索を実現するハイパーグラフベースの階層型メモリ。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>スケーラブルな潜在記憶と 1 億トークン級コンテキストを実現する Memory Sparse Attention。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>検索・評価ツール付きで整備された、すぐ検索に使えるエージェントスキルコーパス。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>メモリシステムにおける事実想起・応用推論・パーソナライズ汎化性能を評価するベンチマーク。</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>エージェントの自己進化・転移効率・エラー回避・スキル活用を長期的に評価するベンチマーク。</td>
</tr>
</table>

<br>

### ローンチパートナー

EverMind および EverOS と連携し、エージェントやワークフローへ共有可能な永続的記憶をもたらす公式・オープンソースのエコシステムパートナーです。各ポスターをクリックすると X の発表投稿をご覧いただけます。

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody：エージェントを切り替えても、記憶はそのまま。](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

エージェントを切り替えても記憶はそのまま。Lody 内のコーディングエージェント間を移動しても、コンテキストがシームレスに引き継がれます。

[発表投稿](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![EverOS メモリ、OpenClaw 2.0 に対応](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

OpenClaw 2.0 にリリース初日から EverOS メモリを統合。応答前の自動リコールと各ターン後の自動キャプチャに対応します。

[発表投稿](https://x.com/evermind/status/2094693219695255703) · [セットアップガイド](../../plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify：すべての Dify ワークフローに長期記憶を](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

あらゆる Dify ワークフローに長期記憶を追加。セルフホスト環境・クラウド環境のどちらにも対応しています。

[発表投稿](https://x.com/evermind/status/2092916532045394307) · [セルフホスト版プラグイン](../../plugins/dify/README.md) · [クラウド版プラグイン](../../plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code：Kimi Code が共有メモリに対応](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Kimi Code 向けの共有メモリ。ワンプロンプトのセットアップで、他のエージェントがすでに学習しているコンテキストをそのまま再利用できます。

[発表投稿](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## ドキュメント

- [docs/agent-install.md](../agent-install.md) — ローカル EverOS および EverOS Cloud 向けエージェント支援セットアップガイド
- [plugins/README.md](../../plugins/README.md) — 公式プラグイン、インストールコマンド、関連エコシステムパッケージ一覧
- [QUICKSTART.md](../../QUICKSTART.md) — エンドツーエンドのチュートリアルと API レスポンス例
- [docs/api.md](../api.md) — HTTP API v2 完全リファレンス
- [docs/storage_layout.md](../storage_layout.md) — ディスク上の Markdown ツリー、フロントマター、インデックス構成
- [docs/how-memory-works.md](../how-memory-works.md) — Markdown・SQLite・LanceDB とリコール処理の仕組み
- [docs/mcp.md](../mcp.md) — `everos-mcp` 経由で Claude Code・Codex・Claude Desktop・Cursor を接続
- [docs/multimodal.md](../multimodal.md) — 画像・PDF・音声・Office ファイルの取り込み
- [docs/device-assistant.md](../device-assistant.md) — マルチユーザーデバイス向け書き込みパスと所有権ルール
- [docs/use-cases.md](../use-cases.md) — ユースケース一覧とインテグレーション例
- [benchmarks/README.md](../../benchmarks/README.md) — LoCoMo・LongMemEval・EverMemBench・SubtleMemory 結果の再現手順
- [docs/engineering.md](../engineering.md) — コントリビューター向け開発リファレンス：ビルド・テスト・CI・規約
- [docs/migration-to-1.0.0.md](../migration-to-1.0.0.md) — レガシー API からの移行ガイド
- [CHANGELOG.md](../../CHANGELOG.md) — リリースノート
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — コントリビューション方法

<br>

<a id="community--contributing"></a>
## コミュニティ＆コントリビューション

[Discord](https://discord.gg/QHQ2YYp7cH)、[WeCom](https://github.com/EverMind-AI/EverOS/discussions/67)、または [X (@evermind)](https://x.com/evermind) でコミュニティにぜひご参加ください。記憶手法、ベンチマーク、インテグレーション、ドキュメント、バグ修正など幅広いコントリビューションを歓迎しています。PR を作成する前に [Issues](https://github.com/EverMind-AI/EverOS/issues) と [CONTRIBUTING.md](../../CONTRIBUTING.md) をご確認ください。

ディスカッション、コラボレーション、EverOS を使って構築したプロジェクトの共有などは、メンテナーの [@ElliotChen](https://x.com/ElliotChen)（X）または [@cyfyifanchen](https://github.com/cyfyifanchen)（GitHub）までお気軽にご連絡ください。

### 開発環境のセットアップ

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # ./.venv を作成して依存パッケージをインストール
uv run everos init        # ~/.everos/everos.toml に OpenRouter キーを追加
uv run everos --help
make test
```

### コントリビューター

EverOS の開発に協力してくださったすべての皆さまに感謝します（Git 履歴整理以前のマージ済み PR 履歴から復元された初期コントリビューターを含みます。[リアルタイムのコミットグラフ](https://github.com/EverMind-AI/EverOS/graphs/contributors)）。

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

### スター数の推移

EverOS があなたのエージェントスタックの役に立ったら、オープンソースのメモリコミュニティを応援するためにもぜひスターをお願いします。

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="スター数の推移チャート" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### ライセンス

[Apache License 2.0](../../LICENSE) — サードパーティの権利表記については [NOTICE](../../NOTICE) を参照してください。

### 引用

研究で EverOS を使用する場合は、[CITATION.md](../../CITATION.md) を参照してください。
