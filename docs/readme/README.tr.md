<div align="center">

![EverOS: her yapay zeka ajanı için paylaşımlı, yerel öncelikli Markdown bellek](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <strong>Türkçe</strong> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

<h2 align="center">EverOS'u ajanlarınızda bugün kullanın.</h2>

<p align="center">
  Claude Code, Codex'te aldığınız kararları hatırlar. OpenClaw, Hermes'in bıraktığı yerden devam eder.<br>
  Diskinizde gerçek Markdown dosyaları — ne bir veritabanı kara kutusu ne de sanal bir dosya sistemi.<br>
  Apache-2.0 · 31 ajan + uç donanım · <strong>LoCoMo'da 1 numara (94.61%)</strong> ve <strong>LongMemEval (94.00%)</strong>.
</p>

</div>

## Başlarken

<details open>
<summary><strong>Seçenek 1 · Ajanınız kursun (önerilen)</strong></summary>

<br>

Bunu **Claude Code, Codex, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode veya WorkBuddy** içine yapıştırın:

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>Seçenek 2 · Manuel bağlanın (tek komutluk eklentiler veya kurulumsuz Cloud MCP)</strong></summary>

<br>

```bash
# Claude Code
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# OpenClaw ve LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Claude Desktop veya herhangi bir stdio MCP istemcisi
uvx everos-mcp
```

**Yerel kurulum gerektirmez:** OAuth MCP istemcilerini (Claude, ChatGPT veya Resmi MCP Registry `io.github.EverMind-AI/everos` üzerinden VS Code) doğrudan `https://everos-mcp.evermind.ai/mcp` adresine bağlayın ([Cloud MCP kılavuzu](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="21%" valign="middle"><strong>Kodlama Ajanları</strong></td>
<td><a href="../../plugins/claude-code/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude Code" width="14" height="14" valign="middle" /> Claude Code</kbd></a> <a href="../../plugins/codex/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-codex.png" alt="Codex" width="14" height="14" valign="middle" /> Codex</kbd></a> <a href="../../plugins/dsh/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dsh.png" alt="DeepSeek Harness" width="14" height="14" valign="middle" /> DeepSeek Harness</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-opencode.png" alt="OpenCode" width="14" height="14" valign="middle" /> OpenCode</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kimi.png" alt="Kimi Code" width="14" height="14" valign="middle" /> Kimi Code</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-minimax.png" alt="MiniMax Code" width="14" height="14" valign="middle" /> MiniMax Code</kbd></a><br><a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-devin.png" alt="Devin" width="14" height="14" valign="middle" /> Devin</kbd></a> <a href="../../plugins/agent-plugin/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-vscode.png" alt="VS Code / Copilot" width="14" height="14" valign="middle" /> VS Code / Copilot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-pi.png" alt="Pi" width="14" height="14" valign="middle" /> Pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kilo.png" alt="Kilo Code" width="14" height="14" valign="middle" /> Kilo Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qwen.png" alt="Qwen Code" width="14" height="14" valign="middle" /> Qwen Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cline.png" alt="Cline" width="14" height="14" valign="middle" /> Cline</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qoder.png" alt="Qoder" width="14" height="14" valign="middle" /> Qoder</kbd></a></td>
</tr>
<tr>
<td width="21%" valign="middle"><strong>Kişisel ve Otonom</strong></td>
<td><a href="../../plugins/openclaw/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openclaw.png" alt="OpenClaw" width="14" height="14" valign="middle" /> OpenClaw &amp; LobsterAI</kbd></a> <a href="../../plugins/hermes/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-hermes.png" alt="Hermes" width="14" height="14" valign="middle" /> Hermes</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-workbuddy.png" alt="WorkBuddy" width="14" height="14" valign="middle" /> WorkBuddy</kbd></a> <a href="https://github.com/EverMind-AI/astrbot_plugin_everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-astrbot.png" alt="AstrBot" width="14" height="14" valign="middle" /> AstrBot</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude" width="14" height="14" valign="middle" /> Claude</kbd></a><br><a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openai.png" alt="ChatGPT" width="14" height="14" valign="middle" /> ChatGPT</kbd></a> <a href="https://github.com/EverMind-AI/Raven"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raven.png" alt="Raven" width="14" height="14" valign="middle" /> Raven</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langbot.png" alt="LangBot" width="14" height="14" valign="middle" /> LangBot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-omp.png" alt="oh-my-pi" width="14" height="14" valign="middle" /> oh-my-pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-everme.png" alt="EverMe CLI" width="14" height="14" valign="middle" /> EverMe CLI</kbd></a></td>
</tr>
<tr>
<td width="21%" valign="middle"><strong>İş Akışları ve SDK'ler</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify Öz Barındırmalı" width="14" height="14" valign="middle" /> Dify Öz Barındırmalı</kbd></a> <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify Bulut" width="14" height="14" valign="middle" /> Dify Bulut</kbd></a> <a href="https://www.convex.dev/components/everos-ai/convex"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-convex.png" alt="Convex" width="14" height="14" valign="middle" /> Convex</kbd></a> <a href="../../plugins/nemo-relay/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-nvidia.png" alt="NVIDIA NeMo Relay" width="14" height="14" valign="middle" /> NVIDIA NeMo Relay</kbd></a><br><a href="../../plugins/mcp/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-mcp.png" alt="everos-mcp" width="14" height="14" valign="middle" /> everos-mcp</kbd></a> <a href="https://pypi.org/project/everos-cloud/"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-python.png" alt="everos-cloud" width="14" height="14" valign="middle" /> everos-cloud</kbd></a> <a href="../../examples/langfuse/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langfuse.png" alt="Langfuse" width="14" height="14" valign="middle" /> Langfuse</kbd></a> <a href="../../examples/memtrace/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-memtrace.png" alt="MemTrace" width="14" height="14" valign="middle" /> MemTrace</kbd></a> <a href="../../docs/mcp.md"><kbd>+ herhangi bir MCP istemcisi</kbd></a></td>
</tr>
</table>

[Tüm eklentiler →](../../plugins/README.md) · [Ajan kurulum kılavuzu →](../../docs/agent-install.md) · [MCP kurulumu →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## Neden EverOS

Çoğu bellek aracı, ajanlarınızın bildiklerini bir vektör deposunun, bir Postgres veritabanının veya özel bir CLI arkasındaki sanal bir dosya sisteminin içine hapseder. Onu açamaz, farkını (diff) inceleyemez veya yanınızda taşıyamazsınız.

EverOS, kalıcı belleği **`~/.everos/` içinde gerçek `.md` dosyaları** olarak saklar — VS Code'da inceleyin, Obsidian'da gezinin, Git ile sürümleyin ve SQLite çalışma zamanı durumunu koruyarak türetilmiş arama dizinini istediğiniz zaman `everos cascade rebuild` ile yeniden oluşturun.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # gelişen kullanıcı profili
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # günlük konuşma bellekleri
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # yeniden kullanılabilir ajan becerileri
│   └── knowledge/                       # paylaşımlı bilgi ve wiki
└── .index/                              # SQLite durumu + yeniden oluşturulabilir LanceDB dizini
```

- **Gerçekten size ait dosyalar** — bir `.md` dosyasını düzenlediğinizde bağlı tüm ajanlar güncellemeyi anında görür; sıfır harici veritabanı sunucusu (Postgres, MongoDB, Redis veya Qdrant gerekmez).
- **Kullanıcıyı hatırlar, ajanı geliştirir** — kullanıcı tercihlerini (`user.md`), yeniden kullanılabilir ajan becerilerinden (`SKILL.md`) ve paylaşımlı bilgiden temiz biçimde ayrı tutar; `user_id`, `app_id` ve `project_id` ile kapsamlandırır.
- **Ajanlar, dosyalar ve uç donanım** — 31 yerel ajan, çok modlu girdiler (görseller, PDF'ler, ses, Office belgeleri) ve paylaşımlı fiziksel cihazlar (ses izi toplantı odaları, kokpitler, akıllı gözlükler, AI PC'ler, robotlar) genelinde çalışır.

### EverOS Karşılaştırması

| | **EverOS** | **OpenViking** | **Hindsight** | **Mem0** |
| :--- | :--- | :--- | :--- | :--- |
| **Doğruluk kaynağı** | **Diskte gerçek `.md` dosyaları** (`~/.everos/`, doğrudan Git ve Obsidian uyumlu) | Sanal `viking://` dosya sistemi (yerel FS / S3 üzerinde AGFS + vektör dizini; `ov` CLI / Studio) | PostgreSQL (`pg0` veya harici Postgres / Oracle) | Vektör veritabanı (Qdrant / Chroma vb.; Cloud'da yerleşik Graph Memory) |
| **Lisans** | **Apache-2.0** | AGPL-3.0 | MIT | Apache-2.0 |
| **Neleri geliştirir** | Kullanıcı profili + epizodik anılar + **yeniden kullanılabilir `SKILL.md`** + wiki | Kaynaklar + L0/L1/L2 özetleri + bellekler ve beceriler | Olgular + gözlemler + zihinsel modeller | Çıkarılan kullanıcı / oturum olguları |
| **Modlar ve cihazlar** | Metin + **görseller, PDF, ses, Office + ses izi / uç cihazlar** | Metin, belgeler, depolar ve VLM kaynakları | Konuşmalar ve metin | Konuşmalar ve uygulama durumu |
| **Sıfır altyapılı yerel mod** | **Evet** (dosyalar + gömülü SQLite ve LanceDB) | Yerel sunucu (embedding + VLM gerekir) | Gömülü `pg0` veya Docker | Gömülü kütüphane veya Docker / Cloud |

[Depolama düzeni →](../../docs/storage_layout.md) · [Bellek nasıl çalışır →](../../docs/how-memory-works.md)

## Kıyaslamalar

<table>
<thead>
<tr>
<th width="300" align="left">Kıyaslama</th>
<th width="200" align="left">Soru Sayısı</th>
<th width="240" align="left">Doğruluk</th>
<th width="460" align="left">Yanıt modeli</th>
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

<sub>* <code>gpt-4.1-mini</code> ile yapılan üç <code>agentic</code> çalıştırmanın en iyisi (yapılandırmalar genelinde <strong>95.78%</strong> seviyesine kadar). Yerel arama gecikmesi: medyan <strong>0.27 s</strong> (<code>hybrid</code>), <strong>6.7 s</strong> (<code>agentic</code>).</sub>

[Kıyaslamaları yeniden üretin →](../../benchmarks/README.md) · [LoCoMo yapılandırmaları →](../../benchmarks/locomo.md) · [İşlem hacmi →](../../benchmarks/throughput.md)

## EverOS ile Geliştirin

**Python 3.12+** ve tek bir LLM API anahtarıyla yerel olarak barındırın (varsayılan olarak [OpenRouter](https://openrouter.ai/keys); OpenAI uyumlu herhangi bir sağlayıcıyı veya Ollama'yı destekler) ya da [`everos-cloud`](https://pypi.org/project/everos-cloud/) kullanın.

```bash
pip install everos && everos init   # ~/.everos/everos.toml içinde [llm] altına api_key değerini ekleyin
everos server start                 # http://127.0.0.1:8000 (/health) adresinde dinler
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
<summary>Model yapılandırması, curl örneği ve çok modlu kurulum</summary>

<br>

| Bölüm | Etkinleştirdiği özellikler | Şablon varsayılanı |
| --- | --- | --- |
| `[llm]` | Yazma işlemleri, Markdown depolama, anahtar kelime araması | `openai/gpt-4.1-mini` (OpenRouter) |
| `+ [embedding]` | Hibrit/vektör araması, yansıtma, beceriler | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Ajan tabanlı arama, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Görseller, PDF'ler, ses, Office belgeleri | `google/gemini-3.8-flash` (OpenRouter) |

```bash
TS=$(($(date +%s)*1000))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default","messages":[{"sender_id":"alice","role":"user","timestamp":'"$TS"',"content":"I prefer a cabin temperature of 22 degrees Celsius."}]}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' -d '{"user_id":"alice","app_id":"default","project_id":"default","query":"cabin temperature","method":"keyword","top_k":5}'
```

Çok modlu ek paketler: `pip install 'everos[multimodal]'` (Office dosyaları için ayrıca LibreOffice gerekir; bkz. [docs/multimodal.md](../../docs/multimodal.md)).

</details>

[Hızlı başlangıç →](../../QUICKSTART.md) · [API v2 referansı →](../../docs/api.md) · [Çok modlu belgeler →](../../docs/multimodal.md) · [Geçiş kılavuzu →](../../docs/migration-to-1.0.0.md)

## Kullanım Senaryoları

### Kurumsal Senaryolar

Uç ve paylaşımlı donanımlar için kalıcı bellek — ses izi toplantı odaları, akıllı kokpitler, birinci şahıs video akıllı gözlükler, AI PC'ler ve bedenlenmiş robotlar. Açık kaynaklı **EverOS Voiceprint + Bellek** referans yığınımız, yerel 3D-Speaker ses izi tanımayı ve isteğe bağlı [**Voice Isolator** (VoxLock)](https://github.com/cyfyifanchen/EverOS-VoicePrint/blob/main/README.en.md#voice-isolator--overlap--target-speaker-isolation) modülünü — tek CPU iş parçacığında 0 dB çakışan konuşmaları ayırıp hedef konuşmacıya kilitlenen — birinci şahıs görsel yakalama, oturumlar arası çalışma alanı bağlamı ve yalıtılmış EverOS belleği ile birleştirir.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v7.webp" alt="EverOS Voiceprint + Bellek: kullanıcı bazlı EverOS belleği ile eşleştirilmiş yerel konuşmacı tanıma" width="100%"></picture></a>

[Voiceprint Kodu →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Voice Isolator A/B →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#release) · [5 Sahneli Canlı Vitrin →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Canlı 3D Oda →](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [Cihaz Asistanı API'si →](../../docs/device-assistant.md)

<table>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v7.webp" alt="Akıllı Kokpit" width="100%"></picture></a>

**Akıllı Kokpit** · Yerel ses izi ve Voice Isolator, yolcu konuşma karışımı içinde her sürücüye kilitlenir ve klima ile navigasyon ayarlarını otomatik geri yükler.

[Canlı Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive) · [Voice Isolator A/B](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#drive)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v7.webp" alt="Giyilebilir Cihazlar ve Akıllı Gözlükler" width="100%"></picture></a>

**Giyilebilir Cihazlar ve Akıllı Gözlükler** · Birinci şahıs egosantrik video park tabelalarını yakalar ve saatler sonra 3B AR rotası sunar.

[Canlı Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v7.webp" alt="AI PC ve Dizüstü Bilgisayarlar" width="100%"></picture></a>

**AI PC ve Dizüstü Bilgisayarlar** · Oturumlar arası çalışma alanı belleği ertesi sabah etkin slaytı ve açık görevleri kaldığı yerden sürdürür.

[Canlı Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v6.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v7.webp" alt="Bedenlenmiş Yapay Zeka ve Robotlar" width="100%"></picture></a>

**Bedenlenmiş Yapay Zeka ve Robotlar** · Ses izi, Voice Isolator ve uzamsal bellek, gürültülü laboratuvarlarda her mühendisi tanır ve tercih ettiği aktarım tepsisini ve rotasını hatırlar.

[Canlı Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
</tr>
</table>

[Etkileşimli 5 sahneli vitrin →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Voice Isolator kıyaslaması →](https://github.com/cyfyifanchen/EverOS-VoicePrint/blob/main/README.en.md#voice-isolator--overlap--target-speaker-isolation) · [Bağımsız cihaz görünümü →](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42 sn video →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### Topluluk Projeleri

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI Sports Agents" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Akıllı Gözlükler</code><br>
Koşu sonrası özetler için EverOS bellek arka ucuna sahip akıllı gözlük koşu, bisiklet ve kürek ajanları. <a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Kod →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite - EverOS ile Bul" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - EverOS ile Bul</a></strong> &nbsp;<code>Kamu Yararı</code><br>
Olası eşleşmeleri ortaya çıkarmak için ebeveynlerin ve çocukların anlatımlarını eşleştiren anlamsal bellek. <a href="https://evermind.ai/usecase_reunite">Daha fazla bilgi →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Kodlama Ajanları</code><br>
Claude Code, Codex, Gemini ve OpenCode'un canlı PTY süreçleri olarak iş birliği yaptığı tarayıcı tabanlı kolektif zihin. <a href="https://github.com/tt-a1i/hive">Kod →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online Bellek Oyunu" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Bellek Oyunu</a></strong> &nbsp;<code>Bellek Oyunu</code><br>
Günlük planlamayı yaşayan bir görev günlüğüne dönüştüren bellek farkındalığına sahip üretkenlik oyunu. <a href="https://github.com/xunyud/Earth-Online">Kod →</a>
</td>
</tr>
</table>

[Tam kullanım senaryosu galerisi →](../../docs/use-cases.md)

## Açık Kaynak Ekosistemi

<table>
<tr><th colspan="2">Çalışma Zamanı, Eklentiler ve SDK'ler</th></tr>
<tr><td width="26%"><strong>EverOS</strong> <em>(bu depo)</em></td><td>Ajanlar ve cihazlar için yerel öncelikli, Markdown tabanlı uzun süreli bellek çalışma zamanı.</td></tr>
<tr><td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(bu depoda)</em></td><td>Resmi MCP sunucusu (<code>uvx everos-mcp</code>) ile Claude Code, Codex, OpenClaw, Hermes, DSH, NVIDIA NeMo Relay, Dify, Antigravity ve VS Code / Copilot CLI için 11 host eklentisi.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>31 yerel ortamı kapsayan birleşik CLI (<code>evercli</code>) ve çoklu ajan eklenti paketi.</td></tr>
<tr><td width="26%"><strong>SDK'ler ve Bileşenler</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>Bellek öncelikli proaktiflik ve beceri evrimini araştıran açık kaynaklı ajan çatısı.</td></tr>
<tr><th colspan="2">Algoritmalar, Araştırma ve Değerlendirme</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>EverOS'a güç veren durumsuz (stateless) çıkarım, sıralama, ayrıştırma ve bellek operatörleri.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>Uzun süreli kabadan inceye (coarse-to-fine) geri çağırım için hipergraf tabanlı hiyerarşik bellek.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>Ölçeklenebilir gizli bellek ve 100 milyon token bağlamları için Memory Sparse Attention.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>Derlenmiş, aramaya hazır ajan beceri derlemleri ve değerlendirme araçları.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>Olgusal hatırlama, akıl yürütme ve ajan öz-evrimi için boylamsal kıyaslamalar.</td></tr>
</table>

### Lansman İş Ortakları

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · Ajan değiştirin, belleğinizi koruyun. ([X](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody))

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · İlk günden otomatik hatırlama ve yakalama. ([X](https://x.com/evermind/status/2094693219695255703) · [Kurulum](../../plugins/openclaw/README.md))

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · Dify iş akışları için uzun süreli bellek. ([X](https://x.com/evermind/status/2092916532045394307) · [Self-Hosted](../../plugins/dify/README.md) · [Cloud](../../plugins/dify_cloud/README.md))

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · Kodlama yığınınız genelinde paylaşımlı bellek. ([X](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code))

</td>
</tr>
</table>

## Topluluk

- **Discord:** [Topluluğa katılın](https://discord.gg/QHQ2YYp7cH)
- **WeCom:** [EverMind Topluluk Grubu](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X:** [@evermind](https://x.com/evermind) · Bakımcı [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **Belgeler ve Sürümler:** [docs.evermind.ai](https://docs.evermind.ai) · [Mühendislik Kılavuzu](../../docs/engineering.md) · [Değişiklik Günlüğü](../../CHANGELOG.md)

### Katkıda Bulunanlar

EverOS'a katkıda bulunan herkese teşekkür ederiz! Siz de dahil olmak ister misiniz? [Katkı Kılavuzu](../../CONTRIBUTING.md) dosyasına göz atın.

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

### Yıldız Geçmişi

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Yıldız Geçmişi Grafiği" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Lisans

Apache 2.0 — bkz. [LICENSE](../../LICENSE).

<details>
<summary>Atıf (BibTeX)</summary>

```bibtex
@misc{everos2026,
  title={EverOS: The Self-Evolving Memory OS for AI Agents},
  author={EverMind AI},
  year={2026},
  url={https://github.com/EverMind-AI/EverOS}
}
```

</details>
