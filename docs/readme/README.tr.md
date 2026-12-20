<div align="center">

![EverOS, yapay zeka ajanlarına kalıcı bellek kazandırır](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">Web Sitesi</a> · <a href="https://docs.evermind.ai">Dokümantasyon</a> · <a href="https://evermind.ai/blogs">Blog</a>
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <strong>Türkçe</strong> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

</div>

<br>

**Halihazırda kullandığınız tüm yapay zeka ajanlarına tek bir paylaşımlı, yerel öncelikli bellek kazandırın — bugünden başlayarak.**

Claude Code, Cursor'da aldığınız kararları hatırlar. Codex, OpenClaw'ın bıraktığı yerden devam eder. Her bellek makinenizde düz, düzenlenebilir Markdown dosyaları olarak yaşar — **1 numaralı uzun süreli hatırlama performansıyla** desteklenir: LoCoMo'da **94.61%** (**95.78%** seviyesine kadar) ve LongMemEval'de **94.00%**.

[Bugün Başlayın](#use-everos-in-your-agents-today) · [Düz Markdown](#your-memory-plain-markdown-on-your-machine) · [Kıyaslamalar](#benchmarks) · [EverOS ile Geliştirin](#build-with-everos) · [Kullanım Senaryoları](#use-cases) · [Ekosistem](#open-source-ecosystem) · [Topluluk](#community--contributing)

<br>

<a id="use-everos-in-your-agents-today"></a>
## EverOS'u Ajanlarınızda Bugün Kullanın

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="Her ajan için tek bellek: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, WorkBuddy, Lody ve MiniMax Code tek bir EverOS bellek katmanını paylaşır" width="100%">

<br>

**30'dan fazla kodlama ajanı, kişisel ajan ortamı, iş akışı platformu ve gözlemlenebilirlik yığını** arasında tek bir paylaşımlı bellek katmanı — hem yerel açık kaynaklı EverOS'u hem de [EverOS Cloud](https://everos.evermind.ai) hizmetini destekler.

<details open>
<summary><strong>Seçenek 1 · Ajanınız sizin için kursun (önerilen)</strong></summary>

<br>

Bu istemi **Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI veya DeepSeek Harness** içine yapıştırın:

```text
EverOS'u kurmak ve bu ajanı paylaşımlı uzun süreli belleğe bağlamak için
https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md adresindeki adımları izle.

Herhangi bir yapılandırmayı değiştirmeden önce yerel self-hosted EverOS mu yoksa EverOS Cloud mu istediğimi sor.
API anahtarlarını sohbete asla geri yazdırma. İşlem tamamlandığında yeni bir oturumda hatırlamayı nasıl doğrulayacağımı söyle.
```

Tam kurulum yönergeleri için [docs/agent-install.md](../agent-install.md) dosyasına bakın.

</details>

<br>

<details>
<summary><strong>Seçenek 2 · Doğrudan bağlanın (tek komutluk eklentiler veya kurulumsuz Cloud MCP)</strong></summary>

<br>

```bash
# Claude Code (yerel kancalar + beceriler)
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex (yerel kancalar)
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code ve GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw ve LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor, Claude Desktop veya herhangi bir stdio MCP istemcisi (bkz. docs/mcp.md)
uvx everos-mcp

# WorkBuddy, Devin, Kimi Code, OpenCode, Pi ve 31 yerel host (bkz. EverMind-AI/EverMe)
npm install -g @everme/cli
```

Yerel kurulum olmadan başlamayı mı tercih ediyorsunuz? **Claude (Web / Desktop / Mobile)** veya **ChatGPT** uygulamasını doğrudan barındırılan OAuth MCP uç noktasına (`https://everos-mcp.evermind.ai/mcp`) bağlayın ([Cloud MCP kılavuzu](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Kodlama Ajanları ve IDE'ler</strong><br><sub>16 ortam</sub></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../mcp.md">Cursor</a> · <a href="../../plugins/antigravity/README.md">Google Antigravity</a> · <a href="../../plugins/agent-plugin/README.md">VS Code ve Copilot CLI</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a><br><sub>Ayrıca <a href="../mcp.md">MCP</a> ve <a href="https://github.com/EverMind-AI/EverMe">birleşik CLI</a> üzerinden: Kimi Code, OpenCode, Pi, Devin, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Kişisel ve Otonom Ajanlar</strong><br><sub>16 host</sub></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw ve LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude ve ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Ayrıca <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> ve <a href="https://everos.evermind.ai">EverOS Console</a> üzerinden uyumlu: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>İş Akışları, Bileşenler ve SDK'ler</strong><br><sub>Pazar yerlerinde yayında</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify Self-Hosted</a> ve <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify Cloud</a> <em>(Dify Marketplace)</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Convex Bileşeni</a> <em>(Convex Directory)</em> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> <em>(PyPI)</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>(Python SDK)</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Gözlemlenebilirlik ve Topluluk</strong><br><sub>Yerleşik ve açık kaynak</sub></td>
<td><a href="../../examples/langfuse/README.md">Langfuse</a> <em>(yerel OpenTelemetry)</em> · <a href="../../examples/memtrace/README.md">MemTrace</a> <em>(yürütme grafiği ilişkilendirmesi)</em> · <a href="../use-cases.md">TEN Framework ve 15+ topluluk projesi</a></td>
</tr>
</table>

[Tüm eklentiler ve kurulum komutları](../../plugins/README.md) · [Ajan kurulum kılavuzu](../agent-install.md) · [MCP kurulumu](../mcp.md) · [EverOS Console](https://everos.evermind.ai)

<br>

<a id="your-memory-plain-markdown-on-your-machine"></a>
## Belleğiniz, Makinenizde Düz Markdown Olarak

Çoğu ajan belleği bir kara kutudur: metin girer, opak vektörler çıkar ve ajanlarınızın ne hatırladığını göremez ya da düzeltemezsiniz. EverOS, gerçek `.md` dosyalarını doğrudan `~/.everos/` dizinine yazar — SQLite ve LanceDB otomatik olarak senkronize kalırken bunları düzenleyicinizde inceleyebilir, Obsidian'da gezinebilir veya geçmişi Git üzerinde takip edebilirsiniz.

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
└── .index/                              # türetilmiş SQLite + LanceDB (yeniden oluşturulabilir)
```

- **Her ajan genelinde tek bellek.** Kendinizi tekrar etmeden kodlama ajanları, masaüstü asistanları ve iş akışı botları arasında geçiş yapın — bellekler `user_id`, `app_id` ve `project_id` ile temiz biçimde kapsamlandırılarak kullanıcı tercihleri ajan deneyiminden ayrı tutulur.

- **Tek doğruluk kaynağı olarak Markdown.** Profiller, günlük epizotlar ve öğrenilen beceriler diskte düz `.md` dosyaları olarak bulunur. Farkları inceleyin, Git ile geri alın veya güncelliğini yitirmiş bir tercihi doğrudan düzenleyin.

- **Hafif yerel yığın.** Markdown + SQLite + LanceDB, bir dosya izleyici aracılığıyla otomatik olarak senkronize kalır — MongoDB, Redis veya harici bir vektör kümesi gerekmez. Anahtar kelime araması, tek bir LLM anahtarıyla ek kurulum gerektirmeden doğrudan çalışır.

- **Çok modlu ve sürekli gelişen yapı.** Metin, görsel, PDF, ses ve Office dosyalarını aynı aranabilir belleğe aktarın. Arka plandaki yansıtma (reflection) süreci ilgili epizotları birleştirir; profilleri ve becerileri kaynak kanıtlara geri bağlantılarla sürekli iyileştirir.

Bellek dosyaları ve yerel dizinler kendi makinenizde kalır. Barındırılan modelleri yapılandırdığınızda, yalnızca model işleme için gönderilen içerik yapılandırdığınız sağlayıcıya ulaşır. Bkz. [docs/storage_layout.md](../storage_layout.md) ve [docs/how-memory-works.md](../how-memory-works.md).

<br>

<a id="benchmarks"></a>
## Kıyaslamalar

Son teknoloji uzun süreli hatırlama performansıyla desteklenen gündelik çoklu ajan kullanımı — yerel bir yığın üzerinde hibrit geri çağırımı saniyenin altında tutar.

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

\* **LoCoMo doğruluğu**, yayımlanan `gpt-4.1-mini` yapılandırmasıyla gerçekleştirilen üç `agentic` çalıştırmasının en iyi sonucudur ve tartışmalı 99 soru, denetlenmiş referans yanıtlar üzerinden yeniden değerlendirilmiştir; tüm model yapılandırmaları genelinde `hybrid` **94.94%** ve `agentic` **95.78%** skoruna ulaşır ([tüm yapılandırmaları karşılaştırın](../../benchmarks/locomo.md)). LongMemEval, EverMemBench ve SubtleMemory için çıkarım ve karar verici modelleri [benchmarks/README.md](../../benchmarks/README.md#results) dosyasında belgelenmiştir.

**Arama gecikmesi** (son yanıt üretimi hariç ayrı olarak ölçülmüştür): `hybrid` ile medyan **0.27 s**, 94.61% skorunu elde eden `agentic` kurulumuyla **6.7 s**.

[Kıyaslamaları yeniden üretin](../../benchmarks/README.md) · [İşlem hacmi (throughput) testleri](../../benchmarks/throughput.md)

<br>

<a id="build-with-everos"></a>
## EverOS ile Geliştirin

EverOS'u yerel olarak çalıştırın ve HTTP API v2 aracılığıyla uzun süreli belleği doğrudan kendi uygulamalarınıza, ajanlarınıza veya cihazlarınıza entegre edin (veya yönetilen [`everos-cloud`](https://pypi.org/project/everos-cloud/) Python SDK'sini ve [Convex bileşenini](https://www.convex.dev/components/everos-ai/convex) kullanın).

**Python 3.12+** ve bir adet [OpenRouter API anahtarına](https://openrouter.ai/keys) ihtiyacınız vardır.

### 1. Kurulum ve yapılandırma

```bash
pip install everos        # veya: uv pip install everos
everos init               # ~/.everos/everos.toml ve ome.toml dosyalarını oluşturur
```

`~/.everos/everos.toml` dosyasını açın ve `[llm]` altında `api_key` değerini ayarlayın. Bu tek anahtar yazma işlemlerini, Markdown depolamayı ve anahtar kelime aramasını etkinleştirir; diğer tüm bölümler isteğe bağlıdır.

| Bölüm | Etkinleştirdiği özellikler | Şablon varsayılanı (sağlayıcı) |
| --- | --- | --- |
| `[llm]` | Ekleme (`add`), flush, Markdown depolama, anahtar kelime araması | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(isteğe bağlı)* | `llm_multiround` araması için karar verici (decider) | Üzerine yazılmadıkça `[llm]` ayarını devralır |
| `+ [embedding]` | Vektör/kullanıcı hibrit araması, yansıtma, beceri çıkarımı | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Ajan tabanlı arama, ajan hibrit araması, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Görseller, PDF'ler, ses dosyaları ve Office belgeleri | `google/gemini-3.8-flash` (OpenRouter) |

- `[embedding]` ve `[rerank]` şablonda varsayılan olarak DeepInfra'yı kullanır; bu nedenle bunları etkinleştirmek için bir DeepInfra anahtarı gerekir (veya `base_url` değerini uyumlu başka bir sağlayıcıya yönlendirebilirsiniz).
- Kıyaslama çalıştırmaları [veri kümesine özel model ayarlarını](../../benchmarks/README.md#results) kullanır; alternatifler için [LoCoMo karşılaştırma tablosuna](../../benchmarks/locomo.md#results-by-model-and-retrieval-method) göz atın.
- Özel bir bellek kök dizini için `everos init --root <path>` komutunu kullanın ve sonraki komutlara aynı `--root` parametresini verin.

### 2. Sunucuyu başlatın

```bash
everos server start
curl http://127.0.0.1:8000/health   # ikinci terminalde: "status":"ok" yanıtını kontrol edin
```

`/health` uç noktası hangi yeteneklerin etkin olduğunu bildirir. Yalnızca `[llm]` yapılandırıldığında `embed` ve `rerank` değerleri `false` kalır ve bunları gerektiren uç noktalar HTTP 422 döndürür.

### 3. İlk belleğinizi ekleyin ve arayın

Tüm etkin uç noktalar `/api/v2` altında yer alır (tam sözleşme için bkz. [docs/api.md](../api.md); `/api/v1` eski sürüm takma adıdır).

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. Bir konuşma kaydedin
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. Kalıcı Markdown belleği çıkarmak için oturum sonunda flush çağırın
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. Belleği arayın (yalnızca LLM kurulumunda "keyword" kullanın; varsayılan "hybrid"dir)
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

Oluşturulan Markdown dosyalarını incelemek için `~/.everos` dizinini açın (dizin hâlâ güncelleniyorsa birkaç saniye bekleyip aramayı yeniden çalıştırın). Tam yanıt yükleri için [QUICKSTART.md](../../QUICKSTART.md) dosyasına bakın.

<details>
<summary>curl kullanmayı mı tercih ediyorsunuz? Aynı add → flush → search akışını terminalden çalıştırın</summary>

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
<summary>İsteğe bağlı: Çok modlu dosyalar (görseller, PDF'ler, ses dosyaları ve Office belgeleri)</summary>

<br>

```bash
pip install 'everos[multimodal]'             # cairosvg üzerinden SVG desteği ekler
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

Ardından `~/.everos/everos.toml` dosyasında `[multimodal]` bölümünü yapılandırın. LibreOffice yalnızca `soffice` aracının önce PDF'ye dönüştürdüğü Office belgeleri (`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`) için gereklidir; yüklü değilse Office yüklemeleri HTTP 415 döndürürken PDF, görsel, ses, HTML ve e-posta yüklemeleri etkilenmeden çalışmaya devam eder. Ayrıntılar için [docs/multimodal.md](../multimodal.md) dosyasına bakın.

</details>

<br>

<a id="use-cases"></a>
## Kullanım Senaryoları

### Kurumsal Senaryolar

EverOS, gündelik kişisel ajanlardan üretim ortamındaki çok kullanıcılı donanım ve kurumsal kurulumlara kadar ölçeklenir. Paylaşımlı araçlar, giyilebilir cihazlar, dizüstü bilgisayarlar ve bedenlenmiş robotlarda cihaz, yerel kimlik ve sensör bağlamını EverOS ile eşleştirerek her kişinin kendi yalıtılmış ve kalıcı belleğini korumasını sağlar (bkz. [docs/device-assistant.md](../device-assistant.md)).

#### Referans uygulama: EverOS Voiceprint + Bellek

EverOS üzerinde uçtan uca eksiksiz bir **Voiceprint + Bellek** referans yığını geliştirip açık kaynaklı olarak yayımladık; diğer donanım kategorileri için özel referans uygulamalar da yakında eklenecektir. Tek bir mikrofon aynı odadaki birden fazla konuşmacıyı destekler: yerel ve ücretsiz 3D-Speaker ses izleri (voiceprint) kimin konuştuğunu belirler ve Windows, macOS ve Linux üzerinde her konuşma turunu ilgili kişinin EverOS kimliğine bağlar.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Bellek: kullanıcı bazlı EverOS belleği ile eşleştirilmiş yerel konuşmacı tanıma" width="100%"></a>

[Kod](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Canlı 3D Oda](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [Sürüm Teslim Kılavuzu](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [Cihaz asistanı API'si](../device-assistant.md)

<br>

#### Dört hedef donanım kurulumu

<table>
<tr>
<td width="50%" valign="top">

[![Akıllı Kokpit: paylaşımlı araç ses izi bellek demosu](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### Akıllı Kokpit · "Böyle tam istediğim gibi."

Ses izi kimliğini kabin klima durumuyla eşleştirin; böylece her sürücünün tercih ettiği sıcaklık bir sonraki yolculukta otomatik olarak hatırlansın.

[Canlı Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![Giyilebilir Cihazlar ve Akıllı Gözlükler: park yeri ses izi bellek demosu](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### Giyilebilir Cihazlar ve Akıllı Gözlükler · "Nereye park ettiğimi hatırla."

Sesli ipuçlarını kamera kareleri ve konum bağlamıyla eşleştirin — park yerini ve fotoğrafı kaydedin, kullanıcı geri döndüğünde ikisini birden gösterin.

[Canlı Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![AI PC ve Dizüstü Bilgisayarlar: sunum devamı ses izi bellek demosu](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### AI PC ve Dizüstü Bilgisayarlar · "Yarın buradan devam edelim."

Sesli niyeti etkin ekran bağlamıyla eşleştirin — sunumu ve tam slayt numarasını kaydedin ki çalışma ertesi sabah kaldığı yerden kesintisiz devam etsin.

[Canlı Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![Bedenlenmiş Yapay Zeka ve Robotlar: kupa yerleştirme ses izi bellek demosu](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### Bedenlenmiş Yapay Zeka ve Robotlar · "Kupamın yeri burası."

Konuşmacı kimliğini işaret etme hareketleri ve uzamsal koordinatlarla eşleştirin — kupayı yerleştirmeden önce her kişinin tercih ettiği noktayı hatırlayın.

[Canlı Demo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[Etkileşimli tarayıcı önizlemesi](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [42 saniyelik demo videosu](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [Cihaz asistanı API'si](../device-assistant.md)

*Not: tarayıcı simülasyonları sayfa yenilendiğinde sıfırlanır; EverOS'a yazmaz veya gerçek donanımı kontrol etmez.*

<details>
<summary>Mikrofonla yerel olarak kalıcı ses belleğini test edin</summary>

<br>

[EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) referans uygulamasını EverOS'a bağlı olarak yerel makinenizde çalıştırın. Konuşmacıları cihaz üzerinde eşleştirir ve belirsiz eşleşmelerde okuma ve yazma işlemlerini atlar; üretim kurulumlarında kullanıcı kimlik doğrulaması ve izin denetimi ayrıca uygulanmalıdır.

</details>

<br>

### Topluluk Projeleri

EverOS topluluğu tarafından geliştirilen açık kaynaklı uygulamaları, iş akışlarını ve deneyleri keşfedin. Bu depoda paketlenmiş örnekler dahil tam galeri için [docs/use-cases.md](../use-cases.md) dosyasına bakın.

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="Akıllı Gözlükler için AIUI Sports Agents" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Akıllı Gözlükler</code><br><br>
Koşu, bisiklet ve salon küreğini kapsayan akıllı gözlük spor ajanları; koşu sonrası özetler için isteğe bağlı EverOS uyumlu bellek arka ucu sözleşmesi sunar.<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Kod</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite - EverOS ile Bul" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - EverOS ile Bul</a></strong> &nbsp;<code>Kamu Yararı</code><br><br>
Ebeveynler hatırladıklarını, çocuklar ise anımsadıklarını anlatır; Reunite olası eşleşmeleri ortaya çıkarmak için anlamsal bellek kullanır.<br><br>
<a href="https://evermind.ai/usecase_reunite">Daha fazla bilgi</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Kodlama Ajanları</code><br><br>
Claude Code, Codex, Gemini ve OpenCode'un gerçek PTY süreçleri olarak iş birliği yaptığı, CLI kodlama ajanları için tarayıcı tabanlı kolektif zihin (hive-mind).<br><br>
<a href="https://github.com/tt-a1i/hive">Kod</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online Bellek Oyunu" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online Bellek Oyunu</a></strong> &nbsp;<code>Bellek Oyunu</code><br><br>
Günlük planlamayı yaşayan bir görev günlüğüne dönüştüren bellek farkındalığına sahip bir üretkenlik oyunu.<br><br>
<a href="https://github.com/xunyud/Earth-Online">Kod</a>
</td>
</tr>
</table>

<br>

<a id="open-source-ecosystem"></a>
## Açık Kaynak Ekosistemi

EverOS, **EverMind açık kaynak ekosisteminin** çekirdek çalışma zamanıdır. Özel olarak ayrılmış depolar; ajan eklentileri, SDK'ler, platform bileşenleri, bellek algoritmaları, uzun bağlam dikkati, beceri derlemleri ve boylamsal kıyaslamaları kapsayarak uçtan uca tek bir bellek yığınında birleşir.

### EverMind Depoları

<table>
<tr>
<th colspan="2">Bellek Çalışma Zamanı, Eklentiler ve SDK'ler</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>(bu depo)</em></td>
<td>Ajanlar ve cihazlar için yerel öncelikli, Markdown tabanlı uzun süreli bellek çalışma zamanı.</td>
</tr>
<tr>
<td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(bu depoda)</em></td>
<td>Resmi MCP sunucusu (<code>uvx everos-mcp</code>) ile Claude Code, Codex, OpenClaw, Hermes Agent, DeepSeek Harness, Dify, Antigravity ve VS Code / Copilot CLI için 10 host eklentisi.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>EverMe ve EverOS genelinde 31 yerel yapay zeka ortamını kapsayan açık kaynaklı CLI (<code>evercli</code>) ve çoklu ajan eklenti paketi.</td>
</tr>
<tr>
<td width="26%"><strong>SDK'ler ve Bileşenler</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> (PyPI) · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> (<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>) · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>Bellek öncelikli proaktiflik ve beceri evrimini araştıran açık kaynaklı ajan çatısı.</td>
</tr>
<tr>
<th colspan="2">Algoritmalar, Araştırma ve Değerlendirme</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>EverOS'a güç veren durumsuz (stateless) çıkarım, sıralama, ayrıştırma ve bellek operatörleri.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>Uzun süreli konuşmalarda kabadan inceye (coarse-to-fine) geri çağırım için hipergraf tabanlı hiyerarşik bellek.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>Ölçeklenebilir gizli bellek ve 100 milyon token bağlamları için Memory Sparse Attention.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>Geri çağırım ve değerlendirme araçlarıyla birlikte derlenmiş, aramaya hazır ajan beceri derlemleri.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>Bellek sistemlerinde olgusal hatırlama, uygulamalı akıl yürütme ve kişiselleştirilmiş genelleme değerlendirmesi.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>Ajanların öz-evrimi, aktarım verimliliği, hata önleme ve beceri kullanımının boylamsal değerlendirmesi.</td>
</tr>
</table>

<br>

### Lansman İş Ortakları

Ajanlara ve iş akışlarına paylaşımlı ve kalıcı bellek sunmak için EverMind ve EverOS ile iş birliği yapan resmi ve açık kaynaklı ekosistem ortakları. X'teki duyuruyu görüntülemek için herhangi bir afişe tıklayın.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody: Ajan değiştirin. Belleğinizi koruyun.](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

Ajan değiştirin, belleğinizi koruyun: bağlam artık Lody'deki kodlama ajanları arasında sizi kesintisiz olarak takip eder.

[Duyuru](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![EverOS belleği, OpenClaw 2.0 için hazır](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

OpenClaw 2.0 için ilk günden hazır EverOS belleği: her yanıttan önce otomatik hatırlama ve her turdan sonra otomatik yakalama.

[Duyuru](https://x.com/evermind/status/2094693219695255703) · [Kurulum kılavuzu](../../plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify: Her Dify iş akışı için uzun süreli bellek](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

Her Dify iş akışı için uzun süreli bellek; hem self-hosted hem de bulut kurulumları için kullanılabilir.

[Duyuru](https://x.com/evermind/status/2092916532045394307) · [Self-hosted eklenti](../../plugins/dify/README.md) · [Bulut eklentisi](../../plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code: Kimi Code artık paylaşımlı belleğe sahip](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Kimi Code için paylaşımlı bellek: tek istemlik kurulum, diğer ajanlarınızın zaten bildiği bağlamı yeniden kullanmasını sağlar.

[Duyuru](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## Dokümantasyon

- [docs/agent-install.md](../agent-install.md) — Yerel EverOS ve EverOS Cloud için ajan destekli kurulum kılavuzu
- [plugins/README.md](../../plugins/README.md) — Resmi eklentiler, kurulum komutları ve tamamlayıcı ekosistem paketleri
- [QUICKSTART.md](../../QUICKSTART.md) — Uçtan uca kılavuz ve örnek API yanıtları
- [docs/api.md](../api.md) — Eksiksiz HTTP API v2 referansı
- [docs/storage_layout.md](../storage_layout.md) — Disk üzerindeki Markdown ağaç yapısı, frontmatter ve dizin düzeni
- [docs/how-memory-works.md](../how-memory-works.md) — Markdown, SQLite, LanceDB ve hatırlama akışı
- [docs/mcp.md](../mcp.md) — Claude Code, Codex, Claude Desktop ve Cursor'ı `everos-mcp` üzerinden bağlama
- [docs/multimodal.md](../multimodal.md) — Görsel, PDF, ses ve Office dosyalarını aktarma
- [docs/device-assistant.md](../device-assistant.md) — Çok kullanıcılı cihaz yazma yolu ve sahiplik kuralları
- [docs/use-cases.md](../use-cases.md) — Tam kullanım senaryosu galerisi ve entegrasyon örnekleri
- [benchmarks/README.md](../../benchmarks/README.md) — LoCoMo, LongMemEval, EverMemBench ve SubtleMemory sonuçlarını yeniden üretme
- [docs/engineering.md](../engineering.md) — Katkıda bulunanlar için mühendislik referansı: derleme, test, CI ve kurallar
- [docs/migration-to-1.0.0.md](../migration-to-1.0.0.md) — Eski API geçiş notları
- [CHANGELOG.md](../../CHANGELOG.md) — Sürüm notları
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — Nasıl katkıda bulunulur

<br>

<a id="community--contributing"></a>
## Topluluk ve Katkı Sağlama

[Discord](https://discord.gg/QHQ2YYp7cH), [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67) veya [X (@evermind)](https://x.com/evermind) üzerinden topluluğa katılın. Bellek yöntemleri, kıyaslamalar, entegrasyonlar, dokümantasyon ve hata düzeltmeleri konusundaki katkılarınız memnuniyetle karşılanır — bir PR açmadan önce [Issues](https://github.com/EverMind-AI/EverOS/issues) sayfasına göz atın ve [CONTRIBUTING.md](../../CONTRIBUTING.md) dosyasını okuyun.

Tartışmalar, iş birlikleri veya EverOS ile geliştirdiklerinizi paylaşmak için X'te [@ElliotChen](https://x.com/ElliotChen) veya GitHub'da [@cyfyifanchen](https://github.com/cyfyifanchen) ile iletişime geçin.

### Geliştirme ortamı kurulumu

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # ./.venv oluşturur ve bağımlılıkları yükler
uv run everos init        # ~/.everos/everos.toml dosyasına bir OpenRouter anahtarı ekleyin
uv run everos --help
make test
```

### Katkıda Bulunanlar

EverOS'un geliştirilmesine destek olan herkese teşekkür ederiz — Git geçmişi temizliğimiz öncesindeki birleştirilmiş PR geçmişinden kurtarılan erken dönem katkıda bulunanlar dahil ([canlı commit grafiği](https://github.com/EverMind-AI/EverOS/graphs/contributors)).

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

### Yıldız Geçmişi

EverOS ajan yığınınıza yardımcı oluyorsa, açık kaynaklı bellek topluluğunu desteklemek için depoya yıldız vermeyi düşünebilirsiniz.

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Yıldız Geçmişi Grafiği" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Lisans

[Apache License 2.0](../../LICENSE) — üçüncü taraf atıfları için [NOTICE](../../NOTICE) dosyasına bakın.

### Atıf

EverOS'u araştırmalarınızda kullanıyorsanız [CITATION.md](../../CITATION.md) dosyasına bakın.
