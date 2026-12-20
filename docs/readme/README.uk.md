<div align="center">

![EverOS надає ШІ-агентам довготривалу пам'ять](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">Сайт</a> · <a href="https://docs.evermind.ai">Документація</a> · <a href="https://evermind.ai/blogs">Блог</a>
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <strong>Українська</strong></sub> <!-- cjk-allow: language switcher -->
</p>

</div>

<br>

**Надайте кожному ШІ-агенту, яким ви вже користуєтеся, спільну локальну (local-first) пам'ять — просто сьогодні.**

Claude Code пам'ятає рішення, ухвалені в Cursor. Codex продовжує з того місця, де зупинився OpenClaw. Кожен спогад зберігається на вашому комп'ютері у звичайних, зручних для редагування файлах Markdown — із **результатом №1 у довготривалому пригадуванні**: **94.61%** на LoCoMo (до **95.78%**) та **94.00%** на LongMemEval.

[Почати сьогодні](#use-everos-in-your-agents-today) · [Звичайний Markdown](#your-memory-plain-markdown-on-your-machine) · [Бенчмарки](#benchmarks) · [Розробка з EverOS](#build-with-everos) · [Сценарії використання](#use-cases) · [Екосистема](#open-source-ecosystem) · [Спільнота](#community--contributing)

<br>

<a id="use-everos-in-your-agents-today"></a>
## Використовуйте EverOS у своїх агентах уже сьогодні

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="Єдина пам'ять для кожного агента: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, WorkBuddy, Lody та MiniMax Code спільно використовують один шар пам'яті EverOS" width="100%">

<br>

Єдиний спільний шар пам'яті для **понад 30 агентів розробки, персональних агентних хостів, платформ робочих процесів і стеків спостережуваності** — із підтримкою як локальної open-source-версії EverOS, так і [EverOS Cloud](https://everos.evermind.ai).

<details open>
<summary><strong>Варіант 1 · Доручіть налаштування вашому агенту (рекомендовано)</strong></summary>

<br>

Вставте цей промпт у **Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI або DeepSeek Harness**:

```text
Виконай інструкцію за посиланням https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
та налаштуй EverOS, щоб підключити цього агента до спільної довготривалої пам'яті.

Перед зміною будь-яких конфігів запитай мене, чи я хочу локальний self-hosted EverOS або EverOS Cloud.
Ніколи не виводь API-ключі в чат. Після завершення підкажи, як перевірити пригадування в новій сесії.
```

Повні інструкції з підключення див. у [docs/agent-install.md](../agent-install.md).

</details>

<br>

<details>
<summary><strong>Варіант 2 · Підключіть напряму (встановлення плагіна однією командою або хмарний MCP без встановлення)</strong></summary>

<br>

```bash
# Claude Code (нативні хуки + навички)
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex (нативні хуки)
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code і GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw і LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor, Claude Desktop або будь-який stdio MCP-хост (див. docs/mcp.md)
uvx everos-mcp

# WorkBuddy, Devin, Kimi Code, OpenCode, Pi та 31 локальний хост (див. EverMind-AI/EverMe)
npm install -g @everme/cli
```

Бажаєте обійтися без локального встановлення? Підключіть **Claude (Web / Desktop / Mobile)** або **ChatGPT** напряму до хмарного OAuth MCP-ендпоінта `https://everos-mcp.evermind.ai/mcp` ([посібник із Cloud MCP](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Агенти розробки та IDE</strong><br><sub>16 середовищ</sub></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../mcp.md">Cursor</a> · <a href="../../plugins/antigravity/README.md">Google Antigravity</a> · <a href="../../plugins/agent-plugin/README.md">VS Code і Copilot CLI</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a><br><sub>Також через <a href="../mcp.md">MCP</a> та <a href="https://github.com/EverMind-AI/EverMe">єдиний CLI</a>: Kimi Code, OpenCode, Pi, Devin, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Персональні та автономні агенти</strong><br><sub>16 хостів</sub></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw і LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude і ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Також сумісні через <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> та <a href="https://everos.evermind.ai">EverOS Console</a>: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Робочі процеси, компоненти та SDK</strong><br><sub>Доступні в каталогах</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify Self-Hosted</a> і <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify Cloud</a> <em>(Dify Marketplace)</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Компонент Convex</a> <em>(Convex Directory)</em> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> <em>(PyPI)</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>(Python SDK)</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Спостережуваність і спільнота</strong><br><sub>Вбудовані та open-source</sub></td>
<td><a href="../../examples/langfuse/README.md">Langfuse</a> <em>(нативний OpenTelemetry)</em> · <a href="../../examples/memtrace/README.md">MemTrace</a> <em>(атрибуція за графом виконання)</em> · <a href="../use-cases.md">TEN Framework і 15+ проєктів спільноти</a></td>
</tr>
</table>

[Усі плагіни та команди встановлення](../../plugins/README.md) · [Посібник із налаштування агентів](../agent-install.md) · [Налаштування MCP](../mcp.md) · [EverOS Console](https://everos.evermind.ai)

<br>

<a id="your-memory-plain-markdown-on-your-machine"></a>
## Ваша пам'ять — звичайний Markdown на вашому комп'ютері

Більшість систем пам'яті для агентів працюють як чорна скринька: на вхід подається текст, всередині опиняються непрозорі вектори, і ви не можете ані побачити, ані виправити те, що запам'ятали ваші агенти. EverOS записує справжні `.md`-файли безпосередньо в `~/.everos/` — переглядайте їх у редакторі, відкривайте в Obsidian або ведіть історію в Git, поки SQLite і LanceDB автоматично залишаються синхронізованими.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # профіль користувача, що розвивається
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # щоденні спогади з діалогів
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # багаторазові навички агента
│   └── knowledge/                       # спільна база знань і вікі
└── .index/                              # похідні індекси SQLite + LanceDB (можна перебудувати)
```

- **Єдина пам'ять для всіх агентів.** Перемикайтеся між агентами розробки, десктопними асистентами та ботами робочих процесів, не повторюючи одне й те саме — пам'ять чітко розмежована за `user_id`, `app_id` і `project_id`, відокремлюючи вподобання користувача від досвіду агентів.

- **Markdown як джерело істини.** Профілі, щоденні епізоди та набуті навички зберігаються на диску як звичайні `.md`-файли. Переглядайте diff, відкочуйте зміни в Git або виправляйте застаріле вподобання напряму.

- **Легкий локальний стек.** Markdown + SQLite + LanceDB автоматично синхронізуються через відстеження змін файлів — без MongoDB, Redis чи зовнішнього векторного кластера. Пошук за ключовими словами працює «з коробки» лише з одним ключем LLM.

- **Мультимодальність і безперервний розвиток.** Завантажуйте текст, зображення, PDF, аудіо й офісні документи в єдину пам'ять із підтримкою пошуку. Фонова рефлексія об'єднує пов'язані епізоди й уточнює профілі та навички з посиланнями на першоджерела.

Файли пам'яті та локальні індекси залишаються на вашому комп'ютері. Під час використання хмарних моделей обраному провайдеру передається лише той вміст, який надсилається на обробку моделлю. Детальніше див. у [docs/storage_layout.md](../storage_layout.md) та [docs/how-memory-works.md](../how-memory-works.md).

<br>

<a id="benchmarks"></a>
## Бенчмарки

Зручність щоденної роботи між агентами в поєднанні з передовою точністю довготривалого пригадування — із субсекундною затримкою гібридного пошуку на локальному стеку.

<table>
<thead>
<tr>
<th width="300" align="left">Бенчмарк</th>
<th width="200" align="left">Запитань</th>
<th width="240" align="left">Точність</th>
<th width="460" align="left">Модель для відповідей</th>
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

\* **Точність на LoCoMo** — найкращий результат із трьох запусків `agentic` в опублікованій конфігурації `gpt-4.1-mini`, де 99 спірних запитань повторно оцінили за перевіреними еталонними відповідями; у порівнянні різних конфігурацій моделей режим `hybrid` досягає **94.94%**, а `agentic` — **95.78%** ([порівняти всі конфігурації](../../benchmarks/locomo.md)). Моделі видобування й ухвалення рішень для LongMemEval, EverMemBench і SubtleMemory задокументовано в [benchmarks/README.md](../../benchmarks/README.md#results).

**Затримка пошуку** (виміряна окремо, без урахування генерації фінальної відповіді): медіанна **0.27 s** у режимі `hybrid` і **6.7 s** у конфігурації `agentic`, що показала 94.61%.

[Відтворити бенчмарки](../../benchmarks/README.md) · [Тести пропускної здатності](../../benchmarks/throughput.md)

<br>

<a id="build-with-everos"></a>
## Розробка з EverOS

Запустіть EverOS локально та інтегруйте довготривалу пам'ять безпосередньо у власні застосунки, агентів або пристрої через HTTP API v2 (або скористайтеся керованим Python SDK [`everos-cloud`](https://pypi.org/project/everos-cloud/) і [компонентом Convex](https://www.convex.dev/components/everos-ai/convex)).

Вам знадобляться **Python 3.12+** і один [API-ключ OpenRouter](https://openrouter.ai/keys).

### 1. Встановлення та налаштування

```bash
pip install everos        # або: uv pip install everos
everos init               # створює ~/.everos/everos.toml та ome.toml
```

Відкрийте `~/.everos/everos.toml` і вкажіть `api_key` у секції `[llm]`. Один цей ключ відкриває запис, зберігання в Markdown і пошук за ключовими словами; усі інші секції необов'язкові.

| Секція | Що відкриває | Типове значення в шаблоні (провайдер) |
| --- | --- | --- |
| `[llm]` | Додавання, скидання (`flush`), зберігання в Markdown, пошук за ключовими словами | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(необов'язково)* | Модель ухвалення рішень для пошуку `llm_multiround` | Успадковує `[llm]`, якщо не перевизначено |
| `+ [embedding]` | Векторний і гібридний користувацький пошук, рефлексія, видобування навичок | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Агентний пошук, гібридний пошук для агентів, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Зображення, PDF, аудіо та офісні документи | `google/gemini-3.8-flash` (OpenRouter) |

- Секції `[embedding]` і `[rerank]` у шаблоні типово налаштовані на DeepInfra, тож для їх увімкнення потрібен ключ DeepInfra (або переспрямування `base_url` на іншого сумісного провайдера).
- У запусках бенчмарків використовуються [налаштування моделей для конкретних датасетів](../../benchmarks/README.md#results); альтернативні варіанти див. у [порівняльній таблиці LoCoMo](../../benchmarks/locomo.md#results-by-model-and-retrieval-method).
- Використовуйте `everos init --root <path>`, щоб задати власний кореневий каталог пам'яті, і передавайте той самий прапорець `--root` у подальших командах.

### 2. Запуск сервера

```bash
everos server start
curl http://127.0.0.1:8000/health   # у другому терміналі: переконайтеся, що повернулося "status":"ok"
```

Ендпоінт `/health` повідомляє, які можливості активні. Якщо налаштовано лише секцію `[llm]`, прапорці `embed` і `rerank` залишаються `false`, а ендпоінти, що їх потребують, повертають HTTP 422.

### 3. Додавання та пошук першого запису пам'яті

Усі активні ендпоінти розташовані під `/api/v2` (повну специфікацію див. у [docs/api.md](../api.md); `/api/v1` збережено як застарілий псевдонім).

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. Записуємо діалог
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. Виконуємо flush наприкінці сесії, щоб видобути довготривалу пам'ять у Markdown
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. Шукаємо збережену пам'ять (для конфігурації лише з LLM використовуйте "keyword"; типово — "hybrid")
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

Відкрийте `~/.everos`, щоб переглянути згенеровані файли Markdown (якщо індекс ще оновлюється, зачекайте кілька секунд і повторіть пошук). Повні приклади відповідей API див. у [QUICKSTART.md](../../QUICKSTART.md).

<details>
<summary>Віддаєте перевагу curl? Запустіть той самий ланцюжок add → flush → search із термінала</summary>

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
<summary>Додатково: мультимодальні файли (зображення, PDF, аудіо та офісні документи)</summary>

<br>

```bash
pip install 'everos[multimodal]'             # додає підтримку SVG через cairosvg
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

Далі налаштуйте секцію `[multimodal]` у `~/.everos/everos.toml`. LibreOffice потрібен лише для офісних документів (`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`), які `soffice` попередньо конвертує в PDF; без нього завантаження офісних файлів повертає HTTP 415, тоді як PDF, зображення, аудіо, HTML і листи працюють без обмежень. Детальніше див. у [docs/multimodal.md](../multimodal.md).

</details>

<br>

<a id="use-cases"></a>
## Сценарії використання

### Корпоративні сценарії

EverOS масштабується від щоденних персональних агентів до промислових багатокористувацьких пристроїв і корпоративних впроваджень. В автомобілях спільного користування, носимих пристроях, ноутбуках і втілених роботах пристрій поєднує локальну ідентифікацію та контекст сенсорів з EverOS, щоб кожна людина мала власну ізольовану довготривалу пам'ять (див. [docs/device-assistant.md](../device-assistant.md)).

#### Еталонна реалізація: EverOS Voiceprint + Memory

Ми створили й відкрили повноцінний наскрізний еталонний стек **Voiceprint + Memory** на основі EverOS, а спеціалізовані еталонні реалізації для решти апаратних напрямів вийдуть згодом. Один мікрофон обслуговує одразу кількох співрозмовників у кімнаті: локальні безкоштовні голосові відбитки 3D-Speaker визначають, хто говорить, і прив'язують кожну репліку до відповідного ідентифікатора EverOS у Windows, macOS і Linux.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Memory: локальна ідентифікація мовця в поєднанні з персональною пам'яттю EverOS" width="100%"></a>

[Код](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Інтерактивна 3D-кімната](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [Матеріали релізу](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [API помічника на пристрої](../device-assistant.md)

<br>

#### Чотири цільові апаратні сценарії

<table>
<tr>
<td width="50%" valign="top">

[![Розумний салон автомобіля: демо голосової пам'яті для спільного авто](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### Розумний салон автомобіля · «Мені так комфортно.»

Поєднайте ідентифікацію за голосом із параметрами клімат-контролю, щоб під час наступної поїздки автоматично відновлювалася бажана температура для кожного водія.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![Носимі пристрої та розумні окуляри: демо запам'ятовування місця паркування за голосом](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### Носимі пристрої та розумні окуляри · «Запам'ятай, де я припаркувався.»

Поєднайте голосові підказки з кадрами камери та контекстом розташування — збережіть місце паркування і фото, а потім покажіть обидва, коли власник повернеться.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![AI PC і ноутбуки: демо продовження роботи з презентацією на базі голосової пам'яті](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### AI PC і ноутбуки · «Продовжимо завтра.»

Поєднайте голосовий намір із контекстом активного екрана — збережіть презентацію та точний номер слайда, щоб наступного ранку безперервно продовжити роботу.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![Втілений ШІ та роботи: демо запам'ятовування місця для чашки за голосом](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### Втілений ШІ та роботи · «Мою чашку став сюди.»

Поєднайте ідентифікацію мовця з вказівними жестами та просторовими координатами — робот запам'ятовує улюблене місце кожної людини, перш ніж поставити чашку.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[Інтерактивний перегляд у браузері](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Демо-відео (42 сек.)](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [API помічника на пристрої](../device-assistant.md)

*Примітка: браузерні симуляції скидаються після оновлення сторінки, не записують дані в EverOS і не керують реальним обладнанням.*

<details>
<summary>Протестувати довготривалу голосову пам'ять локально з мікрофоном</summary>

<br>

Запустіть еталонний застосунок [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) локально разом з EverOS. Він зіставляє мовців безпосередньо на пристрої та пропускає читання й запис за невпевненого збігу; у промислових розгортаннях автентифікацію користувачів і контроль прав доступу потрібно реалізовувати окремо.

</details>

<br>

### Проєкти спільноти

Досліджуйте open-source-застосунки, робочі процеси та експерименти, створені спільнотою EverOS. Повну галерею — разом із прикладами з цього репозиторію — див. у [docs/use-cases.md](../use-cases.md).

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="AIUI Sports Agents для розумних окулярів" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Розумні окуляри</code><br><br>
Спортивні агенти для розумних окулярів для бігу, велоспорту та веслування в приміщенні з опціональним контрактом бекенду пам'яті, сумісним з EverOS, для підсумків після пробіжок.<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Код</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite — пошук з EverOS" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite — пошук з EverOS</a></strong> &nbsp;<code>Соціальний проєкт</code><br><br>
Батьки описують те, що пам'ятають, а діти діляться власними спогадами; Reunite використовує семантичну пам'ять для виявлення можливих збігів.<br><br>
<a href="https://evermind.ai/usecase_reunite">Дізнатися більше</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Агенти для розробки</code><br><br>
Браузерна платформа оркестрації для CLI-агентів розробки, у якій Claude Code, Codex, Gemini та OpenCode співпрацюють як реальні PTY-процеси.<br><br>
<a href="https://github.com/tt-a1i/hive">Код</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online — гра на пам'ять" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online — гра на пам'ять</a></strong> &nbsp;<code>Гра на пам'ять</code><br><br>
Гра для продуктивності з підтримкою пам'яті, що перетворює щоденне планування на живий журнал квестів.<br><br>
<a href="https://github.com/xunyud/Earth-Online">Код</a>
</td>
</tr>
</table>

<br>

<a id="open-source-ecosystem"></a>
## Відкрита екосистема

EverOS — базове середовище виконання **відкритої екосистеми EverMind**. Окремі спеціалізовані репозиторії охоплюють плагіни для агентів, SDK, платформні компоненти, алгоритми пам'яті, увагу для наддовгого контексту, корпуси навичок і лонгітюдні бенчмарки, які складаються в єдиний наскрізний стек пам'яті.

### Репозиторії EverMind

<table>
<tr>
<th colspan="2">Середовище виконання пам'яті, плагіни та SDK</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>(цей репозиторій)</em></td>
<td>Локальне (local-first) середовище виконання довготривалої пам'яті на базі Markdown для агентів і пристроїв.</td>
</tr>
<tr>
<td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(у цьому репозиторії)</em></td>
<td>Офіційний MCP-сервер (<code>uvx everos-mcp</code>) і 10 хост-плагінів для Claude Code, Codex, OpenClaw, Hermes Agent, DeepSeek Harness, Dify, Antigravity та VS Code / Copilot CLI.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>Відкритий CLI (<code>evercli</code>) і мультиагентний набір плагінів, що охоплюють 31 локальний ШІ-хост в EverMe та EverOS.</td>
</tr>
<tr>
<td width="26%"><strong>SDK і компоненти</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> (PyPI) · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> (<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>) · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>Відкрита платформа запуску агентів (agent harness) для дослідження проактивності на базі пам'яті та еволюції навичок.</td>
</tr>
<tr>
<th colspan="2">Алгоритми, дослідження та оцінювання</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>Stateless-оператори видобування, ранжування, парсингу та роботи з пам'яттю, на яких працює EverOS.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>Ієрархічна пам'ять на основі гіперграфів для багаторівневого (coarse-to-fine) пошуку в довгих діалогах.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>Memory Sparse Attention для масштабованої латентної пам'яті та контекстів обсягом до 100 млн токенів.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>Куровані, готові до пошуку корпуси агентних навичок з інструментами видобування та оцінювання.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>Бенчмарк для оцінювання фактичного пригадування, прикладних міркувань і персоналізованого узагальнення в системах пам'яті.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>Лонгітюдне оцінювання саморозвитку агентів, ефективності перенесення досвіду, уникнення помилок і використання навичок.</td>
</tr>
</table>

<br>

### Партнери запуску

Офіційні та open-source-партнери екосистеми, які об'єднуються з EverMind та EverOS, щоб забезпечити спільну довготривалу пам'ять для агентів і робочих процесів. Натисніть на будь-який постер, щоб переглянути анонс в X.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody: Змінюйте агентів. Зберігайте пам'ять.](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

Змінюйте агентів, не втрачаючи пам'ять: контекст тепер безперервно слідує за вами між агентами розробки в Lody.

[Анонс](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![Пам'ять EverOS готова до OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

Підтримка пам'яті EverOS із першого дня релізу OpenClaw 2.0: автоматичне пригадування перед кожною відповіддю та збереження після кожного кроку.

[Анонс](https://x.com/evermind/status/2094693219695255703) · [Посібник із налаштування](../../plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify: Довготривала пам'ять для кожного робочого процесу Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

Довготривала пам'ять для кожного робочого процесу Dify — доступна як для self-hosted, так і для хмарних розгортань.

[Анонс](https://x.com/evermind/status/2092916532045394307) · [Self-hosted плагін](../../plugins/dify/README.md) · [Хмарний плагін](../../plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code: У Kimi Code з'явилася спільна пам'ять](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Спільна пам'ять для Kimi Code: налаштування в один промпт дає змогу повторно використовувати контекст, який уже знають інші ваші агенти.

[Анонс](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## Документація

- [docs/agent-install.md](../agent-install.md) — Посібник із налаштування локального EverOS та EverOS Cloud за допомогою агента
- [plugins/README.md](../../plugins/README.md) — Офіційні плагіни, команди встановлення та супутні пакети екосистеми
- [QUICKSTART.md](../../QUICKSTART.md) — Детальний покроковий посібник і приклади відповідей API
- [docs/api.md](../api.md) — Повний довідник HTTP API v2
- [docs/storage_layout.md](../storage_layout.md) — Структура Markdown-файлів на диску, frontmatter і будова індексів
- [docs/how-memory-works.md](../how-memory-works.md) — Markdown, SQLite, LanceDB і процес пригадування
- [docs/mcp.md](../mcp.md) — Підключення Claude Code, Codex, Claude Desktop і Cursor через `everos-mcp`
- [docs/multimodal.md](../multimodal.md) — Завантаження зображень, PDF, аудіо й офісних файлів
- [docs/device-assistant.md](../device-assistant.md) — Шлях запису та правила володіння пам'яттю для багатокористувацьких пристроїв
- [docs/use-cases.md](../use-cases.md) — Повна галерея сценаріїв використання та приклади інтеграцій
- [benchmarks/README.md](../../benchmarks/README.md) — Відтворення результатів LoCoMo, LongMemEval, EverMemBench і SubtleMemory
- [docs/engineering.md](../engineering.md) — Інженерний довідник для контрибьюторів: збірка, тести, CI, домовленості
- [docs/migration-to-1.0.0.md](../migration-to-1.0.0.md) — Нотатки щодо міграції із застарілого API
- [CHANGELOG.md](../../CHANGELOG.md) — Нотатки про релізи
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — Як долучитися до розробки

<br>

<a id="community--contributing"></a>
## Спільнота та участь у розробці

Долучайтеся до спільноти в [Discord](https://discord.gg/QHQ2YYp7cH), [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67) або [X (@evermind)](https://x.com/evermind). Ми вітаємо будь-який внесок — у методи роботи з пам'яттю, бенчмарки, інтеграції, документацію та виправлення помилок: перегляньте [Issues](https://github.com/EverMind-AI/EverOS/issues) і прочитайте [CONTRIBUTING.md](../../CONTRIBUTING.md), перш ніж відкривати PR.

Для обговорень, співпраці або демонстрації того, що ви створили з EverOS, зв'яжіться з мейнтейнером [@ElliotChen](https://x.com/ElliotChen) в X або [@cyfyifanchen](https://github.com/cyfyifanchen) на GitHub.

### Налаштування середовища розробки

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # створює ./.venv і встановлює залежності
uv run everos init        # додайте ключ OpenRouter у ~/.everos/everos.toml
uv run everos --help
make test
```

### Учасники проєкту

Дякуємо всім, хто допомагає розвивати EverOS — включно з ранніми контриб'юторами, відновленими з історії об'єднаних PR до очищення історії Git ([актуальний графік комітів](https://github.com/EverMind-AI/EverOS/graphs/contributors)).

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

### Історія зірок

Якщо EverOS допомагає вашому агентному стеку, поставте зірку репозиторію, щоб підтримати open-source-спільноту систем пам'яті.

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Графік зростання зірок" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Ліцензія

[Apache License 2.0](../../LICENSE) — відомості про сторонні компоненти див. у [NOTICE](../../NOTICE).

### Цитування

Якщо ви використовуєте EverOS у дослідженнях, див. [CITATION.md](../../CITATION.md).
