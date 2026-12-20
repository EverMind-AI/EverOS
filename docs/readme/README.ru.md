<div align="center">

![EverOS наделяет ИИ-агентов долговременной памятью](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">Сайт</a> · <a href="https://docs.evermind.ai">Документация</a> · <a href="https://evermind.ai/blogs">Блог</a>
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <strong>Русский</strong> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

</div>

<br>

**Дайте каждому ИИ-агенту, которым вы уже пользуетесь, общую локальную (local-first) память — прямо сегодня.**

Claude Code помнит решения, принятые в Cursor. Codex подхватывает задачу с того места, где остановился OpenClaw. Каждая запись хранится на вашей машине в обычных, редактируемых файлах Markdown — с **результатом №1 в долговременном извлечении памяти**: **94.61%** на LoCoMo (до **95.78%**) и **94.00%** на LongMemEval.

[Начать сегодня](#use-everos-in-your-agents-today) · [Обычный Markdown](#your-memory-plain-markdown-on-your-machine) · [Бенчмарки](#benchmarks) · [Разработка с EverOS](#build-with-everos) · [Сценарии использования](#use-cases) · [Экосистема](#open-source-ecosystem) · [Сообщество](#community--contributing)

<br>

<a id="use-everos-in-your-agents-today"></a>
## Используйте EverOS в своих агентах уже сегодня

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="Единая память для каждого агента: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, WorkBuddy, Lody и MiniMax Code используют общий слой памяти EverOS" width="100%">

<br>

Единый общий слой памяти для **более чем 30 агентов разработки, персональных агентных хостов, платформ рабочих процессов и стеков наблюдаемости** — с поддержкой как локальной open-source-версии EverOS, так и [EverOS Cloud](https://everos.evermind.ai).

<details open>
<summary><strong>Вариант 1 · Поручите настройку вашему агенту (рекомендуется)</strong></summary>

<br>

Вставьте этот промпт в **Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI или DeepSeek Harness**:

```text
Выполни инструкцию по ссылке https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
и настрой EverOS, чтобы подключить этого агента к общей долговременной памяти.

Перед изменением любых конфигов спроси меня, хочу ли я локальный self-hosted EverOS или EverOS Cloud.
Никогда не выводи API-ключи в чат. По завершении подскажи, как проверить извлечение памяти в новой сессии.
```

Полную инструкцию по подключению см. в [docs/agent-install.md](../agent-install.md).

</details>

<br>

<details>
<summary><strong>Вариант 2 · Подключите напрямую (установка плагина в одну команду или облачный MCP без установки)</strong></summary>

<br>

```bash
# Claude Code (нативные хуки + навыки)
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex (нативные хуки)
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code и GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw и LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor, Claude Desktop или любой stdio MCP-хост (см. docs/mcp.md)
uvx everos-mcp

# WorkBuddy, Devin, Kimi Code, OpenCode, Pi и 31 локальный хост (см. EverMind-AI/EverMe)
npm install -g @everme/cli
```

Предпочитаете обойтись без локальной установки? Подключите **Claude (Web / Desktop / Mobile)** или **ChatGPT** напрямую к облачному OAuth MCP-эндпоинту `https://everos-mcp.evermind.ai/mcp` ([руководство по Cloud MCP](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Агенты разработки и IDE</strong><br><sub>16 сред</sub></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../mcp.md">Cursor</a> · <a href="../../plugins/antigravity/README.md">Google Antigravity</a> · <a href="../../plugins/agent-plugin/README.md">VS Code и Copilot CLI</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a><br><sub>Также через <a href="../mcp.md">MCP</a> и <a href="https://github.com/EverMind-AI/EverMe">единый CLI</a>: Kimi Code, OpenCode, Pi, Devin, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Персональные и автономные агенты</strong><br><sub>16 хостов</sub></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw и LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude и ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Также поддерживаются через <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> и <a href="https://everos.evermind.ai">EverOS Console</a>: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Рабочие процессы, компоненты и SDK</strong><br><sub>Опубликованы в каталогах</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify Self-Hosted</a> и <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify Cloud</a> <em>(Dify Marketplace)</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Компонент Convex</a> <em>(Convex Directory)</em> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> <em>(PyPI)</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>(Python SDK)</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Наблюдаемость и сообщество</strong><br><sub>Встроенные и open-source</sub></td>
<td><a href="../../examples/langfuse/README.md">Langfuse</a> <em>(нативный OpenTelemetry)</em> · <a href="../../examples/memtrace/README.md">MemTrace</a> <em>(атрибуция по графу выполнения)</em> · <a href="../use-cases.md">TEN Framework и 15+ проектов сообщества</a></td>
</tr>
</table>

[Все плагины и команды установки](../../plugins/README.md) · [Руководство по настройке агентов](../agent-install.md) · [Настройка MCP](../mcp.md) · [EverOS Console](https://everos.evermind.ai)

<br>

<a id="your-memory-plain-markdown-on-your-machine"></a>
## Ваша память — обычный Markdown на вашей машине

Большинство систем памяти для агентов работают как чёрный ящик: на вход подаётся текст, внутри оказываются непрозрачные векторы, и вы не можете ни увидеть, ни исправить то, что запомнили ваши агенты. EverOS записывает настоящие `.md`-файлы прямо в `~/.everos/` — просматривайте их в редакторе, открывайте в Obsidian или ведите историю в Git, пока SQLite и LanceDB автоматически остаются синхронизированными.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # развивающийся профиль пользователя
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # ежедневные воспоминания из диалогов
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # переиспользуемые навыки агента
│   └── knowledge/                       # общая база знаний и вики
└── .index/                              # производные индексы SQLite + LanceDB (пересобираемые)
```

- **Единая память для всех агентов.** Переключайтесь между агентами разработки, десктопными ассистентами и ботами рабочих процессов, не повторяя одно и то же — области памяти чётко разграничены по `user_id`, `app_id` и `project_id`, отделяя предпочтения пользователя от опыта агентов.

- **Markdown как источник истины.** Профили, ежедневные эпизоды и освоенные навыки хранятся на диске как обычные `.md`-файлы. Просматривайте diff, откатывайте изменения в Git или исправляйте устаревшие предпочтения напрямую.

- **Лёгкий локальный стек.** Markdown + SQLite + LanceDB автоматически синхронизируются через отслеживание файловой системы — без MongoDB, Redis и внешних векторных кластеров. Поиск по ключевым словам работает «из коробки» с одним ключом LLM.

- **Мультимодальность и непрерывное развитие.** Загружайте текст, изображения, PDF, аудио и офисные документы в единую память с поддержкой поиска. Фоновая рефлексия объединяет связанные эпизоды и уточняет профили и навыки со ссылками на исходные факты.

Файлы памяти и локальные индексы остаются на вашей машине. При использовании облачных моделей вашему выбранному провайдеру передаётся только содержимое, отправляемое на обработку моделью. Подробнее см. в [docs/storage_layout.md](../storage_layout.md) и [docs/how-memory-works.md](../how-memory-works.md).

<br>

<a id="benchmarks"></a>
## Бенчмарки

Удобство повседневной работы между агентами в сочетании с передовым качеством долговременного извлечения памяти — при субсекундной задержке гибридного поиска на локальном стеке.

<table>
<thead>
<tr>
<th width="300" align="left">Бенчмарк</th>
<th width="200" align="left">Вопросов</th>
<th width="240" align="left">Точность</th>
<th width="460" align="left">Модель для ответов</th>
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

\* **Точность на LoCoMo** — лучший результат из трёх запусков `agentic` в опубликованной конфигурации `gpt-4.1-mini`, где 99 спорных вопросов были повторно оценены по выверенным эталонным ответам; в сравнении различных конфигураций моделей режим `hybrid` достигает **94.94%**, а `agentic` — **95.78%** ([сравнить все конфигурации](../../benchmarks/locomo.md)). Модели извлечения и принятия решений для LongMemEval, EverMemBench и SubtleMemory описаны в [benchmarks/README.md](../../benchmarks/README.md#results).

**Задержка поиска** (измерена отдельно, без учёта генерации финального ответа): медианная **0.27 s** в режиме `hybrid` и **6.7 s** в конфигурации `agentic`, показавшей 94.61%.

[Воспроизвести бенчмарки](../../benchmarks/README.md) · [Тесты пропускной способности](../../benchmarks/throughput.md)

<br>

<a id="build-with-everos"></a>
## Разработка с EverOS

Запустите EverOS локально и интегрируйте долговременную память напрямую в собственные приложения, агентов или устройства через HTTP API v2 (либо используйте управляемый Python SDK [`everos-cloud`](https://pypi.org/project/everos-cloud/) и [компонент Convex](https://www.convex.dev/components/everos-ai/convex)).

Вам понадобятся **Python 3.12+** и один [API-ключ OpenRouter](https://openrouter.ai/keys).

### 1. Установка и настройка

```bash
pip install everos        # или: uv pip install everos
everos init               # создаёт ~/.everos/everos.toml и ome.toml
```

Откройте `~/.everos/everos.toml` и укажите `api_key` в секции `[llm]`. Один этот ключ открывает запись, хранение в Markdown и поиск по ключевым словам; остальные секции необязательны.

| Секция | Что открывает | Значение по умолчанию в шаблоне (провайдер) |
| --- | --- | --- |
| `[llm]` | Добавление, сброс (`flush`), хранение в Markdown, поиск по ключевым словам | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(необязательно)* | Модель принятия решений для поиска `llm_multiround` | Наследует `[llm]`, если не переопределено |
| `+ [embedding]` | Векторный и гибридный пользовательский поиск, рефлексия, извлечение навыков | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Агентный поиск, гибридный поиск для агентов, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Изображения, PDF, аудио и офисные документы | `google/gemini-3.8-flash` (OpenRouter) |

- Секции `[embedding]` и `[rerank]` в шаблоне по умолчанию используют DeepInfra, поэтому для их включения потребуется ключ DeepInfra (или перенаправление `base_url` на другого совместимого провайдера).
- В запусках бенчмарков применяются [настройки моделей для конкретных датасетов](../../benchmarks/README.md#results); альтернативные варианты см. в [сравнительной таблице LoCoMo](../../benchmarks/locomo.md#results-by-model-and-retrieval-method).
- Используйте `everos init --root <path>`, чтобы задать собственный корневой каталог памяти, и передавайте тот же флаг `--root` в последующих командах.

### 2. Запуск сервера

```bash
everos server start
curl http://127.0.0.1:8000/health   # во втором терминале: убедитесь, что вернулось "status":"ok"
```

Эндпоинт `/health` сообщает, какие возможности активны. Если настроена только секция `[llm]`, флаги `embed` и `rerank` остаются `false`, а требующие их эндпоинты возвращают HTTP 422.

### 3. Добавление и поиск первой записи памяти

Все актуальные эндпоинты расположены под `/api/v2` (полная спецификация — в [docs/api.md](../api.md); `/api/v1` сохранён как устаревший псевдоним).

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. Записываем диалог
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. Выполняем flush в конце сессии, чтобы извлечь долговременную память в Markdown
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. Ищем сохранённую память (при настройке только LLM используйте "keyword"; по умолчанию — "hybrid")
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

Откройте `~/.everos`, чтобы посмотреть сгенерированные файлы Markdown (если индекс ещё обновляется, подождите несколько секунд и повторите поиск). Полные примеры ответов API см. в [QUICKSTART.md](../../QUICKSTART.md).

<details>
<summary>Предпочитаете curl? Запустите ту же цепочку add → flush → search из терминала</summary>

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
<summary>Дополнительно: мультимодальные файлы (изображения, PDF, аудио и офисные документы)</summary>

<br>

```bash
pip install 'everos[multimodal]'             # добавляет поддержку SVG через cairosvg
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

Затем настройте секцию `[multimodal]` в `~/.everos/everos.toml`. LibreOffice нужен только для офисных документов (`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`), которые `soffice` предварительно конвертирует в PDF; без него загрузка офисных файлов возвращает HTTP 415, тогда как PDF, изображения, аудио, HTML и электронные письма продолжают работать без ограничений. Подробнее см. в [docs/multimodal.md](../multimodal.md).

</details>

<br>

<a id="use-cases"></a>
## Сценарии использования

### Корпоративные сценарии

EverOS масштабируется от повседневных персональных агентов до промышленных многопользовательских устройств и корпоративных внедрений. В автомобилях с несколькими водителями, носимых устройствах, ноутбуках и воплощённых роботах устройство связывает локальную идентификацию и данные сенсоров с EverOS, благодаря чему каждый пользователь получает собственную изолированную долговременную память (подробнее см. [docs/device-assistant.md](../device-assistant.md)).

#### Эталонная реализация: EverOS Voiceprint + Memory

Мы создали и опубликовали в открытом доступе полноценный сквозной эталонный стек **Voiceprint + Memory** на базе EverOS; выделенные эталонные реализации для остальных аппаратных направлений выйдут следом. Один микрофон обслуживает сразу нескольких собеседников в комнате: локальные бесплатные голосовые отпечатки 3D-Speaker определяют, кто говорит, и привязывают каждую реплику к соответствующему идентификатору EverOS на Windows, macOS и Linux.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Memory: локальная идентификация говорящего в связке с персональной памятью EverOS" width="100%"></a>

[Код](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Интерактивная 3D-комната](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [Материалы релиза](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [API помощника на устройстве](../device-assistant.md)

<br>

#### Четыре целевых аппаратных сценария

<table>
<tr>
<td width="50%" valign="top">

[![Умная кабина автомобиля: демо голосовой памяти для автомобиля с несколькими водителями](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### Умная кабина автомобиля · «Мне так комфортно.»

Свяжите идентификацию по голосу с параметрами климат-контроля, чтобы при следующей поездке автоматически восстанавливалась комфортная температура для каждого водителя.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![Носимые устройства и умные очки: демо запоминания парковочного места по голосу](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### Носимые устройства и умные очки · «Запомни, где я припарковался.»

Объедините голосовые команды с кадрами камеры и геопозицией — сохраните номер парковочного места и фотографию, а затем покажите их, когда владелец вернётся.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![AI PC и ноутбуки: демо продолжения работы с презентацией на базе голосовой памяти](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### AI PC и ноутбуки · «Продолжим завтра.»

Свяжите голосовую команду с контекстом активного экрана — сохраните презентацию и точный номер слайда, чтобы на следующее утро сразу продолжить с того же места.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![Воплощённый ИИ и роботы: демо запоминания места для кружки по голосу](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### Воплощённый ИИ и роботы · «Мою кружку ставь сюда.»

Объедините идентификацию говорящего с указывающими жестами и пространственными координатами — робот запоминает привычное место для кружки каждого человека.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[Интерактивный просмотр в браузере](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Демо-видео (42 сек.)](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [API помощника на устройстве](../device-assistant.md)

*Примечание: браузерные симуляции сбрасываются при обновлении страницы, не записывают данные в EverOS и не управляют реальным оборудованием.*

<details>
<summary>Протестировать долговременную голосовую память локально с микрофоном</summary>

<br>

Запустите эталонное приложение [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) локально в связке с EverOS. Оно сопоставляет голоса непосредственно на устройстве и пропускает операции чтения и записи при неуверенном распознавании; в промышленных развёртываниях аутентификация пользователей и разграничение прав должны обеспечиваться отдельно.

</details>

<br>

### Проекты сообщества

Познакомьтесь с open-source-приложениями, рабочими процессами и экспериментами, созданными сообществом EverOS. Полную галерею — включая примеры из этого репозитория — см. в [docs/use-cases.md](../use-cases.md).

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="AIUI Sports Agents для умных очков" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Умные очки</code><br><br>
Спортивные агенты для умных очков для бега, велоспорта и гребли в помещении с опциональным контрактом бэкенда памяти, совместимым с EverOS, для сводок после тренировок.<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Код</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite — поиск с EverOS" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite — поиск с EverOS</a></strong> &nbsp;<code>Социальный проект</code><br><br>
Родители описывают то, что помнят, а дети делятся своими воспоминаниями; Reunite использует семантическую память для выявления возможных совпадений.<br><br>
<a href="https://evermind.ai/usecase_reunite">Подробнее</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Агенты для разработки</code><br><br>
Браузерная платформа оркестрации для CLI-агентов разработки, где Claude Code, Codex, Gemini и OpenCode взаимодействуют как реальные PTY-процессы.<br><br>
<a href="https://github.com/tt-a1i/hive">Код</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online — игра на память" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online — игра на память</a></strong> &nbsp;<code>Игра на память</code><br><br>
Игра для продуктивности с поддержкой памяти, превращающая повседневное планирование в живой журнал квестов.<br><br>
<a href="https://github.com/xunyud/Earth-Online">Код</a>
</td>
</tr>
</table>

<br>

<a id="open-source-ecosystem"></a>
## Открытая экосистема

EverOS — ключевая среда выполнения **открытой экосистемы EverMind**. Отдельные специализированные репозитории охватывают плагины для агентов, SDK, платформенные компоненты, алгоритмы памяти, внимание на сверхдлинном контексте, корпусы навыков и лонгитюдные бенчмарки, складываясь в единый сквозной стек памяти.

### Репозитории EverMind

<table>
<tr>
<th colspan="2">Среда выполнения памяти, плагины и SDK</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>(этот репозиторий)</em></td>
<td>Локальная (local-first) среда выполнения долговременной памяти на базе Markdown для агентов и устройств.</td>
</tr>
<tr>
<td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(в этом репозитории)</em></td>
<td>Официальный MCP-сервер (<code>uvx everos-mcp</code>) и 10 хост-плагинов для Claude Code, Codex, OpenClaw, Hermes Agent, DeepSeek Harness, Dify, Antigravity и VS Code / Copilot CLI.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>Открытый CLI (<code>evercli</code>) и мультиагентный набор плагинов, охватывающие 31 локальный ИИ-хост в EverMe и EverOS.</td>
</tr>
<tr>
<td width="26%"><strong>SDK и компоненты</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> (PyPI) · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> (<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>) · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>Открытая платформа запуска агентов (agent harness) для исследования проактивности на базе памяти и эволюции навыков.</td>
</tr>
<tr>
<th colspan="2">Алгоритмы, исследования и оценка качества</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>Stateless-операторы извлечения, ранжирования, парсинга и работы с памятью, лежащие в основе EverOS.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>Иерархическая память на основе гиперграфов для многоуровневого (coarse-to-fine) поиска по длинным диалогам.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>Memory Sparse Attention для масштабируемой латентной памяти и контекстов объёмом до 100 млн токенов.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>Курируемые, готовые к извлечению корпусы агентных навыков с инструментами поиска и оценки.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>Бенчмарк для оценки фактического воспроизведения, прикладных рассуждений и персонализированного обобщения в системах памяти.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>Лонгитюдная оценка самоэволюции агентов, эффективности переноса опыта, избегания ошибок и применения навыков.</td>
</tr>
</table>

<br>

### Партнёры запуска

Официальные и open-source-партнёры экосистемы, которые интегрируют EverMind и EverOS, чтобы обеспечить общую долговременную память для агентов и рабочих процессов. Нажмите на любой постер, чтобы открыть анонс в X.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody: Меняйте агентов. Сохраняйте память.](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

Меняйте агентов, не теряя память: контекст теперь бесшовно следует за вами между агентами разработки в Lody.

[Анонс](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![Память EverOS готова к OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

Поддержка памяти EverOS с первого дня релиза OpenClaw 2.0: автоматическое извлечение перед каждым ответом и сохранение после каждого шага.

[Анонс](https://x.com/evermind/status/2094693219695255703) · [Руководство по настройке](../../plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify: Долговременная память для каждого рабочего процесса Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

Долговременная память для каждого рабочего процесса Dify — доступна как для self-hosted, так и для облачных развёртываний.

[Анонс](https://x.com/evermind/status/2092916532045394307) · [Self-hosted плагин](../../plugins/dify/README.md) · [Облачный плагин](../../plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code: В Kimi Code появилась общая память](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Общая память для Kimi Code: настройка в один промпт позволяет переиспользовать контекст, уже известный другим вашим агентам.

[Анонс](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## Документация

- [docs/agent-install.md](../agent-install.md) — Руководство по настройке локального EverOS и EverOS Cloud с помощью агента
- [plugins/README.md](../../plugins/README.md) — Официальные плагины, команды установки и сопутствующие пакеты экосистемы
- [QUICKSTART.md](../../QUICKSTART.md) — Подробное руководство и примеры ответов API
- [docs/api.md](../api.md) — Полный справочник HTTP API v2
- [docs/storage_layout.md](../storage_layout.md) — Структура Markdown-файлов на диске, frontmatter и устройство индексов
- [docs/how-memory-works.md](../how-memory-works.md) — Markdown, SQLite, LanceDB и процесс извлечения памяти
- [docs/mcp.md](../mcp.md) — Подключение Claude Code, Codex, Claude Desktop и Cursor через `everos-mcp`
- [docs/multimodal.md](../multimodal.md) — Загрузка изображений, PDF, аудио и офисных файлов
- [docs/device-assistant.md](../device-assistant.md) — Контур записи и правила владения памятью для многопользовательских устройств
- [docs/use-cases.md](../use-cases.md) — Полная галерея сценариев использования и примеры интеграций
- [benchmarks/README.md](../../benchmarks/README.md) — Воспроизведение результатов LoCoMo, LongMemEval, EverMemBench и SubtleMemory
- [docs/engineering.md](../engineering.md) — Инженерный справочник для контрибьюторов: сборка, тесты, CI, соглашения
- [docs/migration-to-1.0.0.md](../migration-to-1.0.0.md) — Руководство по миграции с устаревшего API
- [CHANGELOG.md](../../CHANGELOG.md) — История релизов
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — Как внести вклад в проект

<br>

<a id="community--contributing"></a>
## Сообщество и участие в разработке

Присоединяйтесь к сообществу в [Discord](https://discord.gg/QHQ2YYp7cH), [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67) или [X (@evermind)](https://x.com/evermind). Мы рады любому вкладу: новым методам работы с памятью, бенчмаркам, интеграциям, документации и исправлениям ошибок — посмотрите [Issues](https://github.com/EverMind-AI/EverOS/issues) и ознакомьтесь с [CONTRIBUTING.md](../../CONTRIBUTING.md) перед открытием PR.

Для обсуждений, сотрудничества или демонстрации своих проектов на EverOS свяжитесь с мейнтейнером [@ElliotChen](https://x.com/ElliotChen) в X или [@cyfyifanchen](https://github.com/cyfyifanchen) на GitHub.

### Настройка среды разработки

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # создаёт ./.venv и устанавливает зависимости
uv run everos init        # добавьте ключ OpenRouter в ~/.everos/everos.toml
uv run everos --help
make test
```

### Участники проекта

Спасибо всем, кто помогает развивать EverOS — включая ранних контрибьюторов, восстановленных из истории объединённых PR до очистки истории Git ([актуальный график коммитов](https://github.com/EverMind-AI/EverOS/graphs/contributors)).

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

### История звёзд

Если EverOS помогает вашему агентному стеку, поставьте звёздочку репозиторию, чтобы поддержать open-source-сообщество систем памяти.

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="График роста звёзд" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Лицензия

[Apache License 2.0](../../LICENSE) — сторонние указания авторства см. в [NOTICE](../../NOTICE).

### Цитирование

Если вы используете EverOS в исследованиях, см. [CITATION.md](../../CITATION.md).
