<div align="center">

![EverOS: спільна локальна (local-first) Markdown-пам'ять для кожного ШІ-агента](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <strong>Українська</strong></sub> <!-- cjk-allow: language switcher -->
</p>

<h2 align="center">Використовуйте EverOS у своїх агентах уже сьогодні.</h2>

<p align="center">
  Claude Code пам'ятає рішення, ухвалені в Codex. OpenClaw продовжує там, де зупинився Hermes.<br>
  Звичайний редагований Markdown на вашому комп'ютері — <strong>№1 на LoCoMo (94.61%)</strong> і <strong>LongMemEval (94.00%)</strong>.
</p>

</div>

## Початок роботи

<details open>
<summary><strong>Варіант 1 · Доручіть налаштування агенту (рекомендовано)</strong></summary>

<br>

Вставте це в **Claude Code, Codex, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode або WorkBuddy**:

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>Варіант 2 · Підключіть вручну (плагіни однією командою або хмарний MCP без встановлення)</strong></summary>

<br>

```bash
# Claude Code
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# OpenClaw і LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Claude Desktop або будь-який stdio MCP-клієнт
uvx everos-mcp
```

**Без локального встановлення:** підключіть OAuth MCP-клієнти (Claude, ChatGPT) напряму до `https://everos-mcp.evermind.ai/mcp` ([посібник із Cloud MCP](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Агенти розробки та IDE</strong></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a> · <a href="../../docs/mcp.md">OpenCode</a> · <a href="../../docs/mcp.md">Kimi Code</a> · <a href="../../docs/mcp.md">MiniMax Code</a> · <a href="../../docs/mcp.md">Devin</a><br><sub>Також через <a href="../../docs/mcp.md">MCP</a> та <a href="https://github.com/EverMind-AI/EverMe">єдиний CLI</a>: Pi, Kilo Code, Qwen Code, Cline CLI, Qoder CLI.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Постійно активні та персональні агенти</strong></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Також сумісно через <a href="https://everos.evermind.ai">EverOS Cloud</a> та <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a>: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Робочі процеси, SDK і трасування</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify Self-Hosted</a> і <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Cloud</a> · <a href="https://www.convex.dev/components/everos-ai/convex">Компонент Convex</a> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> · <a href="../../examples/langfuse/README.md">Langfuse</a> · <a href="../../examples/memtrace/README.md">MemTrace</a> · <a href="../../plugins/nemo-relay/README.md">NVIDIA NeMo Relay</a></td>
</tr>
</table>

[Усі плагіни →](../../plugins/README.md) · [Посібник із налаштування агентів →](../../docs/agent-install.md) · [Налаштування MCP →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## Звичайний Markdown на вашому комп'ютері

Кожен спогад зберігається в читабельних `.md`-файлах у `~/.everos/` — переглядайте їх у редакторі, відкривайте в Obsidian або ведіть версії в Git, поки локальні SQLite і LanceDB синхронізуються автоматично.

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

- **Спільна для агентів** — чітко розмежована за `user_id`, `app_id` і `project_id`, відокремлюючи вподобання користувача від навичок агента.
- **Нульова інфраструктура** — Markdown + SQLite + LanceDB на диску; не потрібні MongoDB, Redis чи зовнішні векторні бази даних.
- **Мультимодальність і саморозвиток** — приймає текст, зображення, PDF, аудіо й офісні файли; фонова рефлексія з часом уточнює профілі та навички.

[Структура сховища →](../../docs/storage_layout.md) · [Як працює пам'ять →](../../docs/how-memory-works.md)

## Бенчмарки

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

<sub>* Найкращий із трьох запусків <code>agentic</code> на <code>gpt-4.1-mini</code> (до <strong>95.78%</strong> у різних конфігураціях). Затримка локального пошуку: медіанна <strong>0.27 s</strong> (<code>hybrid</code>), <strong>6.7 s</strong> (<code>agentic</code>).</sub>

[Відтворити бенчмарки →](../../benchmarks/README.md) · [Конфігурації LoCoMo →](../../benchmarks/locomo.md) · [Пропускна здатність →](../../benchmarks/throughput.md)

## Розробка з EverOS

Розгорніть локально з **Python 3.12+** та одним API-ключем LLM (типово [OpenRouter](https://openrouter.ai/keys); підтримується будь-який OpenAI-сумісний провайдер або Ollama) або використовуйте [`everos-cloud`](https://pypi.org/project/everos-cloud/).

```bash
pip install everos && everos init   # додайте свій api_key у [llm] файлу ~/.everos/everos.toml
everos server start                 # слухає на http://127.0.0.1:8000 (/health)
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
<summary>Налаштування моделей, приклад curl і мультимодальність</summary>

<br>

| Секція | Що відкриває | Типово в шаблоні |
| --- | --- | --- |
| `[llm]` | Запис, зберігання в Markdown, пошук за ключовими словами | `openai/gpt-4.1-mini` (OpenRouter) |
| `+ [embedding]` | Гібридний/векторний пошук, рефлексія, навички | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Агентний пошук, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Зображення, PDF, аудіо, офісні документи | `google/gemini-3.8-flash` (OpenRouter) |

```bash
TS=$(($(date +%s)*1000))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default","messages":[{"sender_id":"alice","role":"user","timestamp":'"$TS"',"content":"I prefer a cabin temperature of 22 degrees Celsius."}]}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' -d '{"user_id":"alice","app_id":"default","project_id":"default","query":"cabin temperature","method":"keyword","top_k":5}'
```

Додатково для мультимодальності: `pip install 'everos[multimodal]'` (плюс LibreOffice для офісних файлів; див. [docs/multimodal.md](../../docs/multimodal.md)).

</details>

[Швидкий старт →](../../QUICKSTART.md) · [Довідник API v2 →](../../docs/api.md) · [Мультимодальність →](../../docs/multimodal.md) · [Посібник із міграції →](../../docs/migration-to-1.0.0.md)

## Сценарії використання

### Корпоративні сценарії

Довготривала пам'ять для edge- та спільних пристроїв — переговорних із розпізнаванням голосу, розумних салонів авто, окулярів із відео від першої особи, AI PC і втілених роботів. Наш open-source еталонний стек **EverOS Voiceprint + Memory** поєднує локальну ідентифікацію голосу 3D-Speaker, захоплення егоцентричного відео та міжсесійний робочий контекст з ізольованою пам'яттю EverOS.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v6.webp" alt="EverOS Voiceprint + Memory: локальна ідентифікація мовця в поєднанні з персональною пам'яттю EverOS" width="100%"></a>

[Код Voiceprint →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Інтерактив 5 сцен →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Інтерактивна 3D-кімната →](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [API помічника на пристрої →](../../docs/device-assistant.md)

<table>
<tr>
<td width="50%" valign="top">

[![Розумний салон автомобіля](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

**Розумний салон автомобіля** · Локальний голосовий відбиток ідентифікує кожного водія й автоматично відновлює клімат і навігацію.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

</td>
<td width="50%" valign="top">

[![Носимі пристрої та розумні окуляри](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

**Носимі пристрої та розумні окуляри** · Відео від першої особи фіксує знаки паркування та орієнтири, а за кілька годин проєктує 3D AR-маршрут до авто.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![AI PC і ноутбуки](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

**AI PC і ноутбуки** · Міжсесійна пам'ять робочого простору наступного ранку відновлює ваш активний слайд і відкриті завдання.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
<td width="50%" valign="top">

[![Втілений ШІ та роботи](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

**Втілений ШІ та роботи** · Голосовий відбиток і просторова пам'ять пам'ятають звичний лоток і траєкторію передачі для кожного інженера.

[Онлайн-демо](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
</tr>
</table>

[Інтерактивна вітрина 5 сцен →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Окремий перегляд пристроїв →](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Відео 42 с →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### Проєкти спільноти

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI Sports Agents" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Розумні окуляри</code><br>
Агенти для бігу, велоспорту та веслування на розумних окулярах із бекендом пам'яті EverOS для підсумків після пробіжок. <a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Код →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite — пошук з EverOS" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite — пошук з EverOS</a></strong> &nbsp;<code>Соціальний проєкт</code><br>
Семантична пам'ять, що зіставляє описи батьків і дітей для виявлення можливих збігів. <a href="https://evermind.ai/usecase_reunite">Дізнатися більше →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Агенти для розробки</code><br>
Браузерна платформа колективної роботи, у якій Claude Code, Codex, Gemini та OpenCode співпрацюють як реальні PTY-процеси. <a href="https://github.com/tt-a1i/hive">Код →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online — гра на пам'ять" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online — гра на пам'ять</a></strong> &nbsp;<code>Гра на пам'ять</code><br>
Гра для продуктивності з пам'яттю, що перетворює щоденне планування на живий журнал квестів. <a href="https://github.com/xunyud/Earth-Online">Код →</a>
</td>
</tr>
</table>

[Повна галерея сценаріїв →](../../docs/use-cases.md)

## Відкрита екосистема

<table>
<tr><th colspan="2">Середовище виконання, плагіни та SDK</th></tr>
<tr><td width="26%"><strong>EverOS</strong> <em>(цей репозиторій)</em></td><td>Локальне (local-first) середовище виконання довготривалої пам'яті на базі Markdown для агентів і пристроїв.</td></tr>
<tr><td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(у цьому репозиторії)</em></td><td>Офіційний MCP-сервер (<code>uvx everos-mcp</code>) і 11 хост-плагінів для Claude Code, Codex, OpenClaw, Hermes, DSH, NVIDIA NeMo Relay, Dify, Antigravity та VS Code / Copilot CLI.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>Єдиний CLI (<code>evercli</code>) і мультиагентний набір плагінів для 31 локального хоста.</td></tr>
<tr><td width="26%"><strong>SDK і компоненти</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>Відкрита платформа запуску агентів (agent harness) для дослідження проактивності на базі пам'яті та еволюції навичок.</td></tr>
<tr><th colspan="2">Алгоритми, дослідження та оцінювання</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>Stateless-оператори видобування, ранжування, парсингу та роботи з пам'яттю, на яких працює EverOS.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>Ієрархічна пам'ять на основі гіперграфів для багаторівневого (coarse-to-fine) довготривалого пошуку.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>Memory Sparse Attention для масштабованої латентної пам'яті та контекстів обсягом до 100 млн токенів.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>Куровані, готові до пошуку корпуси агентних навичок та інструменти оцінювання.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>Лонгітюдні бенчмарки для оцінювання фактичного пригадування, міркувань і саморозвитку агентів.</td></tr>
</table>

### Партнери запуску

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · Змінюйте агентів, зберігайте пам'ять. ([X](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody))

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · Автоматичне пригадування та збереження з першого дня. ([X](https://x.com/evermind/status/2094693219695255703) · [Налаштування](../../plugins/openclaw/README.md))

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · Довготривала пам'ять для робочих процесів Dify. ([X](https://x.com/evermind/status/2092916532045394307) · [Self-Hosted](../../plugins/dify/README.md) · [Cloud](../../plugins/dify_cloud/README.md))

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · Спільна пам'ять для вашого стека розробки. ([X](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code))

</td>
</tr>
</table>

## Спільнота

- **Discord:** [Приєднатися до спільноти](https://discord.gg/QHQ2YYp7cH)
- **WeCom:** [Група спільноти EverMind](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X:** [@evermind](https://x.com/evermind) · Мейнтейнер [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **Документація та релізи:** [docs.evermind.ai](https://docs.evermind.ai) · [Інженерний довідник](../../docs/engineering.md) · [Історія релізів](../../CHANGELOG.md)

### Учасники проєкту

Дякуємо всім, хто долучився до розвитку EverOS! Хочете приєднатися? Ознайомтеся з [посібником для контрибьюторів](../../CONTRIBUTING.md).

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

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Графік зростання зірок" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Ліцензія

Apache 2.0 — див. [LICENSE](../../LICENSE).

<details>
<summary>Цитування (BibTeX)</summary>

```bibtex
@misc{everos2026,
  title={EverOS: The Self-Evolving Memory OS for AI Agents},
  author={EverMind AI},
  year={2026},
  url={https://github.com/EverMind-AI/EverOS}
}
```

</details>
