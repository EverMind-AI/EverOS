<div align="center">

![EverOS: memoria Markdown compartida y local-first para todos los agentes de IA](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <strong>Español</strong> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

<h2 align="center">Usa EverOS en tus agentes hoy.</h2>

<p align="center">
  Claude Code recuerda lo que decidiste en Codex. OpenClaw retoma el trabajo donde lo dejó Hermes.<br>
  Markdown plano y editable en tu máquina — <strong>n.º 1 en LoCoMo (94.61%)</strong> y <strong>LongMemEval (94.00%)</strong>.
</p>

</div>

## Primeros pasos

<details open>
<summary><strong>Opción 1 · Deja que tu agente lo configure (recomendado)</strong></summary>

<br>

Pega esto en **Claude Code, Codex, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode o WorkBuddy**:

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>Opción 2 · Conecta manualmente (plugins en 1 comando o Cloud MCP sin instalación)</strong></summary>

<br>

```bash
# Claude Code
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# OpenClaw y LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Claude Desktop o cualquier cliente MCP stdio
uvx everos-mcp
```

**Sin instalación local:** conecta clientes MCP OAuth (Claude, ChatGPT) directamente a `https://everos-mcp.evermind.ai/mcp` ([guía de Cloud MCP](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Agentes de código e IDE</strong></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a> · <a href="../../docs/mcp.md">OpenCode</a> · <a href="../../docs/mcp.md">Kimi Code</a> · <a href="../../docs/mcp.md">MiniMax Code</a> · <a href="../../docs/mcp.md">Devin</a><br><sub>También vía <a href="../../docs/mcp.md">MCP</a> y <a href="https://github.com/EverMind-AI/EverMe">CLI unificada</a>: Pi, Kilo Code, Qwen Code, Cline CLI, Qoder CLI.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Agentes siempre activos y personales</strong></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>También compatible vía <a href="https://everos.evermind.ai">EverOS Cloud</a> y <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a>: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Flujos de trabajo, SDK y trazado</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify autoalojado</a> y <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Cloud</a> · <a href="https://www.convex.dev/components/everos-ai/convex">Componente de Convex</a> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> · <a href="../../examples/langfuse/README.md">Langfuse</a> · <a href="../../examples/memtrace/README.md">MemTrace</a> · <a href="../../plugins/nemo-relay/README.md">NVIDIA NeMo Relay</a></td>
</tr>
</table>

[Todos los plugins →](../../plugins/README.md) · [Guía de configuración para agentes →](../../docs/agent-install.md) · [Configuración MCP →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## Markdown plano en tu máquina

Cada recuerdo se guarda como archivos `.md` legibles en `~/.everos/` — inspecciónalos en tu editor, explóralos en Obsidian o gestiónalos con Git mientras SQLite y LanceDB locales se mantienen sincronizados automáticamente.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # perfil de usuario en evolución
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # recuerdos diarios de conversaciones
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # habilidades reutilizables del agente
│   └── knowledge/                       # conocimiento compartido y wiki
└── .index/                              # SQLite + LanceDB derivados (reconstruibles)
```

- **Compartida entre agentes** — delimitada limpiamente por `user_id`, `app_id` y `project_id`, separando las preferencias del usuario de las habilidades del agente.
- **Cero infraestructura** — Markdown + SQLite + LanceDB en disco; sin necesidad de MongoDB, Redis ni bases de datos vectoriales externas.
- **Multimodal y autoevolutiva** — ingiere texto, imágenes, PDF, audio y archivos de Office; la reflexión en segundo plano refina perfiles y habilidades con el tiempo.

[Estructura de almacenamiento →](../../docs/storage_layout.md) · [Cómo funciona la memoria →](../../docs/how-memory-works.md)

## Benchmarks

<table>
<thead>
<tr>
<th width="300" align="left">Benchmark</th>
<th width="200" align="left">Preguntas</th>
<th width="240" align="left">Precisión</th>
<th width="460" align="left">Modelo de respuesta</th>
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

<sub>* Mejor de tres ejecuciones <code>agentic</code> con <code>gpt-4.1-mini</code> (hasta <strong>95.78%</strong> entre configuraciones). Latencia de búsqueda local: mediana de <strong>0.27 s</strong> (<code>hybrid</code>), <strong>6.7 s</strong> (<code>agentic</code>).</sub>

[Reproducir benchmarks →](../../benchmarks/README.md) · [Configuraciones de LoCoMo →](../../benchmarks/locomo.md) · [Rendimiento →](../../benchmarks/throughput.md)

## Construye con EverOS

Autoalójalo en local con **Python 3.12+** y una clave de API de LLM (usa [OpenRouter](https://openrouter.ai/keys) por defecto; admite cualquier proveedor compatible con OpenAI u Ollama), o usa [`everos-cloud`](https://pypi.org/project/everos-cloud/).

```bash
pip install everos && everos init   # añade tu api_key bajo [llm] en ~/.everos/everos.toml
everos server start                 # escucha en http://127.0.0.1:8000 (/health)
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
<summary>Configuración de modelos, ejemplo con curl y soporte multimodal</summary>

<br>

| Sección | Habilita | Valor predeterminado |
| --- | --- | --- |
| `[llm]` | Escrituras, almacenamiento Markdown y búsqueda por palabras clave | `openai/gpt-4.1-mini` (OpenRouter) |
| `+ [embedding]` | Búsqueda híbrida/vectorial, reflexión y habilidades | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Búsqueda agéntica y Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Imágenes, PDF, audio y documentos de Office | `google/gemini-3.8-flash` (OpenRouter) |

```bash
TS=$(($(date +%s)*1000))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default","messages":[{"sender_id":"alice","role":"user","timestamp":'"$TS"',"content":"I prefer a cabin temperature of 22 degrees Celsius."}]}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' -d '{"user_id":"alice","app_id":"default","project_id":"default","query":"cabin temperature","method":"keyword","top_k":5}'
```

Extras multimodales: `pip install 'everos[multimodal]'` (más LibreOffice para archivos de Office; consulta [docs/multimodal.md](../../docs/multimodal.md)).

</details>

[Inicio rápido →](../../QUICKSTART.md) · [Referencia API v2 →](../../docs/api.md) · [Docs multimodales →](../../docs/multimodal.md) · [Guía de migración →](../../docs/migration-to-1.0.0.md)

## Casos de uso

### Escenarios empresariales

Memoria persistente para hardware edge y compartido: salas de reunión con huella de voz, cabinas inteligentes, gafas con video en primera persona, PC con IA y robots encarnados. Nuestra pila de referencia de código abierto **EverOS Voiceprint + Memory** combina identificación local con 3D-Speaker, captura visual en primera persona y contexto de espacio de trabajo entre sesiones con memoria aislada de EverOS.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v6.webp" alt="EverOS Voiceprint + Memory: identificación local de hablantes combinada con memoria EverOS por usuario" width="100%"></a>

[Código de Voiceprint →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Demo de 5 escenas →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Sala 3D en vivo →](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [API de asistente de dispositivo →](../../docs/device-assistant.md)

<table>
<tr>
<td width="50%" valign="top">

[![Cabina inteligente](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

**Cabina inteligente** · La huella de voz local identifica a cada conductor y restaura automáticamente climatización y navegación.

[Demo en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

</td>
<td width="50%" valign="top">

[![Wearables y gafas inteligentes](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

**Wearables y gafas inteligentes** · El video egocéntrico en primera persona captura señales de estacionamiento y proyecta una ruta AR 3D horas después.

[Demo en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![PC con IA y portátiles](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

**PC con IA y portátiles** · La memoria entre sesiones retoma tu diapositiva activa y tareas pendientes a la mañana siguiente.

[Demo en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
<td width="50%" valign="top">

[![IA encarnada y robots](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

**IA encarnada y robots** · Huella de voz y memoria espacial recuerdan la bandeja y trayectoria preferida de cada ingeniero.

[Demo en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
</tr>
</table>

[Escaparate interactivo de 5 escenas →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Vista independiente de dispositivos →](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Video de 42 s →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### Proyectos de la comunidad

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI Sports Agents" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Gafas inteligentes</code><br>
Agentes de carrera, ciclismo y remo para gafas inteligentes con backend de memoria EverOS para resúmenes post-entrenamiento. <a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Código →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite - Find With EverOS" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>Bien público</code><br>
Memoria semántica que compara descripciones de padres e hijos para detectar posibles coincidencias. <a href="https://evermind.ai/usecase_reunite">Más información →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Agentes de código</code><br>
Mente colmena nativa del navegador donde Claude Code, Codex, Gemini y OpenCode colaboran como procesos PTY reales. <a href="https://github.com/tt-a1i/hive">Código →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online — Juego de memoria" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online — Juego de memoria</a></strong> &nbsp;<code>Juego de memoria</code><br>
Un juego de productividad con memoria que convierte la planificación diaria en un diario de misiones vivo. <a href="https://github.com/xunyud/Earth-Online">Código →</a>
</td>
</tr>
</table>

[Galería completa de casos de uso →](../../docs/use-cases.md)

## Ecosistema de código abierto

<table>
<tr><th colspan="2">Runtime, plugins y SDK</th></tr>
<tr><td width="26%"><strong>EverOS</strong> <em>(este repositorio)</em></td><td>Runtime de memoria a largo plazo, <em>local-first</em> y nativo en Markdown, para agentes y dispositivos.</td></tr>
<tr><td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(en este repositorio)</em></td><td>Servidor MCP oficial (<code>uvx everos-mcp</code>) y 11 plugins de host para Claude Code, Codex, OpenClaw, Hermes, DSH, NVIDIA NeMo Relay, Dify, Antigravity y VS Code / Copilot CLI.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>CLI unificada (<code>evercli</code>) y conjunto de plugins multiagente que cubren 31 hosts locales.</td></tr>
<tr><td width="26%"><strong>SDK y componentes</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>Entorno de agentes de código abierto centrado en la proactividad basada en memoria y la evolución de habilidades.</td></tr>
<tr><th colspan="2">Algoritmos, investigación y evaluación</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>Operadores sin estado de extracción, ranking, análisis y memoria que impulsan EverOS.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>Memoria jerárquica basada en hipergrafos para la recuperación a largo plazo de grano grueso a fino.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>Memory Sparse Attention para memoria latente escalable y contextos de 100 millones de tokens.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>Corpus curados de habilidades para agentes listos para recuperación y herramientas de evaluación.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>Benchmarks longitudinales de recuerdo factual, razonamiento y autoevolución de agentes.</td></tr>
</table>

### Socios de lanzamiento

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · Cambia de agente, conserva tu memoria. ([X](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody))

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · Recuperación y captura automáticas desde el primer día. ([X](https://x.com/evermind/status/2094693219695255703) · [Configuración](../../plugins/openclaw/README.md))

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · Memoria a largo plazo para flujos de trabajo de Dify. ([X](https://x.com/evermind/status/2092916532045394307) · [Autoalojado](../../plugins/dify/README.md) · [Cloud](../../plugins/dify_cloud/README.md))

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · Memoria compartida en toda tu pila de código. ([X](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code))

</td>
</tr>
</table>

## Comunidad

- **Discord:** [Únete a la comunidad](https://discord.gg/QHQ2YYp7cH)
- **WeCom:** [Grupo comunitario de EverMind](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X:** [@evermind](https://x.com/evermind) · Mantenedor [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **Documentación y versiones:** [docs.evermind.ai](https://docs.evermind.ai) · [Guía de ingeniería](../../docs/engineering.md) · [Historial de cambios](../../CHANGELOG.md)

### Colaboradores

¡Gracias a todas las personas que han contribuido a EverOS! ¿Quieres participar? Consulta la [Guía de contribución](../../CONTRIBUTING.md).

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

### Historial de estrellas

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Gráfico de historial de estrellas" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Licencia

Apache 2.0 — consulta [LICENSE](../../LICENSE).

<details>
<summary>Cita (BibTeX)</summary>

```bibtex
@misc{everos2026,
  title={EverOS: The Self-Evolving Memory OS for AI Agents},
  author={EverMind AI},
  year={2026},
  url={https://github.com/EverMind-AI/EverOS}
}
```

</details>
