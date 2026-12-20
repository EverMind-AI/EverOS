<div align="center">

![EverOS aporta memoria persistente a los agentes de IA](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">Sitio web</a> · <a href="https://docs.evermind.ai">Documentación</a> · <a href="https://evermind.ai/blogs">Blog</a>
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <strong>Español</strong> · <a href="README.fr.md">Français</a> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

</div>

<br>

**Dale a todos los agentes de IA que ya usas una sola memoria compartida y *local-first*, desde hoy mismo.**

Claude Code recuerda lo que decidiste en Cursor. Codex retoma el trabajo justo donde lo dejó OpenClaw. Cada recuerdo vive en tu máquina como archivos Markdown planos y editables, respaldados por la **recuperación a largo plazo n.º 1**: **94.61%** en LoCoMo (hasta **95.78%**) y **94.00%** en LongMemEval.

[Empieza hoy](#use-everos-in-your-agents-today) · [Markdown plano](#your-memory-plain-markdown-on-your-machine) · [Benchmarks](#benchmarks) · [Construye con EverOS](#build-with-everos) · [Casos de uso](#use-cases) · [Ecosistema](#open-source-ecosystem) · [Comunidad](#community--contributing)

<br>

<a id="use-everos-in-your-agents-today"></a>
## Usa EverOS en tus agentes hoy

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="Una sola memoria para cada agente: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, WorkBuddy, Lody y MiniMax Code comparten una única capa de memoria EverOS" width="100%">

<br>

Una sola capa de memoria compartida entre **más de 30 agentes de código, hosts de agentes personales, plataformas de flujos de trabajo y pilas de observabilidad**, compatible con EverOS local de código abierto y [EverOS Cloud](https://everos.evermind.ai).

<details open>
<summary><strong>Opción 1 · Deja que tu agente lo configure por ti (recomendado)</strong></summary>

<br>

Pega este prompt en **Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI o DeepSeek Harness**:

```text
Sigue https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
para configurar EverOS y conectar este agente a la memoria compartida a largo plazo.

Pregúntame si prefiero EverOS local autoalojado o EverOS Cloud antes de modificar cualquier configuración.
Nunca repitas claves de API en el chat. Al terminar, indícame cómo verificar la recuperación en una nueva sesión.
```

Consulta las instrucciones completas de incorporación en [docs/agent-install.md](../agent-install.md).

</details>

<br>

<details>
<summary><strong>Opción 2 · Conecta directamente (plugins en 1 comando o Cloud MCP sin instalación)</strong></summary>

<br>

```bash
# Claude Code (hooks nativos + habilidades)
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex (hooks nativos)
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code y GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw y LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor, Claude Desktop o cualquier host MCP stdio (consulta docs/mcp.md)
uvx everos-mcp

# WorkBuddy, Devin, Kimi Code, OpenCode, Pi y 31 hosts locales (consulta EverMind-AI/EverMe)
npm install -g @everme/cli
```

¿Prefieres no instalar nada en local? Conecta **Claude (Web / Desktop / Mobile)** o **ChatGPT** directamente al endpoint MCP OAuth alojado `https://everos-mcp.evermind.ai/mcp` ([guía de MCP en la nube](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Agentes de código e IDE</strong><br><sub>16 entornos</sub></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../mcp.md">Cursor</a> · <a href="../../plugins/antigravity/README.md">Google Antigravity</a> · <a href="../../plugins/agent-plugin/README.md">VS Code y Copilot CLI</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a><br><sub>También mediante <a href="../mcp.md">MCP</a> y <a href="https://github.com/EverMind-AI/EverMe">CLI unificada</a>: Kimi Code, OpenCode, Pi, Devin, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Agentes personales y autónomos</strong><br><sub>16 hosts</sub></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw y LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude y ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>También compatible mediante <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> y <a href="https://everos.evermind.ai">EverOS Console</a>: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Flujos de trabajo, componentes y SDK</strong><br><sub>Disponibles en marketplaces</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify autoalojado</a> y <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify Cloud</a> <em>(Dify Marketplace)</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Componente de Convex</a> <em>(Convex Directory)</em> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> <em>(PyPI)</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>(SDK de Python)</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Observabilidad y comunidad</strong><br><sub>Integrada y de código abierto</sub></td>
<td><a href="../../examples/langfuse/README.md">Langfuse</a> <em>(OpenTelemetry nativo)</em> · <a href="../../examples/memtrace/README.md">MemTrace</a> <em>(atribución por grafo de ejecución)</em> · <a href="../use-cases.md">TEN Framework y más de 15 proyectos de la comunidad</a></td>
</tr>
</table>

[Todos los plugins y comandos de instalación](../../plugins/README.md) · [Guía de configuración para agentes](../agent-install.md) · [Configuración de MCP](../mcp.md) · [EverOS Console](https://everos.evermind.ai)

<br>

<a id="your-memory-plain-markdown-on-your-machine"></a>
## Tu memoria, en Markdown plano en tu máquina

La mayor parte de la memoria para agentes es una caja negra: entra texto, salen vectores opacos y no puedes ver ni corregir lo que recuerdan tus agentes. EverOS escribe archivos `.md` reales directamente en `~/.everos/`: inspecciónalos en tu editor, explóralos en Obsidian o controla el historial en Git mientras SQLite y LanceDB se mantienen sincronizados automáticamente.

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
└── .index/                              # índices derivados SQLite + LanceDB (reconstruibles)
```

- **Una sola memoria en todos los agentes.** Cambia entre agentes de código, asistentes de escritorio y bots de flujos de trabajo sin repetirte: delimitada limpiamente por `user_id`, `app_id` y `project_id`, manteniendo las preferencias del usuario separadas de la experiencia del agente.

- **Markdown como fuente de verdad.** Los perfiles, los episodios diarios y las habilidades aprendidas viven en disco como archivos `.md` planos. Revisa diffs, revierte cambios con Git o edita directamente una preferencia desactualizada.

- **Pila local ligera.** Markdown + SQLite + LanceDB se mantienen sincronizados automáticamente mediante un monitor de archivos, sin necesidad de MongoDB, Redis ni clústeres vectoriales externos. La búsqueda por palabras clave funciona desde el primer momento con una sola clave de LLM.

- **Multimodal y en evolución continua.** Ingresa texto, imágenes, PDF, audio y archivos de Office en la misma memoria consultable. La reflexión en segundo plano fusiona episodios relacionados y refina perfiles y habilidades manteniendo enlaces a la evidencia de origen.

Los archivos de memoria y los índices locales permanecen en tu máquina. Cuando configuras modelos alojados, solo el contenido enviado para su procesamiento por el modelo llega al proveedor que hayas configurado. Consulta [docs/storage_layout.md](../storage_layout.md) y [docs/how-memory-works.md](../how-memory-works.md).

<br>

<a id="benchmarks"></a>
## Benchmarks

Usabilidad cotidiana entre agentes respaldada por una recuperación a largo plazo de vanguardia, manteniendo la recuperación híbrida por debajo del segundo sobre una pila local.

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

\* La **precisión en LoCoMo** corresponde a la mejor de tres ejecuciones `agentic` con la configuración publicada de `gpt-4.1-mini`, revaluando 99 preguntas disputadas frente a respuestas de referencia auditadas; entre distintas configuraciones de modelos, `hybrid` alcanza el **94.94%** y `agentic` alcanza el **95.78%** ([comparar todas las configuraciones](../../benchmarks/locomo.md)). Los modelos de extracción y decisión utilizados para LongMemEval, EverMemBench y SubtleMemory se documentan en [benchmarks/README.md](../../benchmarks/README.md#results).

**Latencia de búsqueda** (medida por separado, excluyendo la generación de la respuesta final): mediana de **0.27 s** con `hybrid` y **6.7 s** con la configuración `agentic` que obtuvo el 94.61%.

[Reproducir los benchmarks](../../benchmarks/README.md) · [Pruebas de rendimiento](../../benchmarks/throughput.md)

<br>

<a id="build-with-everos"></a>
## Construye con EverOS

Ejecuta EverOS en local e integra memoria a largo plazo directamente en tus propias aplicaciones, agentes o dispositivos mediante la API HTTP v2 (o utiliza el SDK gestionado de Python [`everos-cloud`](https://pypi.org/project/everos-cloud/) y el [componente de Convex](https://www.convex.dev/components/everos-ai/convex)).

Necesitas **Python 3.12+** y una [clave de API de OpenRouter](https://openrouter.ai/keys).

### 1. Instalar y configurar

```bash
pip install everos        # o: uv pip install everos
everos init               # crea ~/.everos/everos.toml y ome.toml
```

Abre `~/.everos/everos.toml` y configura `api_key` bajo `[llm]`. Esa única clave habilita la escritura, el almacenamiento en Markdown y la búsqueda por palabras clave; todas las demás secciones son opcionales.

| Sección | Habilita | Valor predeterminado de la plantilla (proveedor) |
| --- | --- | --- |
| `[llm]` | Inserción, flush, almacenamiento en Markdown y búsqueda por palabras clave | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(opcional)* | Modelo de decisión para la búsqueda `llm_multiround` | Hereda `[llm]` salvo que se sobrescriba |
| `+ [embedding]` | Búsqueda vectorial/híbrida de usuario, reflexión y extracción de habilidades | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Búsqueda agéntica, búsqueda híbrida de agente y Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Imágenes, PDF, audio y documentos de Office | `google/gemini-3.8-flash` (OpenRouter) |

- `[embedding]` y `[rerank]` usan DeepInfra por defecto en la plantilla, por lo que activarlos requiere una clave de DeepInfra (o apuntar `base_url` a otro proveedor compatible).
- Las ejecuciones de benchmarks utilizan [ajustes de modelos específicos por conjunto de datos](../../benchmarks/README.md#results); consulta la [tabla comparativa de LoCoMo](../../benchmarks/locomo.md#results-by-model-and-retrieval-method) para ver alternativas.
- Usa `everos init --root <path>` para definir una ruta raíz de memoria personalizada y pasa el mismo `--root` en comandos posteriores.

### 2. Iniciar el servidor

```bash
everos server start
curl http://127.0.0.1:8000/health   # en una segunda terminal: busca "status":"ok"
```

`/health` indica qué capacidades están activas. Si solo está configurado `[llm]`, `embed` y `rerank` permanecen en `false`, y los endpoints que los requieren devuelven HTTP 422.

### 3. Añadir y buscar tu primera memoria

Todos los endpoints activos se encuentran bajo `/api/v2` (consulta [docs/api.md](../api.md) para ver la especificación completa; `/api/v1` es un alias heredado).

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. Registrar una conversación
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. Ejecutar flush al final de la sesión para extraer memoria persistente en Markdown
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. Recuperar la memoria (usa "keyword" con solo LLM; el valor por defecto es "hybrid")
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

Abre `~/.everos` para inspeccionar los archivos Markdown generados (si el índice aún se está actualizando, espera unos segundos y vuelve a ejecutar la búsqueda). Consulta [QUICKSTART.md](../../QUICKSTART.md) para ver ejemplos completos de las respuestas.

<details>
<summary>¿Prefieres curl? Ejecuta el mismo flujo add → flush → search desde la terminal</summary>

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
<summary>Opcional: Archivos multimodales (imágenes, PDF, audio y documentos de Office)</summary>

<br>

```bash
pip install 'everos[multimodal]'             # añade soporte para SVG mediante cairosvg
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

Después configura `[multimodal]` en `~/.everos/everos.toml`. LibreOffice solo es necesario para documentos de Office (`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`), que `soffice` convierte primero a PDF; sin él, las cargas de archivos de Office devuelven HTTP 415 mientras que las cargas de PDF, imágenes, audio, HTML y correo electrónico siguen funcionando sin cambios. Consulta [docs/multimodal.md](../multimodal.md) para más detalles.

</details>

<br>

<a id="use-cases"></a>
## Casos de uso

### Escenarios empresariales

EverOS escala desde agentes personales cotidianos hasta hardware multiusuario en producción y despliegues empresariales. En vehículos compartidos, wearables, portátiles y robots encarnados, el dispositivo combina la identidad local y el contexto de sensores con EverOS para que cada persona conserve su propia memoria aislada y persistente (consulta [docs/device-assistant.md](../device-assistant.md)).

#### Implementación de referencia: EverOS Voiceprint + Memoria

Hemos construido y publicado en código abierto una pila de referencia completa de extremo a extremo de **huella vocal + memoria** sobre EverOS, a la que seguirán implementaciones de referencia dedicadas para las demás categorías de hardware. Un único micrófono atiende a varios hablantes en la misma sala: las huellas vocales locales y gratuitas de 3D-Speaker identifican quién habla y vinculan cada turno a su ID de EverOS en Windows, macOS y Linux.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Memoria: identificación local de hablantes combinada con memoria EverOS por usuario" width="100%"></a>

[Código](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Sala 3D en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [Guía de entrega](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [API de asistente de dispositivo](../device-assistant.md)

<br>

#### Cuatro despliegues de hardware objetivo

<table>
<tr>
<td width="50%" valign="top">

[![Cabina inteligente: demostración de memoria por huella vocal en vehículos compartidos](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### Cabina inteligente · "Así me gusta."

Combina la identidad por huella vocal con el estado del climatizador de la cabina para recordar automáticamente la temperatura preferida de cada conductor en su próximo viaje.

[Demo en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![Wearables y gafas inteligentes: demostración de memoria por huella vocal para ubicación de estacionamiento](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### Wearables y gafas inteligentes · "Recuerda dónde estacioné."

Combina indicaciones de voz con fotogramas de cámara y contexto de ubicación: guarda la plaza de estacionamiento y la foto, y muestra ambas cuando el usuario regresa.

[Demo en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![PC con IA y portátiles: demostración de memoria por huella vocal para retomar presentaciones](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### PC con IA y portátiles · "Sigamos con esto mañana."

Combina la intención por voz con el contexto activo de la pantalla: guarda la presentación y el número exacto de diapositiva para retomar el trabajo sin fricciones a la mañana siguiente.

[Demo en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![IA encarnada y robots: demostración de memoria por huella vocal para colocación de tazas](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### IA encarnada y robots · "Mi taza va aquí."

Combina la identidad del hablante con gestos de señalamiento y coordenadas espaciales para recordar el lugar preferido de cada persona antes de colocar su taza.

[Demo en vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[Vista previa interactiva en navegador](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Video de demostración de 42 segundos](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [API de asistente de dispositivo](../device-assistant.md)

*Nota: las simulaciones en el navegador se reinician al recargar la página y no escriben en EverOS ni controlan hardware real.*

<details>
<summary>Prueba la memoria de voz persistente en local con un micrófono</summary>

<br>

Ejecuta la aplicación de referencia [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) en local contra EverOS. Identifica hablantes en el propio dispositivo y omite lecturas y escrituras ante coincidencias dudosas; los despliegues en producción deben autenticar a los usuarios y aplicar permisos por separado.

</details>

<br>

### Proyectos de la comunidad

Explora aplicaciones, flujos de trabajo y experimentos de código abierto creados por la comunidad de EverOS. Para ver la galería completa —incluidos los ejemplos empaquetados en este repositorio— consulta [docs/use-cases.md](../use-cases.md).

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="AIUI Sports Agents para gafas inteligentes" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Gafas inteligentes</code><br><br>
Agentes deportivos para gafas inteligentes orientados a carrera, ciclismo y remo indoor, con un contrato opcional de backend de memoria compatible con EverOS para resúmenes posteriores al entrenamiento.<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Código</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite - Find With EverOS" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>Bien público</code><br><br>
Los padres describen lo que recuerdan y los hijos lo que conservan en la memoria; Reunite emplea memoria semántica para detectar posibles coincidencias.<br><br>
<a href="https://evermind.ai/usecase_reunite">Más información</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Agentes de código</code><br><br>
Mente colmena nativa del navegador para agentes de programación CLI donde Claude Code, Codex, Gemini y OpenCode colaboran como procesos PTY reales.<br><br>
<a href="https://github.com/tt-a1i/hive">Código</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online — Juego de memoria" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online — Juego de memoria</a></strong> &nbsp;<code>Juego de memoria</code><br><br>
Un juego de productividad con memoria que convierte la planificación diaria en un diario de misiones vivo.<br><br>
<a href="https://github.com/xunyud/Earth-Online">Código</a>
</td>
</tr>
</table>

<br>

<a id="open-source-ecosystem"></a>
## Ecosistema de código abierto

EverOS es el runtime central del **ecosistema de código abierto EverMind**. Distintos repositorios especializados cubren plugins de agentes, SDK, componentes de plataforma, algoritmos de memoria, atención de contexto largo, corpus de habilidades y benchmarks longitudinales que se combinan en una pila de memoria integral.

### Repositorios de EverMind

<table>
<tr>
<th colspan="2">Runtime de memoria, plugins y SDK</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>(este repositorio)</em></td>
<td>Runtime de memoria a largo plazo, <em>local-first</em> y nativo en Markdown, para agentes y dispositivos.</td>
</tr>
<tr>
<td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(en este repositorio)</em></td>
<td>Servidor MCP oficial (<code>uvx everos-mcp</code>) y 10 plugins de host para Claude Code, Codex, OpenClaw, Hermes Agent, DeepSeek Harness, Dify, Antigravity y VS Code / Copilot CLI.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>CLI de código abierto (<code>evercli</code>) y conjunto de plugins multiagente que cubren 31 hosts de IA locales en EverMe y EverOS.</td>
</tr>
<tr>
<td width="26%"><strong>SDK y componentes</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> (PyPI) · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> (<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>) · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>Entorno de agentes de código abierto centrado en la proactividad basada en memoria y la evolución de habilidades.</td>
</tr>
<tr>
<th colspan="2">Algoritmos, investigación y evaluación</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>Operadores sin estado de extracción, ranking, análisis y memoria que impulsan EverOS.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>Memoria jerárquica basada en hipergrafos para la recuperación conversacional a largo plazo de grano grueso a fino.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>Memory Sparse Attention para memoria latente escalable y contextos de 100 millones de tokens.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>Corpus curados de habilidades para agentes listos para recuperación, con herramientas de recuperación y evaluación.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>Evaluación de recuerdo factual, razonamiento aplicado y generalización personalizada en sistemas de memoria.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>Evaluación longitudinal de la autoevolución de agentes, eficiencia de transferencia, evitación de errores y uso de habilidades.</td>
</tr>
</table>

<br>

### Socios de lanzamiento

Socios oficiales y de código abierto del ecosistema que colaboran con EverMind y EverOS para llevar memoria compartida y persistente a agentes y flujos de trabajo. Haz clic en cualquier póster para ver el anuncio en X.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody: Cambia de agente. Conserva tu memoria.](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

Cambia de agente, conserva tu memoria: ahora el contexto te acompaña sin interrupciones entre los distintos agentes de código dentro de Lody.

[Anuncio](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![Memoria EverOS, lista para OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

Memoria EverOS desde el primer día para OpenClaw 2.0: recuperación automática antes de cada respuesta y captura tras cada turno.

[Anuncio](https://x.com/evermind/status/2094693219695255703) · [Guía de configuración](../../plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify: Memoria a largo plazo para cada flujo de trabajo de Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

Memoria a largo plazo para cada flujo de trabajo de Dify, disponible tanto en despliegues autoalojados como en la nube.

[Anuncio](https://x.com/evermind/status/2092916532045394307) · [Plugin autoalojado](../../plugins/dify/README.md) · [Plugin en la nube](../../plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code: Kimi Code ahora cuenta con memoria compartida](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Memoria compartida para Kimi Code: una configuración en un solo prompt le permite reutilizar el contexto que tus otros agentes ya conocen.

[Anuncio](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## Documentación

- [docs/agent-install.md](../agent-install.md) — Guía de configuración asistida por agente para EverOS local y EverOS Cloud
- [plugins/README.md](../../plugins/README.md) — Plugins oficiales, comandos de instalación y paquetes complementarios del ecosistema
- [QUICKSTART.md](../../QUICKSTART.md) — Recorrido completo de extremo a extremo y ejemplos de respuestas de la API
- [docs/api.md](../api.md) — Referencia completa de la API HTTP v2
- [docs/storage_layout.md](../storage_layout.md) — Estructura Markdown en disco, frontmatter y diseño de índices
- [docs/how-memory-works.md](../how-memory-works.md) — Markdown, SQLite, LanceDB y flujo de recuperación
- [docs/mcp.md](../mcp.md) — Conecta Claude Code, Codex, Claude Desktop y Cursor mediante `everos-mcp`
- [docs/multimodal.md](../multimodal.md) — Ingesta de imágenes, PDF, audio y archivos de Office
- [docs/device-assistant.md](../device-assistant.md) — Ruta de escritura multiusuario para dispositivos y reglas de propiedad
- [docs/use-cases.md](../use-cases.md) — Galería completa de casos de uso y ejemplos de integración
- [benchmarks/README.md](../../benchmarks/README.md) — Reproduce los resultados de LoCoMo, LongMemEval, EverMemBench y SubtleMemory
- [docs/engineering.md](../engineering.md) — Referencia de ingeniería para colaboradores: compilación, pruebas, CI y convenciones
- [docs/migration-to-1.0.0.md](../migration-to-1.0.0.md) — Notas de migración desde la API heredada
- [CHANGELOG.md](../../CHANGELOG.md) — Notas de versión
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — Cómo contribuir

<br>

<a id="community--contributing"></a>
## Comunidad y contribuciones

Únete a la comunidad en [Discord](https://discord.gg/QHQ2YYp7cH), [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67) o [X (@evermind)](https://x.com/evermind). Las contribuciones son bienvenidas en métodos de memoria, benchmarks, integraciones, documentación y correcciones de errores: explora los [Issues](https://github.com/EverMind-AI/EverOS/issues) y lee [CONTRIBUTING.md](../../CONTRIBUTING.md) antes de abrir un PR.

Para debates, colaboraciones o compartir lo que has construido con EverOS, ponte en contacto con el mantenedor [@ElliotChen](https://x.com/ElliotChen) en X o [@cyfyifanchen](https://github.com/cyfyifanchen) en GitHub.

### Configuración de desarrollo

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # crea ./.venv e instala las dependencias
uv run everos init        # añade una clave de OpenRouter en ~/.everos/everos.toml
uv run everos --help
make test
```

### Colaboradores

Gracias a todas las personas que han ayudado a construir EverOS, incluidos los primeros colaboradores recuperados del historial de PR fusionados antes de la limpieza del historial de Git ([gráfico de commits en vivo](https://github.com/EverMind-AI/EverOS/graphs/contributors)).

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

Si EverOS ayuda a tu pila de agentes, considera darle una estrella al repositorio para apoyar a la comunidad de memoria de código abierto.

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Gráfico de historial de estrellas" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Licencia

[Apache License 2.0](../../LICENSE) — consulta [NOTICE](../../NOTICE) para ver las atribuciones de terceros.

### Cita

Si utilizas EverOS en investigación, consulta [CITATION.md](../../CITATION.md).
