<div align="center">

![O EverOS traz memória persistente para agentes de IA](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">Site</a> · <a href="https://docs.evermind.ai">Documentação</a> · <a href="https://evermind.ai/blogs">Blog</a>
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <strong>Português</strong> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

</div>

<br>

**Dê a cada agente de IA que você já usa uma única memória compartilhada e local-first — a partir de hoje.**

O Claude Code lembra o que você decidiu no Cursor. O Codex retoma de onde o OpenClaw parou. Cada memória fica na sua máquina como Markdown simples e editável — sustentada pela **recuperação de longo prazo nº 1**: **94.61%** no LoCoMo (até **95.78%**) e **94.00%** no LongMemEval.

[Comece Hoje](#use-everos-in-your-agents-today) · [Markdown Simples](#your-memory-plain-markdown-on-your-machine) · [Benchmarks](#benchmarks) · [Desenvolva com o EverOS](#build-with-everos) · [Casos de Uso](#use-cases) · [Ecossistema](#open-source-ecosystem) · [Comunidade](#community--contributing)

<br>

<a id="use-everos-in-your-agents-today"></a>
## Use o EverOS nos Seus Agentes Hoje

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="Uma memória para cada agente: Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, WorkBuddy, Lody e MiniMax Code compartilham uma única camada de memória EverOS" width="100%">

<br>

Uma única camada de memória compartilhada entre **mais de 30 agentes de programação, hosts de agentes pessoais, plataformas de fluxo de trabalho e stacks de observabilidade** — com suporte tanto ao EverOS local de código aberto quanto ao [EverOS Cloud](https://everos.evermind.ai).

<details open>
<summary><strong>Opção 1 · Deixe seu agente configurar para você (recomendado)</strong></summary>

<br>

Cole este prompt no **Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI ou DeepSeek Harness**:

```text
Siga https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
para configurar o EverOS e conectar este agente à memória compartilhada de longo prazo.

Pergunte-me se prefiro o EverOS local self-hosted ou o EverOS Cloud antes de alterar qualquer configuração.
Nunca exiba chaves de API de volta no chat. Ao concluir, explique como verificar a recuperação em uma nova sessão.
```

Veja as instruções completas de configuração em [docs/agent-install.md](../agent-install.md).

</details>

<br>

<details>
<summary><strong>Opção 2 · Conecte diretamente (plugins com 1 comando ou Cloud MCP sem instalação)</strong></summary>

<br>

```bash
# Claude Code (hooks nativos + skills)
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex (hooks nativos)
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code e GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw e LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor, Claude Desktop ou qualquer host MCP via stdio (veja docs/mcp.md)
uvx everos-mcp

# WorkBuddy, Devin, Kimi Code, OpenCode, Pi e 31 hosts locais (veja EverMind-AI/EverMe)
npm install -g @everme/cli
```

Prefere zero configuração local? Conecte o **Claude (Web / Desktop / Mobile)** ou o **ChatGPT** diretamente ao endpoint OAuth MCP hospedado `https://everos-mcp.evermind.ai/mcp` ([guia do Cloud MCP](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Agentes de Programação e IDEs</strong><br><sub>16 ambientes</sub></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../mcp.md">Cursor</a> · <a href="../../plugins/antigravity/README.md">Google Antigravity</a> · <a href="../../plugins/agent-plugin/README.md">VS Code e Copilot CLI</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a><br><sub>Também via <a href="../mcp.md">MCP</a> e <a href="https://github.com/EverMind-AI/EverMe">CLI unificada</a>: Kimi Code, OpenCode, Pi, Devin, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Agentes Pessoais e Autônomos</strong><br><sub>16 hosts</sub></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw e LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude e ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Também compatível via <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> e <a href="https://everos.evermind.ai">EverOS Console</a>: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Fluxos de Trabalho, Componentes e SDKs</strong><br><sub>Disponível em marketplaces</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify Self-Hosted</a> e <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify Cloud</a> <em>(Dify Marketplace)</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Componente Convex</a> <em>(Convex Directory)</em> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> <em>(PyPI)</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>(SDK Python)</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Observabilidade e Comunidade</strong><br><sub>Integrado e código aberto</sub></td>
<td><a href="../../examples/langfuse/README.md">Langfuse</a> <em>(OpenTelemetry nativo)</em> · <a href="../../examples/memtrace/README.md">MemTrace</a> <em>(atribuição em grafo de execução)</em> · <a href="../use-cases.md">TEN Framework e 15+ projetos da comunidade</a></td>
</tr>
</table>

[Todos os plugins e comandos de instalação](../../plugins/README.md) · [Guia de configuração para agentes](../agent-install.md) · [Configuração MCP](../mcp.md) · [EverOS Console](https://everos.evermind.ai)

<br>

<a id="your-memory-plain-markdown-on-your-machine"></a>
## Sua Memória, em Markdown Simples na Sua Máquina

A maior parte das memórias de agentes é uma caixa-preta: texto entra, vetores opacos saem, e você não consegue ver nem corrigir o que seus agentes lembram. O EverOS grava arquivos `.md` reais diretamente em `~/.everos/` — inspecione no seu editor, navegue no Obsidian ou acompanhe o histórico no Git enquanto o SQLite e o LanceDB permanecem sincronizados automaticamente.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # perfil de usuário em evolução
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # memórias diárias de conversas
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # habilidades reutilizáveis de agentes
│   └── knowledge/                       # conhecimento compartilhado e wiki
└── .index/                              # SQLite + LanceDB derivados (reconstruíveis)
```

- **Uma única memória em todos os agentes.** Alterne entre agentes de programação, assistentes de desktop e bots de fluxo de trabalho sem precisar se repetir — delimitando memórias de forma limpa por `user_id`, `app_id` e `project_id`, mantendo as preferências do usuário separadas da experiência do agente.

- **Markdown como fonte da verdade.** Perfis, episódios diários e habilidades aprendidas ficam no disco como arquivos `.md` simples. Revise diffs, reverta alterações com o Git ou edite uma preferência desatualizada diretamente.

- **Stack local leve.** Markdown + SQLite + LanceDB permanecem sincronizados automaticamente por meio de um monitor de arquivos — sem necessidade de MongoDB, Redis ou cluster vetorial externo. A busca por palavras-chave funciona imediatamente com uma única chave de LLM.

- **Multimodal e em evolução contínua.** Ingira texto, imagens, PDFs, áudio e arquivos do Office na mesma memória pesquisável. A reflexão em segundo plano mescla episódios relacionados e refina perfis e habilidades com links de volta às evidências de origem.

Os arquivos de memória e os índices locais permanecem na sua máquina. Quando você configura modelos hospedados, apenas o conteúdo enviado para processamento do modelo chega ao provedor configurado. Veja [docs/storage_layout.md](../storage_layout.md) e [docs/how-memory-works.md](../how-memory-works.md).

<br>

<a id="benchmarks"></a>
## Benchmarks

Usabilidade diária entre agentes sustentada por recuperação de longo prazo no estado da arte — mantendo a recuperação híbrida abaixo de um segundo em uma stack local.

<table>
<thead>
<tr>
<th width="300" align="left">Benchmark</th>
<th width="200" align="left">Perguntas</th>
<th width="240" align="left">Acurácia</th>
<th width="460" align="left">Modelo de resposta</th>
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

\* A **acurácia no LoCoMo** corresponde à melhor de três execuções `agentic` com a configuração publicada de `gpt-4.1-mini`, com 99 perguntas contestadas reavaliadas com base em respostas de referência auditadas; entre todas as configurações de modelos, `hybrid` atinge **94.94%** e `agentic` atinge **95.78%** ([comparar todas as configurações](../../benchmarks/locomo.md)). Os modelos de extração e decisão para LongMemEval, EverMemBench e SubtleMemory estão documentados em [benchmarks/README.md](../../benchmarks/README.md#results).

**Latência de busca** (medida separadamente, excluindo a geração da resposta final): mediana de **0.27 s** com `hybrid` e **6.7 s** com a configuração `agentic` que atingiu 94.61%.

[Reproduzir os benchmarks](../../benchmarks/README.md) · [Testes de throughput](../../benchmarks/throughput.md)

<br>

<a id="build-with-everos"></a>
## Desenvolva com o EverOS

Execute o EverOS localmente e integre memória de longo prazo diretamente aos seus aplicativos, agentes ou dispositivos via HTTP API v2 (ou use o SDK Python gerenciado [`everos-cloud`](https://pypi.org/project/everos-cloud/) e o [componente Convex](https://www.convex.dev/components/everos-ai/convex)).

Você precisa de **Python 3.12+** e de uma [chave de API do OpenRouter](https://openrouter.ai/keys).

### 1. Instalar e configurar

```bash
pip install everos        # ou: uv pip install everos
everos init               # cria ~/.everos/everos.toml e ome.toml
```

Abra `~/.everos/everos.toml` e defina `api_key` em `[llm]`. Essa única chave libera gravações, armazenamento em Markdown e busca por palavras-chave; todas as demais seções são opcionais.

| Seção | Recursos liberados | Padrão do template (provedor) |
| --- | --- | --- |
| `[llm]` | Adição (`add`), flush, armazenamento em Markdown, busca por palavras-chave | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(opcional)* | Decisor para busca `llm_multiround` | Herda `[llm]`, salvo se sobrescrito |
| `+ [embedding]` | Busca vetorial/híbrida de usuário, reflexão, extração de habilidades | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Busca agêntica, busca híbrida de agentes, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Imagens, PDFs, áudio e documentos do Office | `google/gemini-3.8-flash` (OpenRouter) |

- `[embedding]` e `[rerank]` usam DeepInfra como padrão no template, portanto habilitá-los exige uma chave do DeepInfra (ou apontar `base_url` para outro provedor compatível).
- As execuções de benchmark usam [configurações de modelo específicas por conjunto de dados](../../benchmarks/README.md#results); consulte a [tabela comparativa do LoCoMo](../../benchmarks/locomo.md#results-by-model-and-retrieval-method) para ver alternativas.
- Use `everos init --root <path>` para definir um diretório raiz de memória personalizado e passe o mesmo `--root` nos comandos seguintes.

### 2. Iniciar o servidor

```bash
everos server start
curl http://127.0.0.1:8000/health   # segundo terminal: verifique se retorna "status":"ok"
```

`/health` informa quais recursos estão ativos. Apenas com `[llm]` configurado, `embed` e `rerank` permanecem `false`, e os endpoints que dependem deles retornam HTTP 422.

### 3. Adicionar e buscar sua primeira memória

Todos os endpoints ativos ficam sob `/api/v2` (veja [docs/api.md](../api.md) para o contrato completo; `/api/v1` é um alias legado).

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. Registrar uma conversa
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. Executar flush ao fim da sessão para extrair memória durável em Markdown
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. Buscar a memória (use "keyword" apenas com LLM; o padrão é "hybrid")
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

Abra `~/.everos` para inspecionar os arquivos Markdown gerados (se o índice ainda estiver atualizando, aguarde alguns segundos e execute a busca novamente). Veja [QUICKSTART.md](../../QUICKSTART.md) para os payloads completos de resposta.

<details>
<summary>Prefere curl? Execute o mesmo fluxo add → flush → search pelo terminal</summary>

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
<summary>Opcional: arquivos multimodais (imagens, PDFs, áudio e documentos do Office)</summary>

<br>

```bash
pip install 'everos[multimodal]'             # adiciona suporte a SVG via cairosvg
brew install --cask libreoffice              # macOS; Debian/Ubuntu: sudo apt-get install -y libreoffice
```

Em seguida, configure `[multimodal]` em `~/.everos/everos.toml`. O LibreOffice é necessário apenas para documentos do Office (`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`), que o `soffice` converte primeiro para PDF; sem ele, envios de arquivos do Office retornam HTTP 415, enquanto envios de PDF, imagem, áudio, HTML e e-mail continuam funcionando normalmente. Veja [docs/multimodal.md](../multimodal.md) para detalhes.

</details>

<br>

<a id="use-cases"></a>
## Casos de Uso

### Cenários Corporativos

O EverOS escala de agentes pessoais do dia a dia até implantações corporativas e de hardware multiusuário em produção. Em veículos compartilhados, wearables, notebooks e robôs incorporados, o dispositivo combina identidade local e contexto de sensores com o EverOS para que cada pessoa mantenha sua própria memória isolada e persistente (veja [docs/device-assistant.md](../device-assistant.md)).

#### Implementação de referência: EverOS Voiceprint + Memória

Construímos e disponibilizamos em código aberto uma stack de referência ponta a ponta de **Voiceprint + Memória** sobre o EverOS, com implementações de referência dedicadas para as demais frentes de hardware a caminho. Um único microfone atende vários locutores na mesma sala: impressões vocais 3D-Speaker locais e gratuitas identificam quem está falando e vinculam cada turno ao respectivo ID no EverOS no Windows, macOS e Linux.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Memória: identificação local de locutores combinada com memória por usuário no EverOS" width="100%"></a>

[Código](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Sala 3D ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [Guia de entrega](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [API de assistente de dispositivo](../device-assistant.md)

<br>

#### Quatro implantações de hardware alvo

<table>
<tr>
<td width="50%" valign="top">

[![Cockpit Inteligente: demonstração de memória por impressão vocal em veículo compartilhado](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### Cockpit Inteligente · "Eu gosto assim."

Combine identidade por impressão vocal com o estado de climatização da cabine para que a temperatura preferida de cada motorista seja recuperada automaticamente na próxima viagem.

[Demonstração ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![Wearables e Óculos Inteligentes: demonstração de memória por impressão vocal para local de estacionamento](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### Wearables e Óculos Inteligentes · "Lembre onde estacionei."

Combine comandos de voz com quadros da câmera e contexto de localização — salve a vaga e a foto, e exiba ambos quando o usuário retornar.

[Demonstração ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![AI PCs e Notebooks: demonstração de memória por impressão vocal para continuação de apresentação de slides](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### AI PCs e Notebooks · "Vamos continuar isso amanhã."

Combine intenção por voz com o contexto ativo da tela — salve a apresentação e o número exato do slide para retomar o trabalho sem atrito na manhã seguinte.

[Demonstração ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![IA Incorporada e Robôs: demonstração de memória por impressão vocal para posicionamento de caneca](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### IA Incorporada e Robôs · "Minha caneca fica aqui."

Combine identidade do locutor com gestos de apontamento e coordenadas espaciais — lembre o lugar preferido de cada pessoa antes de apoiar sua caneca.

[Demonstração ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[Prévia interativa no navegador](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Vídeo demonstrativo de 42 segundos](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [API de assistente de dispositivo](../device-assistant.md)

*Nota: as simulações no navegador são reiniciadas ao recarregar a página e não gravam no EverOS nem controlam hardware real.*

<details>
<summary>Testar memória de voz persistente localmente com um microfone</summary>

<br>

Execute o aplicativo de referência [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) localmente conectado ao EverOS. Ele identifica os locutores no próprio dispositivo e ignora leituras e gravações quando a correspondência é incerta; implantações em produção devem autenticar usuários e aplicar controles de permissão separadamente.

</details>

<br>

### Projetos da Comunidade

Explore aplicativos, fluxos de trabalho e experimentos de código aberto construídos pela comunidade EverOS. Para a galeria completa — incluindo exemplos empacotados neste repositório — veja [docs/use-cases.md](../use-cases.md).

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="AIUI Sports Agents para Óculos Inteligentes" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Óculos Inteligentes</code><br><br>
Agentes esportivos para óculos inteligentes cobrindo corrida, ciclismo e remo indoor, com contrato opcional de backend de memória compatível com o EverOS para resumos pós-treino.<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Código</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite - Encontre com o EverOS" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Encontre com o EverOS</a></strong> &nbsp;<code>Bem Público</code><br><br>
Pais descrevem o que lembram e filhos descrevem suas recordações; o Reunite usa memória semântica para encontrar possíveis correspondências.<br><br>
<a href="https://evermind.ai/usecase_reunite">Saiba mais</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Agentes de Programação</code><br><br>
Mente coletiva nativa no navegador para agentes de programação em CLI, onde Claude Code, Codex, Gemini e OpenCode colaboram como processos PTY reais.<br><br>
<a href="https://github.com/tt-a1i/hive">Código</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online: Jogo de Memória" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online: Jogo de Memória</a></strong> &nbsp;<code>Jogo de Memória</code><br><br>
Um jogo de produtividade com memória que transforma o planejamento diário em um diário de missões vivo.<br><br>
<a href="https://github.com/xunyud/Earth-Online">Código</a>
</td>
</tr>
</table>

<br>

<a id="open-source-ecosystem"></a>
## Ecossistema de Código Aberto

O EverOS é o runtime central do **ecossistema de código aberto EverMind**. Repositórios dedicados cobrem plugins para agentes, SDKs, componentes de plataforma, algoritmos de memória, atenção em contexto longo, corpora de habilidades e benchmarks longitudinais que se compõem em uma única stack de memória ponta a ponta.

### Repositórios EverMind

<table>
<tr>
<th colspan="2">Runtime de Memória, Plugins e SDKs</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>(este repositório)</em></td>
<td>Runtime de memória de longo prazo, local-first e nativo em Markdown para agentes e dispositivos.</td>
</tr>
<tr>
<td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(neste repositório)</em></td>
<td>Servidor MCP oficial (<code>uvx everos-mcp</code>) e 10 plugins de host para Claude Code, Codex, OpenClaw, Hermes Agent, DeepSeek Harness, Dify, Antigravity e VS Code / Copilot CLI.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>CLI de código aberto (<code>evercli</code>) e suíte de plugins multiagente cobrindo 31 hosts de IA locais no EverMe e no EverOS.</td>
</tr>
<tr>
<td width="26%"><strong>SDKs e Componentes</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> (PyPI) · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> (<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>) · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>Harness de agentes de código aberto voltado à proatividade orientada por memória e evolução de habilidades.</td>
</tr>
<tr>
<th colspan="2">Algoritmos, Pesquisa e Avaliação</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>Operadores stateless de extração, ranqueamento, parsing e memória que alimentam o EverOS.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>Memória hierárquica baseada em hipergrafos para recuperação de conversas de longo prazo em múltiplos níveis de granularidade (coarse-to-fine).</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>Memory Sparse Attention para memória latente escalável e contextos de 100 milhões de tokens.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>Corpora curados de habilidades para agentes prontos para recuperação, com ferramentas de busca e avaliação.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>Avaliação de recuperação factual, raciocínio aplicado e generalização personalizada em sistemas de memória.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>Avaliação longitudinal de autoevolução de agentes, eficiência de transferência, prevenção de erros e uso de habilidades.</td>
</tr>
</table>

<br>

### Parceiros de Lançamento

Parceiros oficiais e de código aberto do ecossistema trabalhando com a EverMind e o EverOS para levar memória compartilhada e persistente a agentes e fluxos de trabalho. Clique em qualquer cartaz para ver o anúncio no X.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody: Troque de agente. Mantenha sua memória.](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

Troque de agente, mantenha sua memória: agora o contexto acompanha você sem interrupções entre os agentes de programação no Lody.

[Anúncio](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![Memória EverOS, pronta para o OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

Memória EverOS desde o primeiro dia para o OpenClaw 2.0: recuperação automática antes de cada resposta e captura após cada turno.

[Anúncio](https://x.com/evermind/status/2094693219695255703) · [Guia de configuração](../../plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify: Memória de longo prazo para todo fluxo de trabalho no Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

Memória de longo prazo para todo fluxo de trabalho no Dify, disponível para implantações self-hosted e em nuvem.

[Anúncio](https://x.com/evermind/status/2092916532045394307) · [Plugin self-hosted](../../plugins/dify/README.md) · [Plugin em nuvem](../../plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code: O Kimi Code agora tem memória compartilhada](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Memória compartilhada para o Kimi Code: a configuração com um único prompt permite reutilizar o contexto que seus outros agentes já conhecem.

[Anúncio](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## Documentação

- [docs/agent-install.md](../agent-install.md) — Guia de configuração assistida por agentes para EverOS local e EverOS Cloud
- [plugins/README.md](../../plugins/README.md) — Plugins oficiais, comandos de instalação e pacotes complementares do ecossistema
- [QUICKSTART.md](../../QUICKSTART.md) — Passo a passo completo e exemplos de respostas da API
- [docs/api.md](../api.md) — Referência completa da API HTTP v2
- [docs/storage_layout.md](../storage_layout.md) — Árvore Markdown em disco, frontmatter e layout de índices
- [docs/how-memory-works.md](../how-memory-works.md) — Markdown, SQLite, LanceDB e fluxo de recuperação
- [docs/mcp.md](../mcp.md) — Conecte Claude Code, Codex, Claude Desktop e Cursor via `everos-mcp`
- [docs/multimodal.md](../multimodal.md) — Ingestão de imagens, PDFs, áudio e arquivos do Office
- [docs/device-assistant.md](../device-assistant.md) — Caminho de gravação em dispositivos multiusuário e regras de propriedade
- [docs/use-cases.md](../use-cases.md) — Galeria completa de casos de uso e exemplos de integração
- [benchmarks/README.md](../../benchmarks/README.md) — Reproduza os resultados de LoCoMo, LongMemEval, EverMemBench e SubtleMemory
- [docs/engineering.md](../engineering.md) — Referência de engenharia para contribuidores: build, testes, CI e convenções
- [docs/migration-to-1.0.0.md](../migration-to-1.0.0.md) — Notas de migração da API legada
- [CHANGELOG.md](../../CHANGELOG.md) — Notas de versão
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — Como contribuir

<br>

<a id="community--contributing"></a>
## Comunidade e Contribuição

Participe da comunidade no [Discord](https://discord.gg/QHQ2YYp7cH), [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67) ou [X (@evermind)](https://x.com/evermind). Contribuições são bem-vindas em métodos de memória, benchmarks, integrações, documentação e correções de bugs — explore as [Issues](https://github.com/EverMind-AI/EverOS/issues) e leia [CONTRIBUTING.md](../../CONTRIBUTING.md) antes de abrir um PR.

Para discussões, colaborações ou compartilhar o que você construiu com o EverOS, conecte-se com o mantenedor [@ElliotChen](https://x.com/ElliotChen) no X ou [@cyfyifanchen](https://github.com/cyfyifanchen) no GitHub.

### Ambiente de desenvolvimento

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # cria ./.venv e instala as dependências
uv run everos init        # adicione uma chave do OpenRouter em ~/.everos/everos.toml
uv run everos --help
make test
```

### Contribuidores

Agradecemos a todos que ajudaram a construir o EverOS — incluindo os primeiros contribuidores recuperados do histórico de PRs mesclados antes da limpeza do nosso histórico Git ([gráfico de commits ao vivo](https://github.com/EverMind-AI/EverOS/graphs/contributors)).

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

### Histórico de Estrelas

Se o EverOS ajuda na sua stack de agentes, considere dar uma estrela ao repositório para apoiar a comunidade de memória de código aberto.

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Gráfico de Histórico de Estrelas" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Licença

[Apache License 2.0](../../LICENSE) — veja [NOTICE](../../NOTICE) para atribuições de terceiros.

### Citação

Se você usa o EverOS em pesquisas, consulte [CITATION.md](../../CITATION.md).
