<div align="center">

![EverOS: memória Markdown compartilhada e local-first para todos os agentes de IA](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <strong>Português</strong> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

<h2 align="center">Use o EverOS nos seus agentes hoje.</h2>

<p align="center">
  O Claude Code lembra o que você decidiu no Codex. O OpenClaw retoma de onde o Hermes parou.<br>
  Markdown simples e editável na sua máquina — <strong>nº 1 no LoCoMo (94.61%)</strong> e no <strong>LongMemEval (94.00%)</strong>.
</p>

</div>

## Primeiros Passos

<details open>
<summary><strong>Opção 1 · Deixe seu agente configurar (recomendado)</strong></summary>

<br>

Cole isto no **Claude Code, Codex, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode ou WorkBuddy**:

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>Opção 2 · Conecte manualmente (plugins em 1 comando ou Cloud MCP sem instalação)</strong></summary>

<br>

```bash
# Claude Code
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# OpenClaw e LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Claude Desktop ou qualquer cliente MCP stdio
uvx everos-mcp
```

**Zero configuração local:** conecte clientes OAuth MCP (Claude, ChatGPT) diretamente a `https://everos-mcp.evermind.ai/mcp` ([guia do Cloud MCP](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Agentes de Programação e IDEs</strong></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a> · <a href="../../docs/mcp.md">OpenCode</a> · <a href="../../docs/mcp.md">Kimi Code</a> · <a href="../../docs/mcp.md">MiniMax Code</a> · <a href="../../docs/mcp.md">Devin</a><br><sub>Também via <a href="../../docs/mcp.md">MCP</a> e <a href="https://github.com/EverMind-AI/EverMe">CLI unificada</a>: Pi, Kilo Code, Qwen Code, Cline CLI, Qoder CLI.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Agentes Sempre Ativos e Pessoais</strong></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Também compatível via <a href="https://everos.evermind.ai">EverOS Cloud</a> e <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a>: LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Fluxos de Trabalho, SDKs e Rastreamento</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify Self-Hosted</a> e <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Cloud</a> · <a href="https://www.convex.dev/components/everos-ai/convex">Componente Convex</a> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> · <a href="../../examples/langfuse/README.md">Langfuse</a> · <a href="../../examples/memtrace/README.md">MemTrace</a> · <a href="../../plugins/nemo-relay/README.md">NVIDIA NeMo Relay</a></td>
</tr>
</table>

[Todos os plugins →](../../plugins/README.md) · [Guia de configuração para agentes →](../../docs/agent-install.md) · [Configuração MCP →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## Markdown Simples na Sua Máquina

Cada memória é armazenada como arquivos `.md` legíveis em `~/.everos/` — inspecione no seu editor, navegue no Obsidian ou versione no Git enquanto o SQLite e o LanceDB locais permanecem sincronizados automaticamente.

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

- **Compartilhada entre agentes** — delimitada de forma limpa por `user_id`, `app_id` e `project_id`, separando preferências do usuário de habilidades do agente.
- **Zero infraestrutura** — Markdown + SQLite + LanceDB em disco; sem necessidade de MongoDB, Redis ou banco vetorial externo.
- **Multimodal e autoevolutiva** — ingere texto, imagens, PDFs, áudio e arquivos do Office; a reflexão em segundo plano refina perfis e habilidades ao longo do tempo.

[Layout de armazenamento →](../../docs/storage_layout.md) · [Como a memória funciona →](../../docs/how-memory-works.md)

## Benchmarks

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

<sub>* Melhor de três execuções <code>agentic</code> com <code>gpt-4.1-mini</code> (até <strong>95.78%</strong> entre as configurações). Latência de busca local: mediana de <strong>0.27 s</strong> (<code>hybrid</code>), <strong>6.7 s</strong> (<code>agentic</code>).</sub>

[Reproduzir benchmarks →](../../benchmarks/README.md) · [Configurações do LoCoMo →](../../benchmarks/locomo.md) · [Throughput →](../../benchmarks/throughput.md)

## Desenvolva com o EverOS

Faça self-hosting localmente com **Python 3.12+** e uma chave de API de LLM (padrão [OpenRouter](https://openrouter.ai/keys); compatível com qualquer provedor compatível com OpenAI ou Ollama), ou use [`everos-cloud`](https://pypi.org/project/everos-cloud/).

```bash
pip install everos && everos init   # adicione sua api_key em [llm] no arquivo ~/.everos/everos.toml
everos server start                 # escuta em http://127.0.0.1:8000 (/health)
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
<summary>Configuração de modelos, exemplo com curl e configuração multimodal</summary>

<br>

| Seção | Recursos liberados | Padrão do template |
| --- | --- | --- |
| `[llm]` | Gravações, armazenamento em Markdown, busca por palavras-chave | `openai/gpt-4.1-mini` (OpenRouter) |
| `+ [embedding]` | Busca híbrida/vetorial, reflexão, habilidades | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Busca agêntica, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Imagens, PDFs, áudio, documentos do Office | `google/gemini-3.8-flash` (OpenRouter) |

```bash
TS=$(($(date +%s)*1000))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default","messages":[{"sender_id":"alice","role":"user","timestamp":'"$TS"',"content":"I prefer a cabin temperature of 22 degrees Celsius."}]}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' -d '{"user_id":"alice","app_id":"default","project_id":"default","query":"cabin temperature","method":"keyword","top_k":5}'
```

Extras multimodais: `pip install 'everos[multimodal]'` (mais LibreOffice para arquivos do Office; veja [docs/multimodal.md](../../docs/multimodal.md)).

</details>

[Início rápido →](../../QUICKSTART.md) · [Referência da API v2 →](../../docs/api.md) · [Documentação multimodal →](../../docs/multimodal.md) · [Guia de migração →](../../docs/migration-to-1.0.0.md)

## Casos de Uso

### Cenários Corporativos

Memória persistente para hardware edge e compartilhado — salas com impressão de voz, cockpits inteligentes, óculos com vídeo em primeira pessoa, AI PCs e robôs incorporados. Nossa stack de referência de código aberto **EverOS Voiceprint + Memória** combina identificação local 3D-Speaker, captura visual egocêntrica e contexto de workspace entre sessões com memória isolada no EverOS.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v6.webp" alt="EverOS Voiceprint + Memória: identificação local de locutores combinada com memória por usuário no EverOS" width="100%"></a>

[Código Voiceprint →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Vitrine 5 cenários →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Sala 3D ao vivo →](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [API de Assistente de Dispositivo →](../../docs/device-assistant.md)

<table>
<tr>
<td width="50%" valign="top">

[![Cockpit Inteligente](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

**Cockpit Inteligente** · A impressão de voz local identifica cada motorista e restaura automaticamente climatização e navegação.

[Demonstração ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

</td>
<td width="50%" valign="top">

[![Wearables e Óculos Inteligentes](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

**Wearables e Óculos Inteligentes** · Vídeo egocêntrico em primeira pessoa captura placas de estacionamento e projeta a rota AR 3D horas depois.

[Demonstração ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![AI PCs e Notebooks](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

**AI PCs e Notebooks** · Memória de workspace entre sessões retoma seu slide ativo e pendências na manhã seguinte.

[Demonstração ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
<td width="50%" valign="top">

[![IA Incorporada e Robôs](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

**IA Incorporada e Robôs** · Impressão de voz e memória espacial lembram a bandeja e a trajetória preferidas de cada engenheiro.

[Demonstração ao vivo](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
</tr>
</table>

[Vitrine interativa de 5 cenários →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Visão isolada de dispositivos →](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Vídeo de 42 s →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### Projetos da Comunidade

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI Sports Agents" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Óculos Inteligentes</code><br>
Agentes de corrida, ciclismo e remo para óculos inteligentes com backend de memória EverOS para resumos pós-treino. <a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Código →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite - Encontre com o EverOS" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Encontre com o EverOS</a></strong> &nbsp;<code>Bem Público</code><br>
Memória semântica que relaciona descrições de pais e filhos para revelar possíveis correspondências. <a href="https://evermind.ai/usecase_reunite">Saiba mais →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Agentes de Programação</code><br>
Mente coletiva nativa no navegador onde Claude Code, Codex, Gemini e OpenCode colaboram como processos PTY reais. <a href="https://github.com/tt-a1i/hive">Código →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online: Jogo de Memória" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online: Jogo de Memória</a></strong> &nbsp;<code>Jogo de Memória</code><br>
Um jogo de produtividade com memória que transforma o planejamento diário em um diário de missões vivo. <a href="https://github.com/xunyud/Earth-Online">Código →</a>
</td>
</tr>
</table>

[Galeria completa de casos de uso →](../../docs/use-cases.md)

## Ecossistema de Código Aberto

<table>
<tr><th colspan="2">Runtime, Plugins e SDKs</th></tr>
<tr><td width="26%"><strong>EverOS</strong> <em>(este repositório)</em></td><td>Runtime de memória de longo prazo, local-first e nativo em Markdown para agentes e dispositivos.</td></tr>
<tr><td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(neste repositório)</em></td><td>Servidor MCP oficial (<code>uvx everos-mcp</code>) e 11 plugins de host para Claude Code, Codex, OpenClaw, Hermes, DSH, NVIDIA NeMo Relay, Dify, Antigravity e VS Code / Copilot CLI.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>CLI unificada (<code>evercli</code>) e suíte de plugins multiagente cobrindo 31 hosts locais.</td></tr>
<tr><td width="26%"><strong>SDKs e Componentes</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>Harness de agentes de código aberto voltado à proatividade orientada por memória e evolução de habilidades.</td></tr>
<tr><th colspan="2">Algoritmos, Pesquisa e Avaliação</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>Operadores stateless de extração, ranqueamento, parsing e memória que alimentam o EverOS.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>Memória hierárquica baseada em hipergrafos para recuperação de longo prazo em múltiplos níveis de granularidade (coarse-to-fine).</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>Memory Sparse Attention para memória latente escalável e contextos de 100 milhões de tokens.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>Corpora curados de habilidades para agentes prontos para recuperação e ferramentas de avaliação.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>Benchmarks longitudinais de recuperação factual, raciocínio e autoevolução de agentes.</td></tr>
</table>

### Parceiros de Lançamento

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · Troque de agente, mantenha sua memória. ([X](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody))

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · Recuperação e captura automáticas desde o primeiro dia. ([X](https://x.com/evermind/status/2094693219695255703) · [Configuração](../../plugins/openclaw/README.md))

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · Memória de longo prazo para fluxos de trabalho no Dify. ([X](https://x.com/evermind/status/2092916532045394307) · [Self-Hosted](../../plugins/dify/README.md) · [Cloud](../../plugins/dify_cloud/README.md))

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · Memória compartilhada em toda a sua stack de programação. ([X](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code))

</td>
</tr>
</table>

## Comunidade

- **Discord:** [Participe da comunidade](https://discord.gg/QHQ2YYp7cH)
- **WeCom:** [Grupo da Comunidade EverMind](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X:** [@evermind](https://x.com/evermind) · Mantenedor [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **Documentação e Lançamentos:** [docs.evermind.ai](https://docs.evermind.ai) · [Guia de Engenharia](../../docs/engineering.md) · [Changelog](../../CHANGELOG.md)

### Contribuidores

Agradecemos a todos que contribuíram para o EverOS! Quer participar? Confira o [Guia de Contribuição](../../CONTRIBUTING.md).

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

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Gráfico de Histórico de Estrelas" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Licença

Apache 2.0 — veja [LICENSE](../../LICENSE).

<details>
<summary>Citação (BibTeX)</summary>

```bibtex
@misc{everos2026,
  title={EverOS: The Self-Evolving Memory OS for AI Agents},
  author={EverMind AI},
  year={2026},
  url={https://github.com/EverMind-AI/EverOS}
}
```

</details>
