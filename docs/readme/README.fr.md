<div align="center">

![EverOS : mémoire Markdown partagée et local-first pour tous les agents d'IA](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-unified-v11-2x.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <strong>Français</strong> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

<h2 align="center">Utilisez EverOS dans vos agents dès aujourd'hui.</h2>

<p align="center">
  Claude Code se souvient de ce que vous avez décidé dans Codex. OpenClaw reprend là où Hermes s'est arrêté.<br>
  Du Markdown simple et modifiable sur votre machine — <strong>n° 1 sur LoCoMo (94.61%)</strong> et <strong>LongMemEval (94.00%)</strong>.
</p>

</div>

## Démarrer

<details open>
<summary><strong>Option 1 · Laissez votre agent le configurer (recommandé)</strong></summary>

<br>

Collez ceci dans **Claude Code, Codex, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode ou WorkBuddy** :

```text
Follow https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
to set up EverOS and connect this agent to shared long-term memory.

Ask me whether I want local self-hosted EverOS or EverOS Cloud before changing any config.
Never echo API keys back in chat. When finished, tell me how to verify recall in a new session.
```

</details>

<details>
<summary><strong>Option 2 · Connexion manuelle (plugins en 1 commande ou Cloud MCP sans installation)</strong></summary>

<br>

```bash
# Claude Code
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# OpenClaw et LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Claude Desktop ou tout client MCP stdio
uvx everos-mcp
```

**Aucune installation locale :** connectez les clients MCP OAuth (Claude, ChatGPT) directement à `https://everos-mcp.evermind.ai/mcp` ([guide Cloud MCP](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Agents de code et IDE</strong></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a> · <a href="../../docs/mcp.md">OpenCode</a> · <a href="../../docs/mcp.md">Kimi Code</a> · <a href="../../docs/mcp.md">MiniMax Code</a> · <a href="../../docs/mcp.md">Devin</a><br><sub>Aussi via <a href="../../docs/mcp.md">MCP</a> et la <a href="https://github.com/EverMind-AI/EverMe">CLI unifiée</a> : Pi, Kilo Code, Qwen Code, Cline CLI, Qoder CLI.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Agents permanents et personnels</strong></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw &amp; LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude &amp; ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Aussi compatible via <a href="https://everos.evermind.ai">EverOS Cloud</a> et <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> : LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Workflows, SDK et traçage</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify auto-hébergé</a> et <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Cloud</a> · <a href="https://www.convex.dev/components/everos-ai/convex">Composant Convex</a> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> · <a href="../../examples/langfuse/README.md">Langfuse</a> · <a href="../../examples/memtrace/README.md">MemTrace</a> · <a href="../../plugins/nemo-relay/README.md">NVIDIA NeMo Relay</a></td>
</tr>
</table>

[Tous les plugins →](../../plugins/README.md) · [Guide de configuration agent →](../../docs/agent-install.md) · [Configuration MCP →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## Du Markdown simple sur votre machine

Chaque souvenir est stocké dans des fichiers `.md` lisibles dans `~/.everos/` — inspectez-les dans votre éditeur, parcourez-les dans Obsidian ou versionnez-les avec Git pendant que SQLite et LanceDB locaux restent automatiquement synchronisés.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/
│   │   ├── user.md                      # profil utilisateur évolutif
│   │   └── episodes/
│   │       └── episode-2026-12-20.md    # souvenirs quotidiens de conversations
│   ├── agents/<agent_id>/
│   │   └── skills/
│   │       └── skill_<name>/SKILL.md    # compétences d'agent réutilisables
│   └── knowledge/                       # connaissances partagées et wiki
└── .index/                              # SQLite + LanceDB dérivés (reconstructibles)
```

- **Partagée entre agents** — cloisonnée proprement par `user_id`, `app_id` et `project_id`, séparant les préférences utilisateur des compétences d'agent.
- **Zéro infrastructure** — Markdown + SQLite + LanceDB sur disque ; sans MongoDB, Redis ni base vectorielle externe.
- **Multimodale et auto-évolutive** — ingère texte, images, PDF, audio et fichiers Office ; la réflexion en arrière-plan affine profils et compétences au fil du temps.

[Structure de stockage →](../../docs/storage_layout.md) · [Comment fonctionne la mémoire →](../../docs/how-memory-works.md)

## Benchmarks

<table>
<thead>
<tr>
<th width="300" align="left">Benchmark</th>
<th width="200" align="left">Questions</th>
<th width="240" align="left">Précision</th>
<th width="460" align="left">Modèle de réponse</th>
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

<sub>* Meilleur résultat sur trois exécutions <code>agentic</code> avec <code>gpt-4.1-mini</code> (jusqu'à <strong>95.78%</strong> selon les configurations). Latence de recherche locale : médiane de <strong>0.27 s</strong> (<code>hybrid</code>), <strong>6.7 s</strong> (<code>agentic</code>).</sub>

[Reproduire les benchmarks →](../../benchmarks/README.md) · [Configurations LoCoMo →](../../benchmarks/locomo.md) · [Débit →](../../benchmarks/throughput.md)

## Développez avec EverOS

Auto-hébergez en local avec **Python 3.12+** et une clé API LLM ([OpenRouter](https://openrouter.ai/keys) par défaut ; compatible avec tout fournisseur compatible OpenAI ou Ollama), ou utilisez [`everos-cloud`](https://pypi.org/project/everos-cloud/).

```bash
pip install everos && everos init   # ajoutez votre api_key sous [llm] dans ~/.everos/everos.toml
everos server start                 # écoute sur http://127.0.0.1:8000 (/health)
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
<summary>Configuration des modèles, exemple curl et configuration multimodale</summary>

<br>

| Section | Active | Valeur par défaut |
| --- | --- | --- |
| `[llm]` | Écritures, stockage Markdown et recherche par mots-clés | `openai/gpt-4.1-mini` (OpenRouter) |
| `+ [embedding]` | Recherche hybride/vectorielle, réflexion et compétences | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Recherche agentique et Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Images, PDF, audio et documents Office | `google/gemini-3.8-flash` (OpenRouter) |

```bash
TS=$(($(date +%s)*1000))
curl -X POST http://127.0.0.1:8000/api/v2/memory/add -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default","messages":[{"sender_id":"alice","role":"user","timestamp":'"$TS"',"content":"I prefer a cabin temperature of 22 degrees Celsius."}]}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/flush -H 'Content-Type: application/json' -d '{"session_id":"demo-001","app_id":"default","project_id":"default"}'
curl -X POST http://127.0.0.1:8000/api/v2/memory/search -H 'Content-Type: application/json' -d '{"user_id":"alice","app_id":"default","project_id":"default","query":"cabin temperature","method":"keyword","top_k":5}'
```

Options multimodales : `pip install 'everos[multimodal]'` (plus LibreOffice pour les fichiers Office ; voir [docs/multimodal.md](../../docs/multimodal.md)).

</details>

[Démarrage rapide →](../../QUICKSTART.md) · [Référence API v2 →](../../docs/api.md) · [Docs multimodales →](../../docs/multimodal.md) · [Guide de migration →](../../docs/migration-to-1.0.0.md)

## Cas d'usage

### Scénarios d'entreprise

Mémoire persistante pour le matériel edge et partagé — salles de réunion à empreinte vocale, cockpits intelligents, lunettes vidéo à la première personne, PC IA et robots incarnés. Notre pile de référence open source **EverOS Voiceprint + Memory** associe identification vocale locale 3D-Speaker, capture visuelle égocentrique et contexte d'espace de travail inter-sessions à une mémoire EverOS isolée.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v6.webp" alt="EverOS Voiceprint + Memory : identification locale des locuteurs associée à une mémoire EverOS par utilisateur" width="100%"></a>

[Code Voiceprint →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Vitrine 5 scènes →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Salle 3D interactive →](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [API d'assistant d'appareil →](../../docs/device-assistant.md)

<table>
<tr>
<td width="50%" valign="top">

[![Cockpit intelligent](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

**Cockpit intelligent** · L'empreinte vocale locale identifie chaque conducteur et restaure automatiquement climatisation et navigation.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive)

</td>
<td width="50%" valign="top">

[![Wearables et lunettes connectées](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

**Wearables et lunettes connectées** · La vidéo égocentrique capture panneaux de parking et repères visuels, puis projette l'itinéraire AR 3D des heures plus tard.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![PC IA et ordinateurs portables](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

**PC IA et ordinateurs portables** · La mémoire inter-sessions reprend votre diapositive active et vos tâches en cours le lendemain matin.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
<td width="50%" valign="top">

[![IA incarnée et robots](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v6.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

**IA incarnée et robots** · Empreinte vocale et mémoire spatiale rappellent le plateau et la trajectoire préférés de chaque ingénieur.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
</tr>
</table>

[Vitrine interactive 5 scènes →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Vue appareils autonome →](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Vidéo de 42 s →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### Projets de la communauté

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7a8e6bca.webp" alt="AIUI Sports Agents" width="100%"></a><br>
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Lunettes connectées</code><br>
Agents de course, cyclisme et aviron pour lunettes connectées avec un backend mémoire EverOS pour les bilans post-séance. <a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Code →</a>
</td>
<td width="50%" valign="top">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-840470d7.webp" alt="Reunite - Find With EverOS" width="100%"></a><br>
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>Intérêt général</code><br>
Mémoire sémantique mettant en relation les descriptions des parents et des enfants pour faire émerger des correspondances potentielles. <a href="https://evermind.ai/usecase_reunite">En savoir plus →</a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-7282b38b.webp" alt="Hive Orchestrator" width="100%"></a><br>
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Agents de code</code><br>
Intelligence collective native dans le navigateur où Claude Code, Codex, Gemini et OpenCode collaborent sous forme de véritables processus PTY. <a href="https://github.com/tt-a1i/hive">Code →</a>
</td>
<td width="50%" valign="top">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/uc-f30617a1.webp" alt="Earth Online — Jeu de mémoire" width="100%"></a><br>
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online — Jeu de mémoire</a></strong> &nbsp;<code>Jeu de mémoire</code><br>
Un jeu de productivité doté de mémoire transformant la planification quotidienne en journal de quêtes vivant. <a href="https://github.com/xunyud/Earth-Online">Code →</a>
</td>
</tr>
</table>

[Galerie complète des cas d'usage →](../../docs/use-cases.md)

## Écosystème open source

<table>
<tr><th colspan="2">Runtime, plugins et SDK</th></tr>
<tr><td width="26%"><strong>EverOS</strong> <em>(ce dépôt)</em></td><td>Runtime de mémoire à long terme, <em>local-first</em> et natif Markdown, pour les agents et les appareils.</td></tr>
<tr><td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(dans ce dépôt)</em></td><td>Serveur MCP officiel (<code>uvx everos-mcp</code>) et 11 plugins hôtes pour Claude Code, Codex, OpenClaw, Hermes, DSH, NVIDIA NeMo Relay, Dify, Antigravity et VS Code / Copilot CLI.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMe</a></strong></td><td>CLI unifiée (<code>evercli</code>) et suite de plugins multi-agents couvrant 31 hôtes locaux.</td></tr>
<tr><td width="26%"><strong>SDK et composants</strong></td><td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td><td>Harnais d'agent open source explorant la proactivité centrée sur la mémoire et l'évolution des compétences.</td></tr>
<tr><th colspan="2">Algorithmes, recherche et évaluation</th></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td><td>Opérateurs sans état d'extraction, de classement, d'analyse et de mémoire qui alimentent EverOS.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td><td>Mémoire hiérarchique fondée sur des hypergraphes pour une recherche à long terme du grossier au fin.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td><td>Memory Sparse Attention pour une mémoire latente extensible et des contextes de 100 millions de tokens.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td><td>Corpus sélectionnés de compétences d'agents prêts pour la recherche et outillage d'évaluation.</td></tr>
<tr><td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong> · <strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td><td>Benchmarks longitudinaux pour le rappel factuel, le raisonnement et l'auto-évolution des agents.</td></tr>
</table>

### Partenaires de lancement

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

**EverMind × Lody** · Changez d'agent, gardez votre mémoire. ([X](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody))

</td>
<td width="50%" valign="top">

[![EverOS × OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

**EverOS × OpenClaw 2.0** · Rappel et capture automatiques dès le premier jour. ([X](https://x.com/evermind/status/2094693219695255703) · [Configuration](../../plugins/openclaw/README.md))

</td>
</tr>
<tr>
<td width="50%" valign="top">

[![EverMind × Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

**EverMind × Dify** · Mémoire à long terme pour les workflows Dify. ([X](https://x.com/evermind/status/2092916532045394307) · [Auto-hébergé](../../plugins/dify/README.md) · [Cloud](../../plugins/dify_cloud/README.md))

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

**EverMind × Kimi Code** · Mémoire partagée pour toute votre pile de code. ([X](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code))

</td>
</tr>
</table>

## Communauté

- **Discord :** [Rejoindre la communauté](https://discord.gg/QHQ2YYp7cH)
- **WeCom :** [Groupe communautaire EverMind](https://github.com/EverMind-AI/EverOS/discussions/67)
- **X :** [@evermind](https://x.com/evermind) · Mainteneur [@ElliotChen](https://x.com/ElliotChen) / [@cyfyifanchen](https://github.com/cyfyifanchen)
- **Docs et versions :** [docs.evermind.ai](https://docs.evermind.ai) · [Guide d'ingénierie](../../docs/engineering.md) · [Journal des modifications](../../CHANGELOG.md)

### Contributeurs

Merci à toutes les personnes qui ont contribué à EverOS ! Envie de participer ? Consultez le [Guide de contribution](../../CONTRIBUTING.md).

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

### Historique des étoiles

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Graphique d'historique des étoiles" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Licence

Apache 2.0 — voir [LICENSE](../../LICENSE).

<details>
<summary>Citation (BibTeX)</summary>

```bibtex
@misc{everos2026,
  title={EverOS: The Self-Evolving Memory OS for AI Agents},
  author={EverMind AI},
  year={2026},
  url={https://github.com/EverMind-AI/EverOS}
}
```

</details>
