<div align="center">

![EverOS apporte une mémoire persistante aux agents d'IA](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-hero-banner.webp)

<p align="center">
  <a href="https://x.com/evermind"><img src="https://img.shields.io/badge/EverMind-000000?labelColor=gray&style=for-the-badge&logo=x&logoColor=white" alt="X"></a>
  <a href="https://huggingface.co/EverMind-AI"><img src="https://img.shields.io/badge/🤗_HuggingFace-EverMind-F5C842?labelColor=gray&style=for-the-badge" alt="HuggingFace"></a>
  <a href="https://discord.gg/QHQ2YYp7cH"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdiscord.com%2Fapi%2Fv10%2Finvites%2FQHQ2YYp7cH%3Fwith_counts%3Dtrue&query=%24.approximate_presence_count&suffix=%20online&label=Discord&color=404EED&labelColor=gray&style=for-the-badge&logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://github.com/EverMind-AI/EverOS/discussions/67"><img src="https://img.shields.io/badge/WeCom-EverMind_社区-07C160?labelColor=gray&style=for-the-badge&logo=wechat&logoColor=white" alt="WeChat"></a> <!-- cjk-allow: community name -->
  <br>
  <a href="https://evermind.ai">Site web</a> · <a href="https://docs.evermind.ai">Documentation</a> · <a href="https://evermind.ai/blogs">Blog</a>
  <br>
  <sub><a href="../../README.md">English</a> · <a href="../../README.zh-CN.md">中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.es.md">Español</a> · <strong>Français</strong> · <a href="README.pt.md">Português</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.ru.md">Русский</a> · <a href="README.uk.md">Українська</a></sub> <!-- cjk-allow: language switcher -->
</p>

</div>

<br>

**Offrez à tous les agents d'IA que vous utilisez déjà une même mémoire partagée et *local-first* — dès aujourd'hui.**

Claude Code se souvient de ce que vous avez décidé dans Cursor. Codex reprend là où OpenClaw s'est arrêté. Chaque souvenir vit sur votre machine en simple Markdown modifiable — soutenu par un **rappel à long terme n° 1** : **94.61%** sur LoCoMo (jusqu'à **95.78%**) et **94.00%** sur LongMemEval.

[Commencer aujourd'hui](#use-everos-in-your-agents-today) · [Markdown simple](#your-memory-plain-markdown-on-your-machine) · [Benchmarks](#benchmarks) · [Développez avec EverOS](#build-with-everos) · [Cas d'usage](#use-cases) · [Écosystème](#open-source-ecosystem) · [Communauté](#community--contributing)

<br>

<a id="use-everos-in-your-agents-today"></a>
## Utilisez EverOS dans vos agents dès aujourd'hui

<img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-works-with-agents.webp" alt="Une mémoire unique pour chaque agent : Claude Code, Claude Desktop, Codex, Cursor, Devin, OpenCode, Kimi Code, DeepSeek Harness, Hermes, OpenClaw, Dify, WorkBuddy, Lody et MiniMax Code partagent une même couche mémoire EverOS" width="100%">

<br>

Une seule couche mémoire partagée entre **plus de 30 agents de code, hôtes d'agents personnels, plateformes de workflows et piles d'observabilité** — compatible avec EverOS open source en local et [EverOS Cloud](https://everos.evermind.ai).

<details open>
<summary><strong>Option 1 · Laissez votre agent le configurer pour vous (recommandé)</strong></summary>

<br>

Collez ce prompt dans **Claude Code, Codex, Cursor, OpenClaw, Hermes, Antigravity, Copilot CLI ou DeepSeek Harness** :

```text
Suivez https://raw.githubusercontent.com/EverMind-AI/EverOS/main/docs/agent-install.md
pour configurer EverOS et connecter cet agent à la mémoire partagée à long terme.

Demandez-moi si je préfère EverOS auto-hébergé en local ou EverOS Cloud avant de modifier toute configuration.
Ne répétez jamais de clés API dans la discussion. Une fois terminé, indiquez-moi comment vérifier le rappel dans une nouvelle session.
```

Consultez les instructions d'installation complètes dans [docs/agent-install.md](../agent-install.md).

</details>

<br>

<details>
<summary><strong>Option 2 · Connexion directe (plugins en 1 commande ou Cloud MCP sans installation)</strong></summary>

<br>

```bash
# Claude Code (hooks natifs + compétences)
claude plugin marketplace add EverMind-AI/EverOS && claude plugin install everos@everos --scope user

# Codex (hooks natifs)
codex plugin marketplace add EverMind-AI/EverOS && codex plugin add everos@everos

# VS Code et GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# OpenClaw et LobsterAI
npx --yes --package @everos-ai/openclaw-plugin everos-setup

# DeepSeek Harness (DSH)
dsh plugin --profile web add @everos-ai/dsh-plugin

# Hermes Agent
hermes plugins install EverMind-AI/EverOS/plugins/hermes

# Cursor, Claude Desktop ou tout hôte MCP stdio (voir docs/mcp.md)
uvx everos-mcp

# WorkBuddy, Devin, Kimi Code, OpenCode, Pi et 31 hôtes locaux (voir EverMind-AI/EverMe)
npm install -g @everme/cli
```

Vous préférez aucune installation locale ? Connectez **Claude (Web / Desktop / Mobile)** ou **ChatGPT** directement au point de terminaison MCP OAuth hébergé `https://everos-mcp.evermind.ai/mcp` ([guide MCP Cloud](https://docs.evermind.ai/cloud/mcp)).

</details>

<br>

<table>
<tr>
<td width="28%" valign="top"><strong>Agents de code et IDE</strong><br><sub>16 environnements</sub></td>
<td><a href="../../plugins/claude-code/README.md">Claude Code</a> · <a href="../../plugins/codex/README.md">Codex</a> · <a href="../mcp.md">Cursor</a> · <a href="../../plugins/antigravity/README.md">Google Antigravity</a> · <a href="../../plugins/agent-plugin/README.md">VS Code et Copilot CLI</a> · <a href="../../plugins/dsh/README.md">DeepSeek Harness</a><br><sub>Aussi via <a href="../mcp.md">MCP</a> et <a href="https://github.com/EverMind-AI/EverMe">CLI unifiée</a> : Kimi Code, OpenCode, Pi, Devin, Kilo Code, Qwen Code, MiniMax Code, Cline CLI, Qoder CLI, Grok Build.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Agents personnels et autonomes</strong><br><sub>16 hôtes</sub></td>
<td><a href="../../plugins/openclaw/README.md">OpenClaw et LobsterAI</a> · <a href="../../plugins/hermes/README.md">Hermes Agent</a> · <a href="https://github.com/EverMind-AI/EverMe">WorkBuddy</a> · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">AstrBot</a> · <a href="https://docs.evermind.ai/cloud/mcp">Claude et ChatGPT (OAuth MCP)</a> · <a href="https://github.com/EverMind-AI/Raven">Raven</a><br><sub>Aussi compatible via <a href="https://github.com/EverMind-AI/EverMe">EverMe CLI</a> et <a href="https://everos.evermind.ai">EverOS Console</a> : LangBot, CowAgent, nanobot, oh-my-pi, ZeroClaw, PicoClaw, NanoClaw, Qwen Office.</sub></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Workflows, composants et SDK</strong><br><sub>Disponibles sur les marketplaces</sub></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos">Dify auto-hébergé</a> et <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud">Dify Cloud</a> <em>(Dify Marketplace)</em> · <a href="https://www.convex.dev/components/everos-ai/convex">Composant Convex</a> <em>(Convex Directory)</em> · <a href="../../plugins/mcp/README.md"><code>everos-mcp</code></a> <em>(PyPI)</em> · <a href="https://pypi.org/project/everos-cloud/"><code>everos-cloud</code></a> <em>(SDK Python)</em> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS Tools</a></td>
</tr>
<tr>
<td width="28%" valign="top"><strong>Observabilité et communauté</strong><br><sub>Intégrée et open source</sub></td>
<td><a href="../../examples/langfuse/README.md">Langfuse</a> <em>(OpenTelemetry natif)</em> · <a href="../../examples/memtrace/README.md">MemTrace</a> <em>(attribution par graphe d'exécution)</em> · <a href="../use-cases.md">TEN Framework et plus de 15 projets de la communauté</a></td>
</tr>
</table>

[Tous les plugins et commandes d'installation](../../plugins/README.md) · [Guide de configuration agent](../agent-install.md) · [Configuration MCP](../mcp.md) · [EverOS Console](https://everos.evermind.ai)

<br>

<a id="your-memory-plain-markdown-on-your-machine"></a>
## Votre mémoire, en simple Markdown sur votre machine

La plupart des mémoires d'agents sont des boîtes noires : le texte entre, des vecteurs opaques en sortent, et vous ne pouvez ni voir ni corriger ce dont vos agents se souviennent. EverOS écrit de vrais fichiers `.md` directement dans `~/.everos/` — inspectez-les dans votre éditeur, parcourez-les dans Obsidian ou suivez l'historique dans Git pendant que SQLite et LanceDB restent automatiquement synchronisés.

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

- **Une même mémoire pour tous vos agents.** Passez des agents de code aux assistants de bureau et aux bots de workflows sans vous répéter — cloisonnée proprement par `user_id`, `app_id` et `project_id`, en séparant les préférences utilisateur de l'expérience de l'agent.

- **Le Markdown comme source de vérité.** Les profils, les épisodes quotidiens et les compétences apprises résident sur disque sous forme de simples fichiers `.md`. Consultez les diffs, revenez en arrière avec Git ou modifiez directement une préférence obsolète.

- **Une pile locale légère.** Markdown + SQLite + LanceDB restent synchronisés automatiquement via un observateur de fichiers — sans MongoDB, Redis ni cluster vectoriel externe. La recherche par mots-clés fonctionne immédiatement avec une seule clé LLM.

- **Multimodale et en évolution continue.** Ingérez texte, images, PDF, audio et fichiers Office dans la même mémoire interrogeable. La réflexion en arrière-plan fusionne les épisodes liés et affine les profils et compétences en conservant des liens vers les preuves sources.

Les fichiers de mémoire et les index locaux restent sur votre machine. Lorsque vous configurez des modèles hébergés, seul le contenu envoyé pour traitement par le modèle est transmis au fournisseur que vous avez configuré. Consultez [docs/storage_layout.md](../storage_layout.md) et [docs/how-memory-works.md](../how-memory-works.md).

<br>

<a id="benchmarks"></a>
## Benchmarks

Une simplicité d'usage multi-agents au quotidien appuyée par un rappel à long terme à l'état de l'art — tout en maintenant une recherche hybride sous la seconde sur une pile locale.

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

\* La **précision sur LoCoMo** correspond au meilleur résultat de trois exécutions `agentic` avec la configuration publiée de `gpt-4.1-mini`, dont 99 questions contestées ont été réévaluées par rapport à des réponses de référence auditées ; sur l'ensemble des configurations de modèles, `hybrid` atteint **94.94%** et `agentic` atteint **95.78%** ([comparer toutes les configurations](../../benchmarks/locomo.md)). Les modèles d'extraction et de décision utilisés pour LongMemEval, EverMemBench et SubtleMemory sont documentés dans [benchmarks/README.md](../../benchmarks/README.md#results).

**Latence de recherche** (mesurée séparément, hors génération de la réponse finale) : médiane de **0.27 s** avec `hybrid` et de **6.7 s** avec la configuration `agentic` ayant obtenu 94.61%.

[Reproduire les benchmarks](../../benchmarks/README.md) · [Tests de débit](../../benchmarks/throughput.md)

<br>

<a id="build-with-everos"></a>
## Développez avec EverOS

Exécutez EverOS en local et intégrez une mémoire à long terme directement dans vos propres applications, agents ou appareils via l'API HTTP v2 (ou utilisez le SDK Python managé [`everos-cloud`](https://pypi.org/project/everos-cloud/) et le [composant Convex](https://www.convex.dev/components/everos-ai/convex)).

Vous avez besoin de **Python 3.12+** et d'une [clé API OpenRouter](https://openrouter.ai/keys).

### 1. Installer et configurer

```bash
pip install everos        # ou : uv pip install everos
everos init               # crée ~/.everos/everos.toml et ome.toml
```

Ouvrez `~/.everos/everos.toml` et renseignez `api_key` sous `[llm]`. Cette unique clé active l'écriture, le stockage Markdown et la recherche par mots-clés ; toutes les autres sections sont facultatives.

| Section | Active | Valeur par défaut du template (fournisseur) |
| --- | --- | --- |
| `[llm]` | Ajout, flush, stockage Markdown, recherche par mots-clés | `openai/gpt-4.1-mini` (OpenRouter) |
| `[llm.decider]` *(facultatif)* | Décideur pour la recherche `llm_multiround` | Hérite de `[llm]` sauf surcharge |
| `+ [embedding]` | Recherche vectorielle/hybride utilisateur, réflexion, extraction de compétences | `Qwen/Qwen3-Embedding-4B` (DeepInfra) |
| `+ [rerank]` | Recherche agentique, recherche hybride d'agent, Knowledge Wiki | `Qwen/Qwen3-Reranker-4B` (DeepInfra) |
| `+ [multimodal]` | Images, PDF, audio et documents Office | `google/gemini-3.8-flash` (OpenRouter) |

- `[embedding]` et `[rerank]` utilisent DeepInfra par défaut dans le template ; les activer nécessite donc une clé DeepInfra (ou de pointer `base_url` vers un autre fournisseur compatible).
- Les exécutions de benchmarks utilisent des [réglages de modèles propres à chaque jeu de données](../../benchmarks/README.md#results) ; consultez le [tableau comparatif LoCoMo](../../benchmarks/locomo.md#results-by-model-and-retrieval-method) pour les alternatives.
- Utilisez `everos init --root <path>` pour définir un répertoire racine de mémoire personnalisé, puis passez le même `--root` aux commandes suivantes.

### 2. Démarrer le serveur

```bash
everos server start
curl http://127.0.0.1:8000/health   # dans un second terminal : vérifiez "status":"ok"
```

`/health` indique quelles capacités sont actives. Lorsque seul `[llm]` est configuré, `embed` et `rerank` restent à `false`, et les points de terminaison qui les requièrent renvoient HTTP 422.

### 3. Ajouter et rechercher votre première mémoire

Tous les points de terminaison actifs résident sous `/api/v2` (consultez [docs/api.md](../api.md) pour le contrat complet ; `/api/v1` est un alias historique).

```python
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v2/memory"
ts = int(time.time() * 1000)

with httpx.Client(timeout=60) as client:
    # 1. Enregistrer une conversation
    client.post(f"{BASE}/add", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": ts,
             "content": "I prefer a cabin temperature of 22 degrees Celsius."},
            {"sender_id": "alice", "role": "user", "timestamp": ts + 10_000,
             "content": "Please remember that temperature for my next drive."},
        ],
    }).raise_for_status()

    # 2. Exécuter flush en fin de session pour extraire une mémoire Markdown durable
    client.post(f"{BASE}/flush", json={
        "session_id": "demo-001", "app_id": "default", "project_id": "default",
    }).raise_for_status()

    # 3. Lancer une recherche (utilisez "keyword" avec une config LLM seule ; "hybrid" par défaut)
    res = client.post(f"{BASE}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

Ouvrez `~/.everos` pour inspecter les fichiers Markdown générés (si l'index est encore en cours de mise à jour, patientez quelques secondes et relancez la recherche). Consultez [QUICKSTART.md](../../QUICKSTART.md) pour les payloads de réponse complets.

<details>
<summary>Vous préférez curl ? Exécutez le même flux add → flush → search depuis le terminal</summary>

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
<summary>Facultatif : Fichiers multimodaux (images, PDF, audio et documents Office)</summary>

<br>

```bash
pip install 'everos[multimodal]'             # ajoute la prise en charge SVG via cairosvg
brew install --cask libreoffice              # macOS ; Debian/Ubuntu : sudo apt-get install -y libreoffice
```

Configurez ensuite `[multimodal]` dans `~/.everos/everos.toml`. LibreOffice est uniquement requis pour les documents Office (`.doc`/`.docx`/`.ppt`/`.pptx`/`.xls`/`.xlsx`), que `soffice` convertit d'abord en PDF ; sans lui, les envois de fichiers Office renvoient HTTP 415 tandis que les envois de PDF, d'images, d'audio, de HTML et d'e-mails restent pleinement opérationnels. Consultez [docs/multimodal.md](../multimodal.md) pour plus de détails.

</details>

<br>

<a id="use-cases"></a>
## Cas d'usage

### Scénarios d'entreprise

EverOS passe à l'échelle, des agents personnels du quotidien aux équipements matériels multi-utilisateurs et déploiements d'entreprise en production. Sur les véhicules partagés, les objets connectés, les ordinateurs portables et les robots incarnés, l'appareil associe identité locale et contexte capteurs à EverOS afin que chaque personne conserve sa propre mémoire isolée et persistante (voir [docs/device-assistant.md](../device-assistant.md)).

#### Implémentation de référence : EverOS Voiceprint + Mémoire

Nous avons développé et publié en open source une pile de référence complète de bout en bout **empreinte vocale + mémoire** reposant sur EverOS, avant de publier des implémentations de référence dédiées aux autres segments matériels. Un seul microphone gère plusieurs locuteurs dans la même pièce : les empreintes vocales locales et gratuites de 3D-Speaker identifient qui parle et associent chaque tour de parole à son identifiant EverOS sur Windows, macOS et Linux.

<a href="https://github.com/cyfyifanchen/EverOS-VoicePrint"><img src="https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v2/voiceprint-room-en-v2.webp" alt="EverOS Voiceprint + Mémoire : identification locale des locuteurs associée à une mémoire EverOS par utilisateur" width="100%"></a>

[Code](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Salle 3D interactive](https://cyfyifanchen.github.io/EverOS-VoicePrint/) · [Guide de passation](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/handoff.html) · [API d'assistant d'appareil](../device-assistant.md)

<br>

#### Quatre déploiements matériels cibles

<table>
<tr>
<td width="50%" valign="top">

[![Cockpit intelligent : démonstration de mémoire par empreinte vocale en véhicule partagé](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-cockpit.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

#### Cockpit intelligent · « Je préfère comme ça. »

Associez l'identité par empreinte vocale à l'état de la climatisation afin que la température préférée de chaque conducteur soit rappelée automatiquement lors de son prochain trajet.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#cockpit)

</td>
<td width="50%" valign="top">

[![Wearables et lunettes connectées : démonstration de mémoire par empreinte vocale pour la place de stationnement](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-glasses.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

#### Wearables et lunettes connectées · « Retiens où je me suis garé. »

Associez les consignes vocales aux images caméra et au contexte de localisation — enregistrez la place de stationnement et la photo, puis affichez-les toutes les deux au retour du porteur.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#glasses)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![PC IA et ordinateurs portables : démonstration de mémoire par empreinte vocale pour reprendre une présentation](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-pc.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

#### PC IA et ordinateurs portables · « On reprend ça demain. »

Associez l'intention vocale au contexte actif de l'écran — enregistrez la présentation et le numéro exact de diapositive pour reprendre le travail sans friction le lendemain matin.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#pc)

</td>
<td width="50%" valign="top">

[![IA incarnée et robots : démonstration de mémoire par empreinte vocale pour le placement de tasses](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/device-frame-robot.webp)](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

#### IA incarnée et robots · « Ma tasse va ici. »

Associez l'identité du locuteur aux gestes de pointage et aux coordonnées spatiales — mémorisez l'emplacement préféré de chaque personne avant d'y déposer sa tasse.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html#robot)

</td>
</tr>
</table>

[Aperçu interactif dans le navigateur](https://cyfyifanchen.github.io/EverOS-VoicePrint/web/devices.html) · [Vidéo de démonstration de 42 secondes](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4) · [API d'assistant d'appareil](../device-assistant.md)

*Remarque : les simulations dans le navigateur sont réinitialisées à l'actualisation de la page et n'écrivent pas dans EverOS ni ne pilotent de matériel réel.*

<details>
<summary>Tester la mémoire vocale persistante en local avec un microphone</summary>

<br>

Exécutez l'application de référence [EverOS Voiceprint](https://github.com/cyfyifanchen/EverOS-VoicePrint) en local avec EverOS. Elle identifie les locuteurs directement sur l'appareil et ignore les lectures et écritures en cas de correspondance incertaine ; les déploiements en production doivent authentifier les utilisateurs et appliquer les autorisations séparément.

</details>

<br>

### Projets de la communauté

Découvrez les applications, workflows et expérimentations open source créés par la communauté EverOS. Pour parcourir la galerie complète — y compris les exemples fournis dans ce dépôt — consultez [docs/use-cases.md](../use-cases.md).

<table>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-aiui.webp" alt="AIUI Sports Agents pour lunettes connectées" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">AIUI Sports Agents</a></strong> &nbsp;<code>Lunettes connectées</code><br><br>
Des agents sportifs pour lunettes connectées dédiés à la course à pied, au cyclisme et à l'aviron en salle, avec un contrat de backend mémoire optionnel compatible EverOS pour les bilans post-séance.<br><br>
<a href="https://github.com/EasonZhu1997/AIUI-Sports-Agents">Code</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://evermind.ai/usecase_reunite"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-reunite.webp" alt="Reunite - Find With EverOS" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://evermind.ai/usecase_reunite">Reunite - Find With EverOS</a></strong> &nbsp;<code>Intérêt général</code><br><br>
Les parents décrivent leurs souvenirs et les enfants ce dont ils se rappellent ; Reunite s'appuie sur la mémoire sémantique pour faire émerger des correspondances potentielles.<br><br>
<a href="https://evermind.ai/usecase_reunite">En savoir plus</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/tt-a1i/hive"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-hive.webp" alt="Hive Orchestrator" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/tt-a1i/hive">Hive Orchestrator</a></strong> &nbsp;<code>Agents de code</code><br><br>
Une intelligence collective native dans le navigateur pour les agents de développement en ligne de commande, où Claude Code, Codex, Gemini et OpenCode collaborent sous forme de véritables processus PTY.<br><br>
<a href="https://github.com/tt-a1i/hive">Code</a>
</td>
</tr>
<tr>
<td width="240" valign="middle">
<a href="https://github.com/xunyud/Earth-Online"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/community-dark-earth.webp" alt="Earth Online — Jeu de mémoire" width="224"></a>
</td>
<td width="760" valign="middle">
<strong><a href="https://github.com/xunyud/Earth-Online">Earth Online — Jeu de mémoire</a></strong> &nbsp;<code>Jeu de mémoire</code><br><br>
Un jeu de productivité doté de mémoire qui transforme la planification quotidienne en journal de quêtes vivant.<br><br>
<a href="https://github.com/xunyud/Earth-Online">Code</a>
</td>
</tr>
</table>

<br>

<a id="open-source-ecosystem"></a>
## Écosystème open source

EverOS est le runtime central de l'**écosystème open source EverMind**. Des dépôts dédiés couvrent les plugins d'agents, les SDK, les composants de plateforme, les algorithmes mémoire, l'attention sur contexte long, les corpus de compétences et les benchmarks longitudinaux qui s'assemblent en une pile mémoire complète de bout en bout.

### Dépôts EverMind

<table>
<tr>
<th colspan="2">Runtime mémoire, plugins et SDK</th>
</tr>
<tr>
<td width="26%"><strong>EverOS</strong> <em>(ce dépôt)</em></td>
<td>Runtime de mémoire à long terme, <em>local-first</em> et natif Markdown, pour les agents et les appareils.</td>
</tr>
<tr>
<td width="26%"><strong><a href="../../plugins/README.md">plugins/</a></strong> <em>(dans ce dépôt)</em></td>
<td>Serveur MCP officiel (<code>uvx everos-mcp</code>) et 10 plugins hôtes pour Claude Code, Codex, OpenClaw, Hermes Agent, DeepSeek Harness, Dify, Antigravity et VS Code / Copilot CLI.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMe">EverMind-AI/EverMe</a></strong></td>
<td>CLI open source (<code>evercli</code>) et suite de plugins multi-agents couvrant 31 hôtes d'IA locaux sur EverMe et EverOS.</td>
</tr>
<tr>
<td width="26%"><strong>SDK et composants</strong></td>
<td><a href="https://github.com/EverMind-AI/everos-cloud-sdk-python">everos-cloud-sdk-python</a> (PyPI) · <a href="https://github.com/EverMind-AI/EverOS-Convex">EverOS-Convex</a> (<a href="https://www.convex.dev/components/everos-ai/convex">Convex Directory</a>) · <a href="https://github.com/EverMind-AI/astrbot_plugin_everos">astrbot_plugin_everos</a> · <a href="https://github.com/EverMind-AI/EverOS-Tools">EverOS-Tools</a></td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/Raven">Raven</a></strong></td>
<td>Harnais d'agent open source explorant la proactivité centrée sur la mémoire et l'évolution des compétences.</td>
</tr>
<tr>
<th colspan="2">Algorithmes, recherche et évaluation</th>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverAlgo">EverAlgo</a></strong></td>
<td>Opérateurs sans état d'extraction, de classement, d'analyse et de mémoire qui alimentent EverOS.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/HyperMem">HyperMem</a></strong></td>
<td>Mémoire hiérarchique fondée sur des hypergraphes pour une recherche conversationnelle à long terme du grossier au fin.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/MSA">MSA</a></strong></td>
<td>Memory Sparse Attention pour une mémoire latente extensible et des contextes de 100 millions de tokens.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/SkillCorpus">SkillCorpus</a></strong></td>
<td>Corpus sélectionnés de compétences d'agents prêts pour la recherche, avec outillage de récupération et d'évaluation.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EverMemBench">EverMemBench</a></strong></td>
<td>Évaluation du rappel factuel, du raisonnement appliqué et de la généralisation personnalisée dans les systèmes de mémoire.</td>
</tr>
<tr>
<td width="26%"><strong><a href="https://github.com/EverMind-AI/EvoAgentBench">EvoAgentBench</a></strong></td>
<td>Évaluation longitudinale de l'auto-évolution des agents, de l'efficacité de transfert, de l'évitement des erreurs et de l'usage des compétences.</td>
</tr>
</table>

<br>

### Partenaires de lancement

Des partenaires officiels et open source de l'écosystème qui s'associent à EverMind et EverOS pour apporter une mémoire partagée et persistante aux agents et workflows. Cliquez sur une affiche pour consulter l'annonce sur X.

<table>
<tr>
<td width="50%" valign="top">

[![EverMind × Lody : Changez d'agent. Gardez votre mémoire.](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-lody.webp)](https://x.com/evermind/status/2125079899857989769)

#### EverMind × Lody

Changez d'agent, gardez votre mémoire : votre contexte vous suit désormais sans interruption d'un agent de code à l'autre dans Lody.

[Annonce](https://x.com/evermind/status/2125079899857989769) · [Lody](https://github.com/LodyAI/Lody)

</td>
<td width="50%" valign="top">

[![Mémoire EverOS, prête pour OpenClaw 2.0](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-openclaw.webp)](https://x.com/evermind/status/2094693219695255703)

#### EverOS × OpenClaw 2.0

Mémoire EverOS dès le premier jour pour OpenClaw 2.0 : rappel automatique avant chaque réponse et capture après chaque tour.

[Annonce](https://x.com/evermind/status/2094693219695255703) · [Guide de configuration](../../plugins/openclaw/README.md)

</td>
</tr>

<tr>
<td width="50%" valign="top">

[![EverMind × Dify : Mémoire à long terme pour chaque workflow Dify](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-dify.webp)](https://x.com/evermind/status/2092916532045394307)

#### EverMind × Dify

Une mémoire à long terme pour chaque workflow Dify, disponible aussi bien en déploiement auto-hébergé que dans le cloud.

[Annonce](https://x.com/evermind/status/2092916532045394307) · [Plugin auto-hébergé](../../plugins/dify/README.md) · [Plugin cloud](../../plugins/dify_cloud/README.md)

</td>
<td width="50%" valign="top">

[![EverMind × Kimi Code : Kimi Code dispose désormais d'une mémoire partagée](https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/everos-partner-kimi.webp)](https://x.com/evermind/status/2075084561558671838)

#### EverMind × Kimi Code

Mémoire partagée pour Kimi Code : une configuration en un seul prompt lui permet de réutiliser le contexte que vos autres agents connaissent déjà.

[Annonce](https://x.com/evermind/status/2075084561558671838) · [Kimi Code](https://github.com/MoonshotAI/kimi-code)

</td>
</tr>
</table>

<br>

## Documentation

- [docs/agent-install.md](../agent-install.md) — Guide de configuration assistée par agent pour EverOS local et EverOS Cloud
- [plugins/README.md](../../plugins/README.md) — Plugins officiels, commandes d'installation et paquets complémentaires de l'écosystème
- [QUICKSTART.md](../../QUICKSTART.md) — Guide complet de bout en bout et exemples de réponses de l'API
- [docs/api.md](../api.md) — Référence complète de l'API HTTP v2
- [docs/storage_layout.md](../storage_layout.md) — Arborescence Markdown sur disque, frontmatter et structure des index
- [docs/how-memory-works.md](../how-memory-works.md) — Markdown, SQLite, LanceDB et flux de rappel
- [docs/mcp.md](../mcp.md) — Connecter Claude Code, Codex, Claude Desktop et Cursor via `everos-mcp`
- [docs/multimodal.md](../multimodal.md) — Ingérer images, PDF, audio et fichiers Office
- [docs/device-assistant.md](../device-assistant.md) — Chemin d'écriture multi-utilisateurs pour appareils et règles de propriété
- [docs/use-cases.md](../use-cases.md) — Galerie complète de cas d'usage et exemples d'intégration
- [benchmarks/README.md](../../benchmarks/README.md) — Reproduire les résultats LoCoMo, LongMemEval, EverMemBench et SubtleMemory
- [docs/engineering.md](../engineering.md) — Référence d'ingénierie pour les contributeurs : build, tests, CI et conventions
- [docs/migration-to-1.0.0.md](../migration-to-1.0.0.md) — Notes de migration depuis l'API historique
- [CHANGELOG.md](../../CHANGELOG.md) — Notes de version
- [CONTRIBUTING.md](../../CONTRIBUTING.md) — Comment contribuer

<br>

<a id="community--contributing"></a>
## Communauté et contribution

Rejoignez la communauté sur [Discord](https://discord.gg/QHQ2YYp7cH), [WeCom](https://github.com/EverMind-AI/EverOS/discussions/67) ou [X (@evermind)](https://x.com/evermind). Les contributions sont les bienvenues sur les méthodes de mémoire, les benchmarks, les intégrations, la documentation et les corrections de bugs — parcourez les [Issues](https://github.com/EverMind-AI/EverOS/issues) et lisez [CONTRIBUTING.md](../../CONTRIBUTING.md) avant d'ouvrir une PR.

Pour échanger, collaborer ou partager ce que vous avez construit avec EverOS, contactez le mainteneur [@ElliotChen](https://x.com/ElliotChen) sur X ou [@cyfyifanchen](https://github.com/cyfyifanchen) sur GitHub.

### Environnement de développement

```bash
git clone https://github.com/EverMind-AI/EverOS.git && cd EverOS
uv sync                   # crée ./.venv et installe les dépendances
uv run everos init        # ajoutez une clé OpenRouter dans ~/.everos/everos.toml
uv run everos --help
make test
```

### Contributeurs

Merci à toutes les personnes qui ont contribué à construire EverOS — y compris les premiers contributeurs retrouvés dans l'historique des PR fusionnées avant le nettoyage de notre historique Git ([graphe des commits en direct](https://github.com/EverMind-AI/EverOS/graphs/contributors)).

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

Si EverOS est utile à votre pile d'agents, n'hésitez pas à mettre une étoile au dépôt pour soutenir la communauté open source dédiée à la mémoire.

<a href="https://www.star-history.com/#EverMind-AI/EverOS&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" />
   <img alt="Graphique d'historique des étoiles" src="https://api.star-history.com/svg?repos=EverMind-AI/EverOS&type=Date" width="100%" />
 </picture>
</a>

### Licence

[Apache License 2.0](../../LICENSE) — consultez [NOTICE](../../NOTICE) pour les attributions tierces.

### Citation

Si vous utilisez EverOS dans vos travaux de recherche, consultez [CITATION.md](../../CITATION.md).
