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
  De vrais fichiers Markdown sur votre disque — ni une boîte noire de base de données, ni un système de fichiers virtuel.<br>
  Apache-2.0 · 31 agents + matériel edge · <strong>n° 1 sur LoCoMo (94.61%)</strong> et <strong>LongMemEval (94.00%)</strong>.
</p>

</div>

## Démarrer

<details open>
<summary><strong>Option 1 · Laissez votre agent le configurer (recommandé)</strong></summary>

<br>

Collez ceci dans **Claude Code, Codex, Cursor, OpenClaw, Hermes, DeepSeek Harness, Kimi Code, OpenCode ou WorkBuddy** :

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

# Hermes Agent (catalogue officiel)
hermes plugins install everos

# VS Code et GitHub Copilot CLI
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin

# Claude Desktop ou tout client MCP stdio
uvx everos-mcp
```

**MCP local et Skill :** connectez-vous via `uvx everos-mcp` sur `everos server start` (PyPI `1.8.0`), ou directement au point de terminaison intégré Streamable HTTP `http://127.0.0.1:8000/mcp` depuis les sources / `v1.9+` ([configuration MCP](../../docs/mcp.md) · [skill `everos-memory`](../../skills/everos-memory/SKILL.md)).<br>
**Aucune installation locale :** connectez les clients MCP OAuth (Claude, ChatGPT, Raycast ou VS Code via l'Official MCP Registry `io.github.EverMind-AI/everos`) directement à `https://everos-mcp.evermind.ai/mcp` ([guide Cloud MCP](https://docs.evermind.ai/cloud/mcp)).

</details>

<details>
<summary><strong>Option 3 · Développer avec l'API HTTP ou le SDK Python</strong></summary>

<br>

Auto-hébergez en local avec **Python 3.12+** et une clé API LLM ([OpenRouter](https://openrouter.ai/keys) par défaut ; compatible avec tout fournisseur compatible OpenAI ou Ollama), ou utilisez [`everos-cloud`](https://pypi.org/project/everos-cloud/).

```bash
pip install everos && everos init   # ajoutez votre api_key sous [llm] dans ~/.everos/everos.toml
everos server start                 # écoute sur http://127.0.0.1:8000 (/health)
```

```python
import time
import httpx

API = "http://127.0.0.1:8000/api/v2/memory"
scope = {"session_id": "demo-001", "app_id": "default", "project_id": "default"}

with httpx.Client(timeout=60) as client:
    client.post(f"{API}/add", json={
        **scope,
        "messages": [
            {"sender_id": "alice", "role": "user", "timestamp": int(time.time() * 1000),
             "content": "I prefer a cabin temperature of 22°C."},
        ],
    }).raise_for_status()
    client.post(f"{API}/flush", json=scope).raise_for_status()
    res = client.post(f"{API}/search", json={
        "user_id": "alice", "app_id": "default", "project_id": "default",
        "query": "cabin temperature", "method": "keyword", "top_k": 5,
    }).raise_for_status().json()

for ep in res["data"]["episodes"]:
    print(f"[{ep['score']:.2f}] {ep['subject']}: {ep['summary']}")
```

Pour le SDK Python haut niveau (`from everos import EverOS`), installez depuis les sources ([Démarrage rapide →](../../QUICKSTART.md#1-install)).

[Démarrage rapide →](../../QUICKSTART.md) · [Configuration →](../../docs/configuration.md) · [Référence API v2 →](../../docs/api.md) · [Multimodal (`everos[multimodal]`) →](../../docs/multimodal.md) · [Guide de migration →](../../docs/migration-to-1.0.0.md)

</details>

<br>

<table>
<tr>
<td width="19%" valign="middle"><strong>Agents de code</strong></td>
<td><a href="../../plugins/claude-code/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude Code" width="14" height="14" valign="middle" /> Claude Code</kbd></a> <a href="../../plugins/codex/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-codex.png" alt="Codex" width="14" height="14" valign="middle" /> Codex</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cursor.png" alt="Cursor" width="14" height="14" valign="middle" /> Cursor</kbd></a> <a href="../../plugins/dsh/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dsh.png" alt="DeepSeek Harness" width="14" height="14" valign="middle" /> DeepSeek Harness</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-opencode.png" alt="OpenCode" width="14" height="14" valign="middle" /> OpenCode</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kimi.png" alt="Kimi Code" width="14" height="14" valign="middle" /> Kimi Code</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-devin.png" alt="Devin" width="14" height="14" valign="middle" /> Devin</kbd></a><br><a href="../../plugins/agent-plugin/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-vscode.png" alt="VS Code/Copilot" width="14" height="14" valign="middle" /> VS Code/Copilot</kbd></a> <a href="../../docs/mcp.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-minimax.png" alt="MiniMax Code" width="14" height="14" valign="middle" /> MiniMax Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-kilo.png" alt="Kilo Code" width="14" height="14" valign="middle" /> Kilo Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qwen.png" alt="Qwen Code" width="14" height="14" valign="middle" /> Qwen Code</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-cline.png" alt="Cline" width="14" height="14" valign="middle" /> Cline</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-qoder.png" alt="Qoder" width="14" height="14" valign="middle" /> Qoder</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-pi.png" alt="Pi" width="14" height="14" valign="middle" /> Pi</kbd></a></td>
</tr>
<tr>
<td width="19%" valign="middle"><strong>Personnels et autonomes</strong></td>
<td><a href="../../plugins/openclaw/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openclaw.png" alt="OpenClaw" width="14" height="14" valign="middle" /> OpenClaw &amp; LobsterAI</kbd></a> <a href="../../plugins/hermes/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-hermes.png" alt="Hermes" width="14" height="14" valign="middle" /> Hermes</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raycast.png" alt="Raycast" width="14" height="14" valign="middle" /> Raycast</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-workbuddy.png" alt="WorkBuddy" width="14" height="14" valign="middle" /> WorkBuddy</kbd></a> <a href="https://github.com/EverMind-AI/astrbot_plugin_everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-astrbot.png" alt="AstrBot" width="14" height="14" valign="middle" /> AstrBot</kbd></a> <a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-claude.png" alt="Claude" width="14" height="14" valign="middle" /> Claude</kbd></a><br><a href="https://docs.evermind.ai/cloud/mcp"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-openai.png" alt="ChatGPT" width="14" height="14" valign="middle" /> ChatGPT</kbd></a> <a href="https://github.com/EverMind-AI/Raven"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-raven.png" alt="Raven" width="14" height="14" valign="middle" /> Raven</kbd></a> <a href="https://github.com/LodyAI/Lody"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-lody.png" alt="Lody" width="14" height="14" valign="middle" /> Lody</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langbot.png" alt="LangBot" width="14" height="14" valign="middle" /> LangBot</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-omp.png" alt="oh-my-pi" width="14" height="14" valign="middle" /> oh-my-pi</kbd></a> <a href="https://github.com/EverMind-AI/EverMe"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-everme.png" alt="EverMe CLI" width="14" height="14" valign="middle" /> EverMe CLI</kbd></a></td>
</tr>
<tr>
<td width="19%" valign="middle"><strong>Workflows et SDK</strong></td>
<td><a href="https://marketplace.dify.ai/plugin/evermind-ai/everos"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify auto-hébergé" width="14" height="14" valign="middle" /> Dify auto-hébergé</kbd></a> <a href="https://marketplace.dify.ai/plugin/evermind-ai/everos_cloud"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-dify.png" alt="Dify Cloud" width="14" height="14" valign="middle" /> Dify Cloud</kbd></a> <a href="https://www.convex.dev/components/everos-ai/convex"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-convex.png" alt="Convex" width="14" height="14" valign="middle" /> Convex</kbd></a> <a href="../../plugins/nemo-relay/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-nvidia.png" alt="NVIDIA NeMo Relay" width="14" height="14" valign="middle" /> NVIDIA NeMo Relay</kbd></a><br><a href="../../plugins/mcp/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-mcp.png" alt="everos-mcp" width="14" height="14" valign="middle" /> everos-mcp</kbd></a> <a href="https://pypi.org/project/everos-cloud/"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-python.png" alt="everos-cloud" width="14" height="14" valign="middle" /> everos-cloud</kbd></a> <a href="../../examples/langfuse/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-langfuse.png" alt="Langfuse" width="14" height="14" valign="middle" /> Langfuse</kbd></a> <a href="../../examples/memtrace/README.md"><kbd><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/icon-memtrace.png" alt="MemTrace" width="14" height="14" valign="middle" /> MemTrace</kbd></a> <a href="../../docs/mcp.md"><kbd>+ tout client MCP</kbd></a></td>
</tr>
</table>

[Tous les plugins →](../../plugins/README.md) · [Guide de configuration agent →](../../docs/agent-install.md) · [Configuration MCP →](../../docs/mcp.md) · [EverOS Cloud →](https://everos.evermind.ai)

## Pourquoi EverOS

De vrais fichiers `.md` dans `~/.everos/` — ni une boîte noire vectorielle ni un système de fichiers virtuel. Éditez dans VS Code, explorez dans Obsidian, versionnez avec Git et reconstruisez l'index de recherche dérivé à tout moment avec `everos cascade rebuild` tout en préservant l'état SQLite.

```text
~/.everos/
├── default_app/default_project/
│   ├── users/<user_id>/        # profil user.md + episodes/*.md
│   ├── agents/<agent_id>/      # skills/*/SKILL.md réutilisables
│   └── knowledge/              # connaissances partagées et wiki
└── .index/                     # état SQLite + index LanceDB reconstructible
```

| | **EverOS** | **OpenViking** | **Hindsight** | **Mem0** |
| :--- | :--- | :--- | :--- | :--- |
| **Source de vérité** | **Vrais fichiers `.md` sur disque** (`~/.everos/`, Git et Obsidian) | FS virtuel `viking://` (CLI `ov` / Studio) | PostgreSQL (`pg0` / Postgres externe) | Base vectorielle (Qdrant / Chroma ; Cloud Graph) |
| **Ce qui évolue** | Profil + épisodes + **`SKILL.md`** + wiki | Ressources + résumés L0/L1/L2 + compétences | Faits + observations + modèles mentaux | Faits utilisateur / session |
| **Modalités et edge** | Texte + **images, PDF, audio, Office + empreinte vocale / edge** | Texte, docs, dépôts et VLM | Conversations et texte | Conversations et état d'app |
| **Local et licence** | **Local zéro infra** (SQLite + LanceDB) · **Apache-2.0** | Serveur local (embed + VLM) · AGPL-3.0 | `pg0` embarqué / Docker · MIT | Embarquée / Docker · Apache-2.0 |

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

## Cas d'usage

### Créé par EverMind

Démos de référence de bout en bout conçues et maintenues par l'équipe EverMind — cinq scènes multimodales en périphérie propulsées par notre stack open source **EverOS Voiceprint + Memory** (empreinte vocale locale 3D-Speaker + [**Voice Isolator** optionnel (VoxLock)](https://github.com/cyfyifanchen/EverOS-VoicePrint/blob/main/README.en.md#voice-isolator--overlap--target-speaker-isolation) séparant les voix superposées à 0 dB sur un seul thread CPU) ainsi que **EverOS Companion**, un compagnon otome vivant open source animé par EverOS Relationship Memory.

<table>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-voiceprint-en-v9.webp" alt="Salles de réunion à empreinte vocale" width="100%"></picture></a>

**Salles de réunion à empreinte vocale** · L'empreinte vocale locale 3D-Speaker avec Voice Isolator identifie chaque interlocuteur sur un micro partagé et isole la mémoire EverOS de chaque participant.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#release) · [Salle 3D en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/?lang=en) · [Code](https://github.com/cyfyifanchen/EverOS-VoicePrint)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-cockpit-en-v9.webp" alt="Cockpit intelligent" width="100%"></picture></a>

**Cockpit intelligent** · Empreinte vocale locale et Voice Isolator verrouillent chaque conducteur malgré la diaphonie passager et restaurent climatisation et navigation automatiquement.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#drive) · [Voice Isolator A/B](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#drive)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-glasses-en-v9.webp" alt="Wearables et lunettes connectées" width="100%"></picture></a>

**Wearables et lunettes connectées** · La vidéo égocentrique capture panneaux de parking et repères visuels, puis projette l'itinéraire AR 3D des heures plus tard.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#glasses)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-pc-en-v9.webp" alt="PC IA et copilote gaming" width="100%"></picture></a>

**PC IA et ordinateurs portables** · La mémoire de copilote gaming retient les schémas de phase 2 du boss et vos équipements efficaces de la veille, puis projette verrouillages de points faibles et repères d'esquive HUD dès votre reconnexion.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#pc)

</td>
</tr>
<tr>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-robot-en-v9.webp" alt="IA incarnée et robots" width="100%"></picture></a>

**IA incarnée et robots** · Empreinte vocale, Voice Isolator et mémoire spatiale identifient chaque ingénieur en atelier bruyant et rappellent son plateau et sa trajectoire préférés.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en#robot)

</td>
<td width="50%" valign="top">

<a href="https://cyfyifanchen.github.io/EverOS-Companion/?lang=en"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-companion-en-v8.webp"><img src="https://github.com/EverMind-AI/EverOS/releases/download/docs-media-v1/enterprise-companion-en-v9.webp" alt="EverOS Companion : jeu otome vivant et mémoire relationnelle" width="100%"></picture></a>

**Compagnon IA et jeu otome** · Compagnon 2.5D plein écran avec 4 personnages doublés et animaux animés — isolation par personnage (`project_id`), évolution des préférences OME (`deprecated_by`) et rappel divergent en ~260 ms.

[Démo en direct](https://cyfyifanchen.github.io/EverOS-Companion/?lang=en) · [Coffre mémoire](https://cyfyifanchen.github.io/EverOS-Companion/?lang=en&char=guhuai&open=memory,story) · [Code](https://github.com/cyfyifanchen/EverOS-Companion)

</td>
</tr>
</table>

[Code Voiceprint →](https://github.com/cyfyifanchen/EverOS-VoicePrint) · [Code Companion →](https://github.com/cyfyifanchen/EverOS-Companion) · [Voice Isolator A/B →](https://cyfyifanchen.github.io/EverOS-VoicePrint/showcase.html?lang=en&voxlock=1#release) · [API d'assistant d'appareil →](../../docs/device-assistant.md) · [Vidéo 42 s →](https://github.com/cyfyifanchen/EverOS-VoicePrint/releases/download/docs-media-v1/devices.mp4)

### Créé par la communauté

Applications et expérimentations open source créées par la communauté EverOS.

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
