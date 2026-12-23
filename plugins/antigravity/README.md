# EverOS for Antigravity

EverOS is the context and memory layer for your organization's AI agents. This plugin connects Antigravity to one memory space in your EverOS account.

## What it does

- Searches stored memories and reads the profile EverOS built from them.
- Lists stored memories when you ask to browse them.
- Saves a fact, preference or decision you want kept.
- Deletes this conversation, or particular memories, when you ask.

## Install

Install EverOS from the Antigravity Plugin Marketplace, or from this folder:

```
agy plugin install ./plugins/antigravity
```

Then sign in to EverOS in the browser window that opens and choose the memory space to use. You need an EverOS account. Create one at https://evermind.ai/everos.

## Sign in

The plugin connects to `https://everos-mcp.evermind.ai/mcp` and signs you in with OAuth (Dynamic Client Registration). It stores no credential.

## Files

- `plugin.json`: plugin manifest.
- `mcp_config.json`: the remote MCP server.
- `skills/everos-memory/SKILL.md`: when and how to read and write memory.
- `assets/everos-logo.png`: logo.

## Support

contact@evermind.ai
