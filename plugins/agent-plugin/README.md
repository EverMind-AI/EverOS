# EverOS agent plugin

EverOS is the context and memory layer for your organization's AI agents. This plugin follows the [Agent Plugins 1.0](https://agent-plugins.org) format, so clients that support it, such as VS Code and GitHub Copilot CLI, can install it. It connects the agent to one memory space in your EverOS account.

## What it does

- Searches stored memories and reads the profile EverOS built from them.
- Lists stored memories when you ask to browse them.
- Saves a fact, preference or decision you want kept.
- Deletes this conversation, or particular memories, when you ask.

## Install

VS Code: run **Chat: Install Plugin From Source** and enter `EverMind-AI/EverOS`, then choose `plugins/agent-plugin`.

GitHub Copilot CLI:

```
copilot plugin install EverMind-AI/EverOS:plugins/agent-plugin
```

Then sign in to EverOS in the browser window that opens and choose the memory space to use. You need an EverOS account. Create one at https://evermind.ai/everos.

## Sign in

The plugin connects to `https://everos-mcp.evermind.ai/mcp` and signs you in with OAuth (Dynamic Client Registration). It stores no credential.

## Files

- `plugin.json`: plugin manifest.
- `mcp.json`: the remote MCP server.
- `skills/everos-memory/SKILL.md`: when and how to read and write memory.

## Support

contact@evermind.ai
