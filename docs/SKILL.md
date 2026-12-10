---
name: runidbg
description: >-
  Reverse-engineer, emulate, trace, and deobfuscate Android ARM64 (aarch64)
  native shared libraries (.so) using runidbg v0.6.3 (runidbg-cli, QuickJS
  scripting, 46-tool MCP server, and runidbg-zygisk on-device Unicorn/QBDI tracer).
---

# runidbg AI Agent Skill

The canonical, modular `runidbg` skill package (compatible with `npx skills add`, Antigravity, Claude Code, Codex, and Cursor) now lives at:

- **Main Skill**: [`skills/runidbg/SKILL.md`](../skills/runidbg/SKILL.md)
- **Offline CLI & 46 MCP Tools**: [`skills/runidbg/references/cli-reference.md`](../skills/runidbg/references/cli-reference.md)
- **QuickJS Offline Emulation, Hooks & `.rtape` v3**: [`skills/runidbg/references/js-emulation.md`](../skills/runidbg/references/js-emulation.md)
- **On-Device `runidbg-zygisk` (Unicorn/QBDI, Filters, Probe, Hot Control)**: [`skills/runidbg/references/zygisk-ondevice.md`](../skills/runidbg/references/zygisk-ondevice.md)
- **ARM64 Reversing Playbooks (VMP, Crypto, `batch-diff`, Anti-Debug)**: [`skills/runidbg/references/reversing-playbooks.md`](../skills/runidbg/references/reversing-playbooks.md)

## Quick Install

```bash
# Install directly via skills CLI (Claude Code / Codex / Cursor / Antigravity / OpenCode)
npx skills add TsingShui/runidbg

# Or copy manually into your agent's global or workspace skills folder:
cp -r skills/runidbg ~/.agents/skills/runidbg
# ~/.claude/skills/runidbg  |  ~/.gemini/config/skills/runidbg
```
