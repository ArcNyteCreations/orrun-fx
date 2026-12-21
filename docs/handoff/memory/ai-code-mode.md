---
name: ai-code-mode
description: Read for AI code mode (run_script MCP) state and the bench hold
---
Status: merged (PRs 525, 535); bench on HOLD (2026-12-18)
- Agents drive the app by scripts: agent/codemode.py, core/script_commands.py (search_api, api_docs, run_script), `mcp --code-mode` (4 tools ~900 tokens vs ~98k classic). Monty sandbox (pydantic-monty); frozen app needs monty.exe beside the exe; console twin orrunfx-mcp.exe.
- Owner rule: NO Anthropic API key; bench on a local model (`--backend local`, OpenAI-compatible llama-server). Owner stopped the server: do NOT dispatch the agent bench until the owner says it is up.
- Open owner call after the bench: make code mode the default. How-to: docs/CONNECT_AI.md.
- Gotchas: nested mutating calls collapse to one undo step in run_script; "code" is in paths.TEXT_ARGS.
