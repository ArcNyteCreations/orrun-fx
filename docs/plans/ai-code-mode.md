# Plan: AI code mode (agents drive Orrun FX by writing scripts)

Status: **built 2026-12-18** (A1-A3 + bench harness; owner moved it ahead of rc.1 to test the app with an AI).
Bench runs (A0/A4 numbers) are pending: see "Build notes" at the end. Track: AI agent control (ROADMAP_FULL 2.17, TRACKS "AI agent control"). Roadmap,
**after rc.1**: nothing here blocks or delays an rc.1 item. Owner picked this direction on 2026-12-18.

## Goal

An AI agent drives the whole app by writing short Python scripts against a typed API, instead of calling hundreds
of tools one at a time. Each script runs in a sandbox, is **one undo step**, and can hand pictures back so the agent
sees its work. The same command definitions serve the old one-tool-per-command MCP surface, so nothing breaks.

## Where we are today (assessed 2026-12-18, main 8c6fd9e)

What already fits code mode, and is reused, not rebuilt:

- **One command layer.** `core/commands.py` `COMMANDS` is the API for the app, scripts and MCP (355 commands in the
  frozen API snapshot, `API_VERSION = "1.0"`, deprecations in `core/api.py`, freeze test `tests/agent/test_api_freeze.py`).
- **Typed and checked.** Every command has Python type hints and a docstring; `_check_types` checks arguments at the
  outer call. `_guarded` makes each command all-or-nothing and one undo step; a command calling commands is one
  step already (`self._before` nesting). That nesting is exactly the "whole script = one undo step" we need.
- **Path guard.** `agent/paths.py check_args` refuses hidden/system paths in any argument.
- **Live link.** `mcp/live.py`: agents work on the open app's scene through the app's worker queue; edits show in
  the Agent panel and sit on the artist's undo history; a pause switch refuses all agent calls.
- **Seeing.** Vision commands (`scene_image`, `contact_sheet`, `compare_images`, `graph_image`, `capture_view`,
  `dump_ui`) and `render_final`; `mcp/server.py _with_picture` attaches the PNG to the tool result.
- **Docs.** Agent skill `agent/guide.md`, `docs/AGENTS.md`, tool groups (`--groups`) to shrink the tool list.
- **Paint.** `char_paint_*` live in the splatchar package (package files); brick paint is the Field Paint node
  (`src/orrunfx/paint/` on PR 520's branch, not on main yet). Both are just more commands here: code mode covers them with no extra work.

What is missing:

1. **Context cost.** The MCP server lists **306 tools, about 72k tokens** (measured: `list_tools()` JSON / 4).
   A local Qwen 35B-A3B with 128k context spends over half its window before the first word. `--groups` helps only
   if the agent knows in advance which groups it needs.
2. **No script tool.** Loops, wiring 40 nodes, or "try 5 values and keep the best" cost one model turn per call.
3. **Undo is per call**, so an agent's 40-call build is 40 undo steps for the artist.
4. **No search** over the API; the agent reads the whole tool list or the 450-line guide.

## Prior art (researched 2026-12-18)

| Source | What it does | What we take |
|---|---|---|
| [Cloudflare Code Mode MCP](https://blog.cloudflare.com/code-mode-mcp/) | Two tools, `search` and `execute`; the agent writes JS against the OpenAPI spec inside a V8 isolate with no files, env or network. 2,500 endpoints in about 1,000 tokens (vs 1.17M). | The two-tool surface; the spec stays out of context; only the script's return value comes back. |
| [Anthropic: code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp) | Tools as typed code files the agent reads on demand; `search_tools` with detail levels (names / descriptions / full); data filtered in code before the model sees it; saved code as skills. 150k to 2k tokens in their example. Warns: sandbox, limits and monitoring are real costs. | Detail levels for search; filter in the script; "recipes" later. |
| [Pydantic Monty](https://github.com/pydantic/monty) ([limits](https://pydantic.dev/docs/monty/limitations/)) | Python sandbox written in Rust for AI code: no filesystem, env or network inside; the host passes in the functions it allows; under 1 ms start; resource limits; snapshots. Used by Pydantic AI code mode. v1.7.0, MIT AND PSF-2.0 AND Apache-2.0, wheels for Windows, Linux, macOS. A Python subset (no third-party imports, no `enum`, `inspect`...). | **Our sandbox pick** (see below). |
| [Blender's official MCP (Blender Lab)](https://projects.blender.org/lab/blender_mcp/raw/branch/main/readme_tools.rst) | `execute_blender_code` (full bpy, no sandbox), `search_api_docs`/`get_python_api_docs`, screenshots and viewport renders as images. | Confirms the shape for 3D: run code + search docs + look. Blender runs code unsandboxed with no script-level undo; we do both. |

**Why Python, not JS:** our command layer is Python, models write bpy-style Python well, and a human can run the
same script in the app's own Python unchanged.

## Pick (owner chose Monty on 2026-12-18)

- **Sandbox: Monty.** Scripts run in Monty; the only host functions are our commands (plus `look()` and `log()`).
  The script cannot touch files, env, network or Python internals by construction, which a CPython `exec` with
  filters never guarantees. Alternatives weighed: Pyodide in Deno (MCP Run Python): full CPython but a Deno runtime
  to ship and about 1 s start; a separate CPython process: no real isolation on Windows; a hosted sandbox (Logfire
  Agent Sandboxes): scene data leaves the PC, not free. Risk: Monty is young; we pin the version, and if it fails on a
  machine, `run_script` says so and the classic tools still work.
- **Surface:** `search_api`, `api_docs`, `run_script`, plus the existing `live_status`, `attach_live`, `undo`. Classic
  per-command tools stay ("Full API by default" still holds: every command is reachable from a script).

## Scope

1. **Typed API + search** (generated from `COMMANDS`, never hand-written): a `.pyi`-style stub per group (signature,
   types, docstring), and an index for `search_api(query, detail="names"|"summary"|"full", group=None)` and
   `api_docs(names)`. Also an `orrunfx.api` module so trusted human scripts in the app's CPython call the same names.
2. **`run_script(code, label="")`**: runs in Monty; each host call goes through the same checks as a direct call.
   Today nested calls skip `_check_types` ("commands calling commands are trusted") and the path guard runs only in
   `mcp/server.py`/`mcp/live.py`, so the bridge calls both itself for every host call. `run_script` is a *mutating* guarded command, so the
   whole script is one undo step named
   `Agent script: <label>`, and all-or-nothing (an error mid-script puts the scene and history back exactly).
   Limits: wall time, memory, number of commands, output size; cancel through the existing progress/cancel path.
   Returns the script's return value, printed log (trimmed), the commands it called, and on error the line and
   message. Live mode: the script runs inside the app as one queued job; the Agent panel shows one entry with its
   calls folded under it; the pause switch refuses it.
3. **Look loop.** The bridge collects PNGs itself (`_with_picture` only wraps direct tool results). `look(result)` in a script (or any vision command whose image the script returns) adds the PNG to
   the reply; at most 4 pictures per script, long edge at most 1568 px, each with its caption for text-only models.
4. **Code-mode MCP surface + docs.** `orrunfx-mcp --code-mode` serves only the small surface. The agent skill gets a
   short code-mode version (how to search, script recipes for the gate scene, dressing, node wiring, render and look).
   AGENTS.md section. Code mode becomes the default only if the benchmark (acceptance 8) says so; owner decides.
5. **Benchmark.** 8 fixed tasks (gate scene, cryo pod crash, dress a character, wire a 20-node field network, sculpt
   strokes on bricks, paint a brushed-metal prop, render and judge one shot, fix a broken scene from `sim_health`),
   each run in classic and in code mode, with Claude and with local Qwen 35B-A3B through Hermes. Runs headless on CPU
   (pictures are Qt-drawn, no GPU), logged to `docs/plans/ai-code-mode-bench.md`. Built on the existing vision eval
   (`tests/agent/vision_eval.py`: Claude jobs graded by numbers and by eyes, scripted stand-ins on every PR) by adding a
   `mode` (classic/code) and the new tasks; Qwen runs go through Hermes on Obelisk, started by an agent thread, never
   by the owner. Not a per-PR job (it spends model tokens); per-PR CI holds the deterministic parts.

## Out of scope (flag if asked)

- An AI chat inside the app, or the app starting agents on its own (AGENTS.md: the app never starts an agent).
- Full CPython, numpy or any import inside the sandbox. Heavy maths stays inside commands; if a script needs a new
  maths helper, that is a new command.
- Network or file access from scripts (paths are arguments to commands, checked by the path guard).
- Saved script "recipes" as reusable skills (Anthropic's idea): good, but later; a small follow-up once the
  benchmark shows which scripts recur.
- Hosted sandboxes, GPU work of any kind, and any change to what a command does (the API stays frozen at 1.x;
  `run_script`, `search_api`, `api_docs` are new commands, a minor bump to API 1.1).
- New MCP transport (HTTP/remote). stdio + the live link only.

## Acceptance checks (all automated in CI unless marked)

1. Code-mode tool list is at most 2,000 tokens, measured as `len(json.dumps(list_tools()))/4` (72-78k today).
2. The generated stub/index covers every name in `COMMANDS`; a drift test fails when a command's signature or
   docstring changes and the index was not regenerated (same style as the API freeze test).
3. Sandbox tests: a script cannot open a file, import `os`/`subprocess`/`socket`, read env vars or reach the network;
   hitting the time, memory, call or output limit gives a clean error and leaves the scene untouched.
4. Undo: a script making 40 edits is one undo step; a script that fails at call 39 leaves scene and history equal to
   the snapshot from before it ran (`_Snap.rest` bytes and graph equal, undo/redo lists the same length and labels).
5. A hidden-folder path passed to a command inside a script is refused, as for a direct call.
6. Live: in the app, a script is one Agent panel entry and one Ctrl+Z; the pause switch refuses it. The UI monkey
   test's `pause` and `panel_undo` ops get a script variant.
7. Look: a script that calls `look(scene_image())` returns the picture; a fifth picture is dropped with a note.
8. Benchmark (agent-run, not CI): code mode matches or beats classic on tasks finished, and uses at least 50% fewer
   input tokens and fewer turns, on both Claude and Qwen 35B-A3B. If Qwen does worse in code mode, classic stays its
   default and the bench says why.
9. A fresh subagent checks the finished work against this plan; its report goes in the PR.

## Phases (agent days; one PR per phase, stacked per CLAUDE.md)

| Phase | Work | Days |
|---|---|---|
| A0 | Baseline: extend `vision_eval.py` with the 8 tasks and a mode switch, run it on classic MCP today (Claude + Qwen). This is the "assess how well an AI drives the app" step the roadmap asked for. | 0.5 |
| A1 | Generated typed API, stubs, `search_api`/`api_docs`, `orrunfx.api`, drift test (checks 1-2). | 1.5 |
| A2 | `run_script` in Monty: host bridge, script-level undo and rollback, limits, cancel, live-mode job + Agent panel entry, monkey test (checks 3-6). Monty added to `pyproject.toml` and the frozen exe; licence row in docs/LICENSING.md. | 2 |
| A3 | Look loop, `--code-mode` surface, code-mode skill and AGENTS.md (checks 1, 7). | 1 |
| A4 | Benchmark in code mode, compare, write results; owner picks the default surface (check 8, 9). | 0.5-1 |

Total about 5.5-6 agent days. A0 and A1 can start any time after rc.1 work frees a thread slot (max 3 threads).

## Risks

- **Monty is a Python subset.** Models may write things it rejects (classes with metaclasses, `enum`). The code-mode
  skill names the subset, and errors come back with the line so the agent fixes it next turn.
- **Long cooks inside one script** hold the app's queue. Progress events already stream; the time limit is per
  script and settable; cancel rolls the script back.
- **Big results.** A script that returns a whole geometry dump defeats the point; output is trimmed with a note
  telling the agent to filter in the script.
- **Two surfaces drift.** Both come from `COMMANDS`; the drift test holds them together.

## Build notes (2026-12-18)

- Done: `agent/codemode.py` (index, search with rarity weighting and a small synonym table, stubs; checked-in
  `orrunfx/api.pyi` with a drift test), `core/script_commands.py` (`search_api`, `api_docs`, `run_script`),
  `orrunfx.api`, `--code-mode` (4 tools, ~900 tokens measured vs ~98k for the classic list with the char tools),
  pictures from scripts (`look`, max 4, scaled to 1568 px), Agent panel shows one entry per script, pausing agents
  cancels a running script (rolled back), code-mode skill with recipes that run in CI, UI monkey `script` ops.
- Script errors: a failing *changing* command aborts and rolls back the whole script even if the script catches
  it; a failing *read* raises an exception the script may catch. `undo`, `redo`, `run_script` are refused inside.
- Cancel: the progress path has no cancel, so `Engine.cancel_script()` (an event checked before each command) is
  what the pause switch calls; a pure-Python loop is bounded by Monty's own time limit.
- Found while building: `scene_image` could not show field models or brick objects ("scene is empty"), so an
  agent could not see anything it modelled headless. It now draws the displayed node and every brick object as
  shaded surface cells (CPU, ~0.3 s).
- Installed app: `orrunfx.exe` is windowed and cannot serve stdio, so the PyInstaller spec builds a console twin
  `orrunfx-mcp.exe` (same bundle; `launch.py` runs the MCP server when started under that name) and ships Monty's
  worker `monty.exe` beside it. Licence: pydantic-monty MIT, worker MIT AND Python-2.0.1 AND Apache-2.0
  (Python-2.0.1 added to the allowed list).
- Bench: `vision_eval.py --mode classic|code|both` counts turns, tool calls and input tokens per mode; new
  modelling tasks `hull`, `sculpt`, `network` (graded with two still views). Workflow `agent-bench`
  (workflow_dispatch). Not covered yet: the plan's cryo pod, dressing, paint and render tasks; acceptance 8
  waits for the runs.
- Owner 2026-12-18: no Anthropic API key, so the bench runs on a local model. `vision_eval.py --backend local`
  (tests/agent/local_llm.py) speaks to an OpenAI-compatible server (llama-server with Qwen) for both the agent and
  the grader, stdlib only; a server without a vision projector is detected and the run is marked "blind". Workflow
  `agent-bench` now runs on Obelisk only (`local-gpu`), takes the PC GPU lock (waits up to 4 h behind other GPU
  jobs), uses the running llama-server or starts one from its `server_cmd` input. The Claude column needs a key
  later (`--backend anthropic`); Hermes-driven runs are replaced by this direct loop (same model, same MCP server).

