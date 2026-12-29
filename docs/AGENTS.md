# Driving Orrastra from an AI agent

Any agent that speaks MCP can drive Orrastra: Claude, a local Hermes agent (for example Qwen 4 35B-A3B), or anything else. The full API is exposed by default.

## 1. Start the MCP server

```
orrunfx-mcp                      # stdio; every tool
orrunfx-mcp --groups scene,run   # optional (gas = smoke and fire tools): load fewer tools for a small context window
```

Groups: `scene`, `nodes`, `cloth`, `run`, `cache`, `history`, `markers`, `acoustics` (set acoustics), `foley` (foley from sim events), `voice` (dialogue, creature voices, lip-sync), `assembly` (a scene's first mix and D/M/E stems; all four in AUDIO.md), `edit` (Edit mode on field models: pick named faces, edges, corners and parts, and add Field Edit ops; `field_health` checks a field is a true distance (see FIELD_MODELING.md); see EDIT_MODE.md), `sculpt` (Sculpt mode: brush strokes into Sculpt Layers on fields and Character Bodies, by tissue, with pose correctives; see SCULPT_MODE.md; masks, face sets, gestures, trims and extracts are `sculpt_op`, `sculpt_trim`, `sculpt_extract`), `curves` (Field Splines: `curve_new`, `curve_edit`, `curve_points`; see CURVES.md), `welding` (`weld_heat_tint` beside Field Weld Bead nodes; see WELDING.md), `retopo` (Field Retopo cages, UV seams and the UV check `uv_report`; see UV_RETOPO.md), `bricks` (brick objects: bake a field into bricks, then CSG and sculpt strokes on the bricks each edit reaches, each an undo step; see BRICK_EDITS.md), `paint` (texture painting on fields, the same tools as Paint mode: fill and paint layers, folders, generator masks, 20 smart materials and the person's shelf, brush strokes with tips, mirror, pressure and the eraser, image, text and PBR-folder fills, per-object detail, `paint_describe` (the stack as text), `paint_export` with presets (glTF, USD, Unreal, Unity, Blender; EXR, UDIM), and opt-in AI texturing (`paint_ai_views`, `paint_ai_texture`); see PAINT_ON_BRICKS.md), `map` (the scene map: `scene_map` lists and draws every object as boxes and brick points from above, the side or in 3D, with Find filters such as `type:debris near:Pod` and a height slice; `map_select` and `map_fly_to` select an object and fly the artist's view there in the open app; see docs/plans/scene-map.md), `terrain` (the terrain generator: `terrain_start` lays a landform, a real place or a survey file, `terrain_draw` raises, lowers, smooths and flattens it, draws rivers, ranges, valleys and coasts and paints its ground, `terrain_add` and `terrain_remove` put parts on it and take them away, `terrain_info` says which terrain the scene shows with slope and relief numbers, `terrain_preview` writes its map picture, `terrain_build` bakes a tile into a field model (fine ground along the camera's way with `follow_camera`), `terrain_follow_view` builds it fine where a view looks from, `terrain_lay` adds snow or a ground material that lies where you then draw with `land_draw`, `terrain_export` writes EXR / PNG / OBJ / USD tiles with shared edges; see TERRAIN.md), `compose` (layers, references, payloads and brick store frames, and the USD layer export; see COMPOSITION.md), `parts` (the Parts workspace: closed panels with set gaps on a hull, bolts that drill what they hold, ribs, hinges, double doors, lapped plates, and `parts_check` / `parts_fix`; see PARTS.md), `rig` (Rig mode: bodies, hinges, pistons, gears and the rest on a field's parts, pose keys, Physical mode with motors, stall and break, skeleton export; see RIG_MODE.md), `rig_parts` (save joints as a part, fit it to another model; a ready wheel set), `vehicles` (make any model with wheels drive along a curve on any ground, hitch trailers, report speed and grip; see VEHICLES.md), `char_body`, `char_look` and `char_model` (anatomical characters: bodies, their look and field modeling; see characters/in-orrun-fx.md), `hair` (groom strokes on a Groom Strokes node, the same ones the viewport's Groom tool draws, `export_hair` to USD curves for Orrastra Render and Cycles; hair in a shot is a Hair Object node wired into a Hair Solver, blown by smoke and singed by fire after `set_coupling gas hair field`, soaked by water after `set_coupling fluid hair field`, kept under garments after `set_coupling cloth hair one_way` (`lagged` also lets the hair hold the garment up, VBD cloth); see HAIR.md). Together they are the whole API; loading fewer is only a context-size option.

`orrunfx-skill mcp-config` prints the server entry for your machine, ready to paste.

- **Claude Desktop**: add it under `mcpServers` in `claude_desktop_config.json`.
- **Claude Code**: `claude mcp add orrastra -- orrunfx-mcp` (`orrunfx-skill mcp-config --claude-code` prints the line for this install; the installed Windows app uses `orrunfx-mcp.exe` from its folder).
- **Hermes Agent**: `orrunfx-skill mcp-config --hermes` prints the block for `mcp_servers:` in Hermes' `config.yaml`. On Windows that file is `%LOCALAPPDATA%\hermes\config.yaml` (or `$HERMES_HOME`), elsewhere `~/.hermes/config.yaml`. Back it up first, then run `hermes gateway restart` so chat gateways (Discord and others) pick the tools up; `hermes -z` sees them at once.

Verified 2026-12-11 on Tora's PC: Hermes Agent 0.23.6 with Qwen 4 35B-A3B (llama.cpp) read the skill, built the gate scene, stepped 48 frames and reported light floating, neutral hovering and heavy on the floor, in 7 tool turns. If your chat template rejects `reasoning_effort: medium`, set Hermes' reasoning effort to one the template supports (low or high).

## Code mode: scripts instead of 300 tools

`orrunfx-mcp --code-mode` serves four tools: `search_api` (find commands by what you want to do), `api_docs`
(their typed stubs), `run_script` (a Python script that calls commands as plain functions) and `undo`. The tool
list is about 900 tokens instead of about 98,000. A script runs in the Monty sandbox (pydantic-monty: no files,
network, environment or imports beyond pure modules), every command it calls gets the same path guard and type
checks as a direct agent call, and the **whole script is one undo step** (`Agent: script: <label>`), all-or-nothing:
a failed change, a raised error, a limit (time, calls, memory) or the artist's pause rolls everything back and
returns the line and the reason. `look(result)` hands up to four pictures back. `scene_image` draws field models
(the node with the display flag) and brick objects, so an agent can see what it models. Skill: `orrunfx://skill`
in code mode (source `src/orrunfx/agent/code_mode.md`; its recipes run in `tests/agent/test_codemode.py`). Typed
stubs for humans: `src/orrunfx/api.pyi`, and `from orrunfx import api` runs the same names in your own Python.
Setup for Claude Desktop, Claude Code and Hermes: [CONNECT_AI.md](CONNECT_AI.md). The installed app ships
`orrunfx-mcp.exe` (a console twin of the windowed `orrunfx.exe`) for this. Plan and benchmark:
docs/plans/ai-code-mode.md; the bench runs with the `agent-bench` workflow (classic vs code mode).

Before modeling, an agent reads the **field playbook** (`src/orrunfx/agent/playbook.md`): `orrunfx://playbook`, `api_docs(["playbook"])`,
`orrunfx-skill playbook`, or `playbook.md` beside the installed skill. Its scripts run in `tests/agent/test_playbook.py`.
`scene_image` shows every shown model: `detail` for bevels and gaps, `focus` for one part, `frame`, `camera`, and `paint` for real colors.

## Agents work on the scene you have open

When the Orrastra app is open, `orrunfx-mcp` does not make a scene of its own: every tool runs **inside the
app**, on the scene you are looking at. You see each change in the viewport as it happens, each call in the
Activity log and the **Agent** panel, and an agent's edits sit on your undo history as `Agent: set heavy.density`,
so Ctrl+Z (or *Undo last agent change* in the Agent panel) takes them back. When the agent steps the
simulation, the viewport plays the frames.

AI in Orrastra helps when you ask and never acts on its own: the app never starts an agent. Ask it for a hint
or a check, or ask it to build a whole scene or outfit; both are the same tools. The Agent panel's
*Let agents work on this scene* switch pauses every agent at once; their calls are then refused with a note
that you paused them, and your work is untouched. `orrunfx --no-agents` starts the app without the link.

How it works: the app listens on `127.0.0.1` only (a random port) and writes the port and a random token to a
file only you can read (`%LOCALAPPDATA%\Orrastra\live.json` on Windows, `~/.local/state/orrastra/live.json`
elsewhere). `orrunfx-mcp` reads it, so the same config line works for Claude and Hermes. Calls join the same
queue as your own clicks, one at a time.

Agents may not point any tool at a hidden folder or file (`~/.ssh`, `~/.config`, `~/.bashrc`...), a system
folder, the Windows AppData tree or `~/Library` on macOS (temp is fine), nor climb out of the working folder with
`..`: every argument that looks like a path is checked, list items too, and the call is refused with the reason
(`orrunfx/agent/paths.py`). Project folders, Documents and temp work as before; the artist's own file dialogs are
not limited.

- `orrunfx-mcp` (default): the open app's scene when the app is open, otherwise a private headless scene.
- `orrunfx-mcp --live`: only the app's scene; fails if the app is not open.
- `orrunfx-mcp --headless`: always a private scene (CI, batch jobs, experiments you don't want to see).
- Tools `live_status` (which one you are on) and `attach_live` (move onto the app's scene after opening it,
  without restarting the agent; `attach=false` goes back to a private scene).

## Agents can see

MCP alone gives an agent numbers; these tools give it pictures (the image convention: each returns
`{"image": "<path to a PNG>", "width", "height", "caption", ...}` and the MCP server attaches the PNG so the
model sees it, Claude and vision Qwen alike; the caption says the same thing in words for text-only models):

| Tool | What the agent sees |
|---|---|
| `capture_view` | The artist's own viewport, camera and timeline frame (in the app; headless it falls back to `scene_image` and says so) |
| `scene_image` | The scene now, drawn off-screen, objects named next to them; persp, front, side or top view |
| `contact_sheet` | Runs `frames` frames and shows `shots` of them in one labelled grid (in the app, the frames also play in the viewport) |
| `compare_images` | Before and after side by side, plus the changed pixels in orange, and how much changed and where |
| `graph_image` | The node graph, problems outlined in red |

Pictures are drawn with Qt into an image (no window, no GPU), so they work in CI and on the app's worker
thread. Cloth (garments, straps), hardware, rigid boxes, fluid particles, the tank and mesh colliders are drawn.
Other image tools follow the same convention: `*_image` for engine renders that need no window, `capture_*`
for app views; width at most 1568 px on the long edge.

## Agents know how the simulation is doing

- `sim_health` returns a verdict (`ok`, `warning`, `problem`, or `not built`), one entry per issue (object,
  what is wrong, measured value, limit, hint) and per-solver numbers. Checks: NaN in any solver; fluid
  compression, impossible speeds and leaks out of the tank; rigid bodies through the floor, out of the tank,
  inside each other or too fast; cloth overstretched, seams still open after sewing time, cloth through the
  floor. Limits are in `orrunfx.core.health.LIMITS`.
- Long calls report progress: `step` and `contact_sheet` send MCP progress notifications (frame by frame, at
  most four a second) to clients that ask for them. Live, the app passes its worker's progress through
  `orrunfx-mcp`, and the Agent panel shows a bar while the agent's command runs.

## 2. Give the agent the skill

The skill is a guide written for agents: units, how the node graph works, the rules that save time, recipes, and a reference of every tool and node generated from the code.

```
orrunfx-skill install            # ~/.claude/skills/orrastra and Hermes' skills folder (see below)
orrunfx-skill install --dir D    # D/orrastra/SKILL.md
orrunfx-skill print              # read it
```

An agent that does not load skills can read the same text from the MCP resource `orrunfx://skill` (or the prompt `orrastra_guide`). The server's instructions tell it to.

## What agents get back

- Results are JSON.
- A refused edit returns an error with the reason (for example `density = -5 is outside its limits [1, 50000] kg/m³`), and nothing in the scene changes. An agent can fix that one thing and retry.
- Tool calls run one at a time against the engine, so a client that sends calls in parallel cannot corrupt the scene.
- Live, a call returns once its change is in the app's scene (a long `step` returns when the frames are cooked).
  If the app closes mid-session the agent is told so plainly ("the Orrastra app stopped answering").

## Kept honest by tests

`tests/agent/test_live_link.py` and `tests/app/test_agent_panel.py` run on every PR: agent calls land in the
open window's engine with shared undo, steps move the viewport, refusals change nothing, pausing works, the
token is required, and an agent can attach after the app opens. The UI monkey test sends agent calls in the
middle of the artist's clicks.

**Graded on vision, nightly** (`tests/agent/vision_eval.py`, on the 4090 runner when `ANTHROPIC_API_KEY` is set):
Claude gets artist-style jobs through the MCP server (build the float/sink gate and say where each box ended up;
find and fix a scene whose boxes start inside each other; check and fix the cloth gate). Each is graded twice:
by numbers (the light box is above the heavy one, `sim_health` is clean) and by eyes (a second Claude call sees
a front view and a contact sheet the harness renders itself, plus the agent's report, and scores whether the
goal is visible and whether the report matches the pictures). An agent that never looks is a finding too.
Report in the `gpu-test-reports` artifact (`vision-report/`). The harness runs on every PR with scripted
stand-ins (`tests/agent/test_vision_eval.py`).

Hermes and Qwen: run the same job by hand through Hermes, save the scene, then grade it the same way:
`python tests/agent/vision_eval.py --tasks fix --grade-scene hermes_fix.orrun --agent-report "<Hermes' reply>"`.

`tests/agent/test_skill.py` runs on every PR:

- every tool and node type appears in the reference, and every tool belongs to exactly one group;
- the guide names only tools and node types that exist;
- **every recipe in the guide runs**, call by call, through an MCP client;
- an agent builds and runs the gate scene through MCP alone, and the light box ends up above the neutral one, which is above the heavy one.

End-to-end runs with a real local agent (Hermes above) are done by hand on Obelisk for now.
