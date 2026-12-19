# Try it: install, three 10-minute exercises, report problems

A hand-test guide for the pre-release build. It is unsigned and not a release candidate: expect rough edges, and
tell us about them (last section).

## 1. Install

1. Open the [Releases page](https://github.com/ArcNyteCreations/orrun-fx/releases) and download
   `orrunfx-<version>-setup.exe` from the newest **test-...** pre-release (check it against `SHA256SUMS.txt`:
   `certutil -hashfile orrunfx-...-setup.exe SHA256`).
2. Run it. Windows SmartScreen says "Windows protected your PC" because the build is not code-signed yet:
   **More info > Run anyway**. It installs per user, no admin prompt.
3. The last page opens the **Components** window: let it download what it lists (progress bar per tool), then close it.
4. Start **orrun-fx** from the Start menu. `Help > About` shows the version (every build says 0.1.0-rc.1; tell builds apart by the pre-release name on the Releases page). **Help > Check for Updates...** looks
   for a newer one.

The installer ships the compiled Rust core that Edit and Sculpt need. An NVIDIA GPU is best; without one the app
falls back to the CPU and is slower. More in [WINDOWS_APP.md](WINDOWS_APP.md).

## 2. The modes

Object, Edit, Sculpt and Rig are one latched row in the top arm. **Ctrl+Tab** opens the mode pie at the mouse;
**Tab** toggles Edit on the shown model (and returns to Object from any mode). The window frame colour tells you
which mode you are in. **Esc** or right-click cancels a tool, Enter confirms, Ctrl+Z undoes (one step per edit or stroke).

| Mode | For | Reference |
| --- | --- | --- |
| Object | placing and picking models, nodes, the timeline | [UI_DESIGN.md](UI_DESIGN.md) |
| Edit | hard-surface edits on a field model: extrude, inset, bevel, loop cut, knife | [EDIT_MODE.md](EDIT_MODE.md) |
| Sculpt | brush strokes on a model or a character body, in layers | [SCULPT_MODE.md](SCULPT_MODE.md) |
| Rig | hinges, pistons, gears on the parts of a model; pose, key, physical | [RIG_MODE.md](RIG_MODE.md) |

Selecting in Edit: **1 2 3 4** = vertex, edge, face, part; click, Shift+click adds, Alt+click loop, A all, Alt+A none.
Edit lengths are millimetres and angles degrees; type a number while a tool runs.

## 3. Exercise A: a hard-surface part (Edit, about 10 minutes)

1. Add a **Field Box** (**Shift+A** opens the Add menu: Add > Node > Field Box) and set its size to 0.12 x 0.06 x 0.04 (the node's size is in metres). Press **Tab**.
2. Press **3**, click the top face. **I** then type `6` and Enter (inset). **E** then type `-8` and Enter (a negative depth cuts a pocket, per EDIT_MODE.md).
3. Select the front face: **Ctrl+R** (loop cut), scroll for two cuts, Enter. Select an edge of the pocket, **Ctrl+B**,
   type `2`, scroll to 3 segments, press **C** to try Chamfer vs Round, Enter.
4. **Knife**: press **K**, click four points on the top face and come back to the first to close the loop. The cut-out
   becomes its own part with its cap selected: **E** raise it 3 mm, **Ctrl+B** bevel its top edge.
5. **Ctrl+Z** a few times and back: every step is one undo. **Tab** to leave Edit and look at it in the viewport.

Look for: bevels that fail or leave cracks, the knife cutting the wrong region, selections that jump, anything slow.

## 4. Exercise B: a sculpt (Sculpt, about 10 minutes)

1. Show a model (a Field Sphere, or a **Character Body**) and pick **Sculpt** in the Ctrl+Tab pie.
2. Drag on the surface to draw. **F** then move the mouse sets radius, **Shift+F** strength. **Ctrl+drag** inverts,
   **Shift+drag** smooths.
3. **Shift+Space** opens the brush pie: try Clay Strips and Crease for a brow and wrinkles, Grab to pull a horn (Pinch is in the brush list in the Sculpt box).
4. **X** turns Mirror X on. **N** starts a new layer; lower the old layer's opacity in the Sculpt box.
5. On a Character Body, **1 to 5** pick the tissue (Bone, Muscle, Fat, Skin, Detail): sculpt a muscle bulge with
   Muscle, then bend the elbow and check it follows.

Look for: strokes that lag, holes, layers that do not undo, mirror landing on the wrong side.

## 5. Exercise C: a hinge and a piston (Rig, about 10 minutes)

1. Build a base box, an arm box on top of it, and a small box as a ram barrel. Switch to **Rig** (Ctrl+Tab pie).
2. Click the arm, then **B** (bind into a body); do the same for the ram. Press **J**, click a pin, seam or face, and
   pick **hinge** from the pie: the arm hinges to the base.
3. Drag the needle on the hinge gizmo to pose it. **I** keys it; go to another frame, pose again, **I**.
4. Add a **slider** (or **spring**) joint the same way, for the ram, and drag its needle: the part follows the axis (a
   joint row says `near limit` or `out of reach` when it cannot). The loop **piston** joint has no pie entry yet: ask an AI to add one (`rig_joint`).
5. **P** switches Kinematic to Physical: the motors drive the keyed poses with a force limit. Try **Rocks** to
   drop spheres on it.

Look for: wrong hinge axes, rams that jump, the pose not matching after Physical.

## 6. Connect an AI

The installed app ships a console `orrunfx-mcp.exe` beside `orrunfx.exe`. The full guide is [CONNECT_AI.md](CONNECT_AI.md); this is a copy.
Try this first: in the Agent panel, **Copy Claude setup**, then ask for a part, for example "model a 1.2 m block with a 24 cm port and a filleted rim".
Check the install with `orrunfx-mcp.exe --code-mode` (it should list 4 tools).

Any AI app that speaks MCP can drive Orrun FX: Claude Desktop, Claude Code, or a local model through Hermes. It
works on the scene you have open in the app, so you watch every change land, and you can undo it.

### Two ways to connect

- **Code mode (try this first).** The AI gets four tools and writes short Python scripts that call the app's
  commands. Each script is **one undo step** (Ctrl+Z takes the whole thing back) and all-or-nothing: if anything in
  it fails, nothing changes. Its tool list costs about 900 tokens instead of about 98,000, so even small local
  models have room to think. Add `--code-mode` to the command.
- **Classic.** Every command is its own tool (over 300). Leave out `--code-mode`.

### 1. Find the command for your machine

In the app's **Agent** panel, **Copy Claude setup** copies the exact `claude mcp add` line for this install.
Or use these paths:

| You have | Command |
| --- | --- |
| The installed app (Windows, default "just me" install) | `%LOCALAPPDATA%\Programs\orrun-fx\orrunfx-mcp.exe` (beside `orrunfx.exe`) |
| The installed app, "all users" install | `C:\Program Files\orrun-fx\orrunfx-mcp.exe` |
| A Python install (`pip install`) | `orrunfx-mcp` |

`orrunfx-skill mcp-config --code-mode` prints the Claude Desktop block for your machine, `--claude-code` the
Claude Code line, `--hermes` the Hermes block.

### 2. Add it to your AI app

**Claude Desktop.** Settings > Developer > Edit Config opens `claude_desktop_config.json`. Add (or merge into)
`mcpServers`, save, and restart Claude Desktop. JSON needs the full path with doubled backslashes; replace
`YOU` with your Windows user name (or paste what **Copy Claude setup** or `orrunfx-skill mcp-config` gives you):

```json
{
  "mcpServers": {
    "orrun-fx": {
      "command": "C:\\Users\\YOU\\AppData\\Local\\Programs\\orrun-fx\\orrunfx-mcp.exe",
      "args": ["--code-mode"]
    }
  }
}
```

**Claude Code.** In a terminal:

```
claude mcp add orrun-fx -- "%LOCALAPPDATA%\Programs\orrun-fx\orrunfx-mcp.exe" --code-mode
```

**Hermes (local models).** `orrunfx-skill mcp-config --hermes --code-mode` prints the block for `mcp_servers:` in
`%LOCALAPPDATA%\hermes\config.yaml`; then `hermes gateway restart`. See "A local model" below for the model side.

### A local model (no API key, no cost per call)

A model on your own GPU can drive Orrun FX the same way. Tested setup: Qwen 4 35B-A3B in llama.cpp on a 4090,
with Hermes Agent as the chat app.

1. **Serve the model** with llama.cpp's `llama-server` (any OpenAI-compatible server works: LM Studio, Ollama,
   vLLM):

   ```
   llama-server -m D:\models\Qwen-35B-A3B-Q4_K_M.gguf --mmproj D:\models\mmproj-F16.gguf -c 65536 -ngl 99 --jinja --port 8080
   ```

   - `--jinja` turns on tool calls. Without it the model cannot call Orrun's tools.
   - `--mmproj` (the model's vision file, from the same download page as the model) lets it see the pictures
     `scene_image` returns. Without it the AI still works but is blind, so it cannot check its own work.
   - `-c 65536` is the context. Code mode fits easily in 16k. Classic mode's full tool list alone is about 98k tokens,
     so use code mode with local models.
2. **Point Hermes at it** (its model settings: base URL `http://127.0.0.1:8080/v1`, any API key text) and add the
   Orrun block from `orrunfx-skill mcp-config --hermes --code-mode`. If the model's chat template rejects
   `reasoning_effort: medium`, set Hermes' reasoning effort to `low` or `high`.
3. Start Orrun FX and ask, as above.

**The benchmark** (code mode against classic, graded by pictures) also runs on this server, with no API key:
`python tests/agent/vision_eval.py --backend local --base-url http://127.0.0.1:8080/v1 --mode both --tasks all`.
In CI it is the `agent-bench` workflow on the Obelisk runner: it uses your running `llama-server`, or starts one
from its `server_cmd` input, and waits for the GPU lock behind other GPU jobs.

### 3. Open the app, then ask

1. Start Orrun FX. The **Agent** panel says "Live: agents share this scene" once an AI connects.
2. Ask in plain words, for example:
   - "Model a 1.2 m block with rounded corners and a 24 cm port through the long side, with a filleted rim.
     Show me."
   - "Make a capsule pod as a brick object, carve a groove along one side and add three bumps on top."
   - "Drop 24 boxes of random sizes onto the floor with the node graph and show me how they land."
3. The AI looks at its own work (it gets pictures back) and tells you what it made.

### Staying in control

- **Undo:** Ctrl+Z, or **Undo last agent change** in the Agent panel, takes back the AI's last script whole.
- **Pause:** untick **Let agents work on this scene**. The AI's calls are refused, and a script that is running
  stops at its next step and is rolled back.
- The AI's scripts run in a sandbox (Monty): no files, network or settings on your PC. Files it saves or loads go
  through the same folder rules as every agent call (no hidden or system folders).
- If the app is closed, the AI works on a private scene of its own. Open the app and ask it to "attach live".

### If something goes wrong

- **The AI says the orrun-fx tools are missing:** restart the AI app after editing its config; check the path.
- **"code mode needs the Monty sandbox":** the install is missing `monty.exe` beside `orrunfx.exe` (or, for a
  Python install, `pip install pydantic-monty`). Classic mode (without `--code-mode`) still works.
- **Calls are refused with "paused":** tick **Let agents work on this scene** in the Agent panel.

## 7. Report problems

- Open an issue at <https://github.com/ArcNyteCreations/orrun-fx/issues> with the label **test-build**.
- Give: the pre-release name you installed (Releases page), what you did, what you expected, what happened, and a
  screenshot. Attach `orrunfx.log` (and any `sim-crash-*.log`) from `%LOCALAPPDATA%\orrun-fx` and its `logs` folder if the app crashed or hung.
  If the window froze, also attach `stall.log` from that `logs` folder: when the window stops answering for 20 s
  the app writes there what it was stuck on.
