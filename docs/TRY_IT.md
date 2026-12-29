# Try it: install, three 10-minute exercises, report problems

A hand-test guide for the pre-release build. It is unsigned and not a release candidate: expect rough edges, and
tell us about them (last section).

## 1. Install

1. Open the [Releases page](https://github.com/ArcNyteCreations/orrun-fx/releases) and download
   `orrastra-<version>-setup.exe` from the newest **test-...** pre-release (check it against `SHA256SUMS.txt`:
   `certutil -hashfile orrastra-...-setup.exe SHA256`).
2. Run it. Windows SmartScreen says "Windows protected your PC" because the build is not code-signed yet:
   **More info > Run anyway**. It installs per user, no admin prompt.
3. The last page opens the **Components** window: let it download what it lists (progress bar per tool), then close it.
4. Start **Orrastra** from the Start menu. `Help > About` shows the version (every build says 0.1.0-rc.1; tell builds apart by the pre-release name on the Releases page). **Help > Check for Updates...** looks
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

The installed app ships a console `orrunfx-mcp.exe` beside `orrunfx.exe` (default install:
`%LOCALAPPDATA%\Programs\Orrastra`). The full, current guide is **[CONNECT_AI.md](CONNECT_AI.md)**: Claude Desktop,
Claude Code, Hermes (with the literal `config.yaml` block), a local model with no API key, pause and undo, and
troubleshooting. Use code mode (`--code-mode`): the AI gets four tools (`search_api`, `api_docs`, `run_script`, `undo`)
and each script is one undo step. Check the install with `orrunfx-mcp.exe --code-mode`; start the app first, then ask for
a part, for example "model a 1.2 m block with a 24 cm port and a filleted rim".

## 7. Report problems

- Open an issue at <https://github.com/ArcNyteCreations/orrun-fx/issues> with the label **test-build**.
- Give: the pre-release name you installed (Releases page), what you did, what you expected, what happened, and a
  screenshot. Attach `orrunfx.log` (and any `sim-crash-*.log`) from `%LOCALAPPDATA%\Orrastra` and its `logs` folder if the app crashed or hung.
  (An install updated from Orrun FX keeps both in `%LOCALAPPDATA%\orrun-fx`, and the app in `Programs\orrun-fx`.)
  If the window froze, also attach `stall.log` from that `logs` folder: when the window stops answering for half a second
  the app writes there what it was stuck on.
