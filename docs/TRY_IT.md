# Try it: three 10-minute exercises, and how to report problems

For people testing a build. New to Orrastra? Do [GETTING_STARTED.md](GETTING_STARTED.md) first: it covers installing, the
window and a first scene.

## 1. Which build

Take the newest release from the [Releases page](https://github.com/ArcNyteCreations/orrun-fx/releases). The **test-...**
ones are made in between for a single check. All of them say 0.1.0-rc.1 in **Help > About**, so note the name on the
Releases page. To check the download, compare it with `SHA256SUMS.txt`:
`certutil -hashfile orrastra-...-setup.exe SHA256`.

## 2. The modes

The mode menu sits at the top left of the view. **Ctrl+Tab** opens the same choice at the mouse, and **Tab** switches Edit
Mode on and off. The tools and settings of a mode are on the sidebar's **Tool** page. **Esc** or right-click cancels a
tool, Enter confirms, Ctrl+Z takes back one edit or stroke.

| Mode | For | Reference |
| --- | --- | --- |
| Object | placing and picking things, nodes, the timeline | [UI_DESIGN.md](UI_DESIGN.md) |
| Edit | hard-surface edits: extrude, inset, bevel, loop cut, knife | [EDIT_MODE.md](EDIT_MODE.md) |
| Sculpt | brush strokes on a model or a character's body, in layers | [SCULPT_MODE.md](SCULPT_MODE.md) |
| Rig | hinges, pistons and gears on the parts of a model; pose, key, physics | [RIG_MODE.md](RIG_MODE.md) |

Selecting in Edit: **1 2 3 4** = vertex, edge, face, part; click, Shift+click adds, Alt+click loop, A all, Alt+A none.
**Typed lengths are metres.** Add the unit for anything else: `6mm`, `5cm`. Angles are degrees.

## 3. Exercise A: a hard-surface part (Edit, about 10 minutes)

1. **Shift+A** over the view, **Shape > Cube**. Set its size to 0.12 x 0.06 x 0.04 in the settings on the right (metres).
   Press **Tab**.
2. Press **3** and click the top face. **I**, type `6mm`, Enter (inset). **E**, type `-8mm`, Enter (a negative depth cuts a
   pocket).
3. Select the front face: **Ctrl+R** (loop cut), scroll for two cuts, Enter. Press **2**, select an edge of the pocket,
   **Ctrl+B**, type `2mm`, scroll to 3 segments, press **C** to go through Round, Chamfer, Smooth and Curve, Enter.
4. **Knife**: press **3**, then **K**, click four points on the top face and come back to the first to close the loop. The
   cut-out becomes its own part with its cap selected: **E** `3mm` raises it, **Ctrl+B** rounds its top edge.
5. **Ctrl+Z** a few times and **Ctrl+Shift+Z** back: every step is one undo. **Tab** leaves Edit Mode.

Look for: bevels that fail or leave cracks, the knife cutting the wrong region, selections that jump, anything slow.

## 4. Exercise B: a sculpt (Sculpt, about 10 minutes)

1. Add **Shape > Sphere** (or use a character) and choose **Sculpt Mode**.
2. Drag on the surface to draw. **F** then move the mouse sets the radius, **Shift+F** the strength. **Ctrl+drag** inverts,
   **Shift+drag** smooths.
3. **Shift+Space** opens the brush pie: try Clay Strips and Crease for a brow and wrinkles, Grab to pull a horn. Every brush
   is on the Tool page.
4. **X** turns Mirror X on. **N** starts a new layer; lower the old layer's opacity on the Tool page.
5. On a character's body, **1 to 5** pick the tissue (Bone, Muscle, Fat, Skin, Detail): sculpt a muscle bulge with Muscle,
   then bend the elbow and check that it follows.

Look for: strokes that lag, holes, layers that do not undo, the mirror landing on the wrong side.

## 5. Exercise C: a hinge and a slider (Rig, about 10 minutes)

1. Build a base box, an arm box on top of it and a small box beside the arm. Pick all three and press **Ctrl+J** (Join):
   joints go between the parts of one model.
2. Choose **Rig Mode**. Press **J**, click where the arm meets the base, and pick **hinge** from the pie.
3. Drag the needle on the hinge to pose it. **I** keys it; go to another frame, pose again, **I**.
4. Add a **slider** the same way for the small box and drag its needle: the part follows the axis. A joint's row says
   `near limit` or `out of reach` when it cannot.
5. **P** switches between Kinematic and Physical: in Physical, motors drive the keyed poses with a force limit. Try
   **Rocks** on the Tool page to drop spheres on it.

Look for: wrong hinge axes, parts that jump, the pose not matching after Physical.

## 6. Connect an AI

The installed app ships a console `orrunfx-mcp.exe` beside `orrunfx.exe` (default install:
`%LOCALAPPDATA%\Programs\Orrastra`). The full, current guide is **[CONNECT_AI.md](CONNECT_AI.md)**: Claude Desktop,
Claude Code, Hermes (with the literal `config.yaml` block), a local model with no API key, pause and undo, and
troubleshooting. Use code mode (`--code-mode`): the AI gets four tools (`search_api`, `api_docs`, `run_script`, `undo`)
and each script is one undo step. Check the install with `orrunfx-mcp.exe --code-mode`; start the app first, then ask for
a part, for example "model a 1.2 m block with a 24 cm port and a filleted rim".

## 7. Report problems

- Open an issue at <https://github.com/ArcNyteCreations/orrun-fx/issues> with the label **test-build**.
- Attach the scene if a file does not open, or opens with something missing. Keep the original.
- Give: the pre-release name you installed (Releases page), what you did, what you expected, what happened, and a
  screenshot. Attach `orrunfx.log` (and any `sim-crash-*.log`) from `%LOCALAPPDATA%\Orrastra` and its `logs` folder if the app crashed or hung.
  (An install updated from Orrun FX keeps both in `%LOCALAPPDATA%\orrun-fx`, and the app in `Programs\orrun-fx`.)
  If the window froze, also attach `stall.log` from that `logs` folder: when the window stops answering for half a second
  the app writes there what it was stuck on.
