# Stage with benches (UI bible v3)

Owner decision 2026-12-20 08:21 UTC: the "Stage with benches" v2 boards plus five asks are "the bible for the future
of the UI". Owner 2026-12-20 22:25 UTC: build all of it, **one PR**, many commits. Source of truth for the look:
project files `orrun-fx/ui/BIBLE.md` and the v3 boards in `orrun-fx/ui/mockups/v3/` (drawn mockups, not the app).
Background and research: `orrun-fx/ui/REVIEW.md` (sections 2 and 6).

## Goal

Keep the Stage (frameless shot, two glass Ls, edit box beside the object, Lens on request) and give graph-, table-
and timeline-heavy work room: a panel frame may pin to one window edge, the shot keeps at least 60 % of the window
and re-frames, each verb remembers its bench, the glass becomes obsidian drawn by the engine, the edit box never
covers its object and ties back with an x-ray leader, the dope sheet is complete, and every per-object setting
Blender has gets a home in a schema-driven Lens.

## Scope (all in this PR)

| Part | What | Main files |
|---|---|---|
| B1 Pinning | `stage/bench.py` (pure geometry): pinned frame on ONE edge (right or bottom), shot rect = window minus frame, shot floor 60 %, no pinning below 1600 px wide, bottom pin starts right of the rail. One glass `PinFrame` with tabs and one "..." menu (Float, Pin right, Pin bottom, Window, Close). Both Ls anchor to the shot rect's corners, whole and full size. Camera re-frames by a 2D pan (generalised `set_view_lift`), never crops. | `stage/bench.py`, `stage/window.py`, `viewport.py`, `main_window.py` |
| B2 Benches + rail | Each verb is a bench: open panels, pinned edge, sizes, kept per user in prefs and restored on switch (selection, frame, camera and undo untouched). Shipped defaults: Model/Sculpt/Paint/Groom/Light pure Stage; Simulate Graph + Lens pinned right; Terrain Graph + Lens pinned bottom + map card; Animate Timeline (dope sheet) + Curves pinned bottom; Layout Scene pinned right; Render Lens right. Rail in five groups (BUILD, CHARACTER, MOTION, WORLD, SHOT) that fold; rail state matches built modes (Sculpt, Rig, Paint are built: no "not ready"). | `stage/bench.py`, `stage/window.py`, `prefs.py` |
| B3 Obsidian glass | `glass.slang`: obsidian body (near-black, procedural flow banding with faint green/violet sheen, one slab in window space so bands line up), refraction of the shot darkened to ~30 % and desaturated, ~9 % reflection, top gloss + one specular streak, inner edge shadow, fresnel rim bright at the top-left chamfer fading round the frame. Same recipe in the Qt painter (`paint_glass`) for software views. Text bed 34 %, fields 55 %. Tokens in `theme.py` / `glass_tokens.py`. | `vk/shaders/glass.slang`, `vk/glass.py`, `stage/glass.py`, `theme.py`, `glass_tokens.py` |
| B4 Edit box | Placement: box rect never overlaps the object's screen bounds + 48 px; the side with the most free shot area wins; inside the shot, never under glass or the Ls; re-placed when it would overlap after a camera move. X-ray leader from an anchor ring (clicked surface point, else pivot) to the nearest box edge: dashed inside the object, solid outside, dark under-stroke. No pin. Right-click "Add to edit box" adds a field. | `stage/selection.py`, `stage/editbox.py` |
| B5 Dope sheet + curves | Summary row, object/group rows with expand arrows, channel colour bars and key counts, ruler with numbers, named markers, scene range with outside dimmed, key types (key, breakdown, selected amber), hold bars, playhead with frame, tool row (Only selected, Snap, Interpolation, Handles), selected-keys status; box-select, move, scale, snap. Curves: value axis, handles on the selected key, line style per channel, Fit / Normalize / Bake. | `dope_sheet.py`, `curve_editor.py`, `timeline.py` |
| B6 Every setting | `scene/object_props.py`: a property schema every object type registers (TRANSFORM, DELTA/LOCKS, RELATIONS, LAYERS/SETS, INSTANCING, MOTION PATHS, VISIBILITY, VIEWPORT DISPLAY, CUSTOM PROPERTIES, type data, NODES/MODIFIERS, MATERIALS, PHYSICS, CONSTRAINTS). Lens renders sections from the schema; filter field (`/`), Changed only / All with count; per value: key diamond, changed-from-default bar, right-click menu (Insert key, Clear key, Add driver, Reset to default, Copy to selected, Edit all selected, Add to edit box, Copy data path, Docs F1). Stored only when changed (absent = default), so old scenes load unchanged; any stored-format change goes through a migration + old file in `tests/data/scenes/`. `docs/BLENDER_OBJECT_PROPS.md` inventory diff. | `scene/object_props.py`, `main_window.py` (Lens), `core/commands.py` |
| B7 Terrain bench | The locked terrain look as a bench: Terrain verb in WORLD, big shot (>= 60 % height), map inset card top-right with PLAN / SIDE / HEIGHT / FLOW (HEIGHT and FLOW say why they are off until a terrain exists), bottom frame with the Graph and a LENS / BUILD panel. The terrain generator itself is not built here. | `stage/bench.py`, `scene_map.py` |
| B8 Right stack, jobs, second window | Right frame tabs SCENE / LENS / RENDER / AGENT (two at once when tall); Jobs chip on the bottom arm with a list (bakes, renders, agent scripts); any frame to a second window (keeps the obsidian glass over the blurred shot) and back, remembered per bench, survives screen removal. | `stage/window.py`, `main_window.py` |
| B9 Docs + tests | `docs/UI_DESIGN.md` rewritten to the bible (stale docking text removed); new UI actions in the UI monkey; real-app shots for the owner. | docs, tests |

## Out of scope

- The terrain generator (heightfield, erosion, terrain nodes): its own thread; only its bench and look land here.
- Blender-style free area splitting, a second Classic layout, a GPU node canvas (REVIEW.md "What not to do").
- New simulation, render or character features behind the new settings: a setting with no engine behaviour yet is
  shown greyed with its reason (no dead controls, no fake effect).
- Film-mode renders: none needed (UI compositor only).

## Acceptance (automated gates; CPU/offscreen unless marked)

1. **Pin geometry** (`tests/app/test_stage_benches.py`): for window sizes 1600x900 .. 3840x2160 and both edges,
   pinned frame + shot rect tile the window with no overlap; shot area >= 60 % of the window; the Ls lie inside the
   shot rect and keep their full-size width/height; bottom pin's left edge >= rail's right edge; below 1600 px wide
   `pin()` refuses and the frame floats. At 1366x768 every leg folds to icons and nothing pins.
2. **Re-frame, not crop**: with a right pin the projected centre of the framed subject lies within 5 % of the shot
   rect's centre (second method: project the bounds with the camera after the pan).
3. **Benches**: switching Simulate -> Model -> Simulate restores the same open/pinned panels and sizes and leaves
   selection, frame, camera and undo depth unchanged; benches persist across an app restart (prefs round trip).
   Rail: 5 groups; every verb whose mode exists is enabled; all verbs reachable at 768 px high.
4. **Obsidian glass**: shader compiles (Slang, lavapipe in CI); CPU reference of the material matches the GPU
   output within 3/255 mean on a test frame (lavapipe); contrast on the worst pixel behind each label >= 7:1 for
   values and >= 4.5:1 for keys over a set of bright, dark, saturated and white shots (Qt painter and lavapipe);
   no blue-grey gradient left (token test: body tokens are near-neutral black, chroma < 0.02). 4090:
   the obsidian layers live in the existing glass shader, so the vk-viewport gate's glass budget
   (`glass_tokens.BUDGET_MS`, 0.6 ms at 1080p, warm composes) covers them; it runs on the PR's `gpu` label.
5. **Edit box**: 200 random camera poses x 4 object sizes on the real viewport camera: whenever a clear spot
   exists, box and object bounds + 48 px never overlap, box inside the shot rect, never under a panel or an L,
   leader never crosses another panel; the dashed part of the leader lies inside the object's screen bounds.
6. **Dope sheet**: 500 channels x 2,000 keys: a full repaint under `check_speed` budget equivalent to 60 fps;
   box-select, move, scale, snap and key types tested; markers, range dimming and hold bars present.
7. **Every setting**: coverage test walks the schema of every object type and fails if any property is not
   reachable in the Lens; every keyable property shows a key diamond; Reset/Copy to selected/Edit all selected
   change values through the command API with one undo step each; old scenes in `tests/data/scenes/` load unchanged.
8. **Terrain bench**: shot >= 60 % of the height with the bottom frame open at 1920x1080; map card inside the shot
   rect, clear of both Ls.
9. **Second window**: tear-off and return round trip offscreen with two virtual screens; no panel lost after the
   second screen is removed.
10. **Monkey**: every new button/action is in the UI monkey's coverage list.
11. **Fresh-subagent verify** of this file against the branch, reported in the PR; real-app shots (Simulate,
    Terrain, Animate, Layout, Model edit box, every-setting Lens, 1366 fallback) attached for the owner.
    Look rounds capped at 2.

## As built (2026-12-21, after the fresh-subagent verify)

Met as written: 2, 5, 6, 8, 10. Met with these differences, each also listed in the PR:

- **1, 3**: as written; 3 now also checks undo depth and a second window reading the same preferences.
- **4**: contrast and "no blue-grey" gates pass on the GPU (lavapipe) and the Qt painter. The CPU/GPU match is
  **not** within 3/255: the Qt fallback is up to about 15/255 darker over very bright shots, because it only sees
  the muted blur while the GPU probes the raw shot. A test holds the gap at 18/255 so it cannot grow; closing it
  needs the raw shot's brightness passed to the software painter (follow-up). The 4090 check is the existing
  vk-viewport glass budget (0.6 ms at 1080p) on the PR's `gpu` label.
- **7**: per-row menu has Reset, Copy data path and Docs. The schema's settings are not animatable yet, so Insert
  key, Clear key and Add driver live on the Data tray's fields (their existing key diamonds and expression menu).
  Copy to selected and Edit all selected wait for multi-select, which the app does not have yet.
- **9**: the round trip is tested offscreen on one screen; screen removal is tested as the pure placement rule
  (`keep_on_screen`), since the offscreen platform cannot add or remove screens.
- **11**: shots are in project files `orrun-fx/ui/build/shots/`, attached to the thread.
