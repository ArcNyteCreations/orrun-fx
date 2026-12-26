# Workspaces

*December 2026. The app's work layouts, and how characters are made in it.*

A workspace is a named layout of the window for one kind of work. A character is one object: a workspace changes
what you look at and which tools are at hand, never the data. Selection, frame, camera and undo carry across.

The Splat workspace, the "Posed surfels" and Compare views and the surfel output are gone since 2026-12-26 (API 1.48,
scene format 54): splats are import and export only, and a character is drawn as its posed mesh.

![Poly workspace](screenshots/app-workspace-poly.png)

## Principles

1. **Workspaces are data.** `src/orrunfx/app/workspaces.py` is a table: areas, shortcut, hint. Adding a workspace is
   adding a row; tests check the table.
2. **Your layout is yours.** Each workspace remembers how you arranged it, also between sessions
   (Qt settings, versioned so an older layout never restores into a newer window).

## Layouts

Tabs, grouped by a thin rule: **Layout** · **Character · Poly · Groom** · **Cloth · Animate · FX · Review**.

| Workspace | Areas | For |
| --- | --- | --- |
| Layout (Ctrl+1) | Outliner, Activity, Properties, Node Editor, viewport, timeline | building and simulating the scene |
| Character (Ctrl+2) | **Create** (left), viewport, Outliner, **Character**, timeline | making characters: body and face sliders, presets, tier, background batches |
| Poly (Ctrl+3) | Outliner, **Character**, Properties, viewport, timeline | the posed mesh: UDIM textures, cloth colliders |
| Groom (Ctrl+9) | Outliner, Properties, viewport, timeline; shelf on **Groom** (comb, part, length, density, puff, clump, smooth); Groom tool on (Shift smooths, Ctrl inverts); leaving it, or Esc with no stroke, goes back to Select | hair and fur (docs/HAIR.md, H3/H8b) |
| Cloth (Ctrl+7) | **Pattern** (2D pattern window, left of the Outliner), viewport, Outliner, Properties, timeline | garments: draw and sew panels, pick fabrics, simulate (docs/CLOTH.md "The 2D pattern window") |
| Animate (Ctrl+8) | Outliner, Properties, viewport, timeline with the **Dope Sheet**; shelf on Rig; Pose tool on | animating characters (docs/characters/anatomical-rig.md, A7) |
| FX (Ctrl+5) | Houdini split: Properties over the Node Editor on the right, Spreadsheet (and Curves) under the viewport; shelf on Simulate | effects networks |
| Review (Ctrl+6) | viewport and timeline only, no shelf; turns on Lit, loop and real-time playback | watching the shot |

Ctrl+PgUp and Ctrl+PgDn step through the tabs (as in Blender); the command palette (Ctrl+K) lists every
workspace with its hint.

### How a character shows

- **Outliner:** one row in a *Characters* group.
- **Character area:** the picker, and what the character is made of: package, mesh, tier, version, motion.
- **Viewport:** the posed mesh. `src/orrunfx/app/character_view.py` gathers it on the worker thread into each
  frame's snapshot: from `sim.solvers["character"].skin(name)` and `skin_faces(name)` for a character of the scene, and
  from its collision mesh, posed with UsdSkel at the nearest time code, for a package imported as a body.

## Creating characters in the app

*Added 12 December 2026 (Tora asked). Characters are created in Orrun FX, not in a Blender add-on. Blender keeps
only the bridge (P4: animate there, simulate here).*

**Built (2026-12-19, grown bodies P2):** the Create area's commands run on the real engine. A new character
is grown from anatomy: its whole skeleton from heritable traits, its anatomical body built on it
([characters/grown/README.md](characters/grown/README.md#the-whole-skeleton-p2-splatchargrownskeleton-splatchargrowncreator)).
The sliders are the skeleton's (14, body and face); soft-tissue sliders (waist, belly, girths) come with P3.

### New character flow

File > New Character (Ctrl+Shift+N), the Character area's **+**, or the empty-state card. A three-step sheet
over the viewport, every step with a live preview:

1. **Start from**
   - *Base body*: the MHR body (Apache-2.0, A-pose, metres) with its anatomy (Z-Anatomy field, CC BY-SA subset).
     A few starting points (neutral, broad, slight, older) are just shape presets.
   - *A family*: a child of two characters already in a family file (blend and variation, below).
   - *A sculpt or scan*: an OBJ (from Blender or anything else) that the body is fitted to (`fit_body_shape`,
     P3), so polygon modelers keep their tools.
   - *An existing package*: an Orrun or InsideOut package, as today's Import.
2. **Tier**: **Hero** or **Background**. Background asks "one, or a batch of N?" (below).
3. **Name and place**: the package folder in the project. Publishing makes the package (`create_mhr_character`)
   and adds a `character` object to the scene (`create_object("character", package=…, tier=…)`).

### Body, face and family controls

All three are panels of the Character area in the Character workspace. Every control is an engine command, so an
agent can do over MCP exactly what a person does in the UI, and every change is one undo step.

| Panel | Controls | Engine |
| --- | --- | --- |
| **Body** | Plain sliders: height, weight, muscle, body fat, age, shoulder, waist, hip, leg length. Under *Advanced*, the 45 raw MHR shape components. *Anatomy*: fat thickness by region, muscle size, implants. *Flesh*: jiggle, skin slide, preset (the core's `flesh` settings) | Needs a **live shape setting** on the character (see "Asked of the core" below). Anatomy edits use `set_muscle`, `add_organ`, `fit_body_shape` |
| **Face** | Region sliders: brow, eyes, nose, cheeks, jaw, chin, ears, lips, all driven by the face part of the MHR shape space. An *Expressions* strip (MHR's 72 expression shapes) to check the face moves well. Fine detail goes through **Pull** on the surface, the same tool everywhere | Live shape setting (face part); `model_pull` for detail |
| **Family** | A small tree: parents, children, siblings. Per child: *resemblance* (overall and per parent), *variation*, *seed*. Per trait: inherit, pin, freeze or override, with a badge on every control that is inherited (click it to see from whom). Editing a parent updates its children live and flashes the ones that changed | `family_*` commands (PR 67): `family_add_child`, `family_set_member`, `family_set_trait`, `family_resolve` |
| **Motion test** | A range-of-motion clip and a walk on the timeline, so the flesh sim, skin slide and jiggle can be judged before the character goes into a shot | the character's pose `keys` |
| **Look** | Skin tone, a concept image to fit to, smart materials | `make_concept_kit`, `fit_appearance`, `paint_*` |

### Hero and background

The tier is set when the character is made and can be changed later.

| | Hero | Background |
| --- | --- | --- |
| Skin and fat sim (core tiers) | `hero`: 200k-particle skin sheet, full anatomy, jiggle (about 30 ms a frame on a 4090) | `background`: 20k particles on the light anatomy (about 6 ms). Far away it drops to `crowd` (skinned field) or `far` (plain skinning), chosen by distance to the camera |
| Mesh | MHR LOD 1 mesh carried by the skin sheet, 4K UDIM bake, Cycles skin shader with SSS | a lower LOD mesh, 1K textures, a shared skin material per family or crowd |
| Look | its own concept fit and hand painting | variations of a family or crowd look (smart materials, tone and detail varied by seed) |
| Made | one at a time, by hand | one, or **in batches** |

**Batches (background only).** "Make N" from a family (N children of the chosen parents) or from ranges (for
example height 160–190 cm, ages 20–60, three skin-tone groups), with a seed. The batch shows as one group in the
outliner ("Villagers, 24"), with a contact sheet in the Character area: click one to tweak it, **Reroll** to
replace it, **Promote to hero** to give it the hero tier and its own look. A batch shares one look set and one
anatomy, so 24 characters cost far less than 24 heroes.

While a slider is dragged the window sends `set_character_sliders(final=False)` at most once a frame (and holds back
when the worker is behind), and the worker sends the reshaped frame at once; the release sends one `final=True` edit,
so a drag is one undo step.

## Tests

- `tests/app/test_workspaces.py`: table consistency, switching keeps scene, selection and frame, shortcuts, palette,
  empty state, importing the real InsideOut test package, layouts kept between sessions, old layouts ignored.
- `tests/app/test_character_view.py`: gathering from a package (posed through a shot) and from a core character's solver
  (a failing solver never breaks the viewport), hidden characters, a character drawn in the window.
  `tests/app/test_vk_viewport.py` checks the GPU drawing.
- `tests/stress/test_ui_monkey.py`: workspace keys, importing and picking characters join the random sessions.
