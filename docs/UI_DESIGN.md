# UI design

The interface is a core feature, not a wrapper. The bar is a tool a film artist would choose over the one they already use: fast, calm, beautiful to look at for ten hours, and never in the way of the shot.

## Goals

1. **Instant.** Every interaction answers within one frame (16 ms). Cooking and simulation never block the UI; they run in the background with live progress.
2. **The shot is the hero.** A large, high-quality viewport with the least chrome around it. Panels collapse away; a single key gives a full-screen viewport.
3. **Readable at a glance.** Node state (cooking, cached, error, out of date) visible from across the room through colour and shape, not just text.
4. **Learnable, then fast.** Everything is discoverable by mouse and menus, and every action has a shortcut and a searchable command palette (`Tab` in the node editor, `Ctrl+K` everywhere).
5. **Agent-transparent.** When an AI agent changes the graph over MCP, the artist sees it happen: nodes animate in, changed parameters highlight, and an activity panel shows each call. Every agent action is undoable like a human one.
6. **Studio-standard.** A saved bench per task (pinned panels, a second window); OpenColorIO/ACES colour; hotkeys remappable; works on 4K and multi-monitor setups at any DPI scale.

## Visual language

**Decision (owner, 2026-12-13): the look is Gamma**, written down in the design bible
([Orrun FX design bible (Gamma)](https://claude.ai/artifact/An3hbwe3XqMFW4WWgeLUeS)) and built in phases 1 to 5
(December 2026). This page is the repo's copy of that bible as built: where the code or a later owner decision
differs from the bible or its mockups, this page follows the code and says so. The Stage layout is the app's only
layout (`MainWindow.layout_mode`); `theme.preset` picks its token set (`stage`, the default for Stage; `classic`;
`high_contrast`).

What stays from the earlier Blender-based direction:

- **Icons**: Blender's SVG icon set, unmodified, in `src/orrunfx/app/icons/blender/` with a README giving source,
  commit, copyright (Blender Authors) and licence (GPL-2.0-or-later, compatible with our GPL-3.0-or-later). They
  are tinted at run time with theme colours.
- **The Classic token set**, from Blender's default theme (`release/datafiles/userdef/userdef_default_theme.c`,
  commit `065ab41f`); each token in `theme.py` names the theme field it comes from, changed only where it fails our
  contrast checks.
- **Workflow ideas** from the "Blender's body, Houdini's brain" direction
  ([canvas](https://claude.ai/artifact/5aRaTUTUCT9KB8SVg28Ued)): Houdini network flags and cook-time badges, a
  parameter pane with a keyframe/expression/changed mark on every field, the geometry spreadsheet, tear-off menus,
  saved toolbars, the Z shading menu, a lit preview while a sim cooks. Its look and docked layout are replaced by
  Gamma.

**Not used:** the Blender name and logo (trademarks of the Blender Foundation). Orrastra keeps its own name and
wordmark and says it is not affiliated with the Blender Foundation (Help, About).

Other rules still hold:

- **Design tokens.** All colours, spacing, radii, font sizes and motion timings live in one token file
  (`theme.py`) used by every widget, so the whole app can be re-themed and stays consistent.
- **AI is optional.** The app stands on its own for a human. The agent panel is closed by default, and every change
  the agent makes shows in the scene and undoes like a human one.

## Gamma: the Stage look

The whole window is a view into the scene. Controls sit on pieces of dark frosted glass that float over the shot:
one L for what you do, a mirrored L for what you see. Information about an object appears next to the object. Two
signal colours each have one job: **amber** means a control is on or has focus, **cyan** means live data. Nothing
moves unless the user moved it.

Reference look: the Gamma v3 mockups (`bible/v3/` in the project's design-round files); the owner's favourite is
Gamma v2, which v3 keeps while applying the judges' fixes. Shots of the real app for each phase are under
`screens/2026-12-14-gamma-phase*/`. Mockups are a drawing aid; the app is the reference now.

### Layout: two glass Ls (Arc's layout, 2026-12-23)

`stage/window.py` (`StageChrome`), `stage/sidebar.py`, `stage/hud.py`. Plan: `docs/plans/two-ls-and-basics.md`. It came out of a
round of bots and judges on the whole app, and replaces the sideways words, the edit box and the floating Lens.

- **Top left L: what you do.** The workspaces run along the top (Layout, Modeling, Sculpting ... Rendering). The leg is the tools
  of the workspace and mode, **icons only**, with the word as tooltip and accessible name. T folds the leg away.
- **Bottom right L: what you have.** It starts almost in the bottom left corner. Thin along the bottom (panel buttons, playback,
  ruler, Start and End), it thickens into the
  **sidebar**: the object list on top, the settings under it, page tabs down their left edge. N folds the sidebar away.
- **Nothing pops up over the shot.** Picking an object fills the sidebar. A mode's brushes and settings are its Tool page
  (`Sidebar.adopt`), never a card.
- **The view's own controls are bare**: menus, view modes, axis ball, zoom, pan and camera sit on the shot with a soft shadow and
  no panel (`stage/hud.py`), as in Blender.
- **A panel raises the bottom L itself** (owner, 2026-12-25; mockups v5): for Nodes, Timeline, Curves, Spreadsheet, Library, Map and
  Pattern the arm's own top edge goes up and the panel lies in that same glass, with no glass or outline of its own. Nothing sits
  on top of the L. The strip of buttons under it never moves, and the panel stops at the sidebar, so a node's settings can be
  changed with the graph open. Drag the top edge for height.
- **Up to four panels share the arm** side by side, as many as fit at 280 px each, with a line between them to drag (double-click: even
  shares). Library, Map and Pattern go beside the graph or the timeline by themselves; any others through a panel's Split button or
  Shift+click on a panel's button. The newest is on the right. The picker at the start of a panel's title row puts another panel in its place.
- **Split areas** (owner, 2026-12-26: "Keep the two Ls, split inside them"; drawings `ui/mockups/v6-split-areas/a-*.png`; `app/areas.py`,
  `app/area_layouts.py`, `stage/areas_ui.py`, `app/view_panes.py`): the room between the Ls divides into areas. The top bar, the tool
  column and the sidebar stay.
  - An area shows a view or an editor (Nodes, Timeline, Curves, Spreadsheet, Library, Map). The picker at the start of its header changes
    that, splits it, fills the room with it or closes it. An editor is open once: picked again elsewhere, the two change places.
  - Drag an area's lower corner into it to split it there, or over the area beside it to join them. Drag a border to resize, double-click
    it for even halves, right-click it for Split, Join and Swap. The Window menu has the same, Toggle Quad View (Ctrl+Alt+Q) and Reset Areas.
  - Every view has a camera, a shading and a camera to look through of its own. **The view under the mouse is the live one**: tools, keys and
    menus work in it, and it has the lighter outline. A tool that holds the mouse stays in its view until it is done.
  - **Orthographic views** (`OrbitCamera.ortho`): front, side and top views have no perspective, and turning the view brings it back
    (Preferences > Navigation > Auto Perspective). Numpad 5 switches by hand. In a front or side view the grid faces you, behind everything.
    `project`, `ray` and the drawn picture are exactly parallel; use them, or `wide()` for pixels a metre. `eye()` and `fov` then
    give a far eye with a narrow lens, for what only needs a place to look from; `lens_view()` is the same view with perspective.
  - The first view wears the full header. The others have a short one: picker, which view it is, four shadings, axis ball.
  - Ctrl+Space fills the room with the area under the mouse, and again brings all back. With one view it folds the panels away.
  - One view alone fills the window under the glass, and is lifted for an open panel. With several, each has its own room and none is lifted.
  - Workspaces open with what their job needs once the window is 1600 px wide: Animation a big view, the shot's camera and a close-up over
    Timeline and Curves; Texturing a big view, a close-up and the top over Nodes; Rigging a big view and the front. A layout you change is
    kept for that workspace. Views keep their side and shading between sessions, not a place in a scene.
  - One GPU view draws them all. Never make a second one for another area.
- **The tool column ends above the raised arm**: it goes two icons wide when it must, as Blender's does. Only a column that is
  still too long keeps the arm out of the corner.
- **The list answers the view's keys** (Shift+D, G, R, S, I, X, F2), and a right click on a row opens the same menu as on the thing in the view.
- **The floor is off in a new scene** (overlays menu, Render page); the grid shows instead. Older scenes keep theirs.
- **Standard words.** A label uses the word Blender uses for the same thing (Parent, Insert Keyframe, Material), or
  another 3D app's when Blender has none, and never Blender's word for something else (Follow Path needs a curve there). No sentences or home-made phrases as names; the tooltip explains, and search takes the plain words.
- **Controls answer.** Every button does something or says why not, and long work names itself in the status.
- **A refusal stays.** `MainWindow.refuse(text, still)` keeps the reason in the hint line until `still()` is false; a mode's panel says
  what is missing beside the button that fixes it (Rig: Join Parts; Paint: Rendered View).
- **Ready means the picture is of the scene as it is.** Work in the background and a view still being drawn
  (`VkSurfaceWidget.behind`) name themselves. Water, smoke and sand stay on screen while an edit is simulated again.
- **Keys go to what the mouse is over** (`widgets.EditorFocus`). A number field keeps digits; any other plain key pressed over the view
  takes the typed value and does its job there. Home frames, Shift+Home resets the simulation.

### Benches: pinned panels per verb

`stage/bench.py` (`Bench`, `pin_layout`), `PinFrame` in `stage/window.py`, `Viewport.set_view_lift` / `_fit_room`.
Plan and gates: `docs/plans/stage-benches.md`. The owner made the v2/v3 "Stage with benches" boards the bible for the
UI on 2026-12-20; this section is its in-repo summary.

- **A bench is a verb's saved arrangement**: which panels pin, to which edge, in which groups and tabs, and which
  float. Benches are remembered per verb (`stage/bench/<verb>` in the settings); the shipped ones are in
  `DEFAULT_BENCHES` (Simulate: Graph right with Lens below; Animate: Timeline and Curves along the bottom; Terrain:
  Graph along the bottom with the map as an inset card; Layout and Render: Scene, Lens and Render on the right).
  Verbs with no bench are the pure Stage.
- **One edge only.** The frame pins right or bottom, never both. It is one glass slab with one "..." menu (Float,
  Pin right, Pin bottom, Send to a window, Close), tab rows per group, hairlines between groups and grips on its
  inner edge and between groups.
- **The shot keeps at least 60 %** of the window (`SHOT_FLOOR`); a bottom frame lies in the raised bottom arm,
  as every bottom panel does, and the tool column ends above it. Both Ls stay whole inside the shot, anchored to the window, and the **camera re-frames** the
  subject into the shot instead of cropping it.
- **Nothing pins below 1600 px wide** (`PIN_MIN_W`): the bench's shown panels float as drawers, one per side, and
  pin again when the window grows back.
- **The rail** shows five groups (Build, Character, Motion, World, Shot); one group is open at a time and the lit
  verb's group follows it. Every verb that works is live, Sculpt and Rig included.
- **Right stack.** The right frame's tabs are Scene, Lens, Render and Agent. Render is the scene's render settings
  as a panel (Apply is one undo step and keeps it open, Revert shows the scene's values again; it follows undo).
- **Jobs chip.** On the bottom arm, hidden while nothing runs: the one job's line or "N jobs" (cooks, bakes, final
  renders, wedges, playblasts, agent scripts). Its list stops each one that can be stopped (`stage/jobs.py`).
- **Second window.** "Send to a window" moves the frame's panels into a window of their own for a second monitor
  (`stage/bench_window.py`). It keeps the obsidian glass over the blurred shot. Closing it, or "Back to the shot",
  puts the panels back into the frame. It is remembered per bench (place and size), closes quietly while another
  verb is up and comes back with its bench, and moves to the primary screen if its screen goes away. A panel
  lives in the window or in its drawer, never both; asking for it brings the window forward.
- **Graph-first work** (sims, node networks, terrain) uses the Graph's Full view, with the shot as a glass card, not
  tiled splits.

### Material: glass, rim, chamfers, text beds

`stage/glass.py` (`paint_glass`, `glass_rim`, `chamfer_path`, `Backdrop`).

- **One glass everywhere**: both Ls, the tool fly-out, drawers, side cards, edit boxes, menus. It is a blurred copy of the
  shot behind it (`Backdrop` keeps the shot at 1/16 size, so the downscale is the blur), muted and tinted dark
  (`glass.top` to `glass.bottom`). Where there is no blur (first frame, Reduce transparency, a slow GPU) it paints
  the plain tint `glass.fallback`.
- **Obsidian, not blue-grey** (owner, 2026-12-20). The body is near-neutral volcanic glass drawn by the new engine
  (`vk/shaders/glass.slang`, `obsidian`, tokens in `vk/glass_tokens.py` `OBSIDIAN`): broad faint flow bands, a
  mirrored reflection of the shot, a top gloss and one thin streak, an inner shadow and a fresnel rim. The Qt
  painter draws the same layers for the software path (`paint_obsidian_body`, a seamless 512 px band tile), so
  both read alike. No chroma above 6 in the body. Gates: 7:1 for values and 4.5:1 for keys over white, black,
  grey, fluid, fire and lime shots, GPU and Qt (`tests/app/test_obsidian_glass.py`).
- **Text bed.** Inside the rim every surface has a dark bed (`glass.textbed`, 55 %, over the dimmed shot). All words and controls sit on
  it, so text reads over any scene; contrast checks use its worst case over a white shot (`glass.textbed.worst`).
  Only the rim and a narrow margin stay see-through.
- **Glass rim** gives the glass thickness: a bright outer line (`rim.outer`, dimmer on the edges away from the
  light), a dark line inside it so the rim holds over a bright shot (`rim.dark`), the pale band (`rim.band`, 6 px
  on panels, 3 px on bars), and a thin inner line (`rim.inner`). Cool, so it reads as cut glass, never as metal
  and never cyan. A polished glint runs along the lit top and left edges (`rim.glint`, `rim.bevel`).
- **Chamfers are cut glass**: top-left and bottom-right corners only (`chamfer_path`), drawn as facets of the same
  glass (`facet.*`). The other corners are square. The L shapes cut their outer corner and the ends of their arms
  the same way (`l_points`).
- **No decoration**: no glow, grain, scan lines, circuit traces, reticle, magenta or metal.

### Colour and state

| What | Value | Rule |
| --- | --- | --- |
| Latched (on) | steel blue, `latch.top` #41566A down to `latch.fill` #2B3C4B with a lit edge (mockup v4, approved 2026-12-23; grey before) + amber square `latch.mark` #FF9F2E, 8 px | Slab and obsidian buttons alike, and stylesheet buttons (`LatchMarks`). No cyan fill, underline, side bar, lamp or notch. The square is a shape, so it reads in greyscale and forced colours |
| Focus | amber ring #FF9F2E inside a white outline | Every kind of control |
| Live data | cyan | Playhead, cache range, live readouts only. Never button state, focus, outlines, headings or decoration |
| Warning | yellow `state.warning` #FFD23F | Always its triangle mark plus the word, never amber |
| Selection | white + dark keyline + corner brackets | Every accent hue failed on the water demo (1.05 to 1.42:1); the keyline holds at 12.1:1 |

**Icons on the bars** say their name and key beside them at once (`NameTag`; set the button's `tag` to the side it goes
on), and what they do when the pointer stays. End a tip with the key in brackets, "(G)", and the tag shows it. Sidebar tabs
and object rows are tinted by what they are about (`tint.*`); section headers are filled bands (`band.head`); the picked row
is `row.pick` with an amber bar.

The owner confirmed #3A444C, #FF9F2E and #FFD23F in the real app (2026-12-13). State is never colour alone: a lamp
shows a shape, a colour and a word together. Text roles on the bed: value `text.value` #F2F7FA (numbers, names),
key `text.key` #B6C6CF (the label before a value), tertiary `text.tertiary` #9BB0BC (hints, units), field edge
`field.edge` #8798A4. All text meets 4.5:1 on the worst-case bed (`CONTRAST_PAIRS`).

### Type and readouts

- **Rajdhani** for labels, buttons and headings; **JetBrains Mono** for every number and readout, so digits keep
  their width while they change. Both OFL, shipped as components `font-rajdhani` and `font-jetbrains-mono`
  (`app/fonts.py`).
- **12 px is the floor** (`FLOOR_PX`), with a cap height of at least 9 px checked in the real font. Scale 12, 13,
  14, 15, 17 (`TYPE_SCALE`).
- **Two-tone readouts**: the key dim, the value bright (`CAM` then `35mm`), so the eye finds the value first.
- **Sideways words** only on the two legs. Everything else reads level (the owner kept sideways legs; level leg
  labels are declined for good).

### Controls

`StageButton` in `stage/components.py`; `paint_obsidian` in `stage/glass.py`.

- **Main L: slabs.** Chamfered slabs with a visible top edge (`kind="slab"`, `slab.*`).
- **In the view: obsidian.** The tool fly-out, drawers, side cards, edit boxes and modals use polished obsidian buttons
  (owner, 2026-12-14, after the phase 3 shots; this replaces the bible's flat buttons). A near-black body
  (`obsidian.top` to `obsidian.bottom`), a curved soft reflection in the upper face, cool bounce light along the
  bottom, a dark keyline and a fine lit edge from the cut. **One corner cut, top left** (`cut_path`), not two. The
  face is only a little bigger than its words (`obsidian.pad`, 5 px above and below), so it stands out from its
  bar, while the whole 32 px button stays the click target. No flat "browser" gradients.
- **A press is felt, not animated.** The face drops a pixel, the top highlight (or the reflection) goes dark, the
  fill deepens, at once. No ripple, bounce or fade.
- **Targets** are at least 32 px (`MIN_TARGET`), including obsidian buttons, scrub fields and edit-box actions.
- **Scrub fields** (`ScrubField`, `stage/editbox.py`): ‹ › marks and a fill bar for where the value sits in its
  range. Drag sideways to scrub (Shift fine), arrow keys step (Shift ×10), Return or a click types, Esc puts it back.
  The fill bar is **neutral grey always**, focused or not; the amber ring shows focus (owner: this beats the
  re-judge's "cyan while focused").
- **The step ladder** (`app/ladder.py`). Hold the mouse still on a number: a column of steps (100 to 0.0001) opens. Move up
  or down to pick one, then sideways to change the number by it. A drag that starts at once scrubs; a click types.
- **Right-click menus** (`app/context_menus.py`). One place builds them all, from what was clicked: a shape, a person, a lamp, a camera, several,
  an empty spot, a corner, edge or face in Edit Mode, a posed control, a node, a list row. A title row names it, at most 14 rows
  (`MOST`), first what only that kind of thing has, and All Object Actions last holds the rest. A row that can't work now is left out.
- **Pop-up windows** (`app/stage/dialogs.py`). Every one is a `GlassDialog`: glass frame, a title row with a picture, the main button on the right, Esc closes.
  Ask with `ask_name`, `ask_number`, `confirm`, `choose` and `tell`; `QMessageBox` and `QInputDialog` are not used (a test checks).
- **Menus** (`app/quick_menus.py`). A letter typed in the Add, Object or Select menu searches everything in it. A row whose tip ends with a key of
  the keymap, "(Shift+D)", shows that key while the menu is open. The Add menu stays one screen: a new kind goes into a submenu.
- **Names**. Text for the user goes through `MainWindow.notice` or `in_words`, which turn ids (`field_box1_cut`) into the names on screen.
- **Defaults** (`app/setting_fields.py`). A white bar in front of a setting's name says it is changed. Right-click has Reset
  to Default Value, Reset All to Default Values, Copy and Paste; over a field, Backspace, Ctrl+C and Ctrl+V do the same. A
  panel that makes its own number fields calls `win.setting_fields.track_spin`. Reset All and presets leave alone where a
  thing is, what it is joined to and what was made by hand (`stays`, `core/setting_commands.py`).
- **Presets.** The user's own, one small file each in `presets/` of the asset library: a node's settings, or the shot's
  whole lighting (Lighting > My Presets).
- **Motion.** Nothing moves while the app is idle. Movement comes only from what the user did, such as a drawer
  opening.

### The Qt reskin: one style, no stylesheet boxes

The glass-look judges (2026-12-15, project files `judges/2026-12-15/stack/glass-look/SUMMARY.md`) traced the "web
app" look to the Qt side: identical flat rounded chips with a grey 1 px border, flat fills, one font weight, prose
in the chrome, and a node editor that read as a flow builder. Stylesheets draw that look, so in Stage:

- **One painter for every stock control**: `stage/gamma_style.GammaStyle`, a `QProxyStyle` over Fusion, installed
  by `theme.apply_app_theme`. The stylesheet keeps colours, fonts and spacing only: `theme.strip_painted` drops the
  background/border declarations of rules about buttons, fields, menus, tabs, scroll bars and tooltips (a rule with
  a box takes the painting away from the style). Classic and High Contrast keep the stylesheet look.
- **Shared tokens with the GPU glass**: geometry from `app/glass_tokens.py` (owned by the Slang viewport thread:
  change a value there with both painters in step), colours from `theme.TOKENS`, read at paint time, so Light
  glass reaches both. Lines sit on the device pixel grid (`glass_tokens.snap`).
- **Buttons**: obsidian with one top-left cut (`CUT_SMALL`); icon, ghost, menu and tab buttons have no face until
  hovered. Short words are set in tracked capitals (`wants_caps`: names, paths and sentences keep their case; the
  `caps` property overrides). On the main L, related buttons are **joined strips** (modes; Add, Undo, Redo; the
  drawers): one outline, hairline dividers, each still a 32 px target. Search is drawn as the field it opens.
- **Menus and tooltips**: an opaque obsidian bed, one top-left cut, a dark keyline and a lit 1 px rim; no radius, no
  shadow. Rows are 32 px; shortcuts are right-aligned dim mono; sections are tracked capitals over a hairline.
- **Fields**: the edit box's field bed and edge, numbers right-aligned in mono, focus the amber ring.
- **Two-tone rows**: the edit box and the Lens put the key on the left in the key tone (unit in the tertiary tone)
  and the value on the right in mono, one line each (`editbox.key_label`). Section headers are tracked capitals
  over a hairline, not chips.
- **No prose in the chrome**: the hint line and panel footers are short verb lines; the sentence moves to the
  tooltip.
- **Node editor**: title-only cards at the default zoom (the sentence is the first line of the hover tip; a broken
  node still says why in red), the family colour as a 3 px left edge, no drop shadow, B T D only when on (all three
  on hover or selection), wires neutral grey with **cyan only while data flows** (the target cooks), counts as plain
  words with a dark halo instead of pills, footer counts white unless cooking.
- **Review shots**: `tests/app/gamma_shots.py` opens the real window at 2x and grabs the screen (menus included);
  the `ui-shots` workflow runs it on PRs that touch the look and uploads the pictures.

### Selection

`object_marks.py`, `object_ops.py`, `transform_panel.py`, `look_panel.py`.

- A selected object has an orange outline in the view and its row lit in the list. Hover shows its name.
- A click picks the whole object, as its row in the list does: the same settings, and the arrows where it is. A double click
  beside the arrows goes into the shape under the cursor (a leg, a cutter).
- The sidebar starts with its name, then Transform, the size and form of the shape, Material and Physics (Collision). A new shape
  stands on the ground at the origin.
- Ctrl+J (Object > Join) makes the picked shapes one object, the last picked one's, with its material.
- G, R and S move, turn and scale under the mouse, with X, Y, Z and typed numbers. Object > Cut Hole With, Join With and Keep
  Overlap With list the other shapes.

### Panels

`Drawer` and `StageChrome.slots()` in `stage/window.py`; `Viewport.set_view_lift` in `viewport.py`.

- The view lifts by half a bottom panel's cover as it opens and comes back as it closes, so the subject stays above it.
- **Modals are rare**: only when work truly cannot go on. Never to ask for a name or a path.

### Dope sheet, Curves and the Lens's trays

- **Scene Dope Sheet** (`scene_dope.py`) under the Timeline whenever no character is shown: a row per keyed object
  and channel with its own ruler, markers and the scene range, key shapes by interpolation and hold bars. Box
  select, move, scale, snap and set interpolation; an edit across many channels is one undo step
  (`set_keyframes_many`). Paints 500 channels x 2,000 keys in about 15 ms.
- **Curves** (`curve_editor.py`): a line style per channel, tangent handles on the selected key, and Bake (B).
- **The Lens's trays** (`lens_trays.py`, schema in `scene/object_props.py`): a tab column down the side, one tray
  per area (Data, Object, Transform, Visibility, Display, Custom, Nodes), a filter (`/`) that searches every tray,
  Changed only with a count, and per row Reset, Copy data path and Docs. Blender's per-object settings were the
  checklist (`docs/BLENDER_OBJECT_PROPS.md`), fitted to our UI rather than copied. Right-click a setting to add it
  to the edit box. The Nodes tray lists the object's node chain (nodes replace Blender's modifier stack).
- **Terrain** keeps a big shot with the scene map as a lit inset card top right (`MapCard`); its HEIGHT and FLOW
  modes stay off, saying why, until a terrain exists.

### Appearance: dark and light

Preferences > Themes > Appearance (`theme.appearance`): **Dark (the default look)**, **Light**, **Follow system**.
A user setting only; the scene never switches it, and a bright scene in Dark is not light mode.

- **Dark** is the Gamma look above: dark glass on a dark stage.
- **Light** (owner, 2026-12-14, replacing the bible's "light stage under the same dark glass") changes two things:
  - **The stage** (`LIGHT_STAGE`, `vp.*` and `geo.*`): a mid, cool grey studio (#A9B3BC to #8D98A2) with a grid
    that stays visible, and darker ink drawn straight on it (tank, labels, cursor, Compare titles, node overlays).
    The first, paler stage was too bright and hid the floor grid.
  - **The glass** (`LIGHT_GLASS`, Stage preset only): every Stage surface, menu, panel and button turns a pale blue
    glass with dark text. The rim is white light with a blue-grey line inside; obsidian buttons become pale
    polished glass and the slabs pale too. Classic and High Contrast keep their panels and change the stage alone.
- **Signals in Light.** Latch and focus keep amber #FF9F2E: the latched grey is a blue-grey (#9FB4C5) and the
  square gets a dark edge (`latch.mark.edge`); the focus ring gets a dark outline instead of the white one
  (`focus.outline`). Live data and state colours are deeper shades of the same hues, so they hold on pale glass.
- **Lit shading keeps the scene's own studio** (the film look) in both modes.
- Follow system asks Qt for the computer's colour scheme and follows its changes; Dark when it is unknown.
- In Dark the stage ink follows the text roles (`STAGE_INK`), so custom text colours reach it too. `frost_alpha`
  keeps text at 4.5:1 on either glass, and both modes' pairs are contrast-checked (`STAGE_PAIRS`). Tests:
  `tests/app/test_gamma_appearance.py`.

### Never do

A screen that breaks one of these is wrong, however good it looks: text under 12 px or below 4.5:1; selection by
hue alone or state by colour alone; anything moving while idle; magenta, glow or grain; a panel over the centre
third at 1366 x 768; a modal that blocks work for a name or a path; icon-only primary controls at full width; an
AI chat as the front door; metal on chamfers or edges; a cyan outline round panels or the view; a frame round the
viewport; a second bar beside the main L other than the active verb's tool fly-out; edit boxes or pills on every object at once.

### Still open

- **Glass blur cost** during a heavy sim, measured in the app (the plain-tint fallback is there).
- **View modes** beyond phase 7: Heatmap's pressure, stress and cook time (the solvers don't send them yet);
  Rendered waits for the owner to promote Orrastra Render (gate R8). See "Viewport shading" below.

### Viewport shading

Seven modes in the viewport header (Stage: the right leg), in the Z menu at the mouse, and in the palette; the
choice is kept between sessions. A mode is offered only once it draws in both the GPU and the software viewport,
with a golden image for each (`tests/golden`), a UI monkey-test action and an icon for the folded 1366 leg. View
mode colours never use the chrome's signal cyan or latch amber (`view_modes.away_from_signals` keeps every colour
at least 0.12 apart from both in OKLab; Color's fluid is periwinkle `vp.color.fluid` #8BB3FF; `tests/app/test_view_modes.py` checks both appearances).

| Mode | For | How |
| --- | --- | --- |
| **Lit** (default) | judging a shot | `app/vk/film.py` (was `gl_film.py`): HDR float targets, AgX view transform (Troy Sobotka's, fitted by Benjamin Wrensch) with FXAA, vignette and dither; every lamp of the scene with its own soft shadows (`app/vk/lamps.py`, [plan](plans/lit-lamps.md)) and a 2048² shadow map for the strongest sun; a sky gradient with a softbox that the floor melts into; screen-space fluid (van der Laan, Green and Sainz, I3D 2009): sphere depths, three bilateral passes, normals, refraction with Beer-Lambert absorption, Fresnel sky reflection, key-light specular; glass walls with Fresnel |
| **Solid** | working fast | the forward renderer: a fixed studio light, fluid as particles in one colour |
| **Debug** | checking the solver | fluid particles coloured by speed, as before |
| **Wire** | dense scenes, topology | `app/view_modes.py`: edges only over the empty studio: mesh edges as lines, particles and splats as points, colliders as their twelve edges |
| **X-ray** | seeing inside | surfaces at 35% with nothing writing depth, so inner parts, colliders and emitters show; hidden edges drawn faint first; the selection stays on top |
| **Heatmap** | reading a quantity | speed, heat, smoke or temperature (Z menu > Heatmap Options, or click the scale) on viridis, perceptual and colour-blind safe; objects without the quantity are a flat grey; while on, the bottom arm shows the quantity, min, ramp and max (max = 99th percentile, so one runaway particle doesn't flatten the ramp). Temperature shows what the sims left on models (`thermal.py`: per-vertex surface heat from gas and hot liquid, degrees C; plan `docs/plans/sim-heat-map.md`). Pressure, stress and cook time join once the solvers send them |
| **Color** | checking colours without light; telling touching objects apart | every surface's own colour, look or paint, unlit (Own Colours, the default), or a flat colour per object (shades of its solver's colour) or per solver (Z menu > Color Options), from the solver.* tokens |
| **Rendered** | the final look, live | Orrastra Render's real-time path tracing (TRACKS.md, gate R8). Only the hook exists: `view_modes.register_renderer` hands the view to the renderer, and the button shows only once a renderer has registered. The app never imports the renderer |

Lit needs float render targets; where a GPU lacks them the viewport says so in the log and uses Solid. Lights, sky,
floor, exposure and material roughness come from the shared look (`orrunfx.look`, see [LOOK.md](LOOK.md)), the same
data the Cycles export (`orrunfx-blender --look studio`) and Orrastra Render read; only water colour and the shadow
map size stay in the Vulkan view's `film_look`.

![Lit viewport](screenshots/app-lit-layout.png)

## Main surfaces

| Surface | What makes it great |
| --- | --- |
| Viewport | GPU-drawn straight from solver buffers; smooth orbit at millions of points; volumes ray-marched live; overlays for colliders, forces and fields that can be toggled per solver |
| Node editor | Smooth zoom from overview to detail; colour-coded wires by data type; network boxes, sticky notes, subnets; cook-time badges and heat-map mode to find slow nodes; drag a wire into empty space to search for a node |
| Parameter panel | Grouped, collapsible parameters; drag-to-scrub on any number; keyframe and expression on every field; presets per node; diff view against defaults |
| Timeline | Cached frames shown as a bar; scrub cached frames instantly; play, step, loop, and per-solver substep view |
| Outliner | The shared scene: every object, which solver owns it, and its coupling partners |
| Coupling view | A matrix or graph of which objects interact and how strongly (one-way, lagged, strong), editable in place |
| Agent panel | Live log of MCP calls, with the agent's intent, the diff it made, and one-click undo |
| Preset browser | Visual thumbnails of effect presets (later the spell library), drag into the scene |

## Stage layout (Gamma, phase 2; historical)

Superseded by "Gamma: the Stage look" and "Benches" above (the tool shelf became the fly-out; panels may pin).

The view is frameless: the shot runs edge to edge and two pieces of dark glass shaped like an L sit on it
(`stage/window.py`, `GlassL` in `stage/components.py`). The **main L** sits top left: its arm is the toolbar
(menus, scene and saved state, Add, Undo, Redo, Search, the drawer toggles) and its leg the verbs, written
sideways bottom to top. Its **mirror** sits bottom right: the arm shows the view (camera, the selection, cook
state, cache, a mini scrub ruler, frame, Play) and the leg the view modes (Wire, Solid, X-ray, Heatmap, Color, Debug, Lit), also sideways.
The tool shelf is
horizontal, in the view under the toolbar arm. Below 1400 px wide both legs and the tool shelf fold to icons;
every icon keeps its word as its tooltip and accessible name and shows it on keyboard focus; on very narrow
windows (200 % zoom on 1366 x 768) Undo, Redo and Search fold to icons too and the bottom arm sheds the camera
and cache readouts first. Nothing of the frame or the shelf enters the middle third of the view at 1366 x 768.
Tab runs the toolbar arm, the verb leg, the bottom arm, then the view modes. Stylesheet buttons latch and show
focus the same way as Stage buttons (grey + amber square, amber ring inside white; `LatchMarks`).

The view-mode leg shows only modes that work today: Solid (MatCap is one of its lighting options), Lit and Debug.
Wire, X-ray, Heatmap, Color and Rendered are their own planned build phase (owner, 2026-12-14): Wire draws edges
and points only; X-ray shows surfaces at about 35 % so inner parts show; Heatmap colours by one chosen quantity
(speed, pressure, heat, stress, cook time) with a colour-blind-safe ramp and a scale in the bottom arm; Color gives
each object (or solver) a flat, unlit colour. Rendered is the renderer track's own work (Orrastra Render's real-time
viewport path tracing, docs/handoff/TRACKS.md): this phase only adds its button and the hook, shown once the owner
promotes the renderer into the app. Each joins the
leg only when it works in the GL and the software viewport, with a golden image and a monkey-test action, and none
uses signal cyan or latch amber.

## Design system

The rules below are enforced in code where possible (`src/orrunfx/app/theme.py`, checked by `tests/app/test_design_system.py`), so the UI cannot drift as it grows. `app/ui_lint.py` counts colours written into code, spacing off the grid, type sizes off the scale and menu items not in Title Case; `tests/app/test_ui_lint.py` lets those counts only go down from `tests/app/ui_lint_baseline.json` (run `python -m orrunfx.app.ui_lint` to see each finding). Shortcuts all live in `app/keymap.py`.

**Layout conventions.** These follow what artists already know from studio tools (Houdini, Nuke, Blender, Unreal public docs), with our own visual design:
- Scene and outliner on the left, the viewport in the centre, parameters on the right, and the timeline along the bottom.
- The node network shares the centre with the viewport as a tab or split, so the selection and its parameters are always one glance apart.
- In the Stage, panels float as glass cards or pin to one edge as a bench, saved per verb, and can go to a
  second window (see Benches). The classic layout keeps Qt docks.

**Spacing.** A 4 px grid (2, 4, 8, 12, 16, 24, 32). Related controls sit 4 to 8 px apart, groups 12 to 16, and panels 6 apart with a visible border and gap, following the Gestalt principles of proximity and common region.

**Type.** One UI typeface and one monospace face for numbers. Stage (the Gamma look) uses Rajdhani for labels, buttons and headings and JetBrains Mono for every number (components `font-rajdhani` and `font-jetbrains-mono`); Classic keeps Inter. Sizes come from the type scale 12, 13, 14, 15 and 17 px, and **12 px is the floor**: no text in the app is smaller. Section labels use 12 px semibold caps with tracking. Numbers use the monospace face so values don't jitter while you scrub.

**Colour roles.**

| Role | Tokens | Use |
| --- | --- | --- |
| Surfaces | `bg.app` < `bg.input` < `bg.panel` < `bg.raised` < `bg.hover` | Elevation by lightness, never by pure black |
| Text | `text`, `text.dim`, `text.faint` | Primary, secondary and tertiary text |
| Accent | `accent` | Selection, focus and the primary action only |
| State | `state.cooking`, `state.cached`, `state.warning`, `state.error` | Status only, never decoration |
| Solver | `solver.rigid`, `solver.fluid`, … | Identity of what owns an object, the same in every panel and in the viewport |

**Contrast.** Every text colour on every surface meets WCAG 2.2 AA (4.5:1), and focus rings meet 3:1. A test fails the build if a token change breaks this. State is never shown by colour alone: icons, labels or shapes go with it, for colour-blind artists.

**Interaction states.** Every control has default, hover, pressed, focused (accent ring), disabled and, where it applies, selected and error states. Targets are at least 32 px (`MIN_TARGET`, the Gamma bible; above WCAG 2.5.8's 24 px). Stage buttons: a latched button is grey with an amber square, focus is an amber ring inside a white one, a press drops the face a pixel at once; cyan is live data only, and the primary action in each area is the largest and the only accent-filled one.

**Feedback times.** Under 100 ms feels instant, so hover, selection and scrubbing must land there. 100 ms to 1 s shows a subtle busy hint, and over 1 s shows progress with a cancel button. Cooking never blocks input.

**Icons.** One original set drawn on a 16 px grid with a 1.5 px stroke and rounded joins, with a label or tooltip on every icon. No borrowed icons from other products.

## Reference study: studio tool layouts

Studied from public documentation, December 2026. Images are linked, not copied, and Orrastra keeps its own visual design.

**Houdini** ([main window](https://www.sidefx.com/docs/houdini/basics/ui.html), [screenshot](https://www.sidefx.com/docs/houdini/images/ui/main_window.jpg), [desktops and panes](https://www.sidefx.com/docs/houdini/basics/panes.html), [networks](https://www.sidefx.com/docs/houdini/network/index.html))
- Main menus, then a **shelf** of one-click tools across the top. The shelf builds node setups for you, so beginners never need to touch the network.
- The scene view is centre-left. A **toolbox** runs down its left edge (select, transform, snap, view) and **display options** run down its right edge. An **operation toolbar** above it shows the selected node's key parameters.
- **Parameter editor** top-right and **network editor** bottom-right: the selection and its settings stay one glance apart.
- **Playbar** along the bottom, with a status line and **cook controls** (auto-update on or off) for heavy scenes.
- Everything is a pane with tabs, which can be split, maximized, torn off and **pinned** to a node. Layouts are saved as named **desktops** per task.
- Nodes show **flags** (which is the output, bypass) and **badges** (status icons) under the name, and Tab opens a node menu right where you are.

**Nuke** ([compositing workspace](https://learn.foundry.com/NUKE/content/getting_started/using_interface/using_compositing_env.html))
- A node toolbar down the left, grouped by function. The viewer sits above the node graph, and the properties panel on the right stacks open nodes.
- Every pane has a content menu in its corner to change what it shows.

**Blender** (interface manual)
- **Workspace tabs** across the top (Layout, Modeling, Shading, Animation and so on) switch whole layouts in one click.
- Areas are split freely, and each has a header with its editor type.
- The outliner is top-right, properties bottom-right, and the timeline bottom.
- Tool shelf on the viewport's left (T), sidebar on its right (N).

**What Orrastra takes from this (in our own visual style):**

| Convention | Orrastra version | When |
| --- | --- | --- |
| Shelf of one-click tools | A **preset strip** above the viewport: Floating boxes, Dam break, Heavy splash; Cloth drape and Pod crash shown as coming. Thumbnails come with the preset browser | **Done** (milestone 2) |
| In-viewport tool and display strips | Rails on the viewport's left (Persp, Front, Side, Top, Frame) and right (Grid, Tank, Points, Bodies). Move, pin and cut tools join the left rail with the tools that need them; drawn icons replace the text labels later | **Done** (milestone 2) |
| Selected-node quick bar | Key parameters of the selection shown in a bar over the viewport | With the node editor |
| Parameters above the network | Node editor along the bottom (Blender's Geometry Nodes workspace), parameters in the right column | **Done** (milestone 4) |
| Saved desktops and workspaces | **Workspace tabs** in the header (Layout, Character, Poly, Groom, Cloth, Animate, FX, Review), each a saved dock layout, kept between sessions. See [WORKSPACES.md](WORKSPACES.md) | **Done** (milestone 2) |
| Pane tabs, maximize, pin | Every dock gets tabs, a maximize button and a pin to the selected object | Milestone 3 |
| Cook controls | **Auto-cook toggle** in the timeline; cook progress with Cancel (Esc), keeping the frames already cooked | **Done** (milestone 2) |
| Flags and badges | Node flags (output, bypass, freeze) and state badges (cooking, cached, error) in our token colours | With the node editor |
| Tab menu | **Ctrl+K** opens one fuzzy search over actions, views, workspaces, presets and objects. Tab in the network joins with the node editor | **Done** (milestone 2) |
| Rich timeline (Tora's note: the current one is plain) | Frame ruler with ticks and labels; editable start/end and playback range; per-solver cache bars (cached, stale, cooking); keyframe ticks for the selection; named markers and shot notes; loop, real-time / every-frame playback and fps display; hover a frame for a thumbnail | **Done** except keyframes (no animated parameters yet) and hover thumbnails |

## Heuristic review

Each UI milestone ends with a written review against Nielsen's ten usability heuristics. Findings are fixed or logged before the milestone ships.

**Fixes from the first AI judge run (December 2026)**

Six AI judges (Blender veteran, Houdini TD, Marvelous Designer artist, ZBrush/Substance artist, first-time user,
accessibility critic) used the app by sight only and scored it 6.0/10. Fixed here: the app could hang at launch
(USD loaded on the worker thread while the main thread set up OpenGL; USD now loads on the main thread first);
dialogs and popups were white with light text (the whole app now has a dark Fusion palette from the tokens);
the setup window opened on top of the start screen (the start screen's This PC card offers it instead);
Ctrl+S saves in place and F3 opens search, as in Blender; keys go to the editor under the mouse, so Tab, F and
Home work in the node editor without a click and Home no longer resets the sim from there (`widgets.EditorFocus`).
Every shortcut now lives in one table, `app/keymap.py`, with Blender's and Houdini's key for the same job;
`tests/app/test_keymap.py` fails on a clash or on a live shortcut missing from it.

**Milestone U5 (part 1): one look for every renderer (December 2026)**

Lit's hand-tuned constants became data in `orrunfx.look`: Principled BSDF v2 materials for every physical material
the solvers name, Blender-unit lights, a world, working space, AgX view and exposure in stops. The Lit picture is
unchanged (mean pixel difference 0.4 of 255 against the previous build). The Cycles export can now render with the
viewport's look, so the two can be compared; the match gates are in [LOOK.md](LOOK.md). Heuristic check: #4
consistency and standards (one definition of a material across views) is the gain; nothing on screen changed.

**Milestone U4 (part 2): spreadsheet and flags restyled, one-click wedging (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Wedging reports "2 of 4 done" in the status bar; flags show on hover even when off | Keep |
| Match with the real world | Flags in Houdini's colours (blue display, pink template, yellow bypass); vector columns in Blender's axis colours (P.x red, P.y green, P.z blue) | Keep |
| User control and freedom | Esc stops a wedge and the original value comes back; the scene always ends as it began | Keep |
| Consistency and standards | Wedge sits on the same right-click menu as keyframes and expressions, on every number field | Keep |
| Error prevention | Wedge is greyed out while something cooks or another wedge runs | Keep |
| Recognition over recall | Hovering a flag says what it does, its key (R, W, Q) and whether it is on | Keep |
| Flexibility and efficiency | Spreadsheet rows copy as tab-separated text; columns fit to values from the right-click menu | Multi-parameter wedges (logged) |
| Aesthetic and minimalist design | An empty spreadsheet shows one centred line instead of an empty grid | Keep |
| Help users recover from errors | A failed wedge still reports that it ended and restores the value | Keep |
| Help and documentation | The wedge dialog says what will happen; the contact sheet labels every picture | Keep |

Contrast: new tokens `axis.x/y/z` pass 4.5:1 on header backgrounds; `flag.display`, `flag.template` and `state.warning` pass 3:1 on `node.body` (non-text).

**Milestone U4 (part 1): workspaces that really differ, a shelf you arrange (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Each workspace says what it is for in the status bar; FX opens on the Simulate shelf tab, Review shows "Lit shading" | Keep |
| Match with the real world | FX opens in Houdini's split: viewport left, parameters over the network on the right, spreadsheet under the viewport. Review is a screening room: viewport and timeline only | Keep |
| User control and freedom | Any change to a workspace's areas is kept; the shelf can be shown or hidden per workspace (Review starts without it) | Keep |
| Consistency and standards | Same areas and actions in every workspace, only arranged differently; switching back to Layout puts the network back under the viewport | Keep |
| Error prevention | A workspace's first layout always starts from the home positions, so FX's arrangement never leaks into a fresh Layout | Keep |
| Recognition over recall | The shelf tab follows the workspace (Create in Layout, Simulate in FX, View in Review) | Keep |
| Flexibility and efficiency | Drag shelf tools into your own order; it is saved; right-click resets a tab | Custom shelf tabs and tools from the palette (logged) |
| Aesthetic and minimalist design | Review hides every panel and the shelf; FX hides the outliner (the network is the scene) | Keep |
| Help users recover from errors | Right-click > Reset brings back the first tool order | Keep |
| Help and documentation | Workspace hints in tab tooltips and the status bar | Keep |

Contrast: no new colours.

**Milestone U3: full menus, floating shelf, live cook preview (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | While a cook runs, a badge over the viewport says "Live preview · cooking 29 / 110" and frames appear as they finish | Keep |
| Match with the real world | Menus follow Blender's order (File Edit Add Object Select View, then Simulate Render) with Blender's keys (Shift+A, H, Alt+H, Alt+A, F12) | Keep |
| User control and freedom | Every menu tears off (dotted line on top) into a floating palette; the shelf tears off into its own window and back, and can be hidden (View > Shelf brings it back, the choice is kept) | Keep |
| Consistency and standards | Shelf tools and menu items call the same actions as the header buttons and keys; Jump to Start and Start Screen no longer share one action | Keep |
| Error prevention | A shortcut test fails if one key is bound twice; Render Flipbook says what to do when nothing is cooked yet | Keep |
| Recognition over recall | Each menu item shows its key; shelf tools show icon, name and a tooltip with the key | Keep |
| Flexibility and efficiency | Drag the Box tool onto the floor to drop a box where you point (Houdini shelf style); Select Next/Previous steps through objects | Reorderable and saved shelves come in U4 |
| Aesthetic and minimalist design | Below about 1300 px the menus fold into one ☰ button before the workspace tabs fold | Keep |
| Help users recover from errors | Hide is undone by Show Hidden (Alt+H); Stop in the shelf and Esc both cancel a cook and keep the cooked frames | Keep |
| Help and documentation | Tooltips on every shelf tool; this section | Keep |

Contrast: no new text colours (the cook badge uses `text` on a near-black panel and `state.cooking` for the dot); `tests/app/test_design_system.py` passes unchanged.

**Milestone U2: start screen, headers that fit (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | The start screen shows live checks of the PC (GPU, missing tools) with a fix button | Keep |
| Match with the real world | Templates are named after shots ("Dam break"), recent scenes show a picture of the view | Keep |
| User control and freedom | Esc, a click outside or any choice closes the start screen; "Show at startup" turns it off; Help > Start Screen brings it back | Keep |
| Consistency and standards | Blender-style splash over the window; folded groups keep the same icons in the "more" menu | Keep |
| Error prevention | Missing recent files are shown greyed out with "(missing)" instead of failing on click | Keep |
| Recognition over recall | The status bar shows what each mouse button and key does in the area under the mouse | Keep |
| Flexibility and efficiency | "I mostly work with…" opens the right workspace every time | Keep |
| Aesthetic and minimalist design | At 1366 px nothing overlaps; narrower windows fold the search text, the scene name, then the tabs into one workspace button; area headers fold groups into a "more" menu, so the central area can shrink to about 360 px (room for the Cloth pattern column) | Keep |
| Help users recover from errors | A check that cannot run says so instead of hiding | Keep |
| Help and documentation | Learn links on the start screen (quick start, AI agents as an option, this page) | Write a real quick-start page (logged) |

Contrast: new tokens `text.link` (#8fb3ff) and `bg.card` (#262626) are in the contrast tests; every text colour passes AA on `bg.card`.

**Milestone U1: film viewport (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | The header shows which shading is on (checked button); a notice confirms a switch | Keep; the live cooking preview badge comes with U2 |
| Match with the real world | Water now looks like water (refraction, depth colour, reflections); shadows ground the boxes on the floor | Keep |
| User control and freedom | Shading changes are one click or Z, and kept between sessions; Debug is never more than one step away | Keep |
| Consistency and standards | Same three-button group and icons as Blender's shading buttons; Z as in Blender | Keep |
| Error prevention | Lit falls back to Solid on GPUs without float targets instead of drawing black | Keep |
| Recognition over recall | Tooltips say what each mode is for, not just its name | Keep |
| Flexibility and efficiency | Z menu, header buttons and palette all reach it | Remappable keys still to do |
| Aesthetic and minimalist design | The wire tank became glass; the debug colours left the default view | Liquid rims seen edge-on still show sphere steps at high zoom: add curvature-flow smoothing (logged) |
| Help users recover from errors | A GPU without float targets gets a working Solid view | Show the reason in the status bar (logged) |
| Help and documentation | This section and the shading tooltips | Keep |

Contrast: no new text colours; `tests/app/test_design_system.py` passes unchanged.

**Milestone 1: first window + GPU viewport (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Frame, time, cached range, ms per frame and device are always shown. Cooking has no progress bar yet | Add a cook progress bar with cancel to the timeline |
| Match with the real world | Units are shown on every field (m, kg/m³, m/s) | Keep |
| User control and freedom | No undo yet; edits rebuild from frame 0 | Command-level undo/redo (planned in the command API) |
| Consistency and standards | Solver colours match between the outliner, badges and viewport; layout follows DCC conventions | Keep |
| Error prevention | Fields accept impossible values (negative density) | Add per-parameter ranges in the parameter schema |
| Recognition over recall | The command palette is a placeholder | Build the palette (Ctrl+K) with fuzzy search |
| Flexibility and efficiency | Shortcuts exist for play, step and reset; there are no saved layouts | Add layout presets and remappable hotkeys |
| Aesthetic and minimalist design | The viewport dominates and panels are quiet. The empty space under the parameters is wasted | Fill it with per-object sections (materials, coupling) as they arrive |
| Help users recover from errors | Errors show in the status bar and the Activity log | Add inline field errors |
| Help and documentation | Tooltips on the timeline only | Tooltips on every control, and a link to the docs from each node |

**Milestone 3: rich timeline and Blender-based look (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Per-solver cache lanes, cooking overlay, playback fps, job progress in the status bar | Keep |
| Match with the real world | Layout and controls match Blender, which most artists already know | Keep |
| User control and freedom | Undo covers markers and scene settings too; Ctrl+Space maximize is reversible | Keep |
| Consistency and standards | One icon set, one selection colour, Blender's shortcuts where they exist (Space, Ctrl+Space, Shift+arrows, M) | Keep |
| Error prevention | Start/end fields are clamped; impossible ranges are corrected | Keep |
| Recognition over recall | Menus (File, Edit, Presets, Window, Help) list every command with its shortcut | Keep |
| Flexibility and efficiency | Workspaces, palette, menus and shortcuts reach the same actions | Remappable hotkeys still to do |
| Aesthetic and minimalist design | Tool shelf added with Select (W), Move (G), Add box (Shift+A) and Delete (X); pin and cut join with cloth and destruction | Done for current solvers |
| Help users recover from errors | Refused edits leave the scene untouched | Inline field errors next |
| Help and documentation | Tooltips on every control and menu item | Docs links from nodes later |

**Milestone 2: workspaces, presets, palette, undo, cooking (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Cooks show "Cooking n / N" with a progress bar; undo, redo and cancel confirm in the status bar for 5 s | Keep; per-solver cache bars come with the rich timeline |
| Match with the real world | Fields show units; limits are in real units (density above 0 kg/m³, spacing 5 mm to 1 m) | Keep |
| User control and freedom | Every scene edit is undoable (Ctrl+Z / Ctrl+Shift+Z), from the UI or an agent; cooks can be cancelled | Fixed |
| Consistency and standards | Shortcuts follow DCC habits: Space, F, Home, Ctrl+K, Esc, Ctrl+Z | Keep |
| Error prevention | The engine refuses values outside each parameter's limits and keeps fluid corners ordered; fields cannot be typed past them | Fixed; inline field errors next |
| Recognition over recall | The palette lists every action with its shortcut and category | Fixed |
| Flexibility and efficiency | Drag any number to scrub it (Shift for fine); workspaces keep your own panel layout | Remappable hotkeys still to do |
| Aesthetic and minimalist design | The rails use short text labels | Replace with drawn icons in milestone 3 |
| Help users recover from errors | Refused edits leave the scene and undo history untouched | Keep |
| Help and documentation | Every parameter has a help tooltip with its limits; rails and chips have tooltips | Docs links from nodes later |

## Engineering rules

- The UI only calls the command API. No widget reaches into solver internals.
- The UI thread never waits on the GPU or a cook; results arrive by signals.
- Every UI action is a command, so undo/redo, scripting, macros and MCP all share one history.
- Layouts, hotkeys and themes are plain files so they can be versioned and shared.
- Screenshots of key screens are part of the test suite, so visual regressions are caught like bugs.

## References for study

Study the interaction patterns of studio tools (node editors, parameter panels, timelines) and modern design tools for polish, then design our own. Do not copy any product's layout, icons or artwork.
