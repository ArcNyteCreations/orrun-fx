# Two glass Ls and the basics

Owner 2026-12-23 23:02 UTC described the layout, saw the drawing, and 23:44 UTC said "Yes this plus basics". One PR.
The drawing: project files `orrun-fx/ui/mockups/v4-two-ls/two-ls-modeling.png`. The evidence (9 bot jobs, 10 judges):
`orrun-fx/judges/2026-12-23/whole-app/`. It replaces these parts of the Stage bible: the edit box and its x-ray line,
sideways labels, panels that float by default.

## Goal

Someone who knows Blender can make, name, colour, move, animate and render simple objects here without hunting. The
bots finished 2 of 9 jobs; missing or silent basics caused most of it.

## Part A: the layout

| Step | What | Check |
|---|---|---|
| A1 | Bottom right L: a thin bottom arm (Library, Nodes, Map, Timeline, playback, ruler, frame range) that thickens into the right sidebar as ONE piece of glass. Sidebar: object list over tabbed properties, a grip between them, always open, one key (N) hides it | The L is one path at 1366x768 to 3840x2160; list and properties are both visible with an object selected; N hides and shows |
| A2 | Top left L: workspaces along the top in whole words (Layout, Modeling, Sculpting, Texturing, Rigging, Animation, Simulation, World, Rendering); the current workspace's tools down the left as icons, the name and key on hover | No label is cut or shortened to a letter with the sidebar open; every icon has a tooltip and an accessible name |
| A3 | In the view, with no panel behind them: mode and view menus top left, orientation and snapping top centre, visibility, overlays and shading top right, the axis ball, zoom, pan, camera and perspective under it | Text and icons stay readable over a white, black and grey shot (contrast test) |
| A4 | Clicking an object opens no pop-up: its settings are in the sidebar. The edit box and its line are removed | A click on an object adds no widget over the view |

Every function that loses its old button keeps a home: this is a test over the list of today's actions, not a promise.

## Part B: the basics

| Step | What | Check |
|---|---|---|
| B1 | No silent keys: each key in the keymap acts, or says why it can't. Play never hangs on baked frames, baked frames play back | A test presses every live key on a selected object; bake then play shows different frames |
| B2 | One idea of "object" over scene objects and node results: name, list, select, show/hide (view and render apart) | Rename from the list, F2 and the header, undo restores; links, keys and settings follow the new name |
| B3 | More than one node result is shown at once, in the view and in the final picture. The display flag still means "the node I'm looking at" for old scenes | Two field shapes are both in the view and the render; an old scene's picture is unchanged |
| B4 | Move, rotate, scale (G, R, S with X, Y, Z and typed numbers), duplicate (Shift+D), and keys on any object. Physics is a choice on an object; a box that isn't simulated follows its keys | The bots' table and animation jobs as scripted tests that check the file |
| B5 | Colour and material on any object, the same in Lit, Rendered and the final picture | A red object is red in all three |
| B6 | One Collides switch that boxes, cloth and liquids obey | Cloth stays on a sphere; a box lands on one |
| B7 | Add and Ctrl+K offer Cube, Sphere, Cylinder, Cone, Torus, Plane as field shapes, placed on the ground, selected and shown. A Render button with progress and the finished file's place | Search "sphere", Enter: a visible selected sphere. Save As "cake" writes `cake.orrun` |

## Work in progress that needs a home here
Arc, 2026-12-23: "Take into account work thats in progress". Checked against each open PR's diff that day. These merge
before this one, so nothing they add may lose its place, and each row gets a test once its PR is on main.

| PR | What it adds to the UI | Home in the new layout |
|---|---|---|
| 670 cameras | Cameras panel (cameras, view options), render settings, anime look, several views side by side, Look Through / Lock / Takes | "Cameras" page in the sidebar's tab column, beside Render; the camera round button in the view looks through the camera; the camera's name in the view's text line; Render page takes the new settings; side-by-side views use `stage.shot_rect` |
| 670 object marks | marks and small per-object settings | Viewport Display on the Object page; overlays menu switches them |
| 672 fire | live controls of a ready-made fire | Object page, above the settings worked out from them |
| 648 destruction | Motion, Joints, Breaks Again, Rebar, Tearing sections; Join, Ground Fissure | sections of the Object page; actions stay in Object > Simulate and in search |
| 688 taps | Add > Taps and Drains; Fill, Pour, Drain from a field; key marks on switches | Add menu and search; Object > Simulate; the switch's key diamond in the sidebar row |
| 676 rocks | terrain rows, presets, Follow Camera | Build page and Add menu |
| 679 plants | Land and Plant modes with their boxes, map card drawing row, plant settings | both modes in the mode list; their boxes dock on the sidebar's Tool page like Sculpt's; plant settings on the Object page |
| 671 windows (on main) | Add > Windows | Add menu and search |

679's fold of the mode buttons is not needed: the modes are one list here. The app's name is read from one place, so the
rename to Orrastra (after this PR) is one edit. The village builder is not approved and gets no space reserved.

## Out of scope

New simulation, renderer or character features. The Orrastra rename. Other threads' open work (cameras, fire,
destruction, taps, rocks, plants): merged in as it lands, and its buttons get a home in the new layout.

## Rules

- Shipped nodes and the scene format don't change in place: new node versions or a migration, with an old file in
  `tests/data/scenes/`. The format number and API version are taken just before merging.
- Part A first in the code: open PRs are changing the files Part B needs.
- Speed: selecting an object fills the sidebar in the same frame budget as today's Lens (`check_speed`).

## Done when

1. Every check above is an automated test, and the app's existing tests pass.
2. The nine bot jobs are run again: table, crate, still picture, animation and cloth finish in our app.
3. Shots of the real app for Arc beside the drawing.
4. The scrap test the judges set (4 jobs, 5 runs each, both apps) is run and reported, whatever it says.
