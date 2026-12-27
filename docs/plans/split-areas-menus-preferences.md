# Split areas, right-click menus, Preferences, pop-up windows

Arc, 2026-12-26: split windows; right-click menus that are not overfull and know what was clicked; a preferences window; pop-up
windows that look good. The whole of it is one pull request, on top of `claude/project-thread-o2tm0x`.

## Goal

A person who knows Blender can do a detailed job here with several views and editors open side by side, right-click anything and
see a short menu about that thing, change every setting of the app in one window, and never meet a pop-up that looks like another
program.

## 1. Right-click menus (`app/context_menus.py`)

One place builds every right-click menu from what was clicked. A menu has a title row (icon, name), at most 14 rows, what
is only true for that kind of thing first, then what is common, then Delete, and last **All Object Actions**, the full Object menu, so
nothing can be done only by a menu that is now shorter. Typing a letter still searches everything. A row that cannot work now is
left out, not greyed, unless its place teaches something.

| Clicked | Its own rows | Blender 4.0 |
|---|---|---|
| Shape | Edit Mode, Sculpt, Paint, Material; Cut Hole With and Join With when there is another shape | Shade, Convert, Set Origin |
| Person | Pose, Edit Person, Save Pose, Clothes and hair | Pose Mode is elsewhere |
| Lamp | Power, Size or Angle, Colour, Aim at, On/Off | Adjust Light Power, Radius, Angle, Spot Size, Blend |
| Camera | Look Through, Use for the Shot, Camera to View, Focal Length, Focus Here | Set Active Camera, Focal Length, DOF distance and pick |
| Simulated thing, force | Its settings, Bake | none |
| Several | Join, Parent, Group, Align with the pivot | Join, Parent, Move to Collection |
| Empty spot | Add, Paste, Select All, view and shading, Frame All | Add, Paste |
| Edit mode: corner, edge, face, part | Only the tools that take what is selected | Vertex, Edge and Face menus |
| Pose: a control | Key, Mirror, Reset, Hold | Insert Keyframe, Copy/Paste Pose, Breakdown |
| Node, several nodes, wire, empty network | see the editor | NODE_MT_context_menu |
| List row | the menu of what the row is; the same one as in the view | OUTLINER_MT_object |

## 2. Preferences (`app/preferences_window.py`)

Ctrl+, and Edit > Preferences. The sections on the left, the settings of one section on the right, a search over all of them, a
changed mark and Reset on every setting, Reset Section, Load Factory Preferences, Import, Export, Save Preferences when auto-save is
off. The model (`prefs.py`) and its appliers exist already; the window draws every setting from that list, so a new one needs no
window code. Keymap: every key by editor, searchable, click a key and press the new one, a clash is named and refused, one row or all
back. Components: what is installed, and the setup window. Themes: preset, appearance, own colours with a swatch each.

Blender 4.0's settings, all read. What applies here and was missing is added with an applier: smooth view time, orbit method and
rotate angle, auto perspective, orbit around selection, zoom style, emulate numpad, invert wheel, drag threshold, view name and
object info, navigation gizmo size and handle size, statistics in the status bar, new-key options (only needed, visual, available),
new objects enter Edit Mode, save prompt, auto-save minutes, temporary folder, menus open on mouse over, region text. Each one
is added only once it does something; those left out are named in `docs/PREFERENCES.md` with the reason (Grease Pencil, VSE,
translation, NDOF hardware we can't test, legacy OpenGL limits).

## 3. Pop-up windows (`app/stage/dialogs.py`)

One frame for every pop-up: the glass body and rim of the sidebar, a title row with an icon, a close button and a drag area, one line that says
what will happen, the content, and a footer with one filled main button, the others plain, and a red one for what can't be undone.
Enter does the main one, Esc closes. Message boxes, name boxes and colour pickers go through it (`ask_name`, `ask_number`,
`confirm`, `tell`), so none is a plain system box. File pickers stay the system's own, as in every other program.

## 4. Split areas

Arc picked A, 2026-12-26, 9:33 AM Pacific: the two Ls stay, and the view and the bottom panel split inside them (drawings: project files
`orrun-fx/ui/mockups/v6-split-areas/a-*.png`). The top bar, tool strip and sidebar keep their places. An area is a view or an editor
with its own header and type picker; drag a corner to split or join, drag a border to resize, right-click a border for Split, Join and Swap,
Ctrl+Space fills the window with one; each workspace has its own default areas and keeps the person's. One view widget draws all the
views as panes (never one GPU view per area), and every mode works in the pane under the mouse.

## 5. Orthographic views

Blender's front, side and top views have no perspective; ours had. Added 2026-12-26: Numpad 5, Auto Perspective (on, as in Blender), Quad
View's sides, saved views, and renders of the free view. Done when a clicked point, the drawn picture, the sculpt gestures and a render
agree on where a point is (`tests/app/test_ortho_view.py`).

## Out of scope

Muscle and bone tools (thread "Build the full control rig"), new editors, layouts saved by older versions.

## Done when

- Every row of the table opens its own menu in the real app, none has over 14 rows, and each row in them does its job (test).
- Every setting in `prefs.SETTINGS` has a control in the window, changes live, resets and survives a restart (test).
- No `QMessageBox` or `QInputDialog` is made outside `stage/dialogs.py` (test), and pictures of every pop-up show one style.
- Two views and two editors can be open at once, split, joined, swapped and resized by mouse, and Edit, Sculpt, Paint and Rig work in
  either view (test and real-app pictures).
- UI monkey has the new actions; `docs/UI_DESIGN.md` and `docs/PREFERENCES.md` say what is there.
