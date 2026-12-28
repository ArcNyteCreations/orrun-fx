# Gray look, boxes, sliders and Blender's words

Goal: an interface that looks finished and reads like the tools artists know. Arc, 2026-12-27: gray in place of obsidian black; things that
belong together in a box with a soft shadow; drag sliders with a number that can be typed; group things as Blender and Houdini do; no field with
an odd name; a node shows the same details at every zoom, only smaller.

## Scope
1. The Stage's colours, panels, buttons, menus, fields and typeface (`docs/UI_DESIGN.md`, "Material"). Dark and Light. The old glass goes.
2. Every settings page and window in boxes; the Render page and the Properties in Blender's groups; menus in Blender's order.
3. Every label, choice, menu entry and tip checked against Blender's and Houdini's manuals. Keys, node types and commands keep their code names.
4. The node editor: one look at every zoom, at 50,000 nodes too.
5. A round of bots and judges on what the functions do and how well things are grouped, and its findings fixed.

## Out of scope
The layout (two Ls), the knife (its own thread), new features.

## Acceptance
- `test_gamma_appearance.py` (neutral grays, icons after a theme change), `test_gamma_materials.py` (panel, box, buttons), `test_slider_field.py`
  (drag, Esc, typing, boxes), `test_final_render.py` (the Render page applies at once, undo, refusal), `test_node_look.py` and
  `test_node_editor_scale.py` (same node at every zoom), `test_vk_panels.py` (panels in the Vulkan frame).
- Text is at least 4.5:1 in every theme (`CONTRAST_PAIRS`).
- Before and after pictures from the running app; Arc approved the look on 2026-12-27.
