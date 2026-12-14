# Edit mode on fields (M1)

Hands-on modelling without the agent: pick faces, edges, corners and parts of a field model and edit them with
Blender's keys. Every edit lands as one op in a **Field Edit** node, aimed at a named feature
(docs/FIELD_MODELING.md, "Feature names"), so it re-applies whenever anything upstream changes. Plan and mockups:
the hands-on modelling design doc (decisions section) and `judges/2026-12-14/hands-on-modeling/` in the project
files.

## Modes

Object, Edit, Sculpt and Rig sit as one latched row in the top arm. **Tab** toggles Edit mode on the displayed
field, **Ctrl+Tab** opens the mode pie at the mouse. Sculpt stays clickable and says it is being built
(M3); Rig is live (docs/RIG_MODE.md). In Edit mode the window wears an orange mode frame, the bottom arm shows the mode word and the chip
names the selection ("2 edges of hull"), and the edit box shows the selection, its live readouts and the op list.

## Selecting

| Select | Keys |
| --- | --- |
| Vertex, Edge, Face, Part | 1, 2, 3, 4 |
| Pick, add, remove | click, Shift+click, Ctrl+click |
| Loop, ring | Alt+click, Ctrl+Alt+click |
| Box, lasso, paint | drag (B box; W cycles box, lasso, paint; C paint; Ctrl+wheel paint size; Esc ends) |
| All, none | A, Alt+A |
| Grow, shrink | Ctrl+=, Ctrl+- |
| Similar (normal, area, length, owner) | Shift+G |
| Linked under the mouse, linked | L, Ctrl+L |
| Hide, hide others, unhide | H, Shift+H, Alt+H |
| X-ray (pick through) | Alt+Z |

Selected elements are **Blender orange** `#FF6200` (token `edit.select`), filled, with a dark keyline; the hover
is a dashed outline. Blender's own `#FF8500` sits 0.056 OKLab from the Gamma latch amber `#FF9F2E`, too close to
tell apart, so the hue moved 2° towards red: 0.125 from amber and far from signal cyan (tested in
`tests/app/test_edit_mode.py`). State is never colour alone: selected faces also carry a centre dot, edges end
ticks, parts corner brackets.

## Tools

| Tool | Keys | Works on | Notes |
| --- | --- | --- | --- |
| Move | G, then X / Y / Z, a typed number, Enter | faces (along the normal), parts | corners and edges need the poly cage (M2): the refusal says so |
| Edge Slide | G G on a loop cut's edge | loop cuts | slides the cut (-1..1) |
| Rotate, Scale | R, S (axis keys, typed degrees or factor) | parts | pivot pie: `.` (median, each part, 3D cursor) |
| Extrude | E, typed mm | faces | negative depth cuts a pocket; extruding the face an inset made deepens that op |
| Inset | I, typed mm | flat faces | the new face is selected, ready for E |
| Bevel | Ctrl+B, typed radius; wheel segments; Shift+wheel curve shape; C cycles Round, Chamfer, Smooth, Curve | edges | segments 0 = exact |
| Loop Cut | Ctrl+R, aim by hover (or the selected edge), wheel count, Enter places, Enter or click keeps centred | box edges | |
| Rip, Grid Fill, Delete | V, F, X / Del | seams, cutter holes, parts | |
| Snap pie | Shift+S | | increment, vertex, edge, face; Ctrl flips snapping while dragging, Shift fine |

Units are millimetres for lengths and degrees for angles. Esc or right-click cancels; Enter, Space or click
confirms.

## Pen

A tablet works as the mouse. Paint select follows the pen; the **eraser end** removes from the selection (as
Ctrl does). The pen's side button is the right button (cancel a tool). Every target stays at least 32 px, and
text never drops under 12 px at any UI scale.

## The edit box

- **Title**: what is selected. **Readouts** (signal cyan, the only cyan in the box: live values): wall thickness
  under a face, inside-corner stress factor (Kt = 1 + 2√(h/ρ), capped at 6; a fillet lowers it), edge length,
  part size.
- **The active op**: its value as a scrub field and **Key** (keys the value at the current frame; the node
  recooks per frame while any op has keys).
- **The op list**: every op with its state as a glyph and a word: ✓ ok, ↷ moved, ✕ red, ⊘ blocked, – off,
  ↶ rolled back. Right-click a row to repair it (rebind to the nearest feature, disable, move, roll back from
  here, insert the next op here, remove).
- **Expand** splits the op list into one Field Edit node per op; **Collapse** joins a chain back into one.

## For agents

The same ops, through the `edit` group: `field_pick`, `field_select`, `field_features`, `field_measure`,
`field_edit_op`, `field_edit_ops`, `field_edit_set`, `field_edit_repair`, `field_edit_key`, `field_edit_expand`,
`field_edit_collapse`.

```
field_edit_op(node="hull", op="inset", target="hull.+z", value=0.0, thickness=0.006)   # makes hull_edit
field_edit_op(node="hull_edit", op="extrude", target="hull_edit:1.+z", value=-0.004)
field_edit_op(node="hull_edit", op="bevel", target=["hull.+z|hull.-x", "hull.+z|hull.-y"], value=0.002,
              profile="chamfer")                                                       # one undo step
field_edit_ops(node="hull_edit")   # ops, states, counts, the node's one-line story
```

## Known limits (M1)

- Ops apply in order: a bevel made before a later rotate of the same part does not follow the rotation.
- Moving corners and edges, and edits primitives cannot express, wait for the poly cage (M2); the refusal says so.
- Loop cuts split boxes only.
