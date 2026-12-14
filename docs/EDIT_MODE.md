# Edit mode on fields (M1, M2 poly cage)

Hands-on modelling without the agent: pick faces, edges, corners and parts of a field model and edit them with
Blender's keys. Every edit lands as one op in a **Field Edit** node, aimed at a named feature
(docs/FIELD_MODELING.md, "Feature names"), so it re-applies whenever anything upstream changes. Plan and mockups:
the hands-on modelling design doc (decisions section) and `judges/2026-12-14/hands-on-modeling/` in the project
files.

## Modes

Object, Edit, Sculpt and Rig sit as one latched row in the top arm. **Tab** toggles Edit mode on the displayed
field, **Ctrl+Tab** opens the mode pie at the mouse. Sculpt and Rig stay clickable and say they are being built
(M3, R1). In Edit mode the window wears an orange mode frame, the bottom arm shows the mode word and the chip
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
| Move | G, then X / Y / Z, a typed number, Enter | faces (along the normal), edges, corners, parts | edges and corners turn the part into a poly cage |
| Edge Slide | G G on an edge | loop cuts, cage edge loops | slides the cut (-1..1); on a cage, Ctrl+E pie too |
| Rotate, Scale | R, S (axis keys, typed degrees or factor) | parts, faces, edges, corners | pivot pie: `.` (median, each part, 3D cursor) |
| Proportional | O on/off, Shift+O falloff curve; wheel or Page Up/Down sets the size while moving | cage faces, edges, corners | smooth, sphere, root, sharp, linear, constant |
| Extrude | E, typed mm | faces | negative depth cuts a pocket; extruding the face an inset made deepens that op |
| Inset | I, typed mm | flat faces | the new face is selected, ready for E |
| Bevel | Ctrl+B, typed radius; wheel segments; Shift+wheel curve shape; C cycles Round, Chamfer, Smooth, Curve | edges | segments 0 = exact |
| Loop Cut | Ctrl+R, aim by hover (or the selected edge), wheel count, Enter places, Enter or click keeps centred | box edges | |
| Knife | K, click corners and edges, Backspace drops a point, Enter cuts | cages (a primitive is promoted) | each step of the path stays on one face |
| Bridge Faces | Ctrl+E, 1 | two cage faces with the same corner count | inset both first: a tunnel or handle |
| Crease | Shift+E, typed 0..1 | cage edges | 0 smooth, 1 sharp; weights between are semi-sharp (DeRose) |
| Merge | M: At Center, At First, At Last, By Distance | corners, edges, faces; a part for By Distance | |
| Dissolve | Ctrl+X, or X on a cage element | corners, edges, faces | the cage stays closed: X dissolves instead of deleting |
| Spin | Alt+E, 2; typed degrees, wheel steps, X / Y / Z axis | one cage face | turns about the face's side nearest the cursor |
| Convert to Cage | Alt+E, 3 | parts | box, cylinder, cone, sphere, capsule, torus |
| Rip, Grid Fill, Delete | V, F, X / Del | seams, cutter holes, parts | |
| Snap pie | Shift+S | | increment, vertex, edge, face; Ctrl flips snapping while dragging, Shift fine |

Units are millimetres for lengths and degrees for angles. Esc or right-click cancels; Enter, Space or click
confirms.

## The poly cage (M2)

A **cage** is a field shape made of a quad-mostly polygon cage, smoothed three times (Catmull-Clark) with per-edge
crease weights; its distance field is exact to the smoothed surface. Box modelling works on it as in Blender.

- **Promotion is never silent.** An op a primitive can't express (moving a corner, a knife cut, a crease) turns
  the primitive into a cage first, in the same undo step: the part keeps its name and node id (rigs and other
  ops keep working), a toast says so, the op list shows a `cage` row, and the node's story says `cage: hull`.
  Ctrl+Z keeps the primitive; **Back to Parametric** in the edit box turns the cage op off later (ops that need
  the cage then show as blocked).
- A promoted box has every edge creased, so it stays a box until told otherwise; rounded boxes and cylinders
  are exact (a sharp cage plus a rounding radius).
- **Names.** Faces a primitive had keep their names (`hull.+z`); faces an op makes are `hull.<op id>#k`
  (`hull.hull_edit:4#2`), and `hull.hull_edit:4` names them all. Edges are `face|face`, corners the faces that
  meet there. An extrude or inset keeps the target's name on the moved face, so E after I needs no reselect.
- **Convert to Cage** from any field (palette or agent `field_to_cage`): F6 remeshes it to quads and fits a
  cage to it. **Import Cage (OBJ)** (`field_cage_import`) brings a low-poly mesh in as a cage; OBJ groups name
  its faces.
- The **Field Cage** node takes a cage as JSON or from mesh geometry (crease edges in the point group
  `crease`).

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
`field_edit_collapse`, `field_to_cage`, `field_cage_import`.

```
field_edit_op(node="hull", op="inset", target="hull.+z", value=0.0, thickness=0.006)   # makes hull_edit
field_edit_op(node="hull_edit", op="extrude", target="hull_edit:1.+z", value=-0.004)
field_edit_op(node="hull_edit", op="bevel", target=["hull.+z|hull.-x", "hull.+z|hull.-y"], value=0.002,
              profile="chamfer")                                                       # one undo step
field_edit_ops(node="hull_edit")   # ops, states, counts, the node's one-line story
field_edit_op(node="hull", op="move", target="hull.+x+y+z", value=[0, 0, 0.01])  # promoted: cage + move
field_edit_op(node="hull_edit", op="knife", target="hull.+z|hull.-y",
              path=[{"at": "hull.+z|hull.-y", "t": 0.25}, {"at": "hull.+y|hull.+z", "t": 0.75}])
field_edit_op(node="hull_edit", op="crease", target=["hull.+x|hull.+z", "hull.-x|hull.+z"], value=0.6)  # one op
```

## Known limits (M1)

- Ops apply in order: a bevel made before a later rotate of the same part does not follow the rotation.
- Loop cuts on a primitive box split it into boxes; on a cage they cut a real edge loop.
- A bevel on a cage takes one straight creased edge between flat faces; on curved edges use a crease weight.
- The exit test (tests/app/test_edit_cage.py) box-models a handgun receiver and a sci-fi crate at 200 % in no more
  inputs than Blender 5.3 with a Subdivision Surface modifier.
