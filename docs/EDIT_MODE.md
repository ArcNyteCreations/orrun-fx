# Edit mode on fields (M1, M2 knife and opt-in poly cage)

Hands-on modelling without the agent: pick faces, edges, corners and parts of a field model and edit them with
Blender's keys. Every edit lands as one op in a **Edit Shape** node, aimed at a named feature
(docs/FIELD_MODELING.md, "Feature names"), so it re-applies whenever anything upstream changes. Plan and mockups:
the hands-on modelling design doc (decisions section) and `judges/2026-12-14/hands-on-modeling/` in the project
files.

## Modes

Object, Edit, Sculpt and Rig sit as one latched row in the top arm. **Tab** toggles Edit mode on the displayed
field, **Ctrl+Tab** opens the mode pie at the mouse. Sculpt mode is docs/SCULPT_MODE.md (M3); Rig mode is
docs/RIG_MODE.md. In Edit mode the window wears an orange mode frame, the bottom arm shows the mode word and the chip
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
| Move | G, then X / Y / Z, a typed number, Enter | faces (along the normal), parts; on a cage also edges, corners | edges and corners need Convert to Cage first |
| Edge Slide | G G on an edge | loop cuts, cage edge loops | slides the cut (-1..1); on a cage, Ctrl+E pie too |
| Rotate, Scale | R, S (axis keys, typed degrees or factor) | parts; on a cage also faces, edges, corners | R on the outer face of an extrude tilts the block it made (a grip's rake); pivot pie: `.` |
| Proportional | O on/off, Shift+O falloff curve; wheel or Page Up/Down sets the size while moving | cage faces, edges, corners | smooth, sphere, root, sharp, linear, constant |
| Extrude | E, typed length (0.02, 5mm, 5cm) | faces | negative depth cuts a pocket; extruding the face an inset made deepens that op |
| Inset | I, typed length; O goes outwards (Outset) | flat faces | the new face is selected, ready for E |
| Bevel | Ctrl+B, typed radius; wheel segments; Shift+wheel curve shape; C cycles Round, Chamfer, Smooth, Curve (the next bevel keeps it) | field edges | segments 0 = exact; a cage edge softens by crease weight instead |
| Loop Cut | Ctrl+R, aim by hover (or the selected edge), wheel count, Enter places, Enter or click keeps centred | box edges | |
| Knife | K, click on a flat face: back on the first point closes a loop and cuts, Enter cuts an edge-to-edge line; Backspace drops a point | box faces, knife caps; on a cage, click corners and edges | the cut-out region becomes its own part (`<op id>`, caps `+z`/`-z`, sides `s0`...) whose cap comes selected: E, G, I, Ctrl+B work on it |
| Bridge Faces | Ctrl+E, 1 | two cage faces with the same corner count | inset both first: a tunnel or handle |
| Crease | Shift+E, typed 0..1 | cage edges | 0 smooth, 1 sharp; weights between are semi-sharp (DeRose) |
| Merge | M: At Center, At First, At Last, By Distance | corners, edges, faces; a part for By Distance | |
| Dissolve | Ctrl+X, or X on a cage element | corners, edges, faces | the cage stays closed: X dissolves instead of deleting |
| Spin | Alt+E, 2; typed degrees, wheel steps, X / Y / Z axis | one cage face | turns about the face's side nearest the cursor |
| Convert to Cage | Alt+E, 3 | parts | box, cylinder, cone, sphere, capsule, torus |
| Rip, Fill Hole, Delete | V, F, X / Del | seams, cutter holes, parts | |
| Snap pie | Shift+S | | increment, vertex, edge, face; Ctrl flips snapping while dragging, Shift fine |

Typed lengths are metres, as in the sidebar; 5mm and 5cm work too. Angles are degrees. Esc or right-click cancels; Enter,
Space or click confirms.

## Field edits first, the poly cage on request (M2)

Hard-surface parts are modelled with field edits (push a face, inset, extrude, bevel, loop cut, knife), typed in
millimetres, and stay parametric primitives: exact, named and fast. That was the judges' call after trying both
(project files `orrun-fx/judges/2026-12-14/hands-on/cage/CAGE_VERDICT.md`).

The **knife** cuts a flat face along a line of clicks. A closed loop fences off a region; an open line from edge
to edge splits off the smaller side. The region becomes a prism standing in a matching hole through the part, so
its cap is a face like any other: push it in for a pocket or a port, out for a boss, inset, extrude or bevel it.
The rest of the face keeps its name. While you click, every point stays on the face with a line to the cursor, and
the region about to be cut out is filled: what Enter cuts for an open line (its ends carried on to the face's edges),
or the loop once the cursor is back on the ringed first point. If that path can't cut, the tag says why.

A **cage** is the opt-in tool for free-form shapes with no named face to grab (a tapered grip, a blend between
parts): a polygon cage smoothed three times (Catmull-Clark) with per-edge crease weights, whose distance field is
exact to the smoothed surface, box-modelled as in Blender.

- **Nothing becomes a cage by itself.** An edit a primitive can't express (moving a corner or an edge, a crease)
  is refused with "Convert to Cage first". **Convert to Cage** (Alt+E 3, the search palette, or `field_edit_op` op `cage`)
  turns the selected primitives into cages in one undo step: the part keeps its name and node id, the op list
  shows a `cage` row, and **Back to Parametric** in the edit box turns it off later (ops that need the cage then
  show as blocked).
- A converted box is clean (8 corners, 6 faces) with every edge creased, so it stays a box until softened with a
  crease weight (Shift+E); rounded boxes and cylinders are exact (a sharp cage plus a rounding radius).
- The viewport draws a cage's own subdivided surface, creases sharp, not a meshed preview of its field.
- **Names.** Faces a primitive had keep their names (`hull.+z`); faces an op makes are `hull.<op id>#k`
  (`hull.hull_edit:4#2`), and `hull.hull_edit:4` names them all. Edges are `face|face`, corners the faces that
  meet there. An extrude or inset keeps the target's name on the moved face, so E after I needs no reselect.
- **Convert to Cage** on a field with no primitive in it (palette or agent `field_to_cage`): F6 remeshes it to
  quads and fits a cage to it. **Import Cage (OBJ)** (`field_cage_import`) brings a low-poly mesh in as a cage; OBJ groups name
  its faces.
- **Export Textured Mesh** (File > Export > Selected Object, Textured, or agent `field_export`) writes the displayed field as
  clean quads with UVs (the F6 remesher) and its surface tiles baked to maps: base colour + opacity, ORM, a
  tangent-space normal map, emission, coat weight and a 16-bit height map, as one glTF 2.0 (KHR_materials_*), a
  USD file (UsdPreviewSurface plus the OpenPBR shader) and an OpenPBR MaterialX file side by side
  (`unified/texture_export.py`). A field without tiles exports its shape and the material's constants.
- **Import Textured Prop** (File menu, palette or agent `field_import`) brings a glTF, GLB, USD, FBX or Alembic prop in as a **Import Model**
  node: its shape is the exact distance to its triangles, its base colour, roughness + metal, occlusion and normal
  maps become surface tiles that Rendered shades with (also when the prop is moved or joined to other imports; a cut
  or blend shows the display colour for now). The first import of a file bakes it, later ones open the cache.
  Pieces with **no inside of their own** are read so that they have one (`unified/mesh_repair.py`), or their field grows stalks and
  sheets past their open edges: open caps only a few cells across (bolt heads) are closed, inside-out pieces turned, and
  single sheets read as plates about 2 bake cells thick behind their face. The import says what it repaired; the file isn't changed. Closed meshes stay solid.
- The **Cage** node takes a cage as JSON or from mesh geometry (crease edges in the point group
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
- **Split Into Nodes** splits the op list into one Edit Shape node per op; **Collapse** joins a chain back into one.

## For agents

The same ops, through the `edit` group: `field_pick`, `field_select`, `field_features`, `field_measure`,
`field_edit_op`, `field_edit_ops`, `field_edit_set`, `field_edit_repair`, `field_edit_key`, `field_edit_expand`,
`field_edit_collapse`, `field_to_cage`, `field_cage_import`, `field_import`, `field_export`.

```
field_edit_op(node="hull", op="inset", target="hull.+z", value=0.0, thickness=0.006)   # makes hull_edit
field_edit_op(node="hull_edit", op="extrude", target="hull_edit:1.+z", value=-0.004)
field_edit_op(node="hull_edit", op="bevel", target=["hull.+z|hull.-x", "hull.+z|hull.-y"], value=0.002,
              profile="chamfer")                                                       # one undo step
field_edit_ops(node="hull_edit")   # ops, states, counts, the node's one-line story
field_edit_op(node="hull", op="knife", target="hull.+y",                          # a closed loop: a port
              path=[[0.02, 0.015, 0.03], [0.05, 0.015, 0.03], [0.05, 0.015, 0.045], [0.02, 0.015, 0.03]])
field_edit_op(node="hull_edit", op="cage", target="hull")                            # opt-in: a clean cage
field_edit_op(node="hull_edit", op="move", target="hull.+x+y+z", value=[0, 0, 0.01])
field_edit_op(node="hull_edit", op="knife", target="hull.+z|hull.-y",
              path=[{"at": "hull.+z|hull.-y", "t": 0.25}, {"at": "hull.+y|hull.+z", "t": 0.75}])
field_edit_op(node="hull_edit", op="crease", target=["hull.+x|hull.+z", "hull.-x|hull.+z"], value=0.6)  # one op
```

## Known limits (M1)

- Ops apply in order: a bevel made before a later rotate of the same part does not follow the rotation.
- Loop cuts on a primitive box split it into boxes; on a cage they cut a real edge loop.
- A cage edge softens by crease weight (Shift+E) or a loop cut beside it, not a bevel.
- The knife cuts box faces and the caps of earlier knife cuts (a loop there); edges of a box that a knife line
  crosses keep their names, so bevel them before cutting across them.
- The exit test (tests/app/test_edit_parts.py) models a handgun receiver and a sci-fi crate with field edits at
  200 % in no more inputs than Blender 5.3 needs for the same hard-surface parts, and both stay primitives.
