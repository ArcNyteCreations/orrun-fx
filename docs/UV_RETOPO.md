# UV seams and checks, Retopo mode

Built in the modeling build (docs/plans/modeling-build.md, part F). Code: `src/orrunfx/unified/uv.py`,
`unified/retopo.py`, `core/retopo_nodes.py`, `fields/retopo_commands.py`, `app/draw_modes.py`. Tests:
`tests/unified/test_uv_retopo.py`, `tests/app/test_modeling_modes.py`.

## UVs

Field Quad Remesh unwraps its quads (F6): seams on sharp edges and shape boundaries, plus **your seams** (`seams`,
lines on the surface; `uv_seam_add`, `uv_seams_clear`). `field_export(..., seams=...)` takes them too.
**`uv_report(node)`** checks a layout: `uv_stretch_ok` (share of the area within the stretch limit), `uv_charts`,
`fill` (share of the unit square covered) and `overlap` (share of covered texels two charts both cover; must be 0).

In the app, Retopo mode's **UV Layout** button (or U) shows the Field Quad Remesh's charts in the unit square with
the report in words.

## Retopo mode

On the mode row. With a field shown, Retopo mode adds a **Field Retopo** node on it (the field stays shown; the cage
is drawn over it) and you draw quads on the surface:

| Input | Does |
| --- | --- |
| Four clicks | a quad through them (a corner within a few pixels of a cage vertex reuses it) |
| Drag a corner | move it on the surface |
| X / Delete | delete the face under the cursor |
| R | relax the cage on the surface |
| M | mirror across X (on / off) |
| O / Shift+O | radial copies: off, 3, 4, 5, 6, 8, 12, 16 / the axis they turn round |
| U | the UV layout box |
| Backspace / Esc | drop the last corner / all pending corners |
| Tab | back to Object mode |

**Radial** draws one wedge and repeats it round an axis through the origin (after the mirror). Where a wedge's open
border comes within 1 % of the object of the next copy's border, the two are brought together, so the whole cage is
closed there; draw the wedge's two borders one step of the turn apart. `retopo_edit(op="radial", count=, axis=)` takes any
count up to 64.

The Retopo box adds Merge (corners closer than 1 % of the object), Clear and Export OBJ. The cage stays on the
surface when the field changes upstream (the node projects it when it cooks).

## For agents

Group `retopo` (docs/AGENTS.md): `retopo_new`, `retopo_edit` (ops quad, extend, move, delete, relax, merge, mirror,
radial, clear), `retopo_export` (.obj keeps quads, .gltf triangles), `uv_seam_add`, `uv_seams_clear`, `uv_report`.
