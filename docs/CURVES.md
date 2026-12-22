# Curves: Field Splines, sweeps and Curve mode

Built in the modeling build (docs/plans/modeling-build.md, part C). Code: `src/orrunfx/fields/curves.py` (control
points, handles, evaluation, edits), `splatchar/model/sweep.py` (the swept distance field),
`core/curve_nodes.py`, `fields/curve_commands.py`, `app/draw_modes.py` (Curve mode); NURBS (second round,
docs/plans/modeling-round-two.md): `splatchar/model/nurbs.py`, `core/nurbs_nodes.py`, `fields/nurbs_surface.py`. Tests:
`tests/unified/test_field_splines.py`, `tests/unified/test_nurbs.py`, `tests/app/test_modeling_modes.py`.

## Field Spline

A curve of control points, each with a position, left and right handles (auto, vector, aligned or free), a radius
and a tilt. `type` bezier (de Casteljau), poly or nurbs; `cyclic` closes it; `resolution` samples per segment. It is swept
into a field: `profile` circle (`radius`), rect (`width`, `height`, `round`) or a custom polygon (`shape`), with
`taper` (radius at the end as a share of the start), `twist` (degrees along the length) and `caps` round or flat.
The sweep's distance is the union over the nearby segments with a continuous floor, so it stays a distance bound
where the curve bends tighter than its radius.

**NURBS** curves are pulled toward their points, each by its `weight`. `order` 2 to 6 says how many points shape a
stretch; `knots` endpoint (starts and ends on the end points), uniform, or custom with a `knot_vector`. Radius and tilt
follow the same curve. Nine points with weights 1 and sqrt(1/2) make an exact circle. Subdividing inserts knots, so the
shape is kept exactly (and the knots become custom); adding or deleting a point goes back to endpoint knots. A closed
NURBS curve has to be opened before it can be subdivided.

The older **Field Curve** node (tubes along geometry lines) is unchanged.

**Field Curve Deform** bends a field along a Field Spline (or a polyline field): the field's X axis follows the curve.

## Field NURBS Surface

A `shape` (sheet, tube, sphere, torus, or custom: its own `net` of points and weights) with a `thickness`; a surface that
closes on itself can be solid (thickness 0). The distance is to the surface itself, by Newton steps to its closest
point, not to a mesh of it: sphere, tube and torus are exact. On very uneven nets (weights ten times apart) about one
point in 40,000 can find the second nearest place instead. Points that lie on one another (a sphere's poles, a seam)
are edited together, so a closed surface stays closed, though it can get a crease there. Not built: trimmed surfaces,
and STEP, IGES or 3DM files.

## Curve mode

On the mode row (Object, Edit, Sculpt, Rig, Curve, Retopo). With a Field Spline shown, Curve mode edits it; with any
other field shown, two clicks start a new curve on that field's surface (or on the plane facing the view).

| Input | Does |
| --- | --- |
| Click | add a point after the picked end (on the surface, else on the view plane) |
| Drag a point / handle | move it (a handle drag makes the handles aligned) |
| E | extrude a point at the cursor from the picked end |
| S | subdivide between the picked points (shape kept) |
| X / Delete | delete the picked points |
| C | close or open the curve |
| V | cycle the handle type (Shift+V backward) |
| R | reverse the direction |
| T | next type: Bezier, poly, NURBS (Shift+T backward) |
| W / Shift+W | NURBS: the picked points pull harder / softer (each by its own weight, so a circle stays one) |
| A | pick all or none |
| Tab | back to Object mode |

With a **Field NURBS Surface** shown, Curve mode edits its control net: drag a point, W and Shift+W for its weight, S
for one more row of points after the picked one (Shift+S the other way), A for all. The first edit of a preset turns it
into a custom net.

The Curve box has the same actions as buttons, plus Snap (the picked points onto the field the mode started on).

## For agents

Group `curves` (docs/AGENTS.md): `curve_new`, `curve_edit` (ops add, extrude, move, subdivide, delete, cyclic,
handle, reverse, snap, draw (a freehand stroke fitted within a tolerance), set (radius, tilt, weight), type) and
`curve_points`; `nurbs_new`, `nurbs_edit` (ops move, weight, insert) and `nurbs_points` for surfaces.

## Speed

Per million points on the 4-CPU box, compiled core (numpy): a round sweep 0.34 s (3.5 s), a rectangular one 0.72 s
(10 s), a NURBS sphere 4.5 s (about 440 s).
