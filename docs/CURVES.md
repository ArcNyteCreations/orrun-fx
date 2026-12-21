# Curves: Field Splines, sweeps and Curve mode

Built in the modeling build (docs/plans/modeling-build.md, part C). Code: `src/orrunfx/fields/curves.py` (control
points, handles, evaluation, edits), `splatchar/model/sweep.py` (the swept distance field),
`core/curve_nodes.py`, `fields/curve_commands.py`, `app/draw_modes.py` (Curve mode). Tests:
`tests/unified/test_field_splines.py`, `tests/app/test_modeling_modes.py`.

## Field Spline

A curve of control points, each with a position, left and right handles (auto, vector, aligned or free), a radius
and a tilt. `type` bezier (de Casteljau) or poly; `cyclic` closes it; `resolution` samples per segment. It is swept
into a field: `profile` circle (`radius`), rect (`width`, `height`, `round`) or a custom polygon (`shape`), with
`taper` (radius at the end as a share of the start), `twist` (degrees along the length) and `caps` round or flat.
The sweep's distance is the union over the nearby segments with a continuous floor, so it stays a distance bound
where the curve bends tighter than its radius.

The older **Field Curve** node (tubes along geometry lines) is unchanged.

**Field Curve Deform** bends a field along a Field Spline (or a polyline field): the field's X axis follows the curve.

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
| V | cycle the handle type |
| R | reverse the direction |
| T | Bezier or poly |
| A | pick all or none |
| Tab | back to Object mode |

The Curve box has the same actions as buttons, plus Snap (the picked points onto the field the mode started on).

## For agents

Group `curves` (docs/AGENTS.md): `curve_new`, `curve_edit` (ops add, extrude, move, subdivide, delete, cyclic,
handle, reverse, snap, draw (a freehand stroke fitted within a tolerance), set (radius, tilt), type) and
`curve_points`.

## Speed

The sweep is numpy only for now (about 4 s per million points on the 4-CPU box); a Rust port is follow-up work.
