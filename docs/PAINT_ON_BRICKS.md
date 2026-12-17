# Paint on bricks (P1)

Texture painting works on the unified field's own tiles: every level-0 tile texel of a brick facing is a paint
sample. There is no UV unwrap; UVs appear only when a painted field is exported (File > Export > Textured Mesh).

## Pieces

| Piece | Where |
|---|---|
| Field Paint node (`field_paint`): a layer stack as JSON, cooked on every upstream change | `src/orrunfx/core/paint_nodes.py`, `src/orrunfx/paint/node.py` |
| Samples: texel positions and normals on the zero set, bakes (curvature, AO, cavity, thickness) | `src/orrunfx/paint/surface.py`, `paint.slang` `ps_surface`, `ps_bakes` |
| Stack evaluation on the GPU (layers, masks, fills, blends), matching splatchar's numpy reference | `src/orrunfx/paint/stack.py`, `paint.slang` `ps_stack` |
| Feature-name masks (`hull.+z`, edges, rims, corners, parts) | `src/orrunfx/paint/features.py` |
| Strokes (dabs) and camera image projection (SDF visibility) | `paint.slang` `ps_dabs`, `ps_project` |
| Scene commands for people and agents (`paint_*`, one undo step each) | `src/orrunfx/paint/commands.py` |

The stack's layer model is splatchar's (`packages/splatchar/src/splatchar/paint`): same channels, masks, blend
modes and smart materials, so a stack written for a character package paints a field too. Albedo is linear
ACEScg; tiles store sRGB colour (BC7), roughness + metal (BC5), normals (BC5) and, where anything is
anisotropic, `aniso` (f16: doubled tangent angle times anisotropy, in the facing's in-tile axes).

## Machined finishes

`grooves` is a fill source for marks left by tools: brushing (`linear`), lathe turning (`turned`), face milling
(`milled`) and weld ripples (`weld`), with a `noise` (streaks) or `periodic` profile. It drives roughness,
the normal (the marks' slope) and the anisotropy tangent along the marks, after Raymond et al. 2016
(scratches as an anisotropic lobe) with Gabor-like streaks (Lagae et al. 2009). Smart materials:
`brushed_aluminium`, `turned_steel`, `milled_aluminium`, `weld_bead`.

The renderer reads the `aniso` tiles in viewport, path tracer and film mode: a texel's tile value overrides the
material's anisotropy (0 included).

## Limits (P1)

- Fill layers only; UDIM and part-name masks of the package format are refused (use feature masks).
- `paint` masks with stored values must match the sample count; on bricks paint with strokes instead.
- Tests: `tests/paint` (lavapipe). Real-app shots: `tests/app/paint_shots.py` (vk-viewport workflow, script `paint`).
