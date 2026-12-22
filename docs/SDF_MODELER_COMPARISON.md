# Orrun FX beside other distance-field modellers

Date: 2026-12-22. The question was whether our field modeller is at healthy parity with the others, or better.

**Short answer.** On accuracy, level with Blender or better: well ahead on sharp rims, offsets and fillets, 0.03 of a cell
behind on one plain cut surface. On speed, behind on long chains of hard
cuts and on fillets. On tools, we have what the dedicated SDF modellers list, except a few blend styles, and sculpting
with it. We could only measure against Blender: the dedicated ones have no way to be scripted here, so for those this
page compares published feature lists, not results.

## Measured: against Blender 5.3.1's SDF grid nodes

Blender's grid nodes (OpenVDB) are the strongest free field modeller that can be driven by a script. Both sides kept
the result at 4 mm cells with a band 8 cells wide and were read the same way at the same points, against exact answers.
Numbers are from `docs/sdf_modeler_comparison.json`, made on a 4-core machine with no GPU by

    python scripts/compare_sdf_modelers.py --bpy PYTHON_WITH_BPY --out docs/sdf_modeler_comparison.json

Errors are the 99th percentile, in cells (1 cell = 4 mm); smaller is better.

| Job | Orrun FX, baked | Blender | Orrun FX, unbaked | Time, ours / Blender |
| --- | --- | --- | --- | --- |
| Ball cut out of a block: surface | 0.28 | 0.25 | 0 | 0.25 s / 0.14 s |
| Same, along the sharp rim | **0.02** | 0.24 | 0 | |
| Block grown by 5 cells | **0.04** | 0.12 | 0 | **0.04 s** / 1.23 s |
| Twenty cuts in a row | 0.28 | 0.30 | 0 | 3.28 s / **0.64 s** |
| 30 mm fillet in an inside corner | **0.10** | 0.30 | 0.16 | 6.2 s / **2.0 s** |
| 20 smoothing steps on a ball: shrinks by | 0.25 | 0.28 | 0.25 | 0.88 s / 0.79 s |

- **Unbaked** is what a field model is until something needs it in bricks: a recipe, with no cells and so no cell error
  for cuts, offsets and their like. Blender's grids have no such form.
- Field health is about the same: near the surface the slope is 0.91 to 1.02 on both (1 is a true distance). On the plain
  offset Blender is the more even one (0.998 to 1.001 against our 0.988 to 1.020).
- Our lead on the sharp rim comes from keeping sharp edges beside the cells. Finding them is also where nearly all of the
  time in "twenty cuts" goes, so that is the place to look for speed.
- Blender's fillet has a number of steps and no radius. The table shows the number of steps that came nearest to the
  asked 30 mm (20 of the six tried); ours takes the radius.
- Memory was not measured.

Sculpting has no match in Blender's grid nodes, so there is nothing to put beside it. Our own check of the brushes is
`tests/sculpt/test_field_health.py`.

## Published features: the dedicated SDF modellers

From their own pages, read 2026-12-22. "Not listed" means just that, not that it is missing.

| | Orrun FX | [SDF Modeler 0.7](https://sascha-rode.itch.io/sdf-modeler) | [MagicaCSG 0.7.6 beta](https://github.com/ephtracy/ephtracy.github.io/blob/master/magicacsg.html) | Substance 3D Modeler |
| --- | --- | --- | --- | --- |
| Add, subtract, intersect, smooth blends | Yes | Yes | Yes | Yes |
| Extra blends | Round, chamfer, columns, stairs, pipe, engrave, groove, tongue | Paint, push, avoid, emboss, deboss | Groove, chamfer, avoid | [Not listed](https://helpx.adobe.com/substance-3d-modeler/desktop/getting-started/glossary.html) |
| Mirror and [radial symmetry](https://helpx.adobe.com/substance-3d-modeler/desktop/organize-your-scene/advanced-scene-assembly/symmetry-and-repetition.html) | Both, and tiling | Linear, radial, smooth | Mirror, array | Mirror, radial, kaleidoscope |
| Curves | Bezier, poly, NURBS sweeps | Splines | Sweep, helix, SVG | Not listed |
| NURBS surfaces | Yes | Not listed | Not listed | Not listed |
| Sculpting | 33 brushes on layers | Not listed | Not listed | Yes, clay on [a voxel grid](https://helpx.adobe.com/substance-3d-modeler/desktop/getting-started/glossary.html) |
| Mesh turned into a field | Yes | Not listed | Prototype | Not listed |

What they have and we don't: the avoid, push, emboss and deboss blends as one-click modes, and a kaleidoscope symmetry.
