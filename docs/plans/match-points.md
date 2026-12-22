# Match points: move a feature between two bodies with clicked points

Thread "Characters: transfer details with matched points" (owner go 2026-12-22 02:09 UTC). ONE PR. Earlier grafts
failed because nothing checked that a spot on one body landed on the same spot of the other, the target mesh was too
coarse, and positions were pasted across different curvature (docs/plans/import-base.md Results).

## Goal
The artist clicks the same named spots on two bodies; the app finds which point of one body belongs to which point of
the other, says how far off it is at points it never saw, and moves one region's shape across on the artist's own mesh.

## Scope
1. **Match Points window** (`app/match_points.py`): both bodies side by side, the next point asked by name, a numbered
   dot per point, drag to move, undo/redo, right-click removes. Views are ray cast on the CPU core (no GPU needed), so
   a click is the exact surface point. Colour maps are drawn when the file has them.
2. **Points in the scene** (`scene.matches`, next free scene format): per match the two files with a content hash, units
   scale, and points `{name, a, b}` in the file's own coordinates. Which points are anchors and which are checks comes
   from the list ("chest": 13 anchors, 6 checks). Meshes are never stored in the scene.
3. **Map** (`character/match/wrap.py`): body A is laid onto body B: similarity and smooth warp from the anchors, then a
   non-rigid fit to B's surface with the anchors held. The result is only a map A -> B; both meshes stay.
4. **Check** (`match_check`): each check point of A through the map against the click on B, in mm. Over 5 mm anywhere
   fails. Check points never enter the fit, the region or any setting. ``doubts`` is a second look at each body alone:
   left and right that do not mirror, a midline point off the middle, swapped sides. It only asks for a look.
5. **Transfer** (`character/match/transfer.py`): inside a region round chosen points, the target's mesh is refined to
   the source's detail and takes the source's surface plus a smooth correction that meets the target in position and
   slope. Outside the region every vertex, UV and material, and every polygon wholly outside, stays exactly as it was. Writes a new OBJ; never
   overwrites. The file's normals, groups, vertex colours and loose lines are not written (the command and the window say so).
6. **Commands** for code mode: `match_start`, `match_set_point`, `match_remove_point`, `match_set_height`, `get_match`, `match_remove`,
   `match_check`, `match_transfer`.
7. **Obelisk test**: Arc clicks the points on the CC4 body and the FemFatal sculpt; check and transfer run there on the
   CPU. Those files never leave Obelisk.

## Out of scope
Colour transfer (the target keeps its own map, so the colour of moved skin is not matched), matching whole-body poses,
a shared template or body library, sliders, automatic point finding, rendering.

## Differences from the approved sketch
The sketch wrapped a template onto both bodies. Here one body is wrapped straight onto the other: one fit instead of
two, so one source of matching error instead of two. A template is worth adding only for a library of many bodies.

## Acceptance
- Free bodies with a known true map (pairs of MakeHuman CC0 adults, cut into different triangles): check points <= 5 mm, and the
  same measure over the whole region reported (median, 95th percentile, worst). A same-body round trip does not count.
- Bad matching is caught: one anchor put 30 mm off, or left/right swapped, must fail the 5 mm check or raise a doubt.
- Transfer: outside the region vertices and triangles are byte-identical; no open edges added, no flipped triangles;
  slope change at the region's edge no larger than the target's own; source detail inside kept (<= 0.3 mm on a
  relief bump of known height).
- Points survive save, load and undo; an older scene opens; the window is in the UI monkey test.
- On the owner's two bodies: every check point <= 5 mm AND the owner's eye says it looks right. Either failing is a fail.
- Ends with a fresh check against this plan, reported in the PR.

## Results (2026-12-22)
`scripts/match_points_check.py`: 12 pairs of free bodies (seeds 200-211) nobody had looked at before the settings were
frozen, 1.5 mm of click scatter, the true partner of every vertex known.

| | |
|---|---|
| **Every check point within 5 mm** | **6 of 12 pairs. The acceptance above is NOT met on free bodies** |
| Worst check point per pair | 3.0 to 12.8 mm |
| Collarbone checks over 5 mm | 7 of 24 (median 3.6 mm) |
| Fold checks over 5 mm | 7 of 48 (median 2.5 mm, worst 11.7 mm) |
| Region round the nipples (110 mm of skin) | median 1.0 to 9.3 mm per pair, 95th percentile 2.2 to 17.6 mm |
| Slope change at the region's edge (95th percentile) | larger after than before in 4 of 12 pairs, by up to 1.7 degrees. **Acceptance NOT met in every case** |
| Open edges added | 0 in every pair |
| Triangles turned over | 0 in 7 pairs, 2 to 10 in 4, 433 in one (seed 205). **Acceptance NOT met in every case** |

| Pair | Worst check, mm | Region median / 95th / worst, mm | Edge slope before / after, degrees | Turned over |
|---|---|---|---|---|
| 200 | 3.77 | 5.48 / 9.84 / 12.02 | 10.73 / 8.78 | 0 |
| 201 | 3.03 | 1.88 / 6.66 / 8.6 | 9.68 / 9.39 | 2 |
| 202 | 4.93 | 1.7 / 4.91 / 6.5 | 8.58 / 7.98 | 10 |
| 203 | 6.0 | 3.44 / 7.81 / 9.28 | 9.48 / 7.03 | 0 |
| 204 | 12.8 | 4.36 / 13.1 / 22.03 | 12.22 / 9.49 | 0 |
| 205 | 11.66 | 6.18 / 14.52 / 19.41 | 8.82 / 9.56 | 433 |
| 206 | 5.48 | 2.12 / 5.3 / 10.88 | 8.32 / 10.04 | 0 |
| 207 | 5.58 | 4.78 / 12.34 / 22.28 | 8.23 / 8.62 | 0 |
| 208 | 4.27 | 9.25 / 17.61 / 20.18 | 8.77 / 7.86 | 2 |
| 209 | 4.79 | 0.99 / 2.56 / 4.3 | 8.77 / 8.53 | 5 |
| 210 | 3.64 | 1.14 / 2.2 / 4.01 | 10.09 / 9.03 | 0 |
| 211 | 6.49 | 5.38 / 13.36 / 15.63 | 9.25 / 10.2 | 0 |

What this says:
- **A pass covers the six spots, not the skin between them.** Pair 208 passes at 4.3 mm with a region median of 9.3 mm.
  Points on smooth skin can slide sideways and nothing on the surface shows it. Part of that number is the free bodies'
  own doing: their sliders move vertices along the skin, so "the same vertex" is not always "the same spot".
- **A misplaced anchor is not always caught** (acceptance not met). The six checks alone passed with a nipple anchor
  30 mm off on 2 of 4 pairs; swapped nipples always failed. ``doubts`` adds the mirror test: on 80 random bodies with
  3 mm of scatter it caught every 30 mm sideways move of a nipple, navel, side or fold point and every left/right swap,
  and wrongly flagged 5 good bodies (a throwaway script, not in the repo). **Neither catches a midline point moved up
  or down:** the end check moved a navel 29 mm and a neck notch 28 mm that way and the match still passed.
- Changed while testing: the chin anchor became two shoulder tips, and two marks on the free bodies were put where
  their names say (the "neck notch" had been on the throat and the "collarbone" 65 mm below it). Both came after a
  first set of 8 pairs of which 1 passed, so the 12 pairs above are new ones.
- On the made-up torsos in the tests a 2 mm bump keeps its height within 0.3 mm, and skin outside the region is
  unchanged to the last bit.
- Not shown yet: anything about the owner's two bodies, colour at the region's edge, and moving onto a chest of a very
  different shape.
