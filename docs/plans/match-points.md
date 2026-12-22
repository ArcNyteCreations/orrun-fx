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
   scale, and points `{name, a, b}` in the file's own coordinates. The "chest" list asks for 10 points per body. Meshes are never stored in the scene.
3. **Map** (`character/match/wrap.py`): body A is laid onto body B: similarity and smooth warp from the anchors, then a
   non-rigid fit to B's surface with the anchors held. The result is only a map A -> B; both meshes stay.
4. **Fold finder** (`character/match/fold.py`): from each nipple the skin is followed along plane cuts to where it turns
   forward again, every 15 degrees from 60 inwards to 60 outwards. Where that turn is clear (20 degrees within 2 cm) on
   both bodies it guides the fit.
5. **Check** (`match_check`): the fold found at eight angles between the guides, A's through the map against B's, in mm.
   Over 5 mm anywhere fails; no clear fold fails too. These spots never enter the fit, the region or any setting. ``doubts`` is a second look at each body alone:
   left and right that do not mirror, a midline point off the middle, swapped sides. It only asks for a look.
6. **Transfer** (`character/match/transfer.py`): inside a region round chosen points, the target's mesh is refined to
   the source's detail and takes the source's surface plus a smooth correction that meets the target in position and
   slope. Outside the region every vertex, UV and material, and every polygon wholly outside, stays exactly as it was. Writes a new OBJ; never
   overwrites. The file's normals, groups, vertex colours and loose lines are not written (the command and the window say so).
7. **Commands** for code mode: `match_start`, `match_set_point`, `match_remove_point`, `match_set_height`, `get_match`, `match_remove`,
   `match_check`, `match_transfer`.
8. **Obelisk test**: Arc clicks the points on the CC4 body and the FemFatal sculpt; check and transfer run there on the
   CPU. Those files never leave Obelisk.

## Out of scope
Colour transfer (the target keeps its own map, so the colour of moved skin is not matched), matching whole-body poses,
a shared template or body library, sliders, rendering.

## Differences from the approved sketch
The sketch wrapped a template onto both bodies. Here one body is wrapped straight onto the other: one fit instead of
two, so one source of matching error instead of two. A template is worth adding only for a library of many bodies.

The first version asked for 19 clicks per body, 6 of them checks. The owner could not place them with any confidence
(2026-12-22), and 5 mm of click error passed 0 of 12 free pairs. So the fold clicks, the bottom of the breastbone and the
collarbone checks are gone: the app finds the fold, and checks itself there. **The price: no check is clicked any more, and
nothing checks the match above the breast.** Files with the old points still open.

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
**A correction first.** Until this version the free-body test held its "breast fold" marks 7 to 9 cm from the real fold,
on the side of the ribs. Its pass rates (6 of 12) said nothing about the fold and are withdrawn.

`scripts/match_points_check.py --first 500 --pairs 12 --scatter 3`: 12 pairs of free bodies not used before, every
click 3 mm off on average, the source leaning and turned.

| | |
|---|---|
| **Fold within 5 mm at every spot checked** | **11 of 12 pairs** (worst 1.3 to 3.5 mm; pair 508 fails at 7.3 mm) |
| Collarbones (known on these bodies, never asked for) | 9 of 24 over 5 mm, worst 9.0 mm |
| Skin round the nipples (110 mm) against "the same vertex" | median 2.3 to 14.2 mm per pair |
| Slope change at the region's edge (95th percentile) | larger after than before in 5 of 12 pairs, by up to 2.0 degrees. **Acceptance NOT met in every case** |
| Open edges added | 0 in every pair |
| Triangles turned over | 0 in 10 pairs, 1 in one, 827 in pair 508. **Acceptance NOT met in every case** |

| Pair | Worst fold spot, mm | Worst collarbone, mm | Region median / 95th / worst, mm | Edge slope before / after, degrees | Turned over |
|---|---|---|---|---|---|
| 500 | 2.41 | 3.6 | 4.64 / 13.11 / 23.3 | 11.11 / 10.61 | 0 |
| 501 | 1.51 | 3.7 | 14.15 / 26.4 / 37.23 | 10.78 / 10.78 | 0 |
| 502 | 1.4 | 2.4 | 2.3 / 5.83 / 11.55 | 8.17 / 6.97 | 0 |
| 503 | 3.5 | 5.1 | 4.06 / 12.39 / 17.21 | 8.36 / 9.79 | 0 |
| 504 | 1.57 | 9.0 | 5.44 / 12.1 / 17.16 | 8.31 / 10.03 | 0 |
| 505 | 2.72 | 5.5 | 5.75 / 12.69 / 17.03 | 9.15 / 11.1 | 0 |
| 506 | 1.33 | 4.8 | 3.76 / 8.93 / 11.14 | 8.81 / 7.93 | 0 |
| 507 | 2.11 | 5.5 | 5.76 / 13.66 / 18.45 | 7.68 / 6.51 | 0 |
| 508 | 7.33 | 8.6 | 9.5 / 22.05 / 27.85 | 7.52 / 9.55 | 827 |
| 509 | 2.24 | 7.2 | 4.46 / 7.95 / 16.27 | 10.67 / 10.49 | 1 |
| 510 | 2.86 | 4.0 | 10.59 / 18.8 / 22.87 | 10.76 / 11.56 | 0 |
| 511 | 2.87 | 4.4 | 5.21 / 11.47 / 15.02 | 11.09 / 10.74 | 0 |

What this says:
- **A pass covers the fold, not the skin between it and the nipple, and nothing above the breast.** Points on smooth
  skin can slide sideways and nothing on the surface shows it. Part of the region number is the free bodies' own doing:
  their sliders move vertices along the skin, so "the same vertex" is not always "the same spot".
- The spots checked lie between the guides and come from the same finder, so this check is easier than one with
  clicked points would be. It shows that the map is right along the fold, not that the finder is.
- The finder against an independent measure: on made-up torsos it is within 4 mm of the fold read off their formula
  (tests), and on the owner's two bodies the hand-clicked fold points lie 5 to 34 mm from it.
- Only the nipples and the fold are not enough: without rough points at the neck, shoulders and armpits, the skin
  above the breast went up to 17 cm astray on 2 of 8 pairs. Those points may be 5 mm off.
- A nipple clicked in the wrong place moves the fold's angles with it, on that body only. ``doubts`` (the mirror test)
  is what catches that; a midline point moved up or down is still caught by nothing.
- On a chest without a clear fold the match runs but says "Not checked".
- On the made-up torsos a 2 mm bump keeps its height within 0.3 mm, and skin outside the region is unchanged to the
  last bit.

**The owner's two bodies** (their own clicks, run on their PC on the CPU, the tool's own code): 15 guides, **all 14 fold
spots within 5 mm, worst 3.4: the check passes**. Two of the plan's lines are not met there: 212 of 1.3 M moved triangles
turned over (gathered towards the fold and the region's edge), and the edge slope's 95th percentile grew from 12.5 to 20.3
degrees. The owner has not judged the look yet. Reading, fitting and moving took 6 minutes and 28 GB with a source of 33 M
triangles.
