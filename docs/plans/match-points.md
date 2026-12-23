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
   both bodies it guides the fit. Of several turns at one angle, the one in line with its neighbours is taken.
5. **Check** (`match_check`): the fold found at eight angles between the guides, A's through the map against B's, in mm.
   Over 5 mm anywhere fails; a breast with fewer than 3 spots checked fails too. These spots never enter the fit, the region or any setting. ``doubts`` is a second look at each body alone:
   left and right that do not mirror, a midline point off the middle, swapped sides. It only asks for a look.
6. **Transfer** (`character/match/transfer.py`): inside a region round chosen points, the target's mesh is refined to
   the source's detail and takes the source's surface plus a smooth correction that meets the target in position and
   slope. Outside the region every vertex, UV and material stays exactly as it was, and so does every polygon beyond a graded ring round it. Writes a new OBJ; never
   overwrites. The file's normals, groups, vertex colours and loose lines are not written (the command and the window say so).
   What moves is the whole breasts, or "nipples only": 4 cm of skin round each tip, so the body keeps its own breasts.
   The nipples have a size (80 % is 80 % as large as the source's). A small patch in the middle of plain skin would show
   where the source's fine relief stops, so its relief fades to nothing over the outer 40 % of the patch.
   The relief is measured from the source's own smooth skin, drawn from the skin round the patch averaged over 5 mm. Tied
   to every point of the edge, that smooth skin took its slope from the last pores there: on the owner's bodies the
   nipples came out 4.1 and 5.6 mm high in place of 7.9 and 8.1.
   Round the region the body's own triangles are cut too, coarser and coarser outwards (a side may be a quarter as long
   as its distance from the region), without moving the surface. Before, the fine patch met the large triangles directly
   and the long thin ones between them showed as spikes in smooth shading (owner, 2026-12-22, on the 85 % nipples).
   A coarse body shows flat facets round the fine patch. ``smooth`` ("Smooth the body", off by default) first cuts every
   triangle of the body into four and rounds it (Loop subdivision, moved out so it still passes through the old points),
   once to three times; the window uses two. Then no old polygon is kept. On a free body of 26,756 triangles two steps
   leave the old points within 0.3 mm and take the 95th percentile angle between triangles from 39 to 11 degrees.
   Fingers, toes, ears and other parts under 3 cm thick keep their own triangles: on the owner's body the rounded finger
   skin crossed itself by the nails, and in a fist 12 edges stretched over 3 times where the original had none.
   Written files ask for smooth shading (``s 1``).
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

`scripts/match_points_check.py --first 700 --pairs 12 --scatter 3`: 12 pairs of free bodies not used before the settings
were frozen, every click about 3 mm off, the source leaning and turned.

| | |
|---|---|
| **Fold within 5 mm at every spot checked** | **12 of 12 pairs** (worst 1.1 to 3.6 mm) |
| Collarbones (known on these bodies, never asked for) | 10 of 24 over 5 mm, worst 9.9 mm |
| Skin round the nipples (110 mm) against "the same vertex" | median 1.9 to 11.0 mm per pair |
| Slope change at the region's edge (95th percentile) | larger after than before in 8 of 12 pairs, by up to 3.1 degrees. **Acceptance NOT met in every case** |
| Open edges added | 0 in every pair |
| Triangles turned over | 0 in 5 pairs, 1 in 3, 479 to 743 in 4. **Acceptance NOT met in every case** |

| Pair | Worst fold spot, mm | Worst collarbone, mm | Region median / 95th / worst, mm | Edge slope before / after, degrees | Turned over |
|---|---|---|---|---|---|
| 700 | 1.64 | 3.3 | 10.15 / 21.89 / 28.51 | 8.09 / 9.46 | 743 |
| 701 | 2.4 | 8.7 | 4.52 / 12.18 / 15.3 | 9.98 / 10.82 | 0 |
| 702 | 1.56 | 2.7 | 2.62 / 5.3 / 6.85 | 8.86 / 8.76 | 1 |
| 703 | 1.36 | 1.0 | 5.85 / 11.97 / 14.34 | 8.46 / 9.82 | 1 |
| 704 | 1.97 | 6.6 | 6.74 / 14.21 / 18.15 | 9.13 / 12.02 | 1 |
| 705 | 2.89 | 7.7 | 9.53 / 21.69 / 35.22 | 7.28 / 8.67 | 479 |
| 706 | 1.32 | 3.7 | 2.65 / 10.99 / 16.47 | 8.82 / 8.32 | 0 |
| 707 | 1.66 | 4.4 | 7.0 / 17.52 / 23.44 | 9.18 / 6.89 | 0 |
| 708 | 1.74 | 9.9 | 11.0 / 25.28 / 31.47 | 8.68 / 9.35 | 728 |
| 709 | 1.12 | 5.9 | 1.85 / 4.14 / 6.54 | 10.86 / 7.63 | 0 |
| 710 | 1.22 | 9.7 | 8.89 / 18.81 / 23.3 | 6.33 / 9.46 | 578 |
| 711 | 3.59 | 1.3 | 3.39 / 9.99 / 13.16 | 9.23 / 9.36 | 0 |

The finder took three rounds. Its first version (the sharpest turn at each angle by itself) passed 11 of 12 on pairs
500 to 511, then a fresh check showed it could take a deep navel or a long nipple for the fold, and pass with a fold found on
one breast only. Pairs 600 to 611 then passed only 6 of 12: where two creases lie side by side it jumped between them. Now
the fold is one line round the nipple, and each breast needs its own checked spots. Pairs 700 to 711 came after that.

What this says:
- **A pass covers the fold, not the skin between it and the nipple, and nothing above the breast.** Points on smooth
  skin can slide sideways and nothing on the surface shows it. Part of the region number is the free bodies' own doing:
  their sliders move vertices along the skin, so "the same vertex" is not always "the same spot".
- The spots checked lie between the guides and come from the same finder, so this check is easier than one with
  clicked points would be. It shows that the map is right along the fold, not that the finder is.
- The finder against an independent measure: on made-up torsos it is within 4 mm of the fold read off their formula
  (tests: straight below one nipple), and on the owner's two bodies the hand-clicked fold points lie 5 to 34 mm from it.
- Only the nipples and the fold are not enough: without rough points at the neck, shoulders and armpits, the skin
  above the breast went up to 17 cm astray on 2 of 8 pairs. Those points may be 5 mm off.
- A nipple clicked in the wrong place moves the fold's angles with it, on that body only. ``doubts`` (the mirror test)
  catches it from about 15 mm: a fresh checker's 30 mm moves raised a doubt in 9 of 9 tries and swapped nipples in 4 of 4,
  but moves of 8 to 21 mm passed silently on 7 of 10 pairs. A midline point moved up or down is still caught by nothing.
- On a chest without a clear fold the match runs but says "Not checked".
- On the made-up torsos a 2 mm bump keeps its height within 0.3 mm, and skin outside the region is unchanged to the
  last bit.

**The owner's two bodies** (their own clicks, run on their PC on the CPU, the tool's own code): 15 guides, **all 14 fold
spots within 5 mm, worst 3.4: the check passes**. Two of the plan's lines are not met there: 212 of 1.3 M moved triangles
turned over (gathered towards the fold and the region's edge), and the edge slope's 95th percentile grew from 12.5 to 20.3
degrees. **The owner's verdict on the look (2026-12-22): "really good"**, so this pair
passes. That run used the first version of the finder. Reading, fitting and moving took 6 minutes and 28 GB with a source of 33 M
triangles.

## Lips (2026-12-22)

Arc asked for "only the nipples and lips". A "Lips" match (`points="mouth"`, `character/match/mouth.py`) asks for 7 points:
the two corners, the middle of the upper and lower lip's edge, under the nose, the nose's tip and the chin.

- **The line between the lips** is found on both faces from the front: at 17 places between the corners, the deepest
  groove between the two lip edges, as one even line. Every other place holds the map; the 8 between only check it
  (over 3 mm fails, and so does a mouth without a clear groove).
- **Upper and lower lip never mix**: skin above the line only takes the source's skin from above its line. The change is
  one smooth field for both lips.
- **The mouth still opens**: the skin inside stays the body's own and follows the lips, fading out 18 mm in.
- The nose stays as it is; the change fades to nothing over the outer 30 % of the patch.

**First CC4 result (Arc, 2026-12-23): "the lips though are a mess". Two faults, both fixed:**

- *Wrong line.* FemFatal's mesh has an edge right down the middle of the face. Rays along it slipped through and saw the
  back of the head, so the point finder took the crease under the lower lip (0.5 mm deep) for the mouth (3.1 mm deep,
  18 mm higher). The lower lip landed under CC4's nose. The line check passed at 0.6 mm because the wrong crease is a
  tidy line too. Now three close rays count as one, seven columns decide together, and the check also fails
  when a deeper groove than the line runs across the face.
- *Creases.* Every small triangle was pulled to the nearest place on the source by itself. Now the faces are compared at
  places 2 mm apart and one smooth field moves both lips; the face's own triangles round the mouth are rounded first.
  Fuller lips than the face has room for are made less tall instead of being pushed into the nose.

`mouth.look` judges the result by numbers: creased skin, skin that faces backwards, the depth of the line, teeth that show.
`match_transfer` writes nothing when it fails. On 8 pairs of free faces (seeds 20 to 23 and 40 to 43): no turned-over
triangles (the old way: up to 138) and under 0.5 % of the edges bent sharply. Points put on the crease under the
lower lip on purpose pass the old line check (0.5 to 3 mm) and fail the new one on 6 of 6. Fine wrinkles of the source's lips are not carried over.
