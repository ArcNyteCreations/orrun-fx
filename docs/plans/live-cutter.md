# Live cutter and bevel editing (BoxCutter / MESHmachine workflow)

Arc, 2026-12-22: "I see a lot of rounded bevels. We also need sharp edge bevels" and "We need boxcutter and mesh
machine equivalent workflow here". Ships in PR 623. F4b (docs/FIELD_MODELING.md) already has the parts: Draw Cut,
plugs, repeats, single-edge bevels, panel lines. Missing is the workflow, and a flat bevel on many edges at once.
Reference: https://boxcutter-manual.readthedocs.io/en/latest/hotkeys/ and https://machin3.gumroad.com/l/MESHmachine

## Scope

1. **Flat bevels everywhere.** Field Filter v2 gets `chamfer` (every outside edge) and `chamfer_inside` (every inside
   corner). The bevel is stored so its own edges stay exact, not rounded at the grid. The Bevel tools say Round / Flat.
2. **One node per cutter.** Field Outline v2 holds the whole cutter: outline corners (round or flat), floor bevel,
   wall thickness, copies in a line or ring, mirror, and how far it stands past the face. Version 1 scenes cook as before.
3. **Live cutter.** Draw Cut stays live after the drag: the mouse sets the depth while the real result shows. One undo
   step on confirm. Keys: X cut / slice / inset, J join, A make, B corners, Q floor bevel, C round / flat (or the next
   shape while drawing), T wall, V line / ring copies (wheel: count), 1 2 mirror, R turn, G move, E depth, Tab pause
   (orbit and look), Space or click confirm, Space before the depth cuts right through, Esc or right click gives up.
   Alt draws from the centre, Shift keeps it square.
4. **Reopen and reuse.** L reopens the last cutter (or the picked one) live. Y takes a cutter's outline as the custom shape.
5. **Edit Bevel.** Point at any bevel or fillet we made: drag changes its width, C switches round and flat, Delete
   removes it. It finds the owner by asking which bevel, taken away, changes the surface at that point.

Out of scope: tools that only repair polygons (unf*ck, turn corner, quad corner, normal transfer, stashes: undo and
nodes keep every state), and BoxCutter's knife and HOPS marks (they only add topology).

## Gates

| # | Gate | Pass |
|---|---|---|
| 1 | Chamfer filter on a box, against the exact chamfered box | <= 0.02 mm off on a 400 mm part; flat faces unchanged to 1e-9 |
| 2 | Its bevel edges: turn of the normal happens within | 0.2 of a filter cell |
| 3 | Chamfered cylinder rim against the exact cone | <= 0.05 mm |
| 4 | Inner end of an edge (L bracket) is not notched into the other arm | 0 change past the wall |
| 5 | Outline v2 corners, floor, wall, copies, mirror against closed forms | <= 1e-6 m |
| 6 | Outline v1 scenes | same recipe as before |
| 7 | Live preview: a depth move cooks the real cut | <= 50 ms for the cook on 4 CPUs (one cutter) |
| 8 | Confirm is one undo step; Esc leaves the graph untouched | exact |
| 9 | Reopen gives the same spec back | equal to 1e-9 |
| 10 | Edit Bevel finds the right owner: seam, box corner, cylinder rim, single edge, filter, cutter corner, floor | 7 of 7, none on a plain face |
| 11 | A sci-fi panel through the live cutter by keys | fewer actions than the F4b gate's 12 |

Click tests on Obelisk wait until Arc is off the PC; here the real window is driven off screen by events.

## As built (2026-12-22)

All 11 gates hold (tests/core/test_flat_bevels.py, test_live_cut.py, test_cutter_node.py, tests/app/test_cut_mode.py),
checked once more by an independent reader, whose nine findings and the code review's eleven are fixed.

- Gate 7: the cook of a depth move takes 2 to 3 ms; with the quick bricks the view needs, 27 to 50 ms on 4 CPUs.
  On the 4090 PC with a real mouse the real cut shows 40 ms after a move (median of 16; worst 63 ms).
- Gate 11 counts order of size, not a race: the F4b panel has other parts.
- A flat bevel's own plane is kept as deep into the part as it is the nearest face (2.4 widths at a right angle, at most
  4), so an inward offset or a shell after it is right. An outward offset of more than about a third of the bevel's
  width gives the sharp edge back: put the offset first.
- A flat-bevelled box or cylinder can't become a cage: cages keep only round edges, so it says so.
- Left: the crisp view after a Lasso Trim and on a NURBS surface comes late (48 s and 29 s on 4 CPUs).

## Second step: pull cutters back up, raise a drawn box (asked 2026-12-22)

Checked against BoxCutter's manual (hotkeys, modes, operations, FAQ at boxcutter-manual.readthedocs.io). Its E extrudes
and, pressed again, takes the other face; O moves only the top; G moves; Shift+confirm keeps a cutter for later (ours
always stay); Ctrl+double-click repeats the last cut. The manual does not say what an extrusion past the face does.

| # | Gate | Pass |
|---|---|---|
| 12 | A box pulled up past the face is a block that high; pushed back in, a pocket that deep | <= 1e-6 m |
| 13 | L takes the cutter under the mouse, L again the one before, and changes nothing by itself | exact |
| 14 | O raises only the top: what stands above the face goes, the floor stays | floor <= 1e-6 m |
| 15 | Z moves the whole cutter along the face's normal, and it reopens where it was | <= 1e-9 m |
| 16 | Ctrl+double-click puts in the last cut again, in the middle of where the mouse is | same style and depth |

As built: gates 12 to 16 hold (tests/core/test_live_cut.py, tests/app/test_cut_mode.py).

## Real mouse and keyboard (2026-12-23)

`tests/app/modeling_clicks.py` presses real buttons and keys on the 4090 PC: the live cutter, Edit Bevel, Sculpt
(Radial, Project Onto, Health), Curve and Retopo. Start it only while nobody uses that PC: the `vk-viewport` workflow
with script `modeling`. All 12 parts pass in one run (51225756306). It found two faults, now fixed: nine menu buttons
opened at a long press only, and a block's height became the next cut's depth.
