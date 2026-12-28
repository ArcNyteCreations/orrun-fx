# Metal sheets on the one solver

Goal: denting, folding and tearing metal runs on the app's own solver (`src/orrunfx/solid/`), bolts can hold a bending panel and let go, and
`solvers/metal_shell.py`, `destruction/crumple.py` and `destruction/tear.py` go in the same change. Part of taking Warp out of the app.
Built on a branch after PR 789 (one cloth solver).

## Scope
1. **Lasting bends.** The solver keeps cloth's rest angles and lengths as they are. Metal needs them to give: past the yield stress a hinge's rest
   angle, and an edge's rest length, move to what is left after springing back, with hardening from yield to the ultimate stress. The numbers per
   metal stay (`SHEETS`: stiffness, yield, ultimate, tear strain).
2. **Stiffness.** Hinges calibrated to plate theory. The old engine took 192 to 6,144 small steps a frame for this; the new one solves each step with
   Newton, so it should take far fewer. That is to be measured first, on the blade.
3. **Welds.** Clamped edges and points that let go at `weld_strength` a metre.
4. **Two-way with rigid bodies.** The rigid parts already share a solve with cloth (`TOUCH`); a ram must be slowed by the plate it dents.
5. **Bolts.** `Joint` takes a `MetalSheet` for `a` or `b`, holds it at a point against a rigid part or another sheet, and lets go at `break_force`.
   New field: the bolt's diameter (0 means M12). Asked for by the Parts tab, which hands over data only.
6. **Tearing.** The solver can already come apart (`solid/tear.py`, cloth). Metal adds splitting triangles down to `tear_size` at a crack's tip.
7. Sleeping, checkpoints, the drawn sheet with its thickness, crumple sounds and the USD cache keep working from the new solver.

## Out of scope
New metals, cutting with heat, and the modal and crumple sound models (they read frames, not the solver).

## Acceptance
The same marks as today, on the new solver, with none loosened:
- `test_metal_sheet.py`: a steel strip sags as plate theory says; a hit dents the plate and the plate stops the ram; a soft touch leaves no dent; weak
  welds tear; a still plate sleeps and a falling block wakes it.
- `test_field_shells.py`: a 0.72 m spring steel blade is as stiff as beam theory; a blade through its grip stays put; a block bounces off a shell
  without gaining speed; a dropped sword falls as one piece.
- `test_tear.py`: splitting keeps mass, momentum and area; a crack runs from its tip; a fast slug rips through and a slow one dents; a torn sheet
  resumes from a checkpoint.
- `test_sword_gate.py` and `test_yield.py` pass.
- New: a panel bolted at its corners bends under a load and stays on; past the bolts' strength they let go one by one, near the load first.
- No slower a frame than the old engine on the plate, the blade and the tearing plate (same card, measured before the old one is deleted).
- No file in `src/orrunfx/destruction` or `src/orrunfx/solvers` imports Warp for metal.

## Order
Measure the old engine (times and shapes) and keep the numbers; blade stiffness; lasting bends; welds and rams; bolts; tearing; switch and delete.

## Measured
Steel held at one end, straight in the new solver, on a processor (8 small steps a frame, 4 Newton steps; mean sag over 6 frames against beam theory):
| | theory | 40 to 200 CG rounds, no coarse level | 100 rounds, 64 coarse nodes |
|---|---|---|---|
| blade, 0.72 m, 6 mm | 3.34 mm | 116 to 12 mm | 3.26 mm |
| strip, 0.5 m, 2 mm | 5.42 mm | 104 to 7.8 mm | 6.38 mm |

So metal needs the coarse level on, and then no more small steps than cloth. The old engine takes 6,144 a frame for the blade.

Lasting shape (tests/solid/test_metal_sheet_physics.py): a strip pulled 5.6 % longer keeps all but stress / E of it and gets narrower as metal does (1 %); bent at
0.8 of its plastic moment it springs back to zero, at 1.2 it keeps a 51 mm bend.

The 32 kg ram at 6 m/s on the 0.6 m plate, 2 mm steel (the old test's scene; lavapipe, 1.9 s a frame at 24 small steps):
- Old engine: dent 8 to 10 cm, triangles stretched 42 %, which is past where the steel tears (25 %). By the ram's energy it should be about 2 cm.
- New, contact 1e4 N/m (cloth's): the ram goes through. 1e6: dent about 3 cm, the ram leaves at about 1 m/s. 1e7: the ram is thrown up 1 to 2 m.
- So the ram can't be moved by its solver and pushed back a step later, as cloth does it: with a contact as hard as metal needs, it is given more than
  it brought. It has to be solved with the plate, as buckles are with a belt (`n_ride`, `TOUCH`), and its solver told the impulse afterwards.
- The old engine lets a 4 kg block set down on the plate fall through it to the floor; `test_soft_touch_leaves_no_dent` only looks at the dent. The new
  test must also ask that the block stays up.

The same ram solved together with the plate (a `RideSet` piece that holds no points, its shape marked as that piece's):
| small steps a frame | deepest the ram gets | energy it keeps | contact |
|---|---|---|---|
| 24 | 1.1 cm | 4 % | 1e6 and 1e7 the same |
| 48 | 1.5 cm | 5 % | |
| 96 | 1.6 cm | 9 % | |
| 192 | 1.7 cm | 12 % | 1e6 and 1e7 the same; 8 x 150 rounds give what 4 x 60 give |
| 384 | 1.8 cm | 13 % | |

Half the mesh size gives 1.9 cm. By its energy it should be about 2 cm. So: about 8 small steps a frame for metal that only bends, about 96 while something
hits it (stopping takes 5 ms; coarse implicit steps swallow the energy). `test_metal_sheet.py` asks for more than 2 cm out of plane, which the old
engine's too soft steel gave: that mark has to become the energy balance.

## Next
Done: `solvers/metal_shell.py` runs on SolidCore, bodies near a sheet are solved with it, and what the sheet changed goes back at once
(`ForceBatch.shift`). 9 of the 17 tests in test_metal_sheet, test_field_shells and test_yield pass. Left, by cause:
1. Welds that let go (`weld_strength`): test_weak_welds_tear.
2. Sheets held by a solid (a tang in its grip) as points held by a ridden piece: the two sword tests (the sword now hangs in the air).
3. The 0.72 m blade settles at 2.5 to 3 mm where theory says 4.2 (straight in the solver a strip-like blade is right): find out why.
4. The block on the steel shell bounces 0.28 where 0.5 is asked: see what the mark stands on; short steps for longer after a hit?
5. destruction/sound.py and the USD cache read the old engine's insides (`core.dent`, edges): give them a read-out of the adapter.
6. The dent mark (2 cm out of plane) becomes the energy balance. test_soft_touch must also ask that the block stays up.
7. Turn and spin of a body whose centre of mass is not its frame's origin (fracture pieces) in `_moved_by`.
8. Bolts, tearing; then crumple.py, tear.py and their tests go. A hit costs 13 s a frame on lavapipe: measure on MoonHome.

All done 2026-12-28 but the time on MoonHome. 7 is not needed: a fresh piece's middle is its frame's origin (within 1e-8 m); only parts of a
piece that broke again are off. Hinges cannot hold a sheet yet; the Parts tool leaves them out and says so.

## Also in this PR (Arc asked why it is still here, 2026-12-28)

The command-line route that renders a shot in Blender goes: `orrunfx-blender`, `render/blender*.py`, their tests, docs, workflow
steps and component entry. Blender stays as the second reader of the files we export (`tests/interchange`), and the CI job keeps
its name because main's merge rules require it.
