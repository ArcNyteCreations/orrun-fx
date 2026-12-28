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
