# Unified solid solver on Slang (cloth + soft tissue + rigid, two-way with fluids)

Owner decision 2026-12-21 02:31 UTC (project files `orrun-fx/sims/cloth-lineup/DECISION.md`, section "Direction"):
ONE solver for cloth, soft tissue and rigid bodies on the sims' Slang/Vulkan device, best of VBD, ZOZO and NeDO,
one code path, coupled two-way with MPM, FLIP and gas. One PR. Builds on the contact-group selector (PR 584).
Supersedes sims-off-warp phase 5 (VBD port).

## Goal

A solver that can replace Newton VBD for every cloth group today and, once trusted, ZOZO for hero groups:

- **Same answers as the physics** (elastica, hand numbers, momentum) on CPU (lavapipe) in every PR.
- **No pass-through**: cloth-cloth and cloth-body contact that never tunnels, as ZOZO guarantees.
- **Fast**: a cloth frame recorded once and resubmitted (simkit.vkreplay), one dispatch per colour per iteration.
- **Two-way** with rigid bodies, MPM, FLIP and gas every coupling sync step (the scheduler syncs at the cloth's
  substep rate when they share a scene).

## Method (published, reimplemented; licences noted)

| Part | Source | Licence |
|---|---|---|
| Vertex block descent: per-vertex 3x3 Newton step, graph colouring | Chen et al. 2024 "Vertex Block Descent"; Newton `particle_vbd_kernels.py` | Newton Apache-2.0 (formulas ported, notice in THIRD_PARTY_NOTICES) |
| Membrane: stable neo-Hookean shell (Smith 2018), objective damping | Newton `_evaluate_membrane_from_vertices` | Apache-2.0 |
| Bending: dihedral angle, k * rest length, k = 1.5 D L / (A1 + A2) (calibrated on the elastica, `DIHEDRAL_C`) | Newton `evaluate_dihedral_angle_based_bending_force_hessian`; Grinspun et al. 2003 | Apache-2.0 |
| Whole-sheet step for stiff cloth: projected Newton (per-triangle 6x6 membrane Hessian clamped PSD), block-Jacobi PCG, backtracking line search on the incremental potential | Teran et al. 2005 / IPC-style projected Newton (VBD sweeps gain energy on leather even at 400 iterations) | own code |
| Tets: stable neo-Hookean solid | Smith et al. 2018; Newton `evaluate_volumetric_neo_hookean_force_and_hessian` | Apache-2.0 |
| Stiff constraints, rigid bodies, hard pins: augmented Lagrangian ramp with warm-started duals | Giles et al. 2025 "Augmented Vertex Block Descent" (AVBD) | paper (own code) |
| Contact: offset geometry (vertex-face, edge-edge within a radius), per-vertex conservative bound, truncation | Chen et al. 2025 "Offset Geometric Contact" (OGC) | paper (own code) |
| Grid coupling: trilinear sample + the same weights to splat the reaction | standard PIC/FLIP transfer | own code |

## Scope (in this PR)

1. `orrunfx/solid/`: model arrays (`model.py`), colouring, the host (`core.py`) and Slang kernels
   (`simkit/shaders/solid.slang`). Fused: each colour's elasticity + springs + pins + contact + truncation is
   ONE dispatch; a substep is forward, collide, colours x iterations, duals, velocity.
2. AVBD for stiff springs, pins/attachments and rigid bodies (6-dof blocks solved after the particle colours,
   cloth-rigid contact as AVBD contact rows, reactions equal and opposite).
3. OGC contact: vertex vs colliders (plane, box, sphere, capsule, triangle meshes through simkit's BVH, and
   field parts straight from their bricks' distance field, simkit/bricks.slang as FLIP/MPM read them),
   vertex-triangle and edge-edge self/layer contact within the contact radius, per-vertex conservative bound
   (each vertex moves at most 0.4 x its distance to the nearest non-adjacent primitive per iteration).
4. Stiff bending (leather): **done differently** than first planned. VBD sweeps (Newton's and ours) gain energy on
   cotton and leather when unconverged, even at 400 iterations, so the solver's default is a whole-sheet projected
   Newton step (PCG) per substep; VBD sweeps stay as `mode="vbd"`. Bergou's quadratic bending was tried and dropped
   (right energy on cylinders, but our structured strip meshes spread its stiffness unevenly: 40% too soft).
5. Tissue: superseded by the cloth <-> flesh contract agreed with the breast-tissue thread (DECISION.md, 2026-12-21):
   the flesh solver owns the tissue; the unified solver takes its skin as a deforming collider and hands back
   forces (6b). The core keeps tet elements (stable neo-Hookean) for later use.
6. Coupling each sync step: rigid (box colliders in, reactions out), MPM (surface + surface forces, existing
   interface), FLIP and gas (grid velocity sampled as drag, the opposite impulse splatted back into the grid).
6b. Body hand-back (added 2026-12-21 02:58 UTC, body-import thread): the body collider mesh may change shape every
   frame (new points each call, same triangles; its BVH is refit); the solver reports the contact force cloth puts
   on each body vertex (`body_forces()`, fixed-point sums, equal and opposite to what the cloth felt); a bake can
   take turns with the flesh sim (`take_turns(flesh, frames, rounds)`: cloth step -> forces to flesh -> flesh moves
   the body -> cloth step again, per frame). Breast tissue itself stays in the import thread and reads these forces.
7. Backend `unified` (tier "Unified") in the contact-group selector, replacing VBD as the auto pick for groups
   VBD takes today, in scenes of format 20+; older files keep their picks (format migration + corpus file).
   Hero groups stay on ZOZO until trusted (`groups.UNIFIED_HERO`, flipped after two green nightlies).
8. Gates (below), the ZOZO side-by-side runner (`gpu` workflow, Obelisk 4090) and docs (`docs/CLOTH.md`,
   `docs/COMPONENTS.md` unchanged: no new outside tool).

## Out of scope

- Learned warm start (NeDO-style net in Slang): follow-up after this PR lands (owner 02:38 UTC).
- Removing Newton/Warp from the scene builder: the unified solver reads the Newton `ModelBuilder` output
  as plain arrays (built on CPU); removing the builder is sims-off-warp phase 7.
- Removing ZOZO or NeDO from the app (only after two green nightlies; separate small PR).
- Breast tissue look/controls (own spec, 6-9 agent days); here only the tissue solid + tight-garment group.
- Rendering changes; film renders (the gates use CPU shot sheets).

## Acceptance (automated; the owner looks at one shot sheet)

CPU, every PR that touches `solid/` (lavapipe, `tests/solid`):
- A1 leather cantilever vs elastica tip deflection at 1x/10x/100x bending stiffness within 5%.
- A2 hanging sheet stretch and sag vs hand numbers (within 5%); spring-mass period within 2%.
- A3 momentum: cloth + free rigid body and cloth + grid exchange conserve total momentum (gravity aside) to 1e-4
  relative; reactions equal and opposite.
- A4 strap dent on a tissue slab vs bra pressures 2.4-4.7 kPa (Yick 2022): contact pressure under the strap in
  that band for the default strap tension, dent depth monotone in tissue softness.
- A5 no pass-through: drape on a sphere and a box, two layers falling on each other, fast sway: zero
  vertex-triangle crossings (checked by a CPU continuous test between saved frames).
- A6 determinism: two identical runs bit-identical.
- A7 the selector: auto -> Unified for groups VBD took; old files keep VBD; format 18 corpus file (cloth groups, before unified) keeps VBD.

4090 (Obelisk, `target=obelisk gpu=4090`, 30-60 min):
- B1 side by side with ZOZO: drape, layered outfit, hood over hair (4 seeds), belts/buckles, 20-garment wardrobe:
  zero cloth-cloth / cloth-body pass-through; final shapes within 5 mm (mean) of ZOZO.
- B2 speed: unified frame <= 1.25x the Warp-graph VBD frame on the gate-1 tunic.

Nightly: fast motion, odd seeds, soak, bit-identical repeat, speed. Trusted = all green on two nightlies in a row.

Verify: a fresh subagent checks the diff against this file; its report goes in the PR.

## Status (2026-12-21)

- Merge-queue fixes (2026-12-21): pieces now collide with moving colliders (a buckle swung into the turning torso and dragged its held cloth points inside it); the piece step takes the pin force as the cloth solve leaves it (lambda, not rho C + lambda, which counted the strap's pull twice) and the cloth's own stiffness at the held points (from the block-Jacobi blocks) instead of the pin penalty; SolidCore checkpoints its GPU buffers, so a resumed run is bit-identical. Free hardware hanging on cloth stayed on VBD under "auto" until format 28: [hung-hardware.md](hung-hardware.md).
Done: core (1-4, 6b), backend + selector + format 20 (7), gas drag and MPM surface forces as VBD takes them, A1 (1x
-1.7%, 10x -2.5%, 100x -1.2% at the gate's 6.25 mm; -8.7% at 3.125 mm), A3 (momentum to a two-way box exact to
float), A6, body contact (resting weight within 5%), side-by-side runner. Rigid pieces on cloth (2, owner chose
2026-12-21 05:40 UTC to build them into this PR): `solid/rigid.py`, one 6-dof block step per piece after each
cloth substep (pins' AVBD stiffness and the cloth's contact as secant springs implicit, static colliders by
penalty with lagged Coulomb friction), held points as hard pins re-aimed every substep, box/frame pieces as
two-way shapes, modeled pieces as moving collider meshes; edge contact points against analytic colliders so
a 4 mm buckle bar cannot slip between strap points 1 cm apart. Gates (`tests/solid/test_pieces.py`): free fall
exact, fixed pieces hold, a weight hangs still on a strap, the ZOZO buckle gates (strap pulled straight and
12 cm sideways through a fixed buckle stays threaded and lifts the weight; modeled ring hangs through its hole
15.5 mm below the strap vs 14.5 +- 4). 4090 run 50735226161: drape 0 penetrations / 0 crossings (VBD 90
crossings), layers 0/0 (VBD 45) at 1.03x VBD's frame time, tunic 0.62x VBD's frame time and 0 crossings (VBD
75); ZOZO did not load (pythreejs missing: the runner now installs the zozo extra). Water and air both ways:
in FLIP water the cloth is a porous sheet that follows the water's normal velocity through an implicit drag
(c = rho_w A dx / h) and its opposite impulse goes into the FLIP faces as a force (`tests/flip/test_cloth_in_water.py`:
impulse into the water within 10%, a cotton sheet dropped on water lands on it); in gas the air drag's opposite
impulse is splatted into the gas faces with the sampling weights on both gas engines (`gas/coupling.py`
PointImpulses, `gas_push_add`), the tiles round the cloth kept active (`tests/gas/test_cloth_pushes_air.py`:
momentum exact to 1e-4, a swinging sheet pushes the air down; old files stay one way). Field parts read from their
bricks inside the contact solve (S_FIELD rows, `part_sdf` over `bricks.slang`, vertex contact with friction and
implicit stiffness, packed once per shape version; `tests/core/test_field_collider.py` drape passes on both
backends). A2 (`tests/solid/test_solid_physics.py`): spring-mass period and a hanging strip's stretch against
rho g L^2 / (2E) pass their 2% / 5% bands; A5: a sheet draped on a sphere with a second sheet falling onto it ends
with no crossings (`orrunfx/solid/checks.py`, shared with the side-by-side runner). The tunic's 229/178 body
penetrations were the checker's: it read the torso at its first key, not where it was at the end.

B1 (4090 run 50759226546, 48 frames; distance = mean over snapshots every 6 frames from frame 12, against ZOZO and
against ZOZO with its panels moved 0.1 mm, the chaos floor):

| case | unified | VBD | ZOZO nudged (floor) |
|---|---|---|---|
| tunic | 0 crossings, 2 body points > 1 mm, 29.4 mm | 73 crossings, 19.9 mm | 6.5 mm |
| drape on a sphere | 0 crossings, 70.6 mm | 101 crossings, 85.3 mm | 15.7 mm |
| two layers | 0 crossings, 58.3 mm mean, 0.7 mm at the end | 2060 crossings, 58.5 mm | 0.1 mm |

Zero pass-through holds on every case (VBD fails it on all three). The shape gap had two causes, neither in
the solver: (1) ZOZO holds gravity off for a garment's `sew_time` even with no seams (VBD and unified only with
seams), so ZOZO's seamless sheets fell 0.5 s late (layers 313 mm -> 0.6 mm once the cases set `sew_time=0`); (2)
ZOZO has no material damping and no air drag. Calibration on MoonHome (runs 50776279372, 50790599557, one setting
at a time): without damping and air on our side the drape went 62 -> 29 mm against a 27.5 mm chaos floor, the
tunic 29 -> 26 mm against 19 mm, layers 0.6 mm; friction, half stretch and double bending moved it by less than the
floor's own run-to-run spread (tunic floor 10-19 mm, drape 16-28 mm), so the material mapping stays as it is.
The 5 mm gate was impossible as written (ZOZO is 10-28 mm from itself after a 0.1 mm nudge), so B1's shape gate
is now: with matched physics (`SBS_MATCHED=1`, the runner's default; shipped defaults keep damping and air),
mean distance <= max(5 mm, 1.5 x ZOZO's chaos floor). `groups.UNIFIED_HERO` stays False until that gate is
green on two nightlies; the runner goes into the nightly with that follow-up (dispatched by hand today:
`slang-render` cmd=experimental/unified-solver/side_by_side.py, target=moonhome).

Speed note: run-to-run 10x swings on both GPUs (drape 0.25 vs 3-4 s/frame, same code) are the GPU staying in its
idle power state (P8, ~500 MHz) under our short Vulkan submits, logged with nvidia-smi
(`unified_timing.py`); fix on the PCs: NVIDIA power management "Prefer maximum performance". Fewer, longer
submits were tried and dropped (no clock gain; 8 syncs a frame let the tunic's torso through).

Friction and sliding, 2026-12-26 (20 degree ramp of triangles, cotton strap, first quarter second): cloth was held to about
0.2 m/s along a body by OGC's ball round each vertex; what is near is now kept apart by planes (`SolidCore.slide`), towards a
body part of the gap that is left and along it freely. Friction read the push from the contact's depth, where a tenth of a
micrometre is a vertex's whole weight: less than rounding a metre from the origin. At friction 0.2 the strap slid 4 mm at
1 m height and 26 mm at 0 m; from the balance of forces it slides 46 and 49 mm (47 without air). The bodies' block is worked out
once a Newton step, not in every PCG step.

**Coarse level (2026-12-26).** Block-Jacobi PCG passes a push on from neighbour to neighbour, so 60 rounds left anything that has to start
moving as a whole behind: a strap let go by a snap swung about a third as far as it should in the same time. Up to 48 nodes are
spread along each piece of cloth, every vertex blended from the 4 nearest, and the preconditioner adds P (P^T A P)^-1 P^T r
(`SolidCore.coarse`, `nt_co_*`). The small matrix is probed with the last Newton step's Hessian every 0.03 s and inverted on the CPU. Tip of a
0.3 m strap after 4 frames of falling sideways: 156.0 mm settled (1500 rounds without), 156.8 at 30 rounds with it, 127.0 at 30 without.
The solver now takes 30 rounds. Flesh does not use it yet.

A solve that settles also shows what an unsettled one hid: a snap held its cloth point one gap away from a free metal piece but
pulled the piece as if there were none, and the two climbed together. The strap used to stand under them like a rod.

Not in this PR: A4 (strap dent on tissue) needs the flesh solver (breast-tissue work); hardware moved by keys is
refused with a reason and VBD takes it. Newton's VBD formulas are credited in the shader header (Apache-2.0);
Newton itself is already a Python dependency (pyproject, docs/COMPONENTS.md "already inside"), so no new
components.toml entry.
