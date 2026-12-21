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
| Bending: dihedral angle, k * rest length | Newton `evaluate_dihedral_angle_based_bending_force_hessian` | Apache-2.0 |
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
4. Stiff bending (leather): warm-started AVBD duals on hinges, Chebyshev acceleration, extra iterations on
   stiff colours. **Research risk**: if the leather gate fails, ZOZO stays the leather tier.
5. Tissue: tet soft solids (`SoftBody`), inner vertices driven by the posed body (kinematic AVBD pins); a tight
   garment (bra, corset, waistband, strap) pulls the body's tissue region into its contact group.
6. Coupling each sync step: rigid (box colliders in, reactions out), MPM (surface + surface forces, existing
   interface), FLIP and gas (grid velocity sampled as drag, the opposite impulse splatted back into the grid).
6b. Body hand-back (added 2026-12-21 02:58 UTC, body-import thread): the body collider mesh may change shape every
   frame (new points each call, same triangles; its BVH is refit); the solver reports the contact force cloth puts
   on each body vertex (`body_forces()`, fixed-point sums, equal and opposite to what the cloth felt); a bake can
   take turns with the flesh sim (`take_turns(flesh, frames, rounds)`: cloth step -> forces to flesh -> flesh moves
   the body -> cloth step again, per frame). Breast tissue itself stays in the import thread and reads these forces.
7. Backend `unified` (tier "Unified") in the contact-group selector, replacing VBD as the auto pick for groups
   VBD takes today, in scenes of format 18+; older files keep their picks (format migration + corpus file).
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
- A7 the selector: auto -> Unified for groups VBD took; old files keep VBD; format 18 corpus file loads.

4090 (Obelisk, `target=obelisk gpu=4090`, 30-60 min):
- B1 side by side with ZOZO: drape, layered outfit, hood over hair (4 seeds), belts/buckles, 20-garment wardrobe:
  zero cloth-cloth / cloth-body pass-through; final shapes within 5 mm (mean) of ZOZO.
- B2 speed: unified frame <= 1.25x the Warp-graph VBD frame on the gate-1 tunic.

Nightly: fast motion, odd seeds, soak, bit-identical repeat, speed. Trusted = all green on two nightlies in a row.

Verify: a fresh subagent checks the diff against this file; its report goes in the PR.
