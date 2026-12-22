---
name: unified-solid-solver
description: Unified Slang cloth/solid solver (PR 586): method findings, gates, follow-ups
---
Status: merged (PR 586, 2026-12-21 18:41 UTC)
- Plan `docs/plans/unified-solid-solver.md`; code `simkit/shaders/solid.slang`, `src/orrunfx/solid/{model,core,rigid}.py`; scene format 20 (`settings.cloth_unified`; 18 = cloth_groups PR 584).
- Findings: VBD sweeps gain energy on stiff cloth even at 400 it -> added whole-sheet projected Newton + PCG + line search (PSD-projected membrane Hessian per triangle). Discrete-shell bending was ~2.5x too stiff -> Bergou quadratic bending. Rigid parts (hardware) = host 6-dof pieces; FLIP = porous-sheet drag + opposite impulse; gas = PointImpulses (both engines).
- ZOZO compare: ZOZO is chaotic (0.1 mm nudge -> 8-13 mm). Gap was physics not materials: ZOZO holds gravity off for sew_time and has no damping/air drag. Gate: mean <= max(5 mm, 1.5x nudged-ZOZO floor), `SBS_MATCHED=1`. ZOZO refuses stacked flat layers.
- Lessons: lavapipe segfaults if a brick read sits inside shape/energy loops (own `part_contact` functions); queue failures were buckle passing through a moving torso (rigid statics lacked moving colliders) and double-counted rho; `SolidCore` before_checkpoint/after_restore saves all GPU buffers as one blob.
- GPU: 10x run-to-run swings = GPU stuck in P8 (~500 MHz) under short Vulkan submits; ask for "Prefer maximum performance"; cloth GPU work goes to MoonHome (Obelisk reserved).
- Follow-ups (own PRs): free-buckle swing on the cloth gate (then drop `cloth_unified.auto_refusal`, which keeps free hardware on VBD under auto), nightly side-by-side with a multi-nudge floor, keep the GPU busy in code, keyed hardware, warm-start training.
- Owner: numpy as host setup only is fine.
