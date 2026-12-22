---
name: cloth-lineup
description: Cloth solver lineup decision (ZOZO / VBD / NeDO) and cloth-flesh interface
---
Status: decided (2026-12-21); implemented by unified-solid-solver
- Owner 2026-12-21: solver pick must be per ITEM not per scene; settle it now. First approved a contact-group selector, then superseded 02:31 UTC: build ONE unified Slang solver (VBD/AVBD + OGC + leather fix + tissue tets + two-way MPM/FLIP/gas coupling) in ONE PR, 9-12 agent days. ZOZO = test reference, plus leather tier if the leather gate fails. Supersedes off-warp phase 5.
- Warm start later (owner OK 02:40): own NeDO-style net soft -> leather (stiffness input, energy-trained, in Slang, guess only), own PR, data on MoonHome, RunPod only for training after asking, terminate pods.
- ZOZO probe (4090): rigid bodies push back (slow), mid-run forces and fluid grids work, 20 garments 1.2 s/frame; cannot take externally moved colliders mid-run or contact-force readback. ZOZO is stronger, not faster (46-437 s/frame big cases). Code: branch `claude/project-thread-dio11p` (`experimental/zozo-probe`, no PR).
- Cloth <-> flesh interface (agreed with breast-tissue thread): BodySurface in (x, v per skin vertex per substep), BodyContact out (pressure Pa capped 8 kPa, force, mask), 1-substep lag; no ZOZO alternation; tight garments on the unified solver.
- Today (before unified PR) code picked per SCENE (`Scene.settings.cloth_backend`); ZOZO one-sim guard is `cloth_zozo.py` App.busy.
- Doc: project files `sims/cloth-lineup/DECISION.md`.
