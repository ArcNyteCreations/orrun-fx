---
name: sims-seamless
description: Plan to make all sims seamless: 3 PRs, picks, order, facts
---
Status: plan approved (2026-12-21); PR 1 open, PRs 2 and 3 start when it merges
- Plan: project files `sims/seamless/PLAN.md` (rev 2) + reports A-H. Owner approved 3 PRs 2026-12-21: (1) cache + boxless (~20-26 d, see sims-cache-boxless); (2) "Sims work together" (~50-60 d, gated commits); (3) Weather (~15 d, parallel with 2). Owner rule: new work = ONE PR each.
- PR 2 scope: shared sparse 8^3 grid (MPM 4^3 sub-blocks, memory gate first), Loki-style grid exchange, LAGGED coupling first, Sim Scene wrapping `coupling/scheduler.py`, rigid + hair off Warp to Slang, flesh after the unified cloth solver, liquid L2-L5, flow-map stability.
- PR 3: weather = moisture layer on gas (Thunderscapes ideas, fixed fall speeds).
- Facts: gas already checkpoints; `repeatable` costs 4.2x on Warp (do not default blanket); Cirrus repo has no licence (ideas only); Newton = fallback for MPM.
- Pick includes ORC1 + hash chain (invalidates old checkpoints) + K-frame checkpoints.
