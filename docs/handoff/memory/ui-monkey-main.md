---
name: ui-monkey-main
description: How to diagnose UI monkey hangs/failures; PR 428 cause
---
Status: merged (PRs 428, 435, 452; 2026-12-15)
- "Window never idle in 600 s" was NOT a deadlock: each edit killed and restarted the sim process (3-13 s). Fix: `SimProcess.load/unload` reuse the running process (0.04 s). Also: Outliner lists Field Colliders and Hair; monkey drags only drawn sockets; node editor refresh for FIELD_COMMANDS (`FIELD_READS`).
- Diagnose: `ORRUNFX_LIVESIM_STACKS=240` dumps sim-process stacks per long request; no stack = child idle, time went elsewhere. The monkey is timing dependent; local repro needs `-n 4` contention. Full run 39/39 green on Windows and Ubuntu (Ubuntu 86 of 120 min).
- Later memory lesson: monkey tests use 6-8 GB each, so they run in one `xdist_group("ui_monkey")` (see sims-gas-flow-maps).
- New UI actions must be added to the monkey test (CLAUDE.md).
