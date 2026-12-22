---
name: node-networks
description: Read for node graph track N1-N5, node look, and editor scale decisions
---
Status: merged N1-N5 (PRs 349, 353, 352, 371, 410); editor scale PR 433; N6 not started (2026-12-15)
- Decisions: nested networks in ONE flat graph (no SOP/DOP contexts); zones = start+end nodes joined by a "zone" wire; gas rides the geometry wire as voxel points. Scene format 7 (boxes/notes), 8 (subnets).
- Node look (owner picked 2026-12-15): obsidian card, 7 families geo/mod/fld/emi/sim/hair/out with medallion, solver slab, sim-zone brackets, 14 px sockets; CVD-checked palette; cooking = cyan, latched = amber.
- Editor scale: owner chose "fix Qt" (not a GPU canvas). 50k nodes: open 2.4 s, pan/zoom ~5 ms; edit 270 ms misses 100 ms bar (needs engine change lists).
- LATER: N6 bundles/closures + visual kernels.
- Gotchas: ty ratchet; ui_lint_baseline.json; previews on a Python ThreadPoolExecutor (QThreadPool deadlocked); int params must be sent as int.
