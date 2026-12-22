---
name: hair-cloth
description: Hood-over-hair fix (hair volume shell) and ZOZO vs VBD cost notes
---
Status: merged (PR 369, 2026-12-14)
- Finding: the hood leak was cloth draping between hair guides (~3 cm apart) and under pinned roots, not GPU-only. Fix: two-way VBD cloth collides with a hair volume shell (`hair/hull.py`, from the roots' sphere fit), moved each handover; Hair Object v2 (`cloth_rests_on_hair`), v1 keeps old behaviour.
- Gate measure = odd crossings from root, 4 fixed nudged seeds all must pass, thresholds unchanged. CPU after: two-way 0%, one-way 3.6% (gate 5%).
- Nightly fix: on the 4090 "auto" picked ZOZO for the hood (cloth->hair lagged not counted as two-way). Now auto -> VBD for cloth->hair lagged and `_hood` pins VBD.
- Owner 2026-12-14: "I'm not manually running tests": all 4090 checks automated (`gpu_repeat`, `look_still` markers).
- Why ZOZO is kept (2026-12-15): only guaranteed contact + true stiff leather; costs = one-way, one run per machine, own process, patched fork. Later idea: hair volume pressure inside VBD's implicit solve.
- Gotcha: Warp CPU is deterministic; CUDA float atomics vary run to run. Hair now planned off Warp in "Sims work together".
