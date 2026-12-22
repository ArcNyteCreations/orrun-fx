---
name: rigging-r2b
description: Read for soft-weights rig design (R2b) and open gaps
---
Status: merged (PR 425, 2026-12-15)
- Code: rig/weights.py (volume weights, strokes, locks, transfer), splatchar model/skin.py (SkinStore Newton inverse, LBS/DQ), rig spec "skin". A part is soft OR bound to one bone.
- Open: GL viewport cannot compile the skin node (CPU trace ~1.2 s); weights are a dense grid not bricks; FR9 shell hookup pending; next planned R3.
- Gotchas: ty ratchet 0 diagnostics in new files; splatchar CI runs ruff format --check (format only touched files from packages/splatchar).
