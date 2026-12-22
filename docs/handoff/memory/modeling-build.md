---
name: modeling-build
description: Read for modeling build PR 592 follow-ups and known gaps
---
Status: merged (PR 592, 2026-12-21)
- Scope: sculpt brushes/masks, seams, deforms, filters, curves (new node Field Spline), welds, UV/retopo (modes on the mode row). Plan + As built: docs/plans/modeling-build.md.
- Gaps: deform/sweep/weld numpy only (Warp/Rust fall back); weld ripple/tint/dent are estimates (docs/WELDING.md); sphere UV fill 46%; mask drawn as overlay dots; viewport sometimes draws fields as dotted points in shots (cause not found).
- LATER (owner, merge-now/pick-up-later): distance-health gate on brushes; side-by-side vs an outside SDF modeler; Rust/Warp ports; NURBS, radial symmetry, cross-object Project brush. Separate request: Heat Map view of sim heat on models (passed on).
- Gotchas: Windows CI wide font (judge room on full-word width); diff against origin/main merge-base; app tests need QT_QPA_PLATFORM=offscreen.
