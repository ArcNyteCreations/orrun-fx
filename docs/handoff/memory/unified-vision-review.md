---
name: unified-vision-review
description: Read for app-vs-vision scores and the unbuilt scene Map spec
---
Status: open (2026-12-19)
- Scorecard (0-10): grown body 2.3, UI 6.0, modeling 5.8, Map 2.3, sims 4.3. Verdict: unified scene/engine, not yet a unified tool. Code mode is the strongest path. Files: judges/2026-12-19/unified-vision/SCORECARD.md.
- LATER ITEM: the "Map" = spatial minimap of scene objects (Plan/Side/3D, height slice, click select + F fly, P peek, shot-camera frustum, proxies not meshes). Does not exist; spec in project files scene-map/SPEC.md (mockup's splat dots conflict with splats-import-only: use boxes + brick points).
- Harness gotchas: CPU sims need ORRUNFX_LAVAPIPE_ICD; fresh venv lacks splatchar and Rust core.
