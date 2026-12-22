---
name: scene-composition
description: Read for scene format 13 composition (layers/refs/time) design
---
Status: merged (PR 524, 2026-12-18); rc.1 blocker done
- Owner chose "USD core subset now (L, R, P + time)". Plan docs/plans/scene-composition.md, design docs/COMPOSITION.md. Scene format 13 = compose block (motion blur took 14).
- Design: app keeps a flat Scene; layer files are sparse opinions (diff on save vs composition cached at load, merge on load); refs namespaced "ref:node"; placement = Transform nodes "ref::place<n>". Cloth/scene-held parts written whole. Brick manifest v2 per-chunk [id, sha, bricks, bytes, lo, hi, near]; bricks[].frames.
- Gotchas: diff needs a sentinel (None is a value); merge interprets $delete (use _union for orphan sets); hold the Usd.Stage or prims become invalid.
- Follow-ups (not built): Layers panel UI, variants/inherits, instance transform for referenced bricks, UsdVol/NanoVDB export, USD import, paging after town bench.
- Container: field tests need `uv pip install -e packages/splatchar --no-deps`; libEGL tests fail locally (env only).
