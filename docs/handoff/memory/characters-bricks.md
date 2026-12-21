---
name: characters-bricks
description: Read for the character-on-bricks plan C0-C3 and its hard-won lessons
---
Status: merged C0-C2 (PRs 307, 403, 430); C3 folded into grown-hand PR 453 (2026-12-15)
- Owner bar: finger macro, 2 cm frame, vellus hair visible. Splats are import/export only.
- Skin detail = recipe channels + hit-time displacement, not finer bricks. Skin values stored as surface tiles: melanin stored, Lab derived. BC6H FAILS dE 0.5 at nail folds, so hero stores (hands, face) use f16 tiles r=8 (0.25 mm texel); body uses bc6h.
- Bricks format v2 only when hero instances or bc6h/f16 present. Hero stores are separate instances; nail beds carved into the hand SDF.
- Gotchas: standalone hero store has bricks outside its cover with no tiles (test inside the cover). New species traits appended LAST (keeps seeded founders). Core may not import the renderer (tests/test_layering.py).
- Reference photos: owner decided on three Wikimedia Commons images (CC0 / CC BY-SA / CC BY); do not ask for owner photos again. MicroGlam is NC-only.
- LESSON (C3): macro close-ups looked like "butter" while the fist was warped. Always show whole-object labelled views; gates must include a shape check against real proportions.
- Owner 2026-12-15: MHR body mesh is temp tech; grown-from-anatomy path later superseded by import-base.
