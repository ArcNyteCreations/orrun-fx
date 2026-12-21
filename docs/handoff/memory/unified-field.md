---
name: unified-field
description: Read for brick/field store decisions, budgets and naming
---
Status: merged U0-U2 (PRs 330, 354, 397) (2026-12-15)
- Budget: hard 512 = 692 B/brick memory, 902 disk; views < 6 us/splat (U2 2.7 us). Colour = 4x4 tiles per brick/facing, least-squares bake, BC7; ORM as one BC7 tile loses 3 dB.
- Edge cells: 3 planes/cell cannot hold ~1-cell grooves.
- Owner rules: splats import/export ONLY; Rust brick core top priority (no new numpy brick loops); no DamagedHelmet (partly NC), Khronos SciFi/Flight helmets (CC0) for tests.
- NAMING (owner 2026-12-18): user-facing "Field"/"field models", not "bricks"; app-wide rename later as its own thread, not started.
- Gotchas: Flight Helmet harness OOMs a 16 GB box; native core in cloud needs maturin build + pip install wheel.
- CHANGES.md is generated; decisions go in docs/handoff/decisions/.
