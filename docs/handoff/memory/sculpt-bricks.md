---
name: sculpt-bricks
description: Read for Sculpt-on-Rust-bricks decisions and the welding brush wish
---
Status: merged (PR 456, 2026-12-15)
- Owner decision: Sculpt REQUIRES the compiled core, no numpy twin (native.COMPILED_ONLY); its tests run in the Compiled core job only.
- Design: sculpt.rs SculptStroke (16 brushes); LayerGens base + work gen per corrective key; live preview throttled 90 ms.
- Known nit: sculpt_stroke takes the field at frame 0 (animated upstream replays).
- LATER (owner wish 2026-12-16): procedural photoreal WELDING brush set (spot, MIG/TIG ripples; heat tint/HAZ/spatter via paint layers). Research bead geometry and heat-tint data first. Partly built in modeling-build (estimates).
- GL shots need xvfb + QT_QPA_PLATFORM=xcb.
