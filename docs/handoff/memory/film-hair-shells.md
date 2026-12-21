---
name: film-hair-shells
description: Read for hair strands and posed-body shells in film mode
---
Status: merged (PR 500, 2026-12-18)
- Ported strands (FR8) and shells (FR9) into FilmRenderer (before: it refused them). Hair model: Huang 2022 near-field microfacet, round fibres (EGSR 2025 hair LOD later for whole heads).
- Oracle: frozen fr8_*/fr9_* Warp goldens in tests/data/warp_ref.
- Design: scene.slang scene_query handles shells (one call site) and strands after field tasks; link-time `SCENE_HAIR/SCENE_SHELLS` constants exported true by FilmRenderer.scene_constants. LAMP_MASK moved 0x02 -> 0x08 (0x02 = MASK_SHELL).
- Owner feedback: hairs too dark. Cause: strands.vellus default melanin 0.12; default now 0.03; slang_scenes.vellus_macro pins 0.12 so frozen fr8_vellus still matches.
- Not in scope: strands riding a shell; the app Rendered view carries no strands/shells.
- Process rule: GPU PR runs need the `gpu` label; keep GPU use minimal, one batched run.
