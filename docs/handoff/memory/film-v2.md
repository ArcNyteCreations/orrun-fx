---
name: film-v2
description: Read for film v2/v3 renderer speed work, what failed, and owner rules
---
Status: merged (PRs 576, 578; 2026-12-20/21)
- Result (4090): equal-error vs Cycles 0.78/0.70/0.59x (head/hand/body) at v3 on the old gate; later fair gate ~1.0x (see film-profile). Defaults: RT raygen film, walk loop, mesh-only programs, PRIN_LOBES, LAMB_NEE=2, walk_thr_rr=24, FEAT_SKIN (layered-skin code only when used).
- Plans: docs/plans/film-v2.md (full Results incl. every failed idea), film-v3.md. Tools: tools/slang/film_v2_gate.py, film_v2_profile.py, film_v2_tdr.py. TDR acceptance passed: longest submission 0.089 s.
- FAILED, do not retry: wavefront compute (path state through memory), SER (any), TraceRay/HitObject reorder (5x slower: spill), no-ray fall-through, path regeneration, LAMB_NEE=3, guided share, thr_rr changes, solid-angle lamps, walk_spill, rr_start/rr_sqrt (no gain).
- Owner rule 2026-12-21: NO diffusion-profile or approximate skin methods ("I don't want to sacrifice quality"); only unbiased same-image speedups.
- Cycles source read: same walk/light sampling method; gap was GPU execution (register/divergence), not algorithm.
- Tests: experimental tests/conftest.py forces Warp-era sampling for frozen-oracle tests; app tank-sim tests time out in container (no newton), env only.
- Ops: nightly slang-render cron can hold Obelisk 2+ h; MoonHome timings noisy.
