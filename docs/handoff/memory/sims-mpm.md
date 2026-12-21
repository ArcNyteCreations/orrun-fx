---
name: sims-mpm
description: MPM Lite (sand/mud/jelly) on Slang: design, gates, lessons, look rule
---
Status: merged (PR 467, 2026-12-16)
- Design: MLS-MPM + APIC, quadratic B-splines, explicit; sparse 4^3 blocks, fixed-point int64 P2G (repeatable); recorded once. Materials: jelly, sand (Klar DP), mud (Herschel-Bulkley). Code: `simkit/shaders/mpm.slang`, `orrunfx/mpm/`, `solvers/mpm.py`, `docs/MPM.md`.
- Gates `tests/mpm/test_physics.py`: sand collapse runout 60% of Lube (rate-independent DP limit; mu(I) is the fix if shots need it), mud slump 0.218 vs 0.205, checkpoint resume bit-identical. 4090: sand 0.37 ms/substep at 125k particles, 8.8 ms at 4M.
- Look: surface bricks built on GPU (`mpm_surface.slang`, Yu-Turk anisotropy); sand shown as render grains (16/particle, `mpm/grains.py`); seeding lattice caused rings, random-in-cell fixed it; paler sand per owner.
- OWNER RULE (all sims, 2026-12-16): render each material as what it is. Sand/snow = visible grains, smoke = volume, never liquid-like skins. Sand in water should separate and change water look (coupling, later).
- Open: mud surface texture and sharp fold creases (owner: "can wait").
- Gotchas: checkpoint walker must skip `orrunfx.simkit` (Vulkan handle ints segfault); alloc sizes live in a SimpleNamespace so restores can't desync; nn-distance is a bad compaction metric.
- Env: GPU shots via `slang-render.yml` with `cmd=`; Qt offscreen on Windows draws UI text as boxes (harness only).
