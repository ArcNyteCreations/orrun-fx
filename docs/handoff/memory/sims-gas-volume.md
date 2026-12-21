---
name: sims-gas-volume
description: Smoke/fire as a volume on simkit: LES, plume gate, look, status
---
Status: merged (PR 507, 2026-12-17)
- Gas ported to simkit (`gas/vk.py`, `simkit/shaders/gas.slang`, Warp kept as twin); FORMAT 11; Gas Domain v3 default = simkit; volume march in `app/vk/gas_volume.py`. No-Vulkan machines fall back to the Warp twin without subgrid.
- Added: Deardorff LES subgrid (v3 default), heat_release kW + inflow turbulence, plume gate (`gas/plume_gate.py`, quick CI gate in `tests/gas/`), look smoke|soot, ground bounce, fire glow, cast shadow.
- 4090 plume gate (Obelisk, D*/dx 9.9): heat ok, spread +24%, C_T -16%; FAIL C_W 0.71 and w slope, D*/dx under 10 (use dx 0.012). Inflow turbulence 0.3 was tuned at D*/dx 5 and over-mixes when finer. Handed to the flow-maps thread (see sims-gas-flow-maps).
- Owner look rule: smoke is a volume, never a solid.
- Gotchas: closed=63 + wind has no solution (never test); `test_layering` lets only promoted modules (`app/vk/rendered.py`) import orrunrender; v2 -> v3 upgrade turns on deardorff; slang-render `cmd` runs a file with no args.
