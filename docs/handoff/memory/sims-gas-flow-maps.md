---
name: sims-gas-flow-maps
description: Leapfrog Flow Maps for smoke on simkit: shipped opt-in, open stability work
---
Status: merged (PR 512, 2026-12-20)
- Built: gas flow-map advection (RK4 maps, N2 B-spline, forces + gauge term, clamped BFECC, N=5), `gas/ring_gate.py` (Saffman 0.558), plume gate sweep. Warp fallback uses MacCormack.
- Owner 2026-12-17: "Ship opt-in, fix in a later phase". Default stays maccormack; there is NO node param or Gas Domain v4: flow maps only via `GasDomain.velocity_advection` / GasSettings (scripts, gates). Table of failures in `docs/PYRO.md`.
- KEY GOTCHA: transported impulse differs from velocity by grad(|u|^2/2); at open sides it gave 14 m/s sideways at plume exit. Fix = add h T^T J^T u at the RK midpoint. Clamp B-spline reads to the domain. Flow maps need Courant < ~1.5 (vk splits steps past 1.5).
- 4090: ring speed PASS (0.968 vs Saffman 0.963); leapfrog 2 passes at R/dx 24 (cores fatten 0.19R to 0.36R). Plume at dx 0.012 still blows up (VkResult -2 OOM), not a Courant issue.
- CI lesson: runner OOM ("shutdown signal ~89%" on ubuntu part 2) came from two UI monkey tests in parallel xdist workers (6-8 GB each). Fix = `pytestmark xdist_group("ui_monkey")`. FM keeps ~30 extra fields (memory).
- Open (not started): flow-map stability phase (fine-grid blow-up, core fattening), then a node param.
