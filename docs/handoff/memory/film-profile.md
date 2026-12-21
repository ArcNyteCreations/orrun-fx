---
name: film-profile
description: Read for Nsight GPU Trace findings and the stop-speed-work ruling
---
Status: merged (PR 589, 2026-12-21); speed work STOPPED by owner
- Owner 2026-12-21 14:25 UTC: STOP renderer speed work (film ~= Cycles). Do not resume unless asked. Parked levers: idle lanes (divergence), slangpy frame copy speed. No RunPod for profiling; reserve the 4090 via coordinator first.
- Nsight Graphics GPU Trace on the 4090: SM 21-22%, RT cores 6-8%, VRAM 0.3%, warp occupancy 17-20% (255-register limit), ~8-11 of 32 lanes active. Bound by divergence + register-limited occupancy, not traversal or memory.
- Fair gate (plan docs/plans/film-v4.md): 1.08 / 1.17 / 0.98x Cycles (head/hand/body). Old gate was unfair (Cycles marginal rate vs film window incl. fixed cost).
- Fixed ~30 ms per render = slangpy to_numpy of a 4 MB sum on Windows (~190 MB/s). Rendered view reads back every update: follow-up.
- Working ngfx command pattern: GPU Trace Profiler with --start-after-submits/--limit-to-submits, --architecture Ada, Throughput Metrics. Never pass --platform (hangs).
