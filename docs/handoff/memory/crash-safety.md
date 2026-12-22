---
name: crash-safety
description: Sim-in-own-process default, geo/autosave threads, kill test status
---
Status: merged (PR 363, 2026-12-14)
- Sim process default ON (`ORRUNFX_SIM_PROCESS=0` = in-process); UI reads `SimWorker.sim_frame`; `Engine.sim_elsewhere`; crash toast + log; `recovery.adopt_cache`. Geometry thread (`app/geo_jobs.py`, newest wins). Autosave thread when last copy > 512 KB (a time-based switch failed on Windows: fsync >20 ms). `ORRUNFX_VIEW_POINTS` cap.
- Tests: `tests/app/conftest.py` keeps in-process + `ORRUNFX_UI_GEO_SYNC=1` unless a module is marked `shipped_defaults`; UI monkey uses shipped defaults.
- Fuzz at release settings: Rust readers clean (8M runs); gas_domains:true crash fixed.
- NOT done: the 4090 kill run (`docs/handoff/KILL_TEST.md`). Known gap: contact_sheet, scene_image of a running sim, gas exports, bake_hair_hull still build an in-app sim.
