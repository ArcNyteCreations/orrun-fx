---
name: fr7-gates
description: Read for FR7 hero/finger gates, nightly cron status, and rc.1 scope ruling
---
Status: merged (PRs 498, 508, 531, 532, 574); weekly cron currently OFF
- Owner ruling 2026-12-18: FR7 is NOT an rc.1 blocker; weekly regression check only. Look bar = finger gate + head-skin judges. FR7 has NO 4090 result yet.
- Weekly cron (Sun 02:00 UTC, Obelisk) turned OFF in PR 574 until film v2 lands (comment line in slang-render.yml; STATE.md says how to re-enable).
- Gate design: Khronos props (SciFiHelmet, AntiqueCamera, Corset, Avocado) vs Cycles; FLIP <= Cycles noise floor + 0.03; hero VRAM <= 16 GB. Finger skin vs Mitsuba volpathmis with a real 60 um epidermis mesh; per-region FLIP <= 0.03, dE of mean <= 1. Vellus vs Cycles Principled Hair Huang. Code: bench/fr7.py, bench/fr7_ab.py (blind A/B HTML), tests/test_fr7.py.
- Lessons: SciFiHelmet import timed out at 200 min (1000-3000 cells/axis): now child processes with budgets, FR7_PROP_CELLS 512.
- Owner rules: after every GPU/CI run check ~5 min after start (right runner, no early fail), then at expected finish; report failures at once. Manual workflow dispatch was blocked by auto mode; FR7 forced to label obelisk, never MoonHome. Do not dispatch while Obelisk is busy.
- Flaky: issue 534 (test_fr1_matches_warp lavapipe hang).
- Gotchas: bench/cycles.py add_curves needs python ints (bpy 5.3); QT_QPA_PLATFORM=offscreen + libegl1 for import.
