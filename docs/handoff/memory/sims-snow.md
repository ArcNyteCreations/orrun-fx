---
name: sims-snow
description: Snow on Cam-Clay MPM: model, gates, reality gate, open items
---
Status: merged (PR 490, 2026-12-19)
- Model: NACC Cam-Clay (Gaume 2018) on Hencky; dense side = consistency-condition return; loose side = min(ellipse, MC line) so heaps form; cohesion softens and heals; E from density. Presets powder_snow 100 kg/m3, packed_snow 350. MPM Body v2 (v1 keeps Stomakhin snow; old-scene test in `tests/data/scenes/`).
- Gates `tests/mpm/test_snow.py`: compaction, tension, wave, footprint, heaps, block drops. Not met: 1 m drop gives 2 pieces plus crumbs, not >=5 clumps.
- Look: owner wants snow read as visible ice grains everywhere (grains on both snows, 16/particle), not smooth skin; not over-reflective. Per-grain glints, rest-offset textures move with the material.
- Reality gate (owner 2026-12-19): measured against CC0 snow photos on SUNLIT crops (`tests/look/snow_reality.py`, plan `docs/plans/snow-reality-gate.md`). Packed passes; powder fails only glint 0.138% vs limit 0.10 (the limit was my estimate).
- Lessons: no more one-fault-per-round hand tuning; lock a reference first; powder pits were the surface kernel (2.5 -> 4 fixed). One GPU only: batch changes into one shot run.
- Open (not started): powder glint gate, packed clumps (Voronoi weak faces idea; a 1 m drop crushes ~2/3 of the block first, so needs an impact/crush look), per-grain size spread.
