---
name: cloth-as-field
description: Should cloth be a field/brick model: verdict, HOLD item
---
Status: parked (owner HOLD 2026-12-21 15:35 UTC; not needed for launch)
- Today: pattern -> `build_garment` sheet -> per-frame points+tris cache -> `render/orrun.py _cloth` draws meshes (+ USD). Gap vs the "render fields directly" rule.
- Verdict: per-frame voxelising the sheet into bricks = BAD (~50x memory, rebuild per frame, lost edges/hems). Shell-map hybrid = GOOD: posed prism shell from the sim sheet + rest brick store carrying weave/fuzz/colour (pattern 2D space = rest space); sim stays on the mesh.
- Re-check found `cloth/hero.py` already builds a thick shell (hems, seams, UDIM UVs) for USD only and `ShellMap.stretch()` exists: option B ~3-4 d (was 4-6). Main flaw: weave distorts under strain (no paper solves it).
- Owner approved option B at 03:58 UTC then reversed: HOLD, no spike (0.5 d normal-map vs rest store at 0/20/50% stretch) until he says. Value = hero nicety.
- Research file: project files `cloth-field/RESEARCH-2026-12-21.md`; plan `cloth-field/PLAN.md`. Estimates are reasoning, not measured.
