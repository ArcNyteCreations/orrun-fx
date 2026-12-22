---
name: sims-liquid
description: Liquid FLIP phase L1: pick, plan, gates, lessons, remaining L2-L5
---
Status: merged (PR 566, 2026-12-20; L1 only)
- Pick: keep plan = FLIP/APIC on a hashed sparse grid, later Phase-Field-FLIP; ST-FLIP (SIGGRAPH 2026, CPU, no code) for big steps; pressure MG-PCG; whitewater = Weta wet foam. Skip LBM, flow maps, neural. Plan `docs/plans/sims-liquid.md`.
- Owner 2026-12-19: NO domain boxes ("like the other sims"): sparse blocks follow the water, walls/ground = colliders, kill height + particle budget.
- Phases: L1 core + water look + spray (done); L2 foam/bubbles/air, L3 viscosity/surface tension, L4 coupling + ST-FLIP + Kleefsman gate, L5 ocean (not started; folded into "Sims work together").
- Gates: Lobovsky dam break PASS at dx 5 mm (errors -5..+16%, -33% at 80 mm probe), speed 36 ms/substep at 0.97 M particles (4090), volume 1%, resume bit-identical. Pressure is Jacobi-PCG.
- Look: water surface from water particles only; spray in its own store (0.2-cell droplets); owner "Love it" on film render. Presets (dam_break etc.) still SPH.
- Scene format 15 = water (main took 14 for motion blur); old SPH scene test kept.
- Lessons: APIC C on cut stencils must fit about used faces' centroid (else 15x energy gain); spray phase read at substep-start position; buoyancy = pressure on box surface; liquid steps at its own CFL; film.slang Beer-Lambert needs an in/out toggle; SimpleNamespace state is not checkpointed.
