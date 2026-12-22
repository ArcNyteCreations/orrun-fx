---
name: sims-look-rules
description: Owner rules for sim look and sim process (research first); read before any sim work
---
Status: standing owner rules (2026-12-16/17)
- Render each material as what it is: granular = visible grains (Newton grain-rendering style; skin at most as underlay), smoke/fire = volume never a surface, liquid = surface. Sand in water: sediment separates, water turns turbid (coupling, later).
- Owner 2026-12-16 20:56: "why are we always reinventing the wheel". Before building any solver/material: survey best published models, measured/validation data and open-source code, write a short brief with a pick, get the owner's go, then build. Take equations + validation data; write our own Slang; reference-code licence does not matter for reading.
- Reference sims to examine: Newton MPM examples, Taichi Elements, Genesis, DEM (LIGGGHTS, Yade) for grain look.
- Owner 2026-12-17: eventually multi-sim scenes (snow/sand/mud + water, cloth, rigid, smoke) -> now planned as "Sims work together" (see sims-seamless).
- Owner: one GPU; GPU runs only when truly needed; batch fixes per shot run; measure locally first.
- Owner 2026-12-17: "That looks great" style approvals come from real-app shots; owner reviews look shots before merge.
