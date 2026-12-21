---
name: terrain-research
description: Read for terrain design pick, licence cautions and owner calls
---
Status: merged as research; build done (see terrain-build); later phases parked
- Pick: stateless macro layer (stream power + uplift) in far bricks, phasor-noise amplification for close-up, bounded MPM/FLIP hero zones writing back to bricks, hero features as spline/mask/SDF constraints. Hundreds of km viewable (stateless + LOD bricks); full sim no.
- Order: T0-T3b (no sims, ~18-22 d), T4 river solver, T5 hero zones (blocked on boxless MPM/FLIP), T6 InfiniteDiffusion (weights licence unread). Keep diffusion prior optional, not branded AI.
- Corrections: geotransport and Schott 2024 multi-scale erosion are NOT tile-stable (optional baked macro only). Decide heightfield-in-bricks encoding in T0 (1.5 KB/brick). Add lakes, thermal, strata, auto-material, EXR/USD export, bit-exact tile-seam gate.
- Licence: GPL do-not-copy (richdem, TopoToolbox, Blender ANT, ymir; test-time oracles ok); phasor noise must be reimplemented (only AGPL code). MIT refs: Schott spe_shader.glsl, terrain-descriptors, FastNoiseLite, whitebox-tools. DEM sources: Copernicus GLO-30, AWS terrain tiles.
- Owner: likes the Unified Field basis; declined adding a 200 km fly-over gate; terrain waits for simulation work (2026-12-21).
