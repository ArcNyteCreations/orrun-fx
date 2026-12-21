---
name: rt-meshes-lamps
description: Read for real-time core meshes, lamps, ReSTIR DI and skin SSS
---
Status: merged (PR 510, 2026-12-17)
- Real-time core (pt.slang + rt.slang) now handles mesh triangles, all lamp types, emissive, SSS skin. Owner picked the full option: ReSTIR DI (restir.slang) + light tree, SHaRC-style hash cache only if meshes look noisy, Burley diffusion SSS (diffusion.slang) fed by FR4 cache.
- Mesh tris are opaque under MASK_PLAIN; lamp tris are non-opaque (never committed). film.light_arrays() shared by FilmRenderer and SlangRenderer.
- Numbers (4090, 1080p, ReSTIR on/off ms): live_lights 30.5/23.7, lamps 27.7/16.4, skin 15.8/12.0; ReSTIR noise ~0.4x plain. Skin tiles within ~2% of film; thin parts (ear) ~40% dark: known diffusion limit.
- Thin glass added to the core (tank was a frosted block). Gotcha: triangles ignore tmin (move the origin); reflect branch needs beta/(1-p).
- Open follow-ups: HDRI world in the core (core sees only an average), thin-part skin (single scattering or slab table), mesh hash-grid cache.
- Owner wants plain-language replies, not jargon.
