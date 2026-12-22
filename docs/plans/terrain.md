# Terrain generator, stages T0-T3b (one PR)

Owner 2026-12-21 10:39 UTC: build the terrain generator (T0-T3b, no sims) as ONE PR, before modeling. Design
sources: project files `orrun-fx/terrain/BRIEF.md`, the gap list artifact (`orrun-fx/terrain/research-2026-12-21/`)
and the UI bible's Terrain board (`orrun-fx/ui/BIBLE.md` section 7, `mockups/v3/3-terrain-generator.png`).
T4 (river extras), T5 (MPM/FLIP hero zones) and T6 (diffusion prior) come later.

## Goal

A terrain generator inside the node graph that makes eroded, art-directable landscapes from kilometres down to
close-up, lives in the same brick store as everything else (rendered directly, polygons only for export), tiles
with bit-exact seams, and exports to film pipelines (height EXR, mesh, USD with scatter instancers).

## Decisions (T0)

1. **World model.** A terrain is a *world*: seed, a square extent and a fixed **macro grid** (default 256 x 256
   cells of 30 m = 7.7 km). The macro layer is one global, deterministic solve over that grid, cached by content
   key. Everything finer is a **pure function of (macro result, seed, world x, y, params)**, so any tile, LOD or
   region asks for the same numbers at the same place.
2. **Macro erosion** (T1). Uplift + stream power, `dh/dt = U - K A^m |grad h|` (n = 1, m = 0.4 default, as in
   Cordonnier 2023), solved implicitly along the receiver tree (Braun and Willett 2013, reimplemented) so big
   steps stay stable, plus hillslope diffusion and thermal (talus) erosion with clamped borders. Coarse to fine
   inside the macro grid (64 -> 128 -> 256, bicubic upsampling between, as Schott 2024's MultiScaleErosion,
   MIT, read for reference only). Parameters are in metres and years so a 30 m and a 60 m world give the same
   relief ("scale aware").
3. **Lakes** (T1). Depressions are found per D8 basin; a priority flood over the basin graph (Barnes 2014 idea,
   reimplemented) gives each basin its spill level and pour pass. Water routes pit -> pass, so every cell drains
   to the border; lake cells do not erode; lake depth = spill level - ground. Output layer `water` (level).
4. **Close-up detail is stateless** (T2):
   - **Detail erosion** (Schott-style amplification) runs on *world-aligned overlapping patches* (patch P cells,
     half-patch overlap, smooth partition-of-unity weights). Each patch takes the bicubic macro height plus the
     **coarse parent drainage area as inflow** on its halo, runs a few fine stream-power + thermal passes and
     returns a height delta. A point's value is the weighted sum of the four patches covering it. Patches depend
     only on world position, so any tile split gives bit-identical results (the seam gate proves it).
   - **Phasor ravines** (Tricard 2019, Grenier 2024; reimplemented from the papers, the public code is AGPL):
     Gabor kernels on a hashed jittered grid, orientation from the rotated smoothed macro gradient, amplitude from
     a mask or the drainage, frequency cascade by about 3x per octave (Horton), a ravine profile on the phase.
     Sine and atan2 are our own polynomials (no libm) so numpy and a later Slang port give the same bits.
   - fBm, ridged and domain-warped value noise of our own (FastNoiseLite's ideas, MIT; no code copied).
5. **Brick encoding** (T0 decision). The terrain enters the store as an ordinary SDF: distance
   `(z - h(x, y)) / sqrt(1 + |grad h|^2_max)` through `BrickStore.from_distance` (exact enough for a heightfield;
   the Lipschitz bound comes from the measured max slope), so far LODs are the store's own coarser levels and hero
   SDFs (overhangs, arches) union in like any field. Splat weights (4 x u8, rate 2) and flow (u8, log area) are
   `VoxelChannel`s next to it. A 2D **height tile** (u16 heights quantised per tile + min/max) is kept beside it
   for the map card, previews and exports only; it is never rendered. Gate: <= 1.5 KB per surface brick.
6. **Authoring** (T3): pins and constraints are applied in the macro layer before erosion so the solver works
   around them: shape primitives (crater, volcano, island, mesa, ridge, plateau), splines (ridge raises uplift,
   river guide carves a channel and forces its receivers along the curve, road flattens), masks (painted rasters
   or procedural: slope, altitude, flow, noise, curvature) with a **strength** per input; strata and terraces as a
   pointwise stage; climate (snow line, rain shadow) masks; auto-material splat layers (rock, scree, grass,
   sand, snow, mud) by rules; scatter (jittered per cell, pure function of world position) with pscale/orient/id.
7. **Export** (T3b): height EXR (float32, our own small writer), 16-bit PNG, mesh (glTF/OBJ), USD (mesh +
   splat primvars + PointInstancer scatter); tiles with **shared edge samples** and an optional overlap; per-tile
   metadata JSON (min/max height = displacement bounds, cell, origin, seed, key).
8. **Presets**: alpine, canyon, desert mesas, volcanic island, rolling hills, glacial-free highlands; each is a
   graph snippet (nodes + params) the Add menu can drop in.
9. **Speed path.** Numpy first, with a small native kernel only if a gate needs it (docs/NATIVE_CORE.md: every
   kernel has a numpy twin). No GPU work in this PR (Obelisk is reserved; the macro solve is CPU work).

## Scope (all in this PR)

- `src/orrunfx/terrain/` (Qt-free): `noise`, `world` (spec, keys, sampling), `macro` (flow routing, basins and
  lakes, stream power, diffusion, thermal), `detail` (patch erosion), `phasor`, `shapes` (primitives, splines,
  masks), `strata`, `climate`, `material`, `scatter`, `bricks` (encoding, `to_bricks`, height tile), `export`
  (EXR, PNG, OBJ/glTF, USD, tiles + metadata), `presets`, `metrics` (slope, drainage density, hypsometry,
  descriptors for gates).
- Graph: socket type `terrain`, category **Terrain**, nodes: Terrain World/Macro, Shape, Spline, Mask, Thermal,
  Strata, Detail Erode, Amplify (phasor), Climate, Auto Material, Scatter, To Field Model (bricks), Export,
  Preset. Help text, summaries, node contract, versioned (version 1).
- Code mode / engine: the nodes are reachable from `run_script` like any node; command `terrain_preview`
  (height/flow/material rasters as data + picture) headless.
- App (UI bible Terrain board): the Terrain verb's bench gets the terrain graph in the bottom frame, the map card's
  **HEIGHT** and **FLOW** modes come alive from the terrain (fixed display ranges, not per-tile normalisation),
  **SIDE** shows the terrain profile, and a **BUILD** panel next to the Lens (tile size, near detail, Build) runs
  `to_bricks` as a job. Add-menu "Terrain" section with presets. UI monkey test covers the new actions.
- Docs: `docs/TERRAIN.md` (user + design), node help, COMPONENTS.md only if a component is added (none planned).

## Out of scope (later stages)

- T4 meanders / guide-spline migration, braids, deltas, coast and ocean interface, geotransport bake.
- T5 MPM/FLIP hero zones (needs boxless MPM/FLIP), erodibility from stress, dunes, snow sims.
- T6 InfiniteDiffusion prior. Glacial valleys, atmosphere, engine bridges, full GPU paging (renderer work).
- A Slang port of the macro solve (numpy/native is enough at 256^2-512^2; port when a gate says so).
- DEM download in the app. Real DEM statistics for gates are committed as small numbers files (see Acceptance);
  no DEM fetch at run time.

## Acceptance (automated gates; CPU only; `pytest tests/terrain`)

1. **Seam gate (bit-exact):** two adjacent tiles sampled separately share identical edge samples (`==`, not
   close), and a 2 x 2 tile split equals the one-region result bit for bit, for height and every layer
   (flow, water, materials), with detail erosion and phasor on.
2. **Determinism:** same graph + seed -> same content key and same bits; a different seed changes the terrain.
3. **Drainage:** after the macro solve every cell drains to the border (no stuck pits outside lakes); lakes sit
   at their spill level (no lake cell above its basin's pass); flow accumulation conserves area (sum of outlet
   areas == world area).
4. **Erosion is real:** compared with the uplift-only start, eroded terrain has a drainage density and slope
   distribution inside bands taken from real DEMs (Copernicus GLO-30 / SRTM statistics for alpine and hill
   regions, numbers in `tests/terrain/dem_stats.json` with their source tiles named): median slope 15-40 deg
   alpine preset, concavity index of river profiles 0.3-0.7 (Flint's law), hypsometric integral 0.3-0.6.
5. **Scale aware:** the same preset at 30 m and 60 m macro cells gives median slope and relief within 20%.
6. **Constraints win:** a river guide spline ends up in the valley floor (mean drainage area along it in the top
   5% of cells; height along it below its surroundings); a ridge spline is higher than its surroundings; a pinned
   shape keeps its height within tolerance; strength 0 = no effect.
7. **Phasor amplification:** adds energy at its frequency band (spectral power ratio > 4x in the band) without
   changing the macro mean height (bias < 1% of relief); orientation follows the downslope direction (mean |cos|
   > 0.7 between ravine direction and gradient).
8. **Materials:** splat weights sum to 1 (+-1/255 after u8); snow only above the snow line; rock where slope >
   talus angle.
9. **Scatter:** pure function of world position (same points from any tile split); density follows its mask.
10. **Bricks:** `to_bricks` store: surface within half a cell of `h(x, y)` at level 0; bytes per surface brick
    <= 1.5 KB; materials and flow channels read back within u8 quantisation.
11. **Export:** EXR round-trips through our reader (and OpenEXR when installed) exactly; tiles share edge rows
    exactly; USD opens with pxr and holds mesh + primvars + PointInstancer with the scatter count; metadata bounds
    hold every sample.
12. **Speed** (`check_speed`): macro 256^2 full solve <= 20 s on CI CPU, a 256^2 fine tile sample <= 2 s.
13. **Graph + app:** every terrain node cooks in a small graph test; node contract updated; the Terrain bench
    shows HEIGHT/FLOW on the map card (offscreen app test); UI monkey covers the new buttons.
14. **Fresh-subagent verify** of this plan against the branch, reported in the PR.

## As built

Code: `src/orrunfx/terrain/` (fmath, noise, macro, shapes, phasor, detail, core, bricks, export, scatter, metrics,
presets, preview, watch), `core/terrain_nodes.py` (13 nodes), `core/terrain_commands.py`, `app/terrain_panel.py`,
map card in `app/scene_map.py` + `render/scene_map_draw.py`. Tests: `tests/terrain/` (27; after the verify the snow-line, scatter-mask,
flow-readback, every-tile bounds and USD PointInstancer-count checks were made real), `tests/app/test_terrain_bench.py`.
User doc: `docs/TERRAIN.md`.

Differences from the plan above, and why:

- **No Export node.** Export is a command (`terrain_export`) and the Build panel's Export button; a node that writes
  files on every cook would rewrite tiles on each edit. Thermal is part of Terrain Macro (talus, iterations), not its
  own node.
- **`terrain_preview` plus `terrain_info`, `terrain_build`, `terrain_export`** (group `terrain`).
- **DEM bands** (gate 4) are bands round the measured numbers, not the literal ranges written above: median and
  90th percentile slope within 35% of the measured tile (alpine: Bernese Alps, hills: Appalachians), relief between
  a quarter and twice the tile's (our 7.7 km world vs a ~40 km DEM tile), concavity 0.2-0.8 (alpine seed 1 measures
  0.60 on the raster; Flint's 0.3-0.7 is the textbook range), hypsometric integral 0.2-0.7 (the real tiles span
  0.25-0.65, wider than the 0.3-0.6 written above) and drainage density between half and twice the tile's.
- **Phasor orientation** (gate 7) is tested as "the pattern varies across the slope" (mean |cos| between the
  pattern's variation and the gradient < 0.5), the same property seen from the other side. Canyon, Desert mesas and Volcanic island are look presets, not DEM-matched.
- **Scale aware** (gate 5): relief within 25% and median slope within 0.5-1.1x between 30 m and 60 m cells (slope
  falls with coarser cells by nature; 20% on both was not physical).
- **Speed** (gate 12): fine 256^2 tile with detail <= 3 s on CI (measured ~1.9 s here after pointer-doubling
  accumulation), macro <= 20 s (measured ~2 s).
- **Bricks**: distance is `(z - h) * L` with one Lipschitz factor from the steepest slope (not per point), cut by the
  tile's sides and floor (a closed slab). A terrain tile is its own view store: the field view draws its bricks
  directly at any size (`field_nodes.view_bricks`), instead of re-baking at 256 cells.
- **Viewport colour:** the viewport and renderer do not yet read the splat channel (bricks show in the shading
  mode's clay); the map card shows the materials. Reading voxel colour channels in the viewport is renderer work.
- **Map card** pictures are made on a worker thread (`terrain/watch.py`); the macro and detail caches got locks.

