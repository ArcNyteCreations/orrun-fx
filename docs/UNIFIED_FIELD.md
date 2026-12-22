> **STALE BANNER (2026-12-21).** Size tables using Gaussians/SplatSet are legacy measurements; splats are import/export only.

# Unified material field

One adaptive field per object (shape, matter, spectral light, motion) in a sparse tree of 8x8x8-cell bricks,
read and written by the modeler, every solver and the renderer; splats, quads, particles and strands become
throwaway views made from bricks. The design is the owner's doc "Beyond fields and splats"; the phases are in
`docs/handoff/TRACKS.md` ("Unified material field"). U0 is built, U1's colour question
is measured ("Colour test", "Colour quality"), the owner approved U1 (Dec 14) and U2 (Dec 14): the store is
built and its views are made from it (U2 below); the Field Views node is the only part of the app that uses them yet. Splats are import and export only
(owner, Dec 14): the store is the only storage form and the viewport and renderer read bricks, never splats.

## U0: the baseline (built)

`python -m orrunfx.unified.baseline` (`src/orrunfx/unified/baseline.py`) takes one reference field model and
turns it into every element kind Orrun FX has today, with today's own code, then records bytes per element (in
memory and on disk) and the time of each conversion. Nothing in the app uses it.

- **Reference objects.** `hard`: a 1 x 0.6 x 0.4 m box with a chamfered 12 cm bore (hard surface). `smooth`:
  two balls blended together (organic). Each is meshed at 256 and 512 cells along its longest side.
- **What is made.** Quads from the narrow-band mesher (`fields/mesh.py`), split into triangles; one splat per
  triangle (bound with splatchar `bind`, packed into `SplatStore`, streamed with `stream.build_splats`);
  1M particles filling the object (a `Geometry` wire with P, v, Cd, pscale, age, id, and a point stream folder);
  20,000 straight 16-point fibres on its surface (`hair.Strands`, `fibre_gaussians`, the store's hair block);
  gas voxels 4 mesh cells wide over its inside (`gas.TileGrid` with every solver field, and a VDB file).
- **Bricks.** The 8x8x8-cell bricks the surface passes through at the mesh's own cell (centre within half a
  brick diagonal of the surface) are what U1 would store for the object. For each surface form, "break even"
  is that form's bytes divided by the bricks (or their voxels): the cost at which a brick store is no bigger.
- **Gate.** `tests/unified/test_baseline.py` checks the measured sizes against the layouts other docs give by
  hand (184 B SplatSet, 32/26 B SplatStore, 82 B hair Gaussian, 96 B particle, 4 B per gas field) and that
  every per-area and per-brick number is the row's bytes over the same counts.
- **Machine.** The numbers below are from a 4-CPU cloud container with no GPU and the compiled core on
  (2026-12-14). Bytes do not depend on the machine; seconds do. Raw results: `docs/unified/u0/*.json`.

### Bytes per element (hard object, 512 cells, cell 2.25 mm, 28,328 cm2 of surface)

| Kind | Form | Where | Elements | B per element | B per cm2 |
|---|---|---|---:|---:|---:|
| quads | Geometry wire (P, N float64; int64 topology) | memory | 643,306 quads | 89.0 | 2,021 |
| triangles | Geometry wire (P float64; int64 topology) | memory | 1,286,307 triangles | 45.0 | 2,043 |
| triangles | meshstream folder (all LOD levels) | disk | 1,286,307 triangles | 55.8 | 2,532 |
| splats | splatchar SplatSet (bound, float64) | memory | 1,286,307 splats | 184 | 8,355 |
| splats | SplatStore (f32 positions) | memory | 1,286,307 splats | 32.0 | 1,453 |
| splats | SplatStore (q16 positions) | memory | 1,286,307 splats | 26.0 | 1,181 |
| splats | orrunfx.stream/1 splat folder (all LOD levels) | disk | 1,286,307 splats | 112 | 5,095 |
| particles | Geometry wire (P, v, Cd, pscale, age float64; id int64) | memory | 1,000,000 particles | 96.0 | |
| particles | orrunfx.stream/1 point folder (Cd, all LOD levels) | disk | 1,000,000 particles | 36.5 | |
| strands | hair.Strands (float32 points, per fibre ids) | memory | 20,000 fibres | 504 | |
| strands | HairSplats (one Gaussian per segment) | memory | 300,000 hair Gaussians | 82.0 | |
| strands | SplatStore hair block (f32 positions) | memory | 300,000 hair Gaussians | 42.0 | |
| gas | TileGrid solver state (28 fields) | memory | 712,704 voxels | 112 | |
| gas | VDB file (density, temperature, vec3 vel) | disk | 712,704 voxels | 11.5 | |

In memory the sizes per element are the same for every object and resolution (the JSON files have all four
runs). The disk forms vary a little with the shape (splat folder 103 B a splat on the smooth object, 112 B on the
hard one). Strands are 28 B per point plus 56 B per fibre; the gas VDB keeps only non-zero voxels, so its bytes
per voxel depend on how full the tiles are.

### Conversion times (hard object, 512 cells; 4 CPUs, no GPU)

| From | To | Elements | Seconds | ns per element |
|---|---|---:|---:|---:|
| field | quads | 643,306 | 7.026 | 10,922 |
| quads | triangles | 1,286,612 | 0.562 | 437 |
| quads | Geometry wire | 643,306 | 0.017 | 26.7 |
| triangles | meshstream folder | 1,286,307 | 2.028 | 1,576 |
| triangles | bound splats (splatchar SplatSet) | 1,286,307 | 5.181 | 4,028 |
| bound splats | world splats (pose) | 1,286,307 | 8.276 | 6,434 |
| world splats | SplatStore f32 | 1,286,307 | 0.305 | 237 |
| world splats | SplatStore q16 | 1,286,307 | 0.303 | 235 |
| world splats | splat stream folder | 1,286,307 | 1.256 | 977 |
| field | particles (fill) | 1,000,000 | 1.283 | 1,283 |
| particles | point stream folder | 1,000,000 | 0.765 | 765 |
| strands | hair Gaussians | 300,000 | 0.182 | 607 |
| hair Gaussians | SplatStore hair block | 300,000 | 0.082 | 273 |
| field | gas tiles (activate) | 712,704 | 0.045 | 62.9 |
| field | gas density (sample) | 712,704 | 0.163 | 229 |
| gas tiles | VDB (density, temperature, vel) | 712,704 | 0.118 | 165 |

The smooth object meshes about twice as fast (4.8 us a quad); every other step costs the same per element.

### Bricks and break even

| Run | Cell | Quads | Bricks | Quads per brick | Break even with SplatStore q16 | with the quad wire | Today's total* |
|---|---:|---:|---:|---:|---:|---:|---:|
| hard 256 | 4.51 mm | 161,204 | 4,650 | 34.7 | 1,802 B/brick (3.52 B/voxel) | 6.03 B/voxel | 32 B/voxel |
| hard 512 | 2.25 mm | 643,306 | 20,126 | 32.0 | 1,662 B/brick (3.25 B/voxel) | 5.56 B/voxel | 30 B/voxel |
| smooth 256 | 4.34 mm | 160,958 | 3,011 | 53.5 | 2,780 B/brick (5.43 B/voxel) | 9.29 B/voxel | 48 B/voxel |
| smooth 512 | 2.17 mm | 643,958 | 11,966 | 53.8 | 2,798 B/brick (5.47 B/voxel) | 9.35 B/voxel | 48 B/voxel |

\* Quad wire + SplatStore q16 + splat stream folder + meshstream folder: what an object that is both modelled
and rendered as splats holds today, all of which the field replaces.

Quads per brick hold steady as the cell halves (bricks grow with the square of the resolution, like quads), so
the break even is a property of the shape, not of the resolution: hard surfaces with flat faces and edges give
fewer quads per brick than smooth ones.

### The target U0 sets (owner's decision: "U0 sets the bytes-per-element target")

- **A static surface brick, every channel, at rest in memory: at most 1.5 KB on average (3 B per voxel).** That
  is under the compact splat store on the worst object measured (hard surface, 1,662 B a brick), so the field
  is never bigger than the smallest form Orrun FX keeps today, and it is 10x under today's total of the forms it
  replaces (about 15 KB a brick on the hard object).
- **On disk, streamed with all LOD levels: at most 3.5 KB a brick**, the meshstream folder's cost; the splat
  stream folder (7.2 KB) is the limit not to exceed.
- **Views from bricks (U2) at least as fast as today's chain**: a splat view from bricks under 6 us a splat on
  these 4 CPUs (field to quads, triangles and SplatStore today: 5.5 + 0.4 + 0.2 us a splat), and the pose step
  (6.4 us a splat on the CPU) gone for anything that does not need it.

What follows for U1 (measurement, not a decision): a dense float16 distance alone is 2 B a voxel (1 KB a brick),
which leaves about 0.5 KB a brick for matter, light and motion. Dense per-voxel channels do not fit; channels
other than shape have to live at a coarser rate (per brick or per sub-block), motion only on bricks that move,
and the distance itself near 1 B a voxel (8-bit within the brick's band). The "physics as compression" test
(waiting on U0) now has its numbers to beat: the table above.

### Re-running

```text
python -m orrunfx.unified.baseline --object hard --resolution 512 --out hard-512.json --markdown
```

`--particles`, `--fibres` and `--gas-cell` change the counts. On the owner's 4090 PC the bytes stay the same and
the seconds should be re-measured; nothing here uses the GPU yet.

## Colour test (U1's first gate, measured)

The owner's worry about the field was colour: can it keep a textured prop's colour without UVs, and should that
be a colour per voxel or a flat colour layer? `python -m orrunfx.unified.colour <prop.gltf>`
(`src/orrunfx/unified/colour.py`) reads a prop's base-colour textures and measures both against them.

- **Props.** Two free (CC0) Khronos sample models, used as test input only and not in the repo: SciFi Helmet
  (23k triangles, one 2048 map, 12.6 MB as RGB8) and Flight Helmet (95k triangles, four 2048 maps and one 1024,
  53.5 MB). Get them from `github.com/KhronosGroup/glTF-Sample-Assets` (`Models/<name>/glTF`).
- **Stores.** *Per voxel*: RGB in every voxel of each 8x8x8 brick the surface passes through, read trilinearly.
  *Flat layer*: each brick holds an r x r tile per facing direction the surface takes in it (+x, -x, +y, -y,
  +z, -z), read bilinearly in the tile of the point's facing. *Fitted layer*: the same with the tile on the
  plane of the surface's mean normal and sized to it. Sizes are RGB8, the texture's own unit, without mips.
- **Scoring.** Millions of points spread over the surface by area; the stores are built from one set (about 6
  points a texel, standing in for a bake) and scored on another against the texture at the same points: PSNR in
  8-bit sRGB (higher is better; about 40 dB is hard to tell apart by eye) and the 99th percentile error. The
  texture "re-baked" (its texel grid moved half a texel) is the fair bar: any colour taken from a texture into a
  new layout pays that once.

| SciFi Helmet (texture 12.6 MB) | MB | PSNR dB | 99% error (of 255) |
|---|---:|---:|---:|
| UV texture re-baked, same size | 12.6 | 44.3 | 8 |
| UV texture at half size | 3.1 | 38.7 | 15 |
| **Flat layer, 4x4 tiles, texel-sized** | 13.2 | 39.1 (40.1 with 3x the bake points) | 12 |
| Flat layer, 8x8 tiles, texel-sized | 15.3 | 38.1 | 13 |
| Fitted layer, texel-sized | 12.7 | 38.3 | 13 |
| Per voxel, voxel = 2 texels | 20.7 | 33.1 | 31 |
| Per voxel, voxel = 1 texel | 85.7 | 36.9 | 17 |

| Flight Helmet (textures 53.5 MB) | MB | PSNR dB | 99% error (of 255) |
|---|---:|---:|---:|
| UV texture re-baked, same size | 53.5 | 41.1 | 10 |
| UV texture at half size | 13.4 | 37.5 | 17 |
| **Flat layer, 4x4 tiles, texel-sized** | 42.2 | 36.5 | 18 |
| Fitted layer, texel-sized | 40.5 | 32.7 | 33 |
| Per voxel, voxel = 2 texels | 57.7 | 30.2 | 48 |
| Per voxel, voxel = 1 texel | 265 | 31.9 | 37 |

Flight Helmet was built from 2.4 points a texel (24M points, the cap); on SciFi Helmet going from 3 to 18 points
a texel added 2.6 dB to the flat layer (`SciFiHelmet-convergence.json`), so its flat-layer rows are low by about
that. Raw results: `docs/unified/colour/*.json`.

What it shows:

- **Flat layer, not per voxel.** At a similar size the flat layer is 6 dB better (SciFi: 39 dB at 13 MB against
  33 dB at 21 MB). Per voxel needs 6 to 7 times the memory for less accuracy, smears small text and mixes the two
  colours where faces meet at a sharp edge, and its 3D blocks cannot use the GPU's block compression.
- **Against the UV texture**, the flat layer at the same memory looks like the texture at half its resolution:
  about 4 dB under a same-size re-bake. The difference shows only in close-ups of the finest detail (printed text,
  stitching).
- **Simple tiles win.** 4x4 tiles beat 8x8 (fewer folded surfaces share a tile), and fitting tiles to the surface
  did not help. A 4x4 RGB tile is exactly one GPU compression block (BC1/BC7), so the layer can be stored
  compressed 4 to 8 times like a texture.
- **Where the gap comes from.** Every stored colour here is a re-bake of the texture, sampled at random points.
  A direct bake (reading the texture at each texel's centre) should close part of the gap; colour painted or
  simulated straight into the layer (rust, scorch, paint) has no re-bake at all.

Gate for U1 (colour test): colour is a flat layer of 4x4 tiles per brick and facing, not a voxel channel. The open part was
closing the last ~4 dB against a same-size texture with a direct bake; until then imported textured props are
best kept as mesh and texture. Side-by-side pictures (texture, flat layer, per voxel, texture at half size, with
close-ups) are in the project files (`orrun-fx/unified/colour/`); they are not in the repo.

## Colour quality: closing the gap (measured)

The owner asked what brings the flat layer up to full texture quality without blowing the size and speed budget.
`python -m orrunfx.unified.colour_quality <prop.gltf>` (`src/orrunfx/unified/colour_quality.py`) measures the
candidates on the same props and scoring as the colour test: PSNR against the texture at 500,000 fresh random
surface points, plus bytes, seconds to bake and microseconds to read a point.

- **Direct bake.** Tiles are baked from an even grid of surface points (4 a texel along each side on SciFi
  Helmet, 2 on Flight Helmet, which has 4x the texels) instead of random points, and fitted by least squares to the
  bilinear read: the best tile for the reader, not a blurred average.
- **Block compression.** A 4x4 tile is one GPU block: BC1 (8 bytes) or BC7 (16 bytes). Our BC7 encoder uses
  only mode 6 (one colour line, 16 steps), so its numbers are a floor: a full BC7 encoder can only do better.
  ASTC 4x4 is the same 8 bits a texel. With compression, tiles finer than the texture's texel still fit.
- **Adaptive tile size.** Per brick and facing, 1x1 or 2x2 RGB8, or 4x4 or 8x8 BC1 or BC7, picked to minimise
  error plus a price per byte (the "lam" sweep in the JSON). Plain areas take one colour; printed text takes 8x8.
- **Coarse + detail.** A layer with bricks twice as large (BC7) plus a BC1/BC7 detail tile only where it misses.
- **Palette and patch atlas (VQ).** One 256-colour palette for the prop (1 byte a texel), and a shared atlas of
  4,096 mean-free 4x4 patches learned from the prop that each tile points into (mean colour + patch number).
- **Each mesh keeps its own tiles**, as each object keeps its own bricks in the field. The colour test let a
  prop's meshes share tiles; on Flight Helmet that alone cost 3.4 dB (leather, glass and hose overlap).
- Points whose own brick has no tile for their facing (0.01 to 0.3% of points: slivers the bake grid missed) read the
  nearest neighbouring brick's tile. Before this they read an arbitrary tile, which cost several dB on Flight.

"B per brick" is the colour's share of an 8x8x8 surface brick when the brick's cell is one texel (a surface
brick holds 28 to 36 cells of surface: U0's hard and smooth objects). If colour must be twice as fine as the
shape, multiply by 4.

| SciFi Helmet (texture 12.6 MB) | MB | B per brick | PSNR dB | 99% error |
|---|---:|---:|---:|---:|
| UV texture, BC7 (what a game loads) | 4.2 | 44-56 | 54.9 | 2 |
| UV texture re-baked, same size (colour test's bar) | 12.6 | 131-169 | 44.3 | 8 |
| Colour test's flat layer (random-point bake) | 13.2 | 137-177 | 39.1 | 12 |
| Fitted 4x4 tiles, texel-sized, RGB8 | 13.4 | 140-181 | 41.8 | 8 |
| Fitted 4x4 tiles, texel-sized, BC7 | 4.5 | 47-60 | 41.6 | 8 |
| **Fitted 4x4 tiles, 0.75 texel, BC7** | **7.6** | **79-102** | **43.8** | **6** |
| Fitted 4x4 tiles, 0.5 texel, BC7 | 16.1 | 168-216 | 46.1 | 4 |
| Fitted 4x4 tiles, 0.75 texel, BC1 | 3.8 | 40-51 | 40.7 | 9 |
| **Adaptive tile size** (lam 1) | **4.8** | **49-64** | **43.1** | **4** |
| Adaptive tile size (lam 3) | 3.3 | 34-44 | 42.5 | 5 |
| Coarse + detail (lam 0.3) | 4.2 | 44-56 | 41.4 | 8 |
| Palette 256, 0.75 texel | 7.6 | 79-102 | 43.7 | 6 |
| Patch atlas 4096, 0.75 texel | 2.6 | 27-35 | 40.1 | 12 |

| Flight Helmet (textures 53.5 MB) | MB | B per brick | PSNR dB | 99% error |
|---|---:|---:|---:|---:|
| UV textures, BC7 | 17.8 | 49-63 | 52.0 | 3 |
| UV textures re-baked, same size (colour test's bar) | 53.5 | 146-189 | 41.1 | 10 |
| Colour test's flat layer (random-point bake, meshes sharing tiles) | 42.2 | 115-149 | 36.5 | 18 |
| Fitted 4x4 tiles, texel-sized, meshes sharing tiles | 42.8 | 117-151 | 39.1 | 12 |
| Fitted 4x4 tiles, texel-sized, RGB8 | 43.1 | 118-152 | 42.5 | 9 |
| **Fitted 4x4 tiles, texel-sized, BC7** | **14.4** | **39-51** | **42.1** | **10** |
| **Fitted 4x4 tiles, 0.75 texel, BC7** | **24.5** | **67-87** | **44.4** | **7** |
| Fitted 4x4 tiles, 0.5 texel, BC7 | 52.1 | 142-184 | 45.8 | 6 |
| Adaptive tile size (lam 0.3) | 17.4 | 48-62 | 42.4 | 9 |
| Adaptive tile size (lam 3) | 8.2 | 22-29 | 40.5 | 10 |
| Coarse + detail (lam 0.3) | 11.6 | 32-41 | 41.1 | 11 |
| Palette 256, 0.75 texel | 24.5 | 67-87 | 41.9 | 11 |
| Patch atlas 4096, 0.75 texel | 7.9 | 21-28 | 39.9 | 13 |

Raw results, with every row (BC1, averaged bakes, the whole lam sweeps, bake seconds, read microseconds, how often
each tile size is picked): `docs/unified/colour/*-quality.json`.

What it shows:

- **The gap is closed.** Fitted BC7 tiles at 0.75 texel reach a same-size re-bake of the texture (SciFi 43.8
  against 44.3, Flight 44.4 against 41.1) at 60% and 46% of the texture's RGB8 memory; at 0.5 texel they beat it
  on both (46.1 and 45.8 dB) at 1.3x and 1x. That is what any colour taken from a texture into a new layout can reach, so
  imported textured props no longer have to stay as mesh and texture for colour's sake.
- **What did it, in order:** the least-squares bake from an even grid (+2.5 to 3 dB over the colour test at the
  same size); each mesh keeping its own tiles (+3.4 dB on Flight); BC7, which costs only 0.2 to 0.5 dB against
  RGB8 and pays for tiles finer than the texture. BC1 costs 2 to 4 dB: fine for distant LOD, not for close-ups.
- **Adaptive tile size** is the most compact way to near-full quality when the bake grid is dense (SciFi: 43.1 dB
  at 4.8 MB, 38% of the texture; 27 to 57% of tiles need only one colour). On Flight, baked from half as many
  points per texel, its 8x8 tiles had too few points to fit and it only matched plain BC7 tiles.
- **What didn't:** the patch atlas (vector quantisation) is small but 3 to 4 dB worse; real props have little
  exact repetition. The coarse + detail layer is beaten by adaptive tile size at every size. A 256-colour palette
  matches BC7 on SciFi Helmet (few distinct colours) but is 2.5 dB under it on Flight Helmet and has no hardware
  filtering; BC7 holds up on both.
- **Budget.** At brick cell = texel, BC7 colour is about 40 to 100 B of the 1.5 KB a brick (adaptive: 35 to 65 B).
  Colour twice as fine as the shape is 160 to 400 B, still inside the ~0.5 KB left beside a 1 KB float16 distance.
  On disk, block-compressed tiles stay as they are (LOD adds a third), well inside 3.5 KB.
- **Speed.** Reading a point is 0.4 to 0.9 us in numpy here (0.8 to 2 us on Flight Helmet's millions of tiles;
  adaptive 1.8 and 5.7 us, read in groups by tile size), mostly a binary search for the tile; a brick store
  indexes its tiles directly. On a GPU, tiles packed in a BC7 texture atlas get
  hardware decoding and filtering (a 4x4 tile is one block; reads clamp inside it), so colour adds little to the
  6 us a splat view budget. Baking is a one-off at import: 70 to 150 s per layer for a prop in numpy here.
- **Not measured:** roughness, metal, normal and occlusion maps (more layers of the same kind, more bytes), and
  lit renders. Nothing here renders a field: there is no field renderer yet.

Gate for U1, updated: colour is a flat layer of 4x4 tiles per brick, facing and object, baked by least squares
and stored BC7; 0.75 texel for props that need full texture quality, adaptive tile size where memory matters.

## U1: the brick store (built)

`src/orrunfx/unified/bricks.py` (`BrickStore`) holds one object as bricks; `blocks.py` has the GPU block
codecs; `materials.py` measures the material maps and imports textured props; `budget.py` checks U0's targets.
Nothing in the graph, the solvers or the viewport uses the store yet (views from bricks are U2).

### What a store holds

- **Grid and levels.** Bricks of 8 x 8 x 8 cells. Level `l` has cells of `cell * 2^l`; level `l+1` brick `b` is
  the parent of level `l` bricks `2b .. 2b+1`. The top level is dense over the object's padded box, so every read
  resolves; below it a brick is kept when one of its corners is within 1.8 cells of the surface (more than
  half a cell diagonal, so every cell the surface crosses has its corners at its own level). Further out, reads
  come from the coarser levels. Bricks are sorted by Morton key and found by a binary search.
- **Shape.** One byte per cell corner (512 B a brick): the signed distance within +-4 cells, `d = (q / 255 * 2 -
  1) * 4 * cell_l`, negative inside, trilinear between corners. The `+1` corner of a brick's last cells lives in
  its neighbour, or comes from the coarser level when the neighbour isn't stored; `apron()` gives the 9^3 form a
  renderer uploads. Distance error at the surface: 0.006 cells mean, 0.012 cells at the 99th percentile on the hard
  object at 512 with its edge cells (0.007 / 0.04 without them; 0.004 / 0.012 on the smooth one). The source's Lipschitz bound is kept in the meta.
- **Surface tiles** (colour, material maps, any user tile channel): the colour quality study's method. Per
  brick a 6-bit facing mask and the index of its first tile; a tile is r x r texels (r = 4, 8 or 16 per channel)
  over the brick's face projection, stored as (r/4)^2 GPU blocks: BC7 for colour, BC5 for two channels (normal x
  and y, roughness and metal), BC4 for one. The encoders are real and bit-exact (BC7 mode 6, as the study
  measured; BC4/BC5 with 8-step ends), so the files go to the GPU as they are. Tiles are baked from an even grid
  of surface samples by least squares to the bilinear read, coarser levels from the finer tiles (halved, placed by
  the child's position, children along the facing axis averaged). A read takes the tile of its own brick and
  facing, else the nearest neighbouring brick's tile of that facing, else the same for the normal's second
  facing, else the coarser level, else the channel's
  default. Each object (each mesh of an imported prop) is its own store, so tiles are never shared.
  The second facing matters where the field's normal picks a different facing from the mesh normal the bake
  used (rounded edges): on SciFi Helmet 1.9% of surface hits, which read 7 to 9 dB closer to the textures from the
  second facing's tile than from the coarser level (colour 25.6 against 17.7 dB on those points; FR2 found the
  same and reads it this way too).
  **Normal tiles are in the facing frame**, not the texture's tangent frame, since a renderer of the store has no
  UVs or mesh tangents: with `n` the surface normal and `(a_u, a_v)` the facing's in-plane axes (ascending),
  `T = normalize(e_au - (n . e_au) n)`, `B = n x T`; a tile stores `(N . T, N . B)` as `(v + 1) * 127.5`, z
  rebuilt (>= 0). For minus facings `B` comes out as `-e_av` (right-handed, `T x B = n`). Prop import turns the
  glTF map into this frame with the mesh's own normals and tangents (`materials.facing_normals`); the renderer
  uses the field normal for `n`.
- **Sharp edges** (the owner's choice: edge data in each brick, from FR1's renders of the hard object, where
  trilinear 8-bit corners rounded the bore rim and chamfers off within a cell). For level-0 cells a sharp edge
  or corner passes through, and only those, the store keeps 2 or 3 planes, and a read inside such a cell
  comes from them instead of the trilinear value. 10 bytes a cell: a header byte (bits 0-1 the plane count,
  bit 2 set for min), then per plane an octahedral normal (2 bytes, `q = round(u * 127) + 128`, so axis normals
  are exact; within 0.9 degrees) and an offset (1 byte, `(q - 128) / 127 * 2` cells from the cell centre); plane
  `k` reads `d_k = n_k . (p - centre) - o_k`. On and inside the surface the distance is their max (a convex edge
  or corner) or min (a concave one); off it, the distance to the planes' solid: its nearest face, edge line or
  corner point, so the field stays a true distance round an edge instead of max/min's underestimate (up to
  0.41 cell a cell out of an edge, 0.73 of a corner). `bricks.edge_distance` is the reference.
  Cells are found by `find_edges` from the source (`from_distance(..., edges=30)`, the default): surface points
  with the source's gradient at the crossings on every surface cell's 12 edges flag cells whose normals spread
  past 30 degrees; those and their neighbours get surface points from inside the cell as well. The planes are
  made only from clean samples: a gradient whose difference step straddles the crease reads a blend (about
  0.71 long on a right angle), and a point on the edge line itself reads a normal that turns round the line;
  both would otherwise come out as a third, diagonal plane along a straight edge (F6 found that in the first
  version: 405 of a rotated box's 980 edge cells had three planes; now 9, its corners). Max or min is chosen
  by the surface points, with the corner signs breaking a tie, and the planes are kept only where they fit the
  surface inside the cell better than trilinear (half the error at most, within 0.15 cell) and agree with the
  corners' stored distances; just off the surface counts too (the 3^3 grid points within half a cell of it,
  against the source), since a face on a grid plane reads right on the surface and bends its normals just off
  it. Each plane needs at least one clean sample (planes fitted from blended samples alone came out several
  degrees off on grid-aligned edges).
  A third pass fills the cells the fit misses (M2's knife pocket at 0.5 mm: 15-20% of the rim cells, as notches
  at close range): an edge near a cell face leaves only a sliver of one face in the cell, no sample lands on it,
  and the cell's own fit fails. Every level-0 cell next to an edge cell borrows a neighbour's planes, moved to
  its own centre, where the crease runs through it (`bricks.crease_through`; a corner's record keeps only the
  crease's two planes when the corner itself is outside the cell, if those fit) or where they read it better
  than trilinear (the face cells beside a crease, whose corners hold the distance round the edge, not to their
  face); the planes must agree with the cell's corners and fit its surface samples within 0.15 cell, and the
  closest fit of its neighbours wins. So an edge record means "read this cell by its planes"; code that needs a
  crease's position (dual contouring in `views`, F6's creases) takes only the records whose crease runs through
  their cell. Gate (`tests/unified/test_edge_coverage.py`): every cell a crease passes through has planes on box
  edges on and off grid planes, 2 degrees off and diagonal, and on a knife pocket's rim, floor and walls (but its
  top corners, where two convex rims meet a concave wall: no max or min of 3 planes is that shape); on the
  surface near the creases the read is 0.006-0.016 cell off at the 99th percentile (the u8 distance step) and
  its normal within 2 degrees, where before the cells without planes read 0.09-0.28 cell and 50-85 degrees off.
  Three planes a cell is the limit: a groove or rib about a cell wide needs four
  or more (FR3 saw normals about 20 degrees off for a pixel either side of such a panel groove on SciFi Helmet).
  Smooth shapes get none (the smooth reference object: 0 edge cells). `resolve()`
  finds them again on the layered shape, so a subtracted box keeps crisp concave walls. Hard object at 512:
  16,128 edge cells, 16.9 B a brick on average, edge pass 1.5 s of a 3.4 s build on 4 CPUs (before the third
  pass: 6,144 cells, 6.4 B, 2.0 s build; those numbers below); the distance error within a cell of the surface in those cells
  drops from 0.083 to 0.009 cell mean (0.265 to 0.086 at the 99th percentile, 0.30 to 0.18 at most), and on
  the surface itself to 0.004 mean, 0.013 at most (trilinear: 0.29). Prop import leaves them off (the sampled
  mesh distance is too rough for it).
- **Custom channels** (`add_channel`): any name and type (u8 or u16 over a range, f16, f32), any width, at 1, 2
  or 8 cells a sample (per cell, per 2^3 block, per brick), read trilinearly inside the brick: mana density, flow,
  wetness, temperature. Motion is meant to be one of these, on moving bricks only (not built: U3).
- **Edit layers** (`edit`, `offset`, `paint`): sparse stores on the object's grid, applied in order when read,
  so nothing below is changed and a layer can be switched off, re-weighted or removed. Shape ops: union,
  subtract, intersect (hard or smooth with a radius), replace, and offset (a signed displacement for sculpting,
  with free-form tags and an optional bone frame for the modeling track). Paint: a tile channel's tiles laid over
  the ones below with an opacity. `resolve()` writes a store with the layers applied (the shape resampled through
  them: within 0.25 cell of the layered read, the difference being min-of-trilinear against trilinear-of-min at
  creases).
- **Instances** (`instance`): another store placed by a 3x4 transform, 52 B an instance (48 B transform, 4 B
  reference); the referenced store is held and saved once. Reads take the nearest surface among the store and
  its instances (a KD tree over instance bounds). A store with no bricks of its own is an assembly: a forest, or
  a prop of several meshes.
- **The field interface.** A store has `distance`, `gradient` and `bounds` (and its Lipschitz number), so the
  narrow-band mesher and anything else that takes a field model reads it; `from_field(model, cell)` turns a field
  model into a store.

### On disk

An `orrunfx.stream/1` folder with meta `kind: "bricks"` and `version: 1` (meta.json written last); per level
`L{l}.coord.i32`, `L{l}.key.u64`, `L{l}.sdf.u8`, `L{l}.facing.u8`, `L{l}.tile_first.u32`, one block file per tile
channel (`L{l}.colour.bc7`, `L{l}.normal.bc5`, ...) and one file per custom channel; `L0.edge_cell.u32`
(sorted cell ids, brick index * 512 + z * 64 + y * 8 + x) and `L0.edge_planes.u8` (10 bytes a cell) where the
store has sharp edges (meta `level_edges`, `edges`); edit layers in
`layers/NN-name/`, referenced stores in `refs/NN/`, `instances.f32` and `instances.ref.u32`. Raw little-endian, so
numpy maps it and a renderer uploads it without importing Orrun FX (docs/NATIVE_CORE.md "Brick stores"). Readers
refuse a newer `version` or a layer op they don't know. A small golden store for other readers (Orrun Render's
U1 reader) is in `tests/data/unified/golden-bricks/`: the hard object at 48 cells with edge cells, all four tile
channels, a smooth subtract layer and an assembly of two instances, plus `expected.npz` (query points and what
this reader returns there). `python -m orrunfx.unified.budget --golden <folder>` writes it again; a test checks
the committed files still read to the committed values.

**Version 2 (characters, C1).** A store is written with the oldest version that holds it, so stores without the
following stay version 1. (1) **Hero instances**: `instances.priority.u8` (m), `instances.cover.f32` (m, 6: the
cover box's local lo xyz then hi xyz, in the referenced store's frame) and `instances.band.f32` (m), with meta
`hero_instances` (their count). Priority 0 is a plain instance, as before; above 0 the instance replaces what lies
under it inside its cover box, with weight `w = smoothstep(clamp(inside / band, 0, 1))`, `inside` the distance from
the local point to the nearest box face (`w = 0` outside the box, so a renderer bounds the blend by the box).
Heroes apply lowest priority first over the plain result: `value = lerp(below, hero, w)` for the distance and
every channel, tile channels included (`BrickStore.sample` is the reference). Only the pick of one surface (the
material, `sample_sdf(nearest=True)`, and the views' cut between body and hero) goes to the hero where `w >= 0.5`.
Plain instances never blend. Cover boxes are checked: lo < hi, band 0 .. half the smallest side.
Characters keep the band small (1 cm) and the boxes tight: a ray in the band evaluates both stores. (2) The
**`bc6h`** (BC6H_UF16, 16 bytes a block) and **`f16`** (three half floats a texel, 96 bytes a block) tile codecs
hold physical values (encoding `skin`), not 0..255: Orrun Render's skin tiles `skin_epi` = (melanin, eumelanin,
epidermis mm) and `skin_derm` = (blood, oxygenation, scatter).

### Measured against U0's targets

`python -m orrunfx.unified.budget --object hard --resolution 512` builds U0's reference objects as stores at U0's
cell, bakes colour (BC7), ORM (BC7) and normals (BC5) as 8 x 8 tiles (a tile texel is one cell) or 16 x 16
(`--fine`: materials twice as fine as the shape), saves them and reads them back. 4 CPUs, no GPU; raw results in
`docs/unified/u1/`.

| Object, 512 cells | Bricks (level 0) | Tiles a brick | Memory a brick | Disk a brick, 6 levels | Distance read | Tile read |
|---|---:|---:|---:|---:|---:|---:|
| hard, tile texel = cell | 13,361 | 0.81 | 698 B | 909 B | 1.7 us | 2.7 us |
| hard, materials 2x finer | 13,361 | 0.81 | 1,166 B | 1,555 B | 1.7 us | 3.7 us |
| smooth, tile texel = cell | 12,113 | 0.86 | 702 B | 943 B | 1.5 us | 2.4 us |
| smooth, materials 2x finer | 12,113 | 0.88 | 1,211 B | 1,647 B | 1.5 us | 3.8 us |
| **target** | | | **1,536 B** | **3,584 B** | | |

Memory per brick is 532 B of shape (512 distance, 12 coords, 8 key), 6.5 B of edge cells on the hard object (17 B since the third pass),
5 B of tile table and 52 to 76 B per material channel at r = 8 (three channels), about 4x that at r = 16. Counted against U0's own brick count (its
looser "centre within half a brick diagonal" rule found 20,126 bricks on the hard object), the hard object's store
is 464 B per U0 brick in memory and 603 B on disk; it is 329 B per cm2 of surface against 1,181 B for the compact
splat store. The forest row: 10,000 instances of the hard object are 12.6 MB by instance against 120 GB as
copies. Reads are the numpy reference reader; the views' 6 us a splat budget is for U2.

### Material maps (U1's first measurement)

The coordinator's note was to measure roughness, metal, occlusion and normals early, on the colour study's
harness, since full PBR at twice the shape's detail might not fit. `python -m orrunfx.unified.materials
<prop.gltf>` does that: same props, same scoring (PSNR against the texture at 500,000 fresh surface points, the
normal map also as the angle between normals), even bake grid of 2 points a texel, 4 x 4 tiles per brick, facing
and mesh. "B per brick" is at brick cell = texel (28 to 36 surface cells a brick), as in the colour study.

| SciFi Helmet, 0.75 texel tiles | MB | B per brick | PSNR dB | 99% error | Note |
|---|---:|---:|---:|---:|---|
| colour, BC7 | 7.2 | 76-98 | 43.5 | 6 | (texture BC7: 54.9 dB at 4.2 MB) |
| colour, adaptive (flat tiles as one value) | 5.2 | 54-70 | 43.4 | 6 | 43% of tiles flat |
| ORM (occlusion, roughness, metal), BC7 | 7.2 | 76-98 | 35.0 | 26 | (texture BC7: 36.1 dB) |
| ORM as RGB8 tiles | 21.7 | 227-292 | 38.3 | 17 | |
| **roughness + metal BC5, occlusion BC4** | **10.9** | **114-146** | **37.8** | **18** | |
| roughness + metal only, BC5 | 7.2 | 76-98 | 37.2 | 17 | two channels scored |
| normal, BC5 (z rebuilt) | 7.2 | 76-98 | 38.9 | 18 | 0.89 deg mean (texture BC5: 0.42) |
| normal, adaptive | 6.2 | 65-83 | 38.9 | 18 | 0.92 deg, 25% flat |

At texel-sized tiles (half the bytes): colour 41.4 dB, ORM BC7 32.7, ORM as BC5 + BC4 35.5, normals 1.2
degrees.

| Flight Helmet, 0.75 texel tiles | MB | B per brick | PSNR dB | 99% error | Note |
|---|---:|---:|---:|---:|---|
| colour, BC7 | 24.5 | 68-87 | 44.4 | 7 | (texture BC7: 52.0 dB at 17.8 MB) |
| colour, adaptive | 21.3 | 59-75 | 44.4 | 7 | 24% of tiles flat |
| ORM, BC7 | 24.5 | 68-87 | 39.2 | 15 | (texture BC7: 44.6 dB) |
| ORM as RGB8 tiles | 73.6 | 203-260 | 40.2 | 13 | |
| **roughness + metal BC5, occlusion BC4** | **36.8** | **101-130** | **40.0** | **14** | |
| roughness + metal only, BC5 | 24.5 | 68-87 | 40.3 | 11 | RGB8: 40.4 |
| normal, BC5 (z rebuilt) | 24.5 | 68-87 | 41.3 | 13 | 0.67 deg mean (texture BC5: 0.29) |
| normal, adaptive | 18.7 | 51-66 | 41.3 | 13 | 0.72 deg, 37% flat |

Flight Helmet was run at 0.75 texel only (its four 2048 maps are 36M bake points a map; the run needs the
machine to itself). Raw results: `docs/unified/u1/*-materials.json`.

What it shows:

- **The whole brick fits.** Shape (537 B with its tile table) plus colour, roughness/metal and normals at full
  quality (0.75 texel) is 765 to 830 B a brick at cell = texel on SciFi Helmet and 740 to 800 B on Flight
  Helmet: about half the 1.5 KB target (occlusion as well adds 35 to 50 B). With materials
  twice as fine as the shape it is 1,350 to 1,710 B, over at the dense end, so there the adaptive tile size is
  needed (it takes 10 to 30% off), or the shape cell is matched to the texture.
- **ORM should not be one BC7 tile.** BC7 mode 6 puts a block's texels on one colour line, and occlusion,
  roughness and metal vary independently: 3.3 dB lost against RGB8 tiles on SciFi Helmet (35.0 against 38.3), 1 dB
  on Flight Helmet. Roughness and metal as BC5 (two channels, each with its own ends, 16 B a block) plus occlusion
  as BC4 (8 B) lose 0.25 to 0.4 dB.
  Occlusion is the one map a path tracer computes for itself, so it can be left out (BC5 alone: 16 B a block);
  prop import keeps it.
- **Normals in BC5** lose about 0.4 dB against RGB8 tiles and read within 0.7 to 0.9 degrees of the map (the
  texture in BC5: 0.3 to 0.4 degrees): the tile re-bake, not the codec, is most of the error, as for colour.
- **BC7 mode 6 is the floor.** A full BC7 encoder (multi-subset modes) would lift colour and would make a
  three-channel ORM tile workable; it is the first thing to add if tile quality matters more than bake time.

### A textured prop as brick stores (end to end)

`python -m orrunfx.unified.materials <prop.gltf> --store <folder>` imports each mesh as its own store
(`import_parts`: shape from the mesh, tiles baked from all four maps, cell = 0.75 texel with 8 x 8 tiles), saves
it, opens it and scores reads from the store (its own lookups and the real BC blocks) against the textures.
SciFi Helmet (`docs/unified/u1/SciFiHelmet-store.json`):

| Read from the store | PSNR dB | 99% error | Read (numpy) |
|---|---:|---:|---:|
| colour (BC7) | 41.3 | 6 | 13 us |
| roughness + metal (BC5) | 35.6 | 17 | 12 us |
| occlusion (BC4) | 36.9 | 10 | 9 us |
| normal (BC5, facing frame) | 38.5 (0.86 degrees mean) | 19 | 12 us |

Normals stored in the facing frame score as they did in the texture's tangent frame (0.86 against 0.83
degrees mean), so the frame a renderer can read costs nothing. 120,422 bricks, 1.1 tiles a brick: 784 B a brick in memory and 1,058 B on disk with every level, inside the
targets. That is 94 MB against 38 MB for the three maps as RGB8 textures, because at a cell of 0.75 texel the
shape (512 B a brick) is far finer than the mesh needs: the shape cell should follow the shape and the tiles go
to r = 16 (texel half a cell), the "materials 2x finer" row above. Reads through the store are 1.6 to 2.1 dB under
the harness's numbers for the same tile texel (colour 43.5, roughness + metal 37.2); the store bakes 8 x 8 tiles
over a brick twice as wide and its distance comes from the approximate mesh distance, and which of these costs
the 2 dB is not pinned down yet. Import took 17 to 25 minutes in numpy here, almost all in the mesh distance (a KD
tree over 30M surface samples) and the least-squares bakes.

### Not in U1

- Views from bricks (splats, quads, particles, strands) and their 6 us a splat budget: U2 (built, below). Solvers writing
  back (motion on moving bricks, damage and melt as layers): U3. Orrun Render reading the store: U4 (its thread
  builds against this format now).
- A compiled or GPU reader and writer (the reference is numpy), a full BC7 encoder, adaptive tile size inside
  the store format (it is measured, not stored), an exact mesh distance for imports (the import uses the nearest
  of dense surface samples, within about a quarter cell), and custom channels read across brick edges.
- Edge cells for imported meshes (they need an exact mesh distance first), and edges at the coarser levels
  (a far view reads the trilinear level; an edge narrower than a coarse cell is rounded there).

## U2: views from bricks (built)

`src/orrunfx/unified/views.py` makes every element kind Orrun FX uses from a brick store, on demand and thrown
away after: the store is the object, the views are how other code sees it. `python -m orrunfx.unified.views
--object hard --resolution 512` measures them on U0's objects (raw JSON: `docs/unified/u2/*.json`). The graph's
**Field Views** node (`core/brick_nodes.py`) samples a field into a store (once per field and resolution) and hands
on one view as geometry.

- **Surface points** (`surface`): one point per surface cell (a cell whose 8 corners change sign), by dual
  contouring on the store's own corners. Along a cell edge the store's distance is linear, so the crossings are
  exact for what it holds; the point fits the crossings' tangent planes (the mesher's truncated solve). In the
  level-0 sharp-edge cells the point fits the stored planes instead, so edges and corners stay sharp. Normals are
  the store's gradient by central differences at the cell corners, trilinear at the point (FR0 found central
  differences 4x better than the trilinear gradient). A brick is read with its 26 neighbours as one 11^3 grid; a
  neighbour that is not stored holds no surface (U1 keeps every brick a surface cell touches), so it has one sign
  and only its sign is read, from the coarser level at its centre, and gradients next to it are one-sided.
- **Quads** (`quads`): one vertex per surface point and one quad per crossing cell edge, wound outwards, each edge
  owned by the brick of its lower corner, so a mesh is closed and every edge is found once. Same element count
  as the field mesher on the source at the same cell; `Mesh.triangles()` splits them as Field to Mesh does.
- **Splats** (`splats`), for export only (owner's decision, Dec 14: splats are import and export only, with no splat viewport, fallback or storage path; the viewport and renderer read bricks): one round surfel per surface point, facing its normal, with the radius (one sigma) of a
  disc of the area the cell holds: a plane crosses `1 + (|n_a| + |n_b|) / |n_max|` cells per column, so a cell
  holds `cell^2 / |n|_1` of it (within 2% of the mesh's area on both objects). Colour from the `colour` tiles
  (sRGB tiles, linear splats, as FR2 shades); `Splats.store()` packs a `SplatStore`. No mesh in between.
- **Particles** (`particles`): about one point per `spacing` cube (or `count` points), one jittered point per cube
  of a grid at the level whose cell is about the spacing, thinned at random to the density asked for. Cells are
  classified from the top level down by their centre distance (deeper than half a diagonal plus half a cell: wholly
  in or out), so the inside fills without reading the distance; only points in surface cells read level 0.
- **Strands** (`strands`): roots spread over the surface by area (times a custom channel as density, when named),
  jittered inside each cell's disc, growing along the normal with an optional droop; a `hair.Strands`.
- **Posing is a deform view** (agreed with the renderer and the modelling track): the store holds the rest pose,
  and `Skin` (linear blend skinning from rest and posed bone matrices, weights per point or from a custom channel
  of the store), `Shell` (a posed tetrahedral skin shell: each point bound once to its rest tet by
  barycentrics, normals by the tet's deformation gradient; for characters driven by the XPBD skin sheet) or
  `Affine` moves a view after it is made: splats, meshes, particles and strands alike. Static
  objects never pay for it. **Instances** are the same step: an assembly's view makes each referenced store's
  view once and places a copy per instance. **Edit layers** are resolved first, so a view never reads them half
  applied. **Levels:** `level` makes the same view from a coarser level (a quarter of the splats each level).
  **Regions:** each element carries its brick's Morton key, and `region=(lo, hi)` remakes only the bricks in a
  box (bit-identical to the same elements of a full view), for remaking what an edit touched.

### Measured (4 CPUs, no GPU, numpy on 4 threads; U0's objects at 512 cells)

| View | Hard (643,306 cells, 6,195 edge cells) | Smooth (643,960 cells) |
|---|---|---|
| Splats with colour, packed as SplatStore | 1.75 s, **2.72 us a splat** | 1.52 s, **2.36 us a splat** |
| Splats without colour | 1.98 us | 1.99 us |
| Quads | 2.44 us a quad (+0.66 s to triangles) | 2.31 us a quad |
| Particles (1M) | 2.12 us a particle | 1.56 us |
| Strands (20,000 x 16 points) | 1.24 s | 1.23 s |
| Pose (linear blend skin, 8 bones) | 0.30 us a splat | 0.25 us |
| Splat distance to the source (cells) | 0.007 mean, 0.033 p99 | 0.005 mean, 0.015 p99 |
| Splat normal against the source | 0.52 deg mean, 15 deg p99 (edge cells) | 0.24 deg mean, 0.76 deg p99 |

- **The U0 target is met**: under 6 us a splat on these 4 CPUs (2.4 to 2.7 us). Per object the gain is larger:
  U0's chain made one splat per triangle (1.29M) through quads, triangles and the SplatStore in 7.9 s (hard) and
  4.0 s (smooth); the view covers the same surface with one splat per cell in 1.75 s and 1.52 s (4.5x and 2.6x
  faster). Posing went from 6.4 us a splat (splatchar's bound pose) to 0.3 us, and a static object skips it.
- Quads from bricks are 2.4 us against 10.9 (hard) and 4.8 us (smooth) for the field mesher on the source: the
  store has already paid for the distance. Particles cost more than U0's rejection fill of the analytic field
  (1.3 us): the reference reader's level-0 reads (2 to 3 us a point, numpy) are the cost, so this is where a
  compiled reader would pay first.
- Each level down holds a quarter of the splats (161k, 40k, 10k, 2.5k, 574 on the hard object), so a far view
  costs a quarter as much per level.
- The hard object's splat normals are off by up to 15 degrees (p99) in edge cells: one surfel cannot face both
  sides of an edge. The mesh view keeps edges sharp (the vertex sits on the stored planes); splats along an edge
  would need two per cell, which matters only for export.

### Not in U2

- A compiled or GPU view builder (numpy on threads is the reference; the 1.5x gate applies when one is
  proposed), splats split along sharp edges, and particles with velocities or ages (U3: solvers write back).
- Clean, feature-aligned quads (F6, built: `unified/quadmesh.py`, FIELD_MODELING.md "F6") build on these quads and
  the store's edge planes; they are not the dual contouring mesh. Views at coarser levels round edges narrower than a coarse cell (no edge cells above level 0).

## Skin and detail-recipe tile channels (FR6, the C2 format note)

Tile channels that hold physical values rather than 8-bit colour. They follow the surface-tile layout above (facing
mask, `tile_first`, r x r texels, (r/4)^2 blocks of 4x4, bilinear read clamped to [0.5, r - 0.5]); only the codec and
the meaning of a texel are new. A reader that doesn't know a channel's `encoding` skips it.

- **Float codecs** (`unified/blocks.py`): `bc6h` (BC6H_UF16, 16 bytes a block, all 14 modes; `unified/bc6h.py`), `f16`
  (three half floats a texel, 96 bytes a block, the lossless reference) and `r32f` (one float32 a texel, 64 bytes a
  block). Only `encoding` "skin", "recipe" and "physical" may use them.
- **Skin** (`encoding` "skin"; agreed with Characters C1): `skin_epi` = (melanin, eumelanin, epidermis thickness mm),
  `skin_derm` = (blood, oxygenation, scatter), physical values, read as max(v, 0). Where a store has no tile, the
  material's `SkinParams` stand. Hero stores (hands, face) use `f16` at r = 8 (0.25 mm texel = cell); `bc6h` is for
  the body and LOD stores. Measured on the generated finger: BC6H against f16 is dE2000 p99 1.5 per texel
  (0.87 rendered at 1024 spp), so it misses the dE < 0.5 gate for hero skin.
- **Detail recipe** (`encoding` "recipe"): fine relief that the renderer adds at hit time as a displacement of the
  surface (d - h = 0, h <= 0 mm), so skin detail finer than the 0.25 mm cell needs no finer bricks. Each channel json
  carries `scale` and `offset` (physical = stored x scale + offset):

  | channel | codec | values | scale, offset |
  |---|---|---|---|
  | `ridge_phase` | r32f | friction-ridge phase in cycles (baked for a bilinear read; continuous across tiles) | 1, 0 |
  | `ridge_depth` | bc4 | ridge depth mm | 0.12/255, 0 |
  | `pores` | bc5 | pore density per cm^2, pore size mm | 600/255, 0.2/255; 0, 0.05 |
  | `tension_dir` | bc5 | Langer's lines as a doubled angle (cos 2a, sin 2a) x anisotropy, in the facing's in-tile axes | 2/255, -1 |
  | `relief` | bc5 | microrelief depth mm, Worley cell size mm | 0.1/255, 0.8/255; 0, 0.2 |

  Store meta `"recipe": {"singular": [[x, y, z, nx, ny, nz, s], ...]}` lists ridge singular points in store-local
  units: the phase (radians) gets s x the angle around each point's normal. Characters (C2) use them for minutiae
  (ridge endings and forks, s = +-1); pattern cores and deltas are already in the baked phase. The height function
  is `orrunrender.recipe.height` (CPU reference; `slang/field.slang` `recipe_h` reads the same), relief finer than a pixel's
  footprint fades (all kept below half its feature size, none from twice it). Per-brick bounds (deepest h, steepest
  slope) let the renderer skip bricks the relief can't reach. C2 made the height Lipschitz everywhere, so the bounds
  hold: within 0.1 mm of a singular point the ridge blends to its mean depth (a spiral's phase gradient grows as
  1/distance); pores sit on one fixed jittered lattice (spacing 10/sqrt(600) mm) and density picks which points are
  pits (each with its own threshold, softened by 0.05), and a pit fades out as its centre goes 0.3 to 0.5 spacings
  off the tangent plane; furrows sit on fixed octave lattices (0.2 x 2^k mm), a cell size between two blending
  them, and Langer's direction is lifted along the facing axis into the tangent plane. (A lattice scaled by a
  tile's density or cell size slid every pit and furrow wherever that value changed.) The writer sets each texel
  to the recipe at its own surface point: where the line through the texel centre along the facing axis crosses
  the surface facing the tile's way (`character.recipe_maps.bake_recipe_tiles`), not by a least-squares fit.
- **Crease curves** (C2): `"recipe": {"creases": {"points": [[x, y, z], ...], "depth_mm": [...], "width_mm": [...],
  "start": [...]}}` holds rest-space polylines (store-local units; `start` is each curve's first point) for flexion
  creases, knuckle wrinkles and the nail fold, each point with a depth D and half width W in mm. At distance r (mm)
  from a segment, D and W interpolated along it, the height is -D (1 - (r/W)^2)^2 for r < W; where creases overlap
  the deepest wins; each fades under the footprint as a feature of size 2W. The renderer lists each level-0 brick's
  segments at load (`recipe.crease_lists`: a segment's box grown by W), and the per-brick bounds add the deepest D
  and the slope 1.54 D / W.
- **Colour follows relief** (C2): where a skin hit has relief, the skin tiles' melanin is scaled by 1 + 0.35 s and
  blood by 1 - 0.25 s, s = clamp(-h / 0.1 mm, 0, 1) (`recipe.colour_coupling`): furrows, creases and pores are
  darker, crests pinker.
- **Writer** (`unified/bricks.py`): `TileChannel(..., scale, offset)` with `stored()` / `physical()`, codec `r32f`,
  and `BrickStore.recipe` (`singular`, `creases`) written to and read from the meta. Any of them makes a version 2
  store. Generator: `orrunfx.character.recipe_maps` (docs/characters/C2.md).

- **OpenPBR extras** (`encoding` "physical", `f16` or `bc6h`; materials phase A, 2026-12-17): the OpenPBR inputs the
  8-bit base tiles don't carry, as physical floats. `emission` = linear Rec.709 radiance in the units of a material's
  emission (OpenPBR emission_color x emission_luminance / 683); film mode adds it where a path hits (not a sampled
  light). `openpbr_mask` = (geometry_opacity 0-1, coat_weight 0-1, height mm along the normal): opacity cuts out
  (paths and shadow rays step through 1 - opacity, as through a thin wall), coat weight scales the material's coat,
  height is for export (a displacement map) and is shaded by baking its slope into the `normal` tiles
  (`field_tiles.height_normals`). `bc6h` is unsigned, so a negative height needs `f16`. Both read as defaults where
  a store has none (0 emission; opacity 1, coat 1, height 0). Texture export (`unified/texture_export.py`) writes
  them out as maps.

## U2: views from bricks (built)

`src/orrunfx/unified/views.py` makes every element kind Orrun FX uses from a brick store, on demand and thrown
away after: the store is the object, the views are how other code sees it. `python -m orrunfx.unified.views
--object hard --resolution 512` measures them on U0's objects (raw JSON: `docs/unified/u2/*.json`). The graph's
**Field Views** node (`core/brick_nodes.py`) samples a field into a store (once per field and resolution) and hands
on one view as geometry.

- **Surface points** (`surface`): one point per surface cell (a cell whose 8 corners change sign), by dual
  contouring on the store's own corners. Along a cell edge the store's distance is linear, so the crossings are
  exact for what it holds; the point fits the crossings' tangent planes (the mesher's truncated solve). In the
  level-0 sharp-edge cells the point fits the stored planes instead, so edges and corners stay sharp. Normals are
  the store's gradient by central differences at the cell corners, trilinear at the point (FR0 found central
  differences 4x better than the trilinear gradient). A brick is read with its 26 neighbours as one 11^3 grid; a
  neighbour that is not stored holds no surface (U1 keeps every brick a surface cell touches), so it has one sign
  and only its sign is read, from the coarser level at its centre, and gradients next to it are one-sided.
- **Quads** (`quads`): one vertex per surface point and one quad per crossing cell edge, wound outwards, each edge
  owned by the brick of its lower corner, so a mesh is closed and every edge is found once. Same element count
  as the field mesher on the source at the same cell; `Mesh.triangles()` splits them as Field to Mesh does.
- **Splats** (`splats`), for export only (owner's decision, Dec 14: splats are import and export only, with no splat viewport, fallback or storage path; the viewport and renderer read bricks): one round surfel per surface point, facing its normal, with the radius (one sigma) of a
  disc of the area the cell holds: a plane crosses `1 + (|n_a| + |n_b|) / |n_max|` cells per column, so a cell
  holds `cell^2 / |n|_1` of it (within 2% of the mesh's area on both objects). Colour from the `colour` tiles
  (sRGB tiles, linear splats, as FR2 shades); `Splats.store()` packs a `SplatStore`. No mesh in between.
- **Particles** (`particles`): about one point per `spacing` cube (or `count` points), one jittered point per cube
  of a grid at the level whose cell is about the spacing, thinned at random to the density asked for. Cells are
  classified from the top level down by their centre distance (deeper than half a diagonal plus half a cell: wholly
  in or out), so the inside fills without reading the distance; only points in surface cells read level 0.
- **Strands** (`strands`): roots spread over the surface by area (times a custom channel as density, when named),
  jittered inside each cell's disc, growing along the normal with an optional droop; a `hair.Strands`.
- **Posing is a deform view** (agreed with the renderer and the modelling track): the store holds the rest pose,
  and `Skin` (linear blend skinning from rest and posed bone matrices, weights per point or from a custom channel
  of the store), `Shell` (a posed tetrahedral skin shell: each point bound once to its rest tet by
  barycentrics, normals by the tet's deformation gradient; for characters driven by the XPBD skin sheet) or
  `Affine` moves a view after it is made: splats, meshes, particles and strands alike. Static
  objects never pay for it. **Instances** are the same step: an assembly's view makes each referenced store's
  view once and places a copy per instance. **Edit layers** are resolved first, so a view never reads them half
  applied. **Levels:** `level` makes the same view from a coarser level (a quarter of the splats each level).
  **Regions:** each element carries its brick's Morton key, and `region=(lo, hi)` remakes only the bricks in a
  box (bit-identical to the same elements of a full view), for remaking what an edit touched.

### Measured (4 CPUs, no GPU, numpy on 4 threads; U0's objects at 512 cells)

| View | Hard (643,306 cells, 6,195 edge cells) | Smooth (643,960 cells) |
|---|---|---|
| Splats with colour, packed as SplatStore | 1.75 s, **2.72 us a splat** | 1.52 s, **2.36 us a splat** |
| Splats without colour | 1.98 us | 1.99 us |
| Quads | 2.44 us a quad (+0.66 s to triangles) | 2.31 us a quad |
| Particles (1M) | 2.12 us a particle | 1.56 us |
| Strands (20,000 x 16 points) | 1.24 s | 1.23 s |
| Pose (linear blend skin, 8 bones) | 0.30 us a splat | 0.25 us |
| Splat distance to the source (cells) | 0.007 mean, 0.033 p99 | 0.005 mean, 0.015 p99 |
| Splat normal against the source | 0.52 deg mean, 15 deg p99 (edge cells) | 0.24 deg mean, 0.76 deg p99 |

- **The U0 target is met**: under 6 us a splat on these 4 CPUs (2.4 to 2.7 us). Per object the gain is larger:
  U0's chain made one splat per triangle (1.29M) through quads, triangles and the SplatStore in 7.9 s (hard) and
  4.0 s (smooth); the view covers the same surface with one splat per cell in 1.75 s and 1.52 s (4.5x and 2.6x
  faster). Posing went from 6.4 us a splat (splatchar's bound pose) to 0.3 us, and a static object skips it.
- Quads from bricks are 2.4 us against 10.9 (hard) and 4.8 us (smooth) for the field mesher on the source: the
  store has already paid for the distance. Particles cost more than U0's rejection fill of the analytic field
  (1.3 us): the reference reader's level-0 reads (2 to 3 us a point, numpy) are the cost, so this is where a
  compiled reader would pay first.
- Each level down holds a quarter of the splats (161k, 40k, 10k, 2.5k, 574 on the hard object), so a far view
  costs a quarter as much per level.
- The hard object's splat normals are off by up to 15 degrees (p99) in edge cells: one surfel cannot face both
  sides of an edge. The mesh view keeps edges sharp (the vertex sits on the stored planes); splats along an edge
  would need two per cell, which matters only for export.

### Not in U2

- A compiled or GPU view builder (numpy on threads is the reference; the 1.5x gate applies when one is
  proposed), splats split along sharp edges, and particles with velocities or ages (U3: solvers write back).
- Clean, feature-aligned quads (F6) build on these quads and the store's edge planes; they are not the dual
  contouring mesh. Views at coarser levels round edges narrower than a coarse cell (no edge cells above level 0).

