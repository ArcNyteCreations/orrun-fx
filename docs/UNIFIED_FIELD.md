# Unified material field

One adaptive field per object (shape, matter, spectral light, motion) in a sparse tree of 8x8x8-cell bricks,
read and written by the modeler, every solver and the renderer; splats, quads, particles and strands become
throwaway views made from bricks. The design is the owner's doc "Beyond fields and splats"; the phases are in
`docs/handoff/TRACKS.md` ("Unified material field"). U0 is built, U1's colour question
is measured ("Colour test", "Colour quality"), and the owner approved U1 (Dec 14); nothing in the app uses the
field yet.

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
