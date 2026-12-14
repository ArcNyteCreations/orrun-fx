# Unified material field

One adaptive field per object (shape, matter, spectral light, motion) in a sparse tree of 8x8x8-cell bricks,
read and written by the modeler, every solver and the renderer; splats, quads, particles and strands become
throwaway views made from bricks. The design is the owner's doc "Beyond fields and splats"; the phases are in
`docs/handoff/TRACKS.md` ("Unified material field"). Only U0 is built.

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
