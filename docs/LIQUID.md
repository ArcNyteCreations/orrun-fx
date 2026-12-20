# Water (FLIP liquid)

Water that splashes, pours and floats things, simulated on the sims' GPU kit (simkit: Slang on Vulkan) and drawn as
a surface: refracting, and tinted by depth in film renders. Phase L1 of [plans/sims-liquid.md](plans/sims-liquid.md).
The older particle fluid (SPH, `solvers/sph_fluid.py`, the Fluid Block node) stays for old scenes.

## Using it

- **Add > Water** puts a column of water against the tank's -x wall (it breaks like a dam) or, with no tank, a
  1 m pool block on the ground. Nodes: **Water** (shape, box, velocity, cell size, density, Splash, ground, kill
  height) into a **Liquid Solver**.
- There is **no domain box**. The grid follows the water (sparse 4x4x4-cell blocks found through a hash table), so
  water can run off a ledge and across open ground for as far as it goes. What holds it is colliders: the tank,
  the ground plane (Ground, when there is no tank), rigid boxes, field parts, characters' meshes. Two limits stop
  runaway water: the **kill height** (particles below it are gone) and the particle pool (it grows as needed).
- **Splash** is the FLIP share (0.9: lively; 0 is APIC, calmer).
- **Cell size** sets the detail: 1 cm for close shots, 2-4 cm to block a shot out. Particles: 8 a cell.
- Still water **sleeps** after a second at rest (no work at all) and wakes when anything moves in it; off screen it
  freezes (activity regions, [SPARSE_SOLVERS.md](SPARSE_SOLVERS.md)).

## How it works (`src/orrunfx/simkit/shaders/flip.slang`, `src/orrunfx/flip/core.py`)

FLIP/APIC on a staggered grid with quadratic B-splines, the free surface from a phase field (the particles' mass per
cell, Phase-Field-FLIP, Braun, Bender and Thuerey 2025) with a ghost-fluid pressure boundary, and pressure by
Jacobi-preconditioned CG run wholly on the GPU (iterations stop by setting the next dispatches to 0 groups).
P2G sums are fixed-point int64 atomics and the CG's dot products deterministic tree sums, so a run repeats bit for
bit and resumes from a checkpoint bit for bit.

- APIC's affine matrix is fitted about the centre of the faces actually used: at a wall or the free surface the
  stencil is cut, and the textbook formula then turns a uniform flow into a false shear that feeds energy in (a dam
  break ran 15x too fast before this).
- Spray: a particle whose cell phase falls under 0.3 flies ballistically with air drag and rejoins where it lands.
  The phase is read where the particle was at the substep's start (read where it moved, the leading face of any
  fast blob looked like air and a thrown bucket turned to spray).
- Floating things: the water's pressure is sampled on each box's own surface (points half a cell apart, pressure
  extrapolated from one and two cells out), not on grid faces, which count a footprint up to a cell too wide.
- The coupler hands over at the rigid bodies' rate (24 a frame); the water steps only when its own CFL limit is
  due (at most every 1/60 s), and its forces hold in between.

## Look

The surface is Zhu and Bridson's particle surface built as bricks on the GPU (the MPM surface code), in two stores
per water: the water itself from its water particles only, with a wide, well-smoothed kernel (4 spacings, Yu-Turk
lambda 0.9, surface 1.2 spacings out so still water keeps its level within half a cell; MPM's 2 spacings left
grain-sized lumps on moving water: FLIP's surface particles are noisier than a solid's), and the spray (`<name>
spray`) as small droplets 0.2 cells across, so a splash reads as mist, not marbles. Hiding a water hides its spray.
Lit shows it glossy blue-green; film renders (F12) trace it as water (IOR 1.333) with Beer-Lambert absorption at
pure water's measured coefficients (Pope and Fry 1997: 0.26, 0.057, 0.009 per metre at 610, 550, 450 nm): clear in a
glass, blue-green when deep. (The live Rendered view shows it opaque until its film preview takes over.) Foam,
bubbles and whitewater are phase L2.

## Gates

CI on lavapipe (`tests/flip`, simkit-tests workflow, about 2 minutes):

| Gate | Measure | Limit |
| --- | --- | --- |
| Still water | RMS speed after 2 s, hydrostatic pressure at mid depth, volume | < 1 % of sqrt(g h), 2 %, 1 % |
| Martin and Moyce 1952 | surge front, n^2 = 2 column (start delay up to T 0.3 for the gate lift) | 10 % |
| Floating crate | draft of a density-500 crate through the coupler | 5 % (2.5 % now) |
| No box | water off a 2 m ledge runs past 10 m; the grid leaves nothing behind | - |
| Far puddles | two puddles 1 km apart vs side by side: blocks and time | 5 %, 10 % |
| Sleep, resume | sleeps at rest, wakes when stirred; checkpoint resume bit-identical | exact |

The maximum particle speed never reaches 1 % of sqrt(g h) at rest: FLIP keeps a few cm/s of jitter in the top
layer, so the still-water gate is on the RMS speed.

4090 (`src/orrunfx/flip/gate_gpu.py`, slang-render target=obelisk gpu=4090): Lobovsky et al. 2014 wall pressures
(sensor 1 within 20 %), 1 M particles under 40 ms a substep, and the look shots. Not met yet: the Kleefsman 2005
obstacle case (its gauge data is not in the repo; it moves to L4 with ST-FLIP).
