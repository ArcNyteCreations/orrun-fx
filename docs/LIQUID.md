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
- **Thickness** (viscosity, Pa s) makes oil (0.1), honey (10) or tar (100 and more); water stays at 0. **Surface
  tension** (N/m, water 0.072) pulls drops round, with a **contact angle** at walls (under 90 degrees wets, over 90
  beads). It only shows on drops and ripples a few cells across; at a 1 cm cell leave it 0.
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

## Foam, bubbles and fine spray

**Foam** on the Water node (0 none, 1 plenty) adds a layer the water carries but does not feel
(`src/orrunfx/flip/foam.py`, after Ihmsen et al. 2012). Air goes in where the flow shears hard next to the surface
(0.3 to 1.5 m/s across a cell, in water moving faster than 0.6 m/s) and where droplets land. What it makes is spray in
the air, foam at the surface (it rides the water and fades over **Foam lasts** seconds) or bubbles inside (they rise at
0.25 m/s and do not fade until they reach the top), decided each step by the water round it. Slots are handed out by
prefix sums, so it repeats bit for bit and resumes from a checkpoint. At most 200,000 at a time. It is drawn as white
specks (`<name>::foam`); hiding the water hides them.

## Thick liquids and surface tension

- **Viscosity** is implicit, so honey takes no smaller steps: pressure, then the full viscous stress on the faces in
  Batty and Bridson's (2008) variational form (coiling and folding need the full stress, not a blur of the velocity),
  then pressure again. Liquid grips walls (no slip). Particles beside a wall spread a sixth of their volume into it;
  the solve counts that share back, without which the grip was a sixth too weak at any resolution. Its stop test
  weighs each face by the liquid it carries (nearly empty faces settle last and move nothing).
- **Surface tension** is a pressure on the free surface, sigma times the curvature of the smoothed phase field, in the
  same ghost-fluid boundary the pressure uses; steps are held to the grid's shortest capillary wave. The contact angle
  turns the surface's normal at walls.
- Both are off at 0: no memory, no work, and the same result bit for bit as before they existed.
- Limits: a wall that cuts through cells grips up to 9 % off (1 % on the grid); a drop needs 6 cells a radius, and at
  that size its period is 9 % long and a 60 degree contact angle settles nearer 45.

## Ocean

**Ocean wind** on the Water node (or Add > Ocean) makes the water's box a piece cut out of open sea
(`src/orrunfx/flip/ocean.py`): things float, splash and make foam in it as in any water, and the sea is drawn round it.

- **Waves.** The heights follow the JONSWAP spectrum for the wind (m/s, 10 m up) and the distance it blew over
  (**Wind's run**), lowered in shallow water (TMA, **Sea depth**), spread round the wind's direction as Hasselmann
  et al. 1980 measured; formulas as collected by Horvath 2015, summed with FFTs (Tessendorf 2001) over three patches
  that repeat at different lengths. 10 m/s over 50 km: 1.45 m waves, 38 m long. Phases come from the seed.
- **The tank.** Its sides and floor move as linear wave theory says the sea does there (depth counted from the moving
  surface, Wheeler 1970). Each substep the two cells round it are refilled with water that moves with the sea, so
  water flows in and out; what splashes over a side is gone. Within 15 % of the sides the water is eased to the sea's
  speed, so a wake does not bounce back. Linear waves carry slightly the wrong volume (a share of their steepness), so
  the sides let in the difference: the level stays with the sea's.
- **What to set.** The box's top is still water's level. Make it at least half a wave wide and deeper than the waves are
  high. Waves shorter than 8 cells are left out of the tank and the sea alike. One water per Liquid Solver, no tank
  object. It never sleeps.
- **Limits.** The sea does not break or feel what happens in the tank (a wake ends at the side). The sea outside is a
  surface with no chop (its crests are as round as its troughs), and at the edge of the simulated piece the FLIP
  surface can show a slight step against it.

## Look

The surface is Zhu and Bridson's particle surface built as bricks on the GPU (the MPM surface code), in two stores
per water: the water itself from its water particles only, with a wide, well-smoothed kernel (4 spacings, Yu-Turk
lambda 0.9, surface 1.2 spacings out so still water keeps its level within half a cell; MPM's 2 spacings left
grain-sized lumps on moving water: FLIP's surface particles are noisier than a solid's), and the spray (`<name>::spray`)
as small droplets 0.2 cells across, so a splash reads as mist, not marbles. Hiding a water hides its spray.
Lit shows it glossy blue-green; film renders (F12) trace it as water (IOR 1.333) with Beer-Lambert absorption at
pure water's measured coefficients (Pope and Fry 1997: 0.26, 0.057, 0.009 per metre at 610, 550, 450 nm): clear in a
glass, blue-green when deep. (The live Rendered view shows it opaque until its film preview takes over.)

## Gates

CI on lavapipe (`tests/flip`, simkit-tests workflow, about 8 minutes):

| Gate | Measure | Limit |
| --- | --- | --- |
| Still water | RMS speed after 2 s, hydrostatic pressure at mid depth, volume | < 1 % of sqrt(g h), 2 %, 1 % |
| Martin and Moyce 1952 | surge front, n^2 = 2 column (start delay up to T 0.3 for the gate lift) | 10 % |
| Floating crate | draft of a density-500 crate through the coupler | 5 % (2.5 % now) |
| No box | water off a 2 m ledge runs past 10 m; the grid leaves nothing behind | - |
| Far puddles | two puddles 1 km apart vs side by side: blocks and time | 5 %, 10 % |
| Sleep, resume | sleeps at rest, wakes when stirred; checkpoint resume bit-identical | exact |
| Honey spreading (Huppert 1982) | radius of a round heap | 15 % (2 % now) |
| Thick flow between walls | mean speed against Poiseuille's, walls on / between grid planes | 3 %, 15 % |
| Swinging drop | Rayleigh's period, 6 cells a radius | 10 % (8.6 % now) |
| Foam | made against the energy the water loses (Lamarre and Melville 1991): correlation, amount per joule between a 0.3 m and a 0.8 m dam; gone when calm | 0.93, 40 %, under 10 % of the peak |
| Ocean spectrum | a thousand buoys' records against JONSWAP / TMA, four bands of equal energy | 5 % |
| Ocean tank | a 10 m tank in 1 m waves for 3 s: level against the sea's, shape of its middle | 8 %, 5 % of the wave height |
| Contact angle | half ball settling at 60 and 120 degrees, no gravity | 20 degrees |

The maximum particle speed never reaches 1 % of sqrt(g h) at rest: FLIP keeps a few cm/s of jitter in the top
layer, so the still-water gate is on the RMS speed.

4090 (`src/orrunfx/flip/gate_gpu.py`, slang-render target=obelisk gpu=4090): Lobovsky et al. 2014 wall pressures
(sensor 1 within 20 %), 1 M particles under 40 ms a substep, and the look shots. 

4080 (`src/orrunfx/coupling/together_gate_gpu.py`, slang-render target=moonhome app=true), 2026-12-22:

| Case | Measure | Result | Limit |
| --- | --- | --- | --- |
| Kleefsman 2005, dam break against a box, 18 mm cells (0.87 M particles) | water reaches the box | 0.024 s late | 0.03 s |
| | mean pressure at its foot (P1) while the water piles up, then runs back | 1.26 x, 1.13 x the measured | 0.75 to 1.25 |
| | the same 8 cm higher (P3) | 0.90 x, 1.02 x | 0.75 to 1.25 |
| Open sea, 16 m tank in 1 m waves for 20 s (1.4 M particles) | level against the sea's; shape of its middle | 5 cm; 6.5 cm | 8 cm |

P1 while the water piles up misses its limit by a hundredth, at both cell sizes tried (1.23 at 27.5 mm). In the
experiment P1 falls to P3's reading there, though it sits 8 cm lower; water at rest would read 0.15 rho g H more.
