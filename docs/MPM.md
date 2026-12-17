# MPM Lite: sand, snow, mud (and jelly)

MPM Lite is the material point method solver for granular and soft materials. It runs on the sims' Slang/Vulkan
kit (`src/orrunfx/simkit`): a GPU when there is one, Mesa lavapipe on the CPU otherwise. Mixed MPM for stiff
materials (metal, concrete; Daviet, SIGGRAPH 2026) is the next phase.

## Using it

- **Add > Sand, Snow and Mud** drops a body of that material; the first one adds an **MPM Domain** round the tank
  (or a 2 x 2 x 1.5 m box on the ground).
- Nodes: **MPM Domain** (box, cell size, ground, friction), **MPM Body** (material, box or sphere, start
  velocity, material overrides; 0 keeps the preset), wired into an **MPM Solver**. One domain per solver.
- A body gets 2 x 2 x 2 particles a cell. The cell size sets detail and cost: 4 cm previews quickly, 1-2 cm for
  a shot.
- Scene format 10 added `mpm_domains` and `mpm_bodies` (docs/SCENE_FORMAT.md).

## Materials (`src/orrunfx/mpm/materials.py`)

| Preset | Model | Defaults |
|---|---|---|
| sand | Hencky strain, Drucker-Prager cone (Klar et al. 2016) with Tampubolon et al. 2017's volume correction | 1600 kg/m3, E 350 kPa, friction angle 32 deg |
| snow | fixed corotated with plastic hardening (Stomakhin et al. 2013) | 400 kg/m3, E 140 kPa, theta_c 2.5e-2, theta_s 7.5e-3, xi 10 |
| mud | Herschel-Bulkley viscoplastic (Yue et al. 2015), yield stress tau_y in shear (von Mises) | 1700 kg/m3, tau_y 1 kPa (thick mud), eta 50 Pa s, n 1 |
| jelly | fixed corotated elastic | 1000 kg/m3, E 50 kPa |

## How it works (`src/orrunfx/simkit/shaders/mpm.slang`, `src/orrunfx/mpm/core.py`)

- MLS-MPM with APIC transfers and quadratic B-splines, explicit. The substeps a call takes follow the CFL limit of
  the stiffest material's wave speed (snow's hardening read back each call) and of the fastest particle or
  collider.
- Sparse grid: blocks of 4 x 4 x 4 nodes claimed each substep through a dense block table over the domain. If the
  block pool overflows, the call is undone from a copy of the particles, the pool doubles and the call runs again.
- P2G scatters in fixed-point int64 atomics, so a run repeats bit for bit.
- A call is recorded once as a Vulkan command buffer and resubmitted (simkit `vkreplay`).
- Colliders: rigid bodies two-way (impulses back to the body, lagged), animated boxes, field colliders (bricks,
  sampled on the GPU), character skin (one way), cloth (two-way through its surface).
- Checkpoints: the particles are copied out before a checkpoint and written back after a restore.
- Each body's surface is a brick store built on the GPU every frame (`src/orrunfx/mpm/surface.py`,
  `simkit/shaders/mpm_surface.slang`): Zhu-Bridson's particle distance over Yu and Turk's (2013) smoothed centres
  and stretched kernels (spread as standard deviations, stretch at most 3), so a sheet reads as a sheet and the
  seeding lattice does not show as ridges; then `BrickStore.from_distance`'s sparse
  build as compute passes (cull by brick centre, sample 8^3 corners, quantise, keep bricks within 1.8 cells,
  children of kept bricks next level; compaction by simkit's prefix sum). Only kept bricks come back to the host,
  in the store format the Rust core, the renderers and saving read. The viewport (every view mode) and Lit trace
  these stores like any field object, with shadows; grains are drawn only for a body without a surface.

## Look

Each material is drawn as what it is (owner, 2026-12-16: sand is grains, not a solid skin):

- **Sand**: render grains, 16 per simulated particle (`orrunfx/mpm/grains.py`, `simkit/shaders/mpm_grains.slang`),
  Newton's method (`render_grains.py`): seeded in a ball round the particle, moved each frame by the particle's
  motion and its APIC velocity gradient, pulled back into its ellipsoid (radius 0.6 spacing, its F). Each grain's
  colour lies between the material's two (light and dark minerals). Grains are 0.15 spacing in radius (Newton's
  look: fine grains read as sand, big ones as pebbles); a frame carries up to 8M (`ORRUNFX_GRAIN_POINTS`). A skin
  0.2 spacing out sits under the outer grains so nothing shows through.
  Particles start at a random place in each seeding cell: a lattice's rows and layers show as rings once sand
  slumps.
- **Mud, snow, jelly**: the brick surface. Lit gives it the material's roughness (mud 0.22: wet and glossy) and
  mottles its colour and roughness towards a second colour with 3 octaves of noise (3 cm down), faded below the
  pixel size.
- Mud's preset is thick mud (1 kPa yield): it heaps about 6 cm deep.
- `orrunfx/app/mpm_shot_gpu.py` takes real-app shots on a 4090 pod (slang-render.yml target=runpod), and draws
  Newton's own sand grains (its implicit MPM, same block and time) in our viewport beside ours.

## Gates (tests/mpm, CI: simkit-tests on lavapipe)

- `test_core.py`: the GPU substep against a numpy twin (`tests/mpm/mpm_reference.py`) for all four materials with
  ground, walls and a moving box; bit-repeatable runs; the block pool growing mid-call.
- `test_surface.py`: the GPU brick build against `from_distance` over the same distance (same bricks at every
  level, corners within one quantisation step); a ball of particles reads as a ball.
- `test_physics.py`, measured on lavapipe:

| Check | Reference | Measured | Gate |
|---|---|---|---|
| Free fall, sliding on frictionless ground | g t^2 / 2, momentum | exact to float precision | 1e-3 |
| Sand column collapse, axisymmetric, a = 1 | Lube et al. 2004: runout 1.24 R0, H 0.74 H0 | runout 0.74 R0, H 0.67 H0, volume kept | H within 0.12, runout 0.55-1.3 of Lube |
| Mud slump, tau_y / (rho g H) = 0.25 | Pashias et al. 1996 (Tresca yield = sqrt(3)/2 tau_y) | slump 0.218 | 0.205 within 0.04 |
| Box pressed 2-3 cm and lifted | snow and sand keep the print, jelly does not | snow 2.8 / 3, sand 2.9 / 3, jelly 0 | 70 % kept / < 4 mm |

**Known limit (surfaces):** a layer thinner than about one particle spacing breaks into holes and streaks
(a runny mud of 100 Pa spreads to about 6 mm; the Add menu's preview cell of 4 cm seeds every 2 cm). A finer
cell fixes it; the preset's thick mud (1 kPa) stands about 6 cm deep.

**Known limit:** the sand's runout is about 60 % of Lube's experiments at the preset's 32 degree friction (75 %
at 22 degrees; the deposit height matches). The cause is the rate-independent Drucker-Prager friction: real
flowing grains slide on a lower friction than they pile at. A rate-dependent friction (mu(I), Jop et al. 2006,
as in Dunatunga and Kamrin 2015) is the fix if shots need longer runouts; the gate only lets the runout improve.
