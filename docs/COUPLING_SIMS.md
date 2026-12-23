# Sims acting on each other

Put sand, water and a crate in one scene and they push each other: nothing needs wiring. Every solver steps on one
clock (`coupling/scheduler.py`) and the pairs below are connected by default. A scene can name its own rules in
`coupling`. Files saved before format 24 keep `settings.sims_together` off.

| Pair | How | Where |
|---|---|---|
| Sand, snow, mud, jelly and water | both ways, on the water's grid (below) | `coupling/sediment.py`, `flip.slang` `fls_*` |
| Water, sand, snow, mud, jelly and smoke, fire, air | both ways, on the gas's grid (below) | `gas/mixture.py`, `gas_mix.slang` |
| Rigid bodies, boxes and field parts in smoke | rigid both ways, the others stir it | `gas/coupling.py` |
| Rigid bodies in water and in sand | both ways; animated boxes, field parts and characters only push | `solvers/liquid.py`, `solvers/mpm.py` |
| Cloth in smoke and wind | both ways | `solvers/cloth_unified.py`, `gas/coupling.py` |
| Cloth in water and against sand | both ways (in water as a porous sheet) | `solvers/liquid.py`, `solvers/mpm.py` |
| Hair in smoke and wind | one way: it is blown | `hair/solver_slang.py` |
| Hair in water | one way: it gets wet, floats and is carried; the water does not feel it | `hair/wet.py` |
| Force objects (wind, vortex, magnet, push, spring...) | one way, on every solver in the table but the old SPH fluid ([FORCES.md](FORCES.md)) | `coupling/forces.py`, `solvers/forces.py` |
| Cloth on hair | both ways with a cloth solver that takes forces | `hair/cloth_contact.py` |

Cloth in water pushes on the water that is really there: each point's push is shared out by the water its neighbouring
faces carry, and the drag it feels falls with it, so a wet edge in a thin splash neither launches the splash nor follows it.

Clothes pressing into a character's skin is not in the list: it changes which cloth solver runs, so a scene asks for it
(below). Hair does not touch rigid bodies, sand or field parts; it rests on the body it grows from.

## Sim Scene
A **Sim Scene** node between the solvers and the Output has a switch per pair and **Handovers**, the fewest times a
frame the sims pass forces on (0: automatic). Its panel lists the pairs that meet in the shot. Without the node every
pair is on. It is stored as `Scene.sim_scene` (`{"off": [...], "handovers": n}`); a pair switched off also drops rules
the scene names itself. The command `sim_report` says who acted on whom and how hard in the last step
(`coupling/sim_scene.py`).

## Material in water
Two velocities on the same grid faces, one pressure (mixture theory: Gao et al. 2018, Tampubolon et al. 2017).

- The water reads the MPM particles in place on the GPU and scatters their volume, mass and momentum to its faces.
- **Drag**: Ergun's law where grains are packed, Wen and Yu's where they are dilute (Gidaspow 1994), with Schiller and
  Naumann's coefficient. It is solved together with the pressure, so fine grains need no smaller steps.
- **Pressure**: one solve for the volume flux of both. Buoyancy, the water rising as sand goes in, and the lower weight
  of a bed under water all follow from it.
- Sand and snow have pores the water fills (sand 60 % quartz, snow's ice share from its density; grains 0.5 mm and
  1 mm). Jelly and mud have none.
- **Lag**: the material gets its velocity change after each water step. During its next steps it feels the last
  exchange's acceleration, up to 2 g, and that share is taken off before the next exchange. A bed's own weight reaches
  its steady share in about a second.
- Material wider than a water cell is scattered as up to 4 x 4 x 4 points.

### Gates (`tests/coupling/test_material_in_water.py`)
| Gate | Limit |
|---|---|
| Momentum kept (drag alone; with pressure) | 1e-5; 1 % of what was exchanged (sheared water alone loses 0.16 % at its free surface) |
| 0.5 mm grains settle at their terminal speed (7.8 cm/s) | 15 % |
| Sand raises the water by its grain volume | 10 % |
| A bed's load on the floor is its dry load less the water it displaces | 10 % of the displaced weight |
| A bed under water lies still | 2 cm/s RMS |
| A block at half the water's density floats half under; at twice, it sinks | 7 % of its height |
| Runs repeat | bit for bit |

## Water and material in air
On the gas's own steps, in the tiles the gas has awake (`gas/mixture.py`; the simkit gas engine only).

- A voxel at least half full of water or material is a wall that moves with it: smoke flows round and over it, and a
  splash pushes the air. The gas does not press back on it (air at these speeds weighs too little to matter).
- Loose grains, flakes, lumps and spray droplets feel drag towards the air (Schiller and Naumann; 0.44 at speed) and
  the air gets the opposite impulse. Both velocities are solved together, so falling sand drags the air down with it.
- Outside the gas's awake tiles, loose material feels the domain's wind. It does not wake tiles there: a splash far
  from any smoke stirs nothing.

### Gates (`tests/coupling/test_material_in_air.py`)
| Gate | Limit |
|---|---|
| Momentum kept between grains and air; between spray and air | 0.1 %; 1 % of what was exchanged |
| 0.5 mm quartz falls through still air at 4 m/s | 10 % |
| Wind moves loose sand, not the inside of a bed | 0 inside |
| Smoke blown at a pool from 12 cm stays out | under 1 % (without the coupling: over 30 %) |
| A resumed run equals a straight one | bit for bit |

## Clothes on flesh
`character -> cloth` with mode `lagged` (`set_coupling`): tight clothes press into a character's skin and drag it along,
and the skin pushes back (`coupling/flesh.py`). It needs the unified cloth solver, which `auto` picks for such a scene.
With `one_way` the clothes only follow the skin. Either way the character may move: before, that needed ZOZO.

- The flesh runs by its own substeps, so the cloth meets the skin on its way through a frame, not once at its end.
- A steady pressure sinks the skin by pressure x fat thickness / 10 kPa (about 2 mm under a 3 kPa bra band with 6 mm of
  fat). How the skin jiggles is unchanged.
- The skin feels at most 8 kPa. What a garment presses beyond that is left out and reported in the scene stats
  (`cloth_pressure_capped`), next to the force on the skin (`cloth_force_n`).

### Gates (`tests/coupling/test_flesh.py`)
| Gate | Limit |
|---|---|
| Force on the flesh equals the force on the cloth | 1 % |
| Pressure cap | 8 kPa |
| Depth under a steady pressure | 10 % |
| With nothing pressing, the skin moves as it does without cloth | 1e-12 m (mesh skins), 1e-6 m (sheets) |
