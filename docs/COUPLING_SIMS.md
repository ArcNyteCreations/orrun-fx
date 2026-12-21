# Sims acting on each other

Put sand, water and a crate in one scene and they push each other: nothing needs wiring. Every solver steps on one
clock (`coupling/scheduler.py`) and the pairs below are connected by default. A scene can name its own rules in
`coupling`. Files saved before format 21 keep `settings.sims_together` off.

| Pair | How | Where |
|---|---|---|
| Sand, snow, mud, jelly and water | both ways, on the water's grid (below) | `coupling/sediment.py`, `flip.slang` `fls_*` |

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
| Momentum kept (drag alone; with pressure) | 1e-5; 2 % of what was exchanged |
| 0.5 mm grains settle at their terminal speed (7.8 cm/s) | 15 % |
| Sand raises the water by its grain volume | 10 % |
| A bed's load on the floor is its dry load less the water it displaces | 10 % |
| A bed under water lies still | 2 cm/s RMS |
| A block at half the water's density floats half under; at twice, it sinks | 7 % of its height |
| Runs repeat | bit for bit |
