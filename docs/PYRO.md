# Smoke and fire (gas solver)

Orrun FX simulates smoke, fire and other gases on a **sparse GPU grid**. It is built as a general gas engine,
not a smoke-only tool: clouds, storms, lightning-lit air, nebulae and spells reuse the same grid and building
blocks.

Code: `src/orrunfx/gas/` (engine) and `src/orrunfx/solvers/gas.py` (the adapter on the shared clock).

### Two engines, one solver

The engine runs on the **simkit** (Slang compute on Vulkan, `gas/vk.py` + `simkit/shaders/gas.slang`): the
default for new Gas Domains (node version 3 and later, Pyro Preset version 3 and later). The original Warp engine (`gas/solver.py`,
`grid.py`, `ops.py`, `pressure.py`) stays as its twin and for scenes saved before format 11, which keep `engine:
warp` until their Gas Domain node is upgraded. The two share the host side (`gas/tiles.py`: tiles, sleep and wake;
`gas/settings.py`) and are checked step for step against each other (`tests/gas/test_vk_twin.py`: smoke columns
with both advection schemes, fire with turbulence and a rotated box source, closed walls, wind): fields agree to
float rounding and the pressure solve takes the same number of iterations. Each step records every kernel into one
command buffer; the conjugate-gradient loop runs on the GPU in blocks of 4 guarded iterations (a flag stops the
rest once converged), so a step reads back one flag, not every residual. Cloth and hair that read the gas's wind
get a Warp copy of the velocity per gas step (`velocity_field`); the microsolver nodes (`gas_nodes.py`) still
run on Warp.

### Drawn as a volume

Smoke and fire are never drawn as a surface or a cloud of dots (owner rule). The snapshot carries the gas as
sparse 8^3 leaves (`GasDomainSolver.volume`, the film renderer's layout) and the Vulkan viewport ray-marches it
(`app/vk/gas_volume.py`, `shaders/gas_view.slang`): per voxel a transmittance to the key light and to the sky,
then per pixel a march up to the scene's depth with Wrenninge's multiple-scattering octaves and Cycles' blackbody
emission, in the Principled Volume look Rendered uses (`orrunrender.volume.pyro_volume`). On a test plume it
matches the film path tracer's mean colour within 3% (smoke) and its fire's peak within 2.5%. Solid, Wire, X-ray
and Color composite it over the sRGB frame; Lit over its linear HDR before AgX; Heatmap keeps per-voxel dots
coloured by value. Rendered hands the gas to the film preview (the real-time core has no volumes).

Two looks (`GasDomain.look`, `orrunrender.volume.GAS_LOOKS`): **smoke** (scattering colour 0.86, Houdini's warm
absorption tint, single-scatter albedo ~0.92; the Gas Domain v3 and Pyro Preset v3 default) and **soot** (albedo
0.5, the look before; Pyro's wreckage fire, thruster and explosion keep it). From the look judge's findings
(judges/2026-12-17/smoke-volume/sola-look.md) the viewport lights the smoke from the whole sphere: the sky from
above and the lit floor's bounce from below (floor albedo x (E_key cos + pi L_sky) / pi), each through its own
transmittance; octave contribution `a = min(albedo, 1/2)` (4 octaves for bright smoke); a trilinear, jittered
light march (nearest reads printed stripes); the fire's glow on the smoke round it (nearby emission along 14
directions, attenuated, as Houdini's scatter field); the gas's shadow on the scene behind (the key light's share
of the light, times one minus the gas's transmittance towards it); interleaved gradient noise for the march start
and a soft roll-off of bright fire in the flat views. Against the film path tracer (48 px, 128 spp, sun + uniform
sky): soot 5% brighter, smoke 4% brighter. Gates in `tests/app/test_vk_gas_volume.py`: smoke at least half the
floor's radiance and 1.5x soot, the shadow takes the key's share off behind thick smoke, fire lights smoke it
cannot be seen through. The Blender export (`blender_pyro.py`) still draws soot only.

### Small flames

A flame's light adds up through its depth, and the look has one glow per metre for every fire, tuned on fires about a
metre deep. Measured along the brightest sight line (renderer's units, no smoke in front), the campfire reaches 0.43,
the torch (10 cm deep) 0.014 and the candle (7.5 mm) 0.0013: hot, the right shape, and invisible beside a moonlit
floor. Real flames get no dimmer that way: a small luminous flame is dense with glowing soot.

`GasDomain.flame_brightness` (1 = the look as it was) multiplies the flame's glow in the viewport, Rendered, final
renders and the Blender export (`pyro.json`). It never changes the sim. Pyro Preset version 4 sets it: 300 for the
candle and 30 for the torch, which brings both to the campfire's 0.4, divided by the preset's scale so a flame looks
the same at any size, and never below 1, so larger fires draw as in version 3 (`gas/presets.py` `flame_brightness`).

Pyro Preset version 5 leaves this behind for the campfire, torch, candle and wreckage fire: they burn with oxygen
(next section), and their soot's own temperature and amount set the glow, so `flame_brightness` is 1.

### Burning with oxygen

`GasDomain.combustion: oxygen` (the Gas Domain v4 default; "simple" is every older scene) burns fuel only where it
meets air and stops when the air runs out (`VkOxygenCombustion`, `gas_burn_air` in `gas.slang`). Nothing about oxygen
is left to the artist: a fire is sized by its **power**. A Gas Source's `fire_power` (kW) makes it a fuel bed that gives
off hot gas of wood's richness just fast enough to carry that power, and the height follows (Heskestad).

- **Channels.** `fuel` (one unit heats its own gas by `heat` K), `burnt` (the share of the air used up; 0 is fresh air, so
  empty tiles need no filling), `flame` (soot, parts per million by volume), `temperature`, `density` (smoke).
  Temperature, fuel and burnt are shares of the gas and ride on its **mass**, which is carried as a field of its own
  (`mass`, `gas_advect_mass`, `gas_diffuse_mass`): cold air weighs five times what a flame does, so equal volumes of the two
  make mostly air. Averaging by volume made heat from nothing (170 kW in the plume of a 60 kW fire) and flames twice too tall.
- **Swelling.** Gas swells until its mass at its temperature fills its voxel (`gas_fill_space`), which takes in burning,
  radiation and mixing at once.
- **The bed** gives off exactly its power as hot gas, whatever air blows through it (`gas_bed`); embers relight it on its own
  fuel. A box-shaped bed with full `noise` is patchy and dies away towards a round, ragged rim (`bed_taper`) at the same
  total power, so its flames don't stand on a bright rectangle. `tests/gas/test_light_gas.py` holds heat plus unburnt fuel to within 3 % of what was fed in.
- **Burning.** `min(fuel, what the air can burn)` at FDS's mixing rate (the fastest of molecular mixing, subgrid eddies
  and buoyancy across a voxel), out below 13.5 % oxygen when cool.
- **Hot gas is light** (`GasSettings.light_gas`): a pressure slope pushes gas at 1500 K five times as hard as cold air, which
  is what rolls a fire's edge into puffs; gas of one density only stands as a column. The projection keeps constant
  coefficients and takes the difference from the last steps' pressure (Dodd and Ferrante 2014, `gas_light_push`). A hot ball
  let go in still air takes off at 1.25 g (its weight says 1.14 g in endless air, 1.16 g in the test's box), against 0.55 g
  without it (`tests/gas/test_light_gas.py`).
- **Soot** forms in hot fuel short of air, burns off at the edge and where the fuel has just run out, and turns to smoke once it stops glowing. It burns
  off at 150 a second at 1800 K and slower where cooler (Nagle and Strickland-Constable), so tips glow on. It radiates
  part of its heat away (`radiation` 0.3 of the thin-gas rate, since soot sheets are far thinner than a voxel), which is what keeps sooty fires at 1300 to 1600 K and a candle near 1800 K.
- **Smoke** is the share of escaping soot set by `soot`, and it does not feed back on the flame. The campfire at 0.2 gives
  off 0.38 m^2 of smoke a second; dry wood gives about 0.65 (1.5 % of its mass as soot, 8.7 m^2/g, 13 MJ/kg), a share of
  0.35. The presets are set by eye (owner 2026-12-23):
  0.05 for the campfire, 0.08 for the torch, 0.6 for the wreckage fire, none for the candle. Turn `soot` up for damp wood or burning
  plastic.
- **Light.** Soot glows by Planck's law with its own absorption (8.75 per metre and ppm), at one exposure for every fire:
  1850 K is 27 times as bright as 1480 K. The older look has a glow of T^4, 2.4 times, which flattened every flame.
- **Gates** (`gas/fire_gate.py`, `fire_gpu.py` on a GPU): height `0.235 Q^0.4 - 1.02 D` (Heskestad), puffing
  `1.5 / sqrt(D)` Hz, candle 2 to 4 cm and 1600 to 2100 K. `fire_gpu.py` burns the presets as they ship and fails
  when height or puffing is more than 25 % off.
- **Against footage** (FIRESENSE wood fires, Zenodo 836749): rims and bodies have the colours of the real ones; the
  brightest parts stay less yellow (green/red 0.63 to 0.78 against 0.98 to 1.01), as those cameras overexpose them, and
  the edges are smoother than a real log fire's.
- It runs on the simkit engine only. Without a Vulkan device the domain falls back to simple burning, with a note.

### Fine fire over coarser air

`GasDomain.air: fast` (what the ready-made fires use; a new Gas Domain starts on `full`) solves the air and its pressure on voxels twice `voxel_size`, and smoke,
heat, fuel, air and soot on `voxel_size` (the split of Wētā's Kora, Stomakhin et al. 2026). The pressure solve is about four
fifths of a step, and it has an eighth of the voxels. The swirls the coarse air cannot hold are put back as a
divergence-free noise as strong as its subgrid energy says (`GasSettings.detail`, `gas_swirl`), carried along by the hot
gas. A fan or jet only a few voxels wide is too small for the coarse air: one 2.4 voxels in radius moved hair half as far
as it does with `full`, so use `full` where such a push matters. In code: `solver.cg` is the grid the channels live on, `solver.grid` the air's; without a split they are one object.

With the split, one fine tile of still gas stays awake round the fire and the air keeps the full `pad`. The awake tiles are
chosen again only once the fastest gas could have crossed half that margin, or a source has moved or changed size (`_tiles_hold`).
A graphics card drops to idle clocks between small dispatches, so the same step can take several times as long on a card
with little else to do: compare timings only beside the clocks `fire_gpu.py` prints.

Seconds a frame to simulate and show in the app at Detail 1, RTX 4080, 2026-12-23 (version 4 of the preset beside it):

| Fire | Version 5 | Version 4 |
|---|---|---|
| Campfire | 0.77 | 0.74 |
| Torch | 0.61 | 0.53 |
| Candle | 0.50 | 0.43 |
| Wreckage fire | 0.50 | 0.97 |

### Turbulence and plume gates

A grid-resolved hot column never mixes into the air: without a model only numerical diffusion spreads it, and
finer grids make it worse. The simkit engine adds Deardorff's subgrid model as FDS uses it (`subgrid:
deardorff`, the Gas Domain v3 default): `nu_t = C_v dx sqrt(k_sgs)`, `k_sgs = |u - u_hat|^2 / 2` with `u_hat` a
3x3x3 box filter, `C_v = 0.1`, turbulent Prandtl 0.5, explicit conservative face fluxes capped at the stable
`dx^2 / 6 dt`. A Gas Source's `heat_release` (kW) pours in exactly that power (`rho_a cp dT V = Q dt` over the
voxels it covers) and its `inflow_turbulence` stirs the air round it with curl noise of that fraction of its speed
(`sqrt(g D*)` for a heat source, D* = (Q / (rho cp T sqrt g))^0.4).

Gates (`gas/plume_gate.py`), heat flux measured as `rho_a cp int dT w dA`, time-averaged:

| Run | D*/dx | Heat flux vs Q | db_T/dz (0.12) | dT_c constant (S&G 25.7) | w_c constant (S&G 1.03) |
|---|---|---|---|---|---|
| no model, no inflow turbulence | 5 | flat | 0.031 | 160-240 | - |
| Deardorff, inflow 0.3 | 5 | within 1% | 0.120 | 23-30, slope -1.62 (-5/3) | 0.67-0.84, slope -0.20 (-1/3) |
| Deardorff, inflow 0.5 | 5 | within 1% | 0.145 | 19-23 | 0.61-0.76 |

CI (`tests/gas/test_plume_gate.py`, lavapipe, D*/dx 2.5): heat flux within 10% at every station and the model
widens the plume by over 1.3x. The 4090 gate (`python -m orrunfx.gas.plume_gate --full`, D*/dx 10) asks for
Shabbir & George's constants and the spread within 25%, slopes -5/3 +-0.25 and -1/3 +-0.15. New Gas Domain and
Pyro Preset nodes (v3) cap flames at 1200 K above the air (measured 1300-1500 K; 2200 K was a premixed flame's).

### Flow-map air motion and vortex ring gates

A one-step back-trace (MacCormack) blurs the air's own motion a little every step, so swirls, wakes and vortex
rings fade within a few voxels of travel. The simkit engine can carry it along **flow maps** instead
(`GasDomain.velocity_advection = "flow_map"` / `GasSettings`, for scripts and the gates only, not yet a node
parameter: it fails two 4090 gates, below, and keeps ~30 more fields per domain; the default stays `maccormack`; Leapfrog Flow Maps, Sun et al., SIGGRAPH 2025, reimplemented from
the paper and its MIT reference code in `gas/vk.py` `_step_flow_map` / `_fm_reinit` and `gas.slang`
`gas_fm_pull`):

- Each step keeps the projected **leapfrog midpoint velocity** `u_{s+1/2}` (`u_{s-3/2}` carried `2 dt` by
  `u_{s-1/2}`; the first two steps of a cycle start it with `dt/2` and `dt`) and the change forces, sources and
  subgrid mixing made that step. Smoke, heat and fuel ride on the midpoint velocity (still conservative).
- Every `flow_map_steps` steps (5, the paper's value) every face is carried back to the cycle's start through the
  stored velocities (RK4 on the backward map and its Jacobian `T`, quadratic B-spline velocities and gradients) and
  the velocity becomes the covector pullback `T^T u0(psi)` plus the forces carried the same way (the paper's
  Eq. 8 path integral, trapezoid per step: buoyancy, sources, confinement and the Deardorff term all enter here).
  The path integral also carries the gauge term `grad(|u|^2 / 2)`: `T^T u0(psi)` solves the impulse equation,
  which differs from Euler's by that gradient. The projection could remove it in a closed box, but not where an
  open side holds the pressure at 0: without it a plume leaving the top of its box got 14 m/s of sideways
  velocity, and even a uniform stream lost 8% at the sides (with it, 0.01%).
  One BFECC round on the forward map, clamped to the range of the face and its six neighbours (the paper's clamp
  leaves the face itself out, which cuts every peak each cycle), halves the pullback's error; then one more
  pressure projection. Velocities are read with the B-spline throughout: trilinear reads of the pulled-back field
  kept a ring 2% more energy per radius but let a plume's exit at an open side blow up.
- Tiles change only between cycles (a tile woken mid-cycle would have no history): mid-cycle the set may only
  grow, after closing the cycle early, when gas or a newly started source reaches past the pad tiles.
- A cycle needs one fixed step: when the frame's step size changes, the cycle closes early at the old one.
- Memory: 6 fields per stored step (midpoint velocity and change) plus the cycle's start velocity, 33 more floats
  a voxel at 5 steps (about twice a MacCormack domain). Solids are re-imposed after the pullback (the paper leaves
  moving solids to future work). A machine with no Vulkan device runs the Warp twin with MacCormack and says so.

Gates (`gas/ring_gate.py`): a thin Gaussian-core ring must travel at Saffman's speed `Gamma / (4 pi R) (ln(8 R /
a) - 0.558)` within 10%, with circulation, radius and core size measured from the sim's own vorticity; kinetic
energy kept per ring radius travelled is the numerical-viscosity measure; two coaxial rings must leapfrog at least
3 times in flow-map mode (MacCormack's count recorded). On lavapipe (CI, `tests/gas/test_ring_gate.py`):

| Run | R/dx | Speed / Saffman | Energy kept per radius |
|---|---|---|---|
| MacCormack | 8 | 0.977 | 0.58 |
| flow maps | 8 | 0.964 | 0.91 |
| flow maps | 16 | 0.985 | 0.98 |

At R/dx 8 the cores (a = 1.6 dx) blur while one ring passes through the other, so leapfrogging is judged at R/dx
16 only, in a box that moves with the pair (a wind of -1.6 ring speeds).

The 4090 gate (`python -m orrunfx.gas.ring_gate --full`: speed at R/dx 24, leapfrogging at R/dx 16) and the plume
gate with flow maps run from `src/orrunfx/gas/flow_map_gate_gpu.py`. 4090 run 50103003692 and RTX 4080 re-run
50167153023 (2026-12-17):

| Gate | Flow maps | MacCormack | Want |
|---|---|---|---|
| Ring speed / Saffman, R/dx 24 | 0.968 / 0.963 (pass) | 0.814 / 0.772 | within 10% |
| Leapfrog passes, R/dx 16 | 1 | 3-4 (recorded) | >= 3 |
| Leapfrog passes, R/dx 24 | 2 | - | >= 3 |
| Plume, dx 0.012 (D*/dx 10) | blows up (device out of memory) | not run | plume gates |

Open (later phase): the cores of leapfrogging rings fatten from 0.19 R to 0.36 R within one pass and the pair
merges (more steps per map or no BFECC clamp don't change it; finer grids help a little), and the plume blows
up at fine grids even with steps under Courant 1.5 (`FM_COURANT` splits longer ones; at Courant ~3.5 it blew up
on the CPU too). Flow maps stay opt-in until both pass.

**Stretch limit (2026-12-22).** A map also ends once the gas has stretched too far under it: when the sum over its steps
of dt times the largest strain rate reaches `GasSettings.flow_map_strain` (1.0; 0 = no limit). RTX 4080, MoonHome run
50942493633 (`src/orrunfx/gas/flow_map_stability_gpu.py`), swirls in a closed box for 200 steps, energy above its start
at worst (want under 1 %) and energy left at the end:

| Box | No limit | Limit 1.0 | Limit 2.0 | MacCormack |
|---|---|---|---|---|
| 64, Courant 1.5 | 0.98 %, left 0.62 | 0.01 %, left 0.36 | 0.36 %, left 0.41 | 0 %, left 0.32 |
| 128, Courant 1.5 | 0.08 %, left 0.82 | 0.08 %, left 0.88 | 0.08 %, left 0.78 | - |
| 64, Courant 1.5, no BFECC clamp | 2.7 %, left 0.69 | 0.12 %, left 0.40 | 0.61 %, left 0.46 | - |

The plume at dx 0.012 ran its 4 s with the limit and its median speed was within 5 % of MacCormack's. It did not blow up
without the limit in this run either (3.8 s), so the run does not show that the limit is what cured the earlier
blow-up. The limit costs detail on coarse grids at long steps, where it ends the map almost every step. The ring keeps
its speed (0.996 of the target). Leapfrogging rings still merge: flow maps stay opt-in.

## How it works

| Part | What it does | File |
| --- | --- | --- |
| Sparse tile grid | Space is cut into 8 x 8 x 8 voxel tiles; only tiles with smoke, heat, fuel or a source hold memory. A tile is exactly an OpenVDB leaf node, so export is a copy. Tiles wake ahead of the gas and sleep behind it every step. | `gas/grid.py` |
| Advection | Velocity: second-order Runge-Kutta back-trace plus a MacCormack correction with a limiter, or flow maps (scripts and gates only, see above). Smoke, heat, fuel and flame (Gas Domain and Pyro Preset version 2, `advection: conservative`): finite volume, each face's flux upwind plus a limited Lax-Wendroff correction (Sweby, MC limiter), substepped to a total Courant number under 0.9. What leaves one voxel enters the next, so a plume keeps its mass to float rounding, with no overshoots or negative smoke. Version 1 nodes and scenes before format 6 keep the MacCormack back-trace for scalars too (sharper, but a rising plume lost up to a third of its smoke at 5 cm voxels). | `gas/ops.py` |
| Forces | Ideal-gas buoyancy from the exact density deficit dT / (T_ambient + dT), in real kelvin (the usual Boussinesq dT / T_ambient makes a 2000 K flame rise at 7 g; this stays under 1 g), smoke weight, vorticity confinement masked to where smoke or heat is, and moving curl-noise turbulence where it is hot. | `gas/ops.py`, `gas/combustion.py` |
| Combustion | Fuel burns above an ignition temperature as a first-order reaction (exact per step, never burns more than there is), releasing heat, soot, visible flame with its own lifetime, and expansion that the pressure solve turns into billowing and blast. | `gas/combustion.py` |
| Pressure | Conjugate gradients with a multigrid V-cycle preconditioner (MGPCG) on the sparse tiles: about 7 to 10 iterations whatever the grid size. Coarse levels are sparse tile grids too. A pocket of gas walled in on every side (between wreck pieces, or a fully closed box) gets one open-air voxel, so expanding fire in it can never make the solve run to NaN. | `gas/pressure.py` |
| Boundaries | Closed sides are walls, open sides let gas leave; the outer layer of the active region is open air (pressure 0), so the solve and the velocity update always see the same faces. | `gas/ops.py` |
| Sources | Spheres and boxes (posable, so they can ride on rigid bodies), "max" or "add" emission, moving Perlin noise, start and end frames. | `gas/sources.py` |
| VDB export | Pure numpy OpenVDB writer (format 224): density, temperature and velocity in one file per frame; checked voxel by voxel against the OpenVDB library inside Blender. A matching reader loads our caches back. | `gas/vdb.py` |

Everything runs on the RTX GPU or the CPU from the same kernels. Kernels only gather (no float atomics), so
a re-run gives the same voxels bit for bit, in fast mode too.

### Coupling

| Rule (`scene.coupling`) | Effect |
| --- | --- |
| `{"source": "rigid", "target": "gas", "mode": "one_way"}` (or `"anim"`) | Boxes are solid to the gas; the faces around them move with the box (moving and spinning), so a falling crate pushes smoke aside and leaves a wake. |
| `{"source": "rigid", "target": "gas", "mode": "lagged"}` | Also the gas pushes back: quadratic air drag, 1/2 rho Cd A v^2, from the gas velocity around each box and the air density at its temperature (hot air is thinner). Capped so a light body never overshoots the gas speed in one handover. A jet lifts a 2 g chip; a 6 kg block falls through it. |
| `{"source": "gas", "target": "cloth", "mode": "field"}` | Cloth (VBD backend) feels the moving air: per-triangle drag against the sampled gas velocity, wind included. `cloth_backend: auto` picks VBD for such scenes. |

`GasSource.attach_to` names a rigid or animated box: the source rides on it (centre is an offset in the box's
frame) and pushes gas with the box's velocity and spin, so burning wreckage trails smoke. `GasDomain.wind`
is a uniform background air velocity: stored velocities are relative to it, so still air far from any smoke
blows with it, solids hold it back, and VDB velocity includes it.

### Burning solids

Breakables of a material that burns (wood: `char_rate` in destruction/materials.py) catch from hot gas at their
surface, char inwards at their real rate and give fuel into the air round them while they burn
(`gas/burning.py`, a reaction run before combustion). See docs/FIELD_MODELING.md, F3c-3.

### On the shared clock

The gas takes as many steps per frame as its fastest gas needs (CFL, up to `max_steps`), not one per
coupling handover. With a rigid solver handing over 24 times a frame, the gas still steps 1 to 8 times,
on evenly spread handovers, and when it needs more than the handovers it asks the scheduler to split them.

### Reusing it (storms, clouds, spells)

`GasSolver` takes a list of named channels (`Channel`), and lists of reactions, extra forces and collider
rasterizers. A storm solver is a `GasSolver` with humidity and cloud-water channels, a condensation
reaction and a large-scale wind force; nothing in the grid, advection or pressure code changes.

## Scene objects

- `GasDomain`: the air with no box (Dec 21, docs/plans/sims-cache-boxless.md): `lo`/`hi` place the voxel grid and
  the walls of the closed sides (`-z` is the ground); open sides have no end, tiles grow past them to wherever the
  gas goes (signed tile coordinates, hash index). `pad` (2) tiles of still air stay awake round the gas: with 1,
  the edge of the awake air (pressure 0) bent a rising puff's top by 3.5 %; with 2 it matches 8 to 0.3 %
  (`python -m orrunfx.gas.open_gate`). `max_tiles` caps the awake tiles (one warning, the gas stops spreading),
  and what culling puts to sleep is summed per channel in the solver's `lost`. Also: voxel size, ambient
  temperature, buoyancy,
  smoke weight, vorticity, dissipation, cooling, wind, CFL and the most steps per frame; combustion
  (ignition, burn rate, heat, max temperature, soot, flame lifetime, flame brightness, expansion) and turbulence (strength, size).
  Time and forces: `time_scale` (slow motion), `min_steps`, `gravity_scale`, `flame_vorticity` (extra swirl where it burns).
  Look only, the sim is the same: `smoke_color`, `smoke_opacity`, `smoke_scatter` (which way smoke throws light), `flame_tint`.
- `GasSource` shapes: ball, box, cylinder, any field model (`shape` "model", `model` its node) and the painted parts of a My Map
  (`shape` "map": a slab as high as `size` says, inside the box). `skin` keeps to a layer under the surface (of a map: to its rim, as
  mist along a shore), `grow` emits from further out. `speed` blows along the shape's own Z, fanned out by `spread`; `rotation`
  turns both. `substeps` fills the gaps a fast source leaves between steps. `trails` lumps fly out as it starts, fall, and draw smoke
  behind them; the trail thins as it burns out. `attach_to` a breakable: every piece faster than `trail_least` smokes along its way.
  A sampled shape is 72 distances long (a map 384), so detail finer than that is rounded (`gas/shape.py`).
- `GasSource`: shape, centre, size, density, temperature (kelvin above ambient), fuel, velocity, mode,
  noise, start and end frames, and `attach_to` (a rigid or animated box it rides on). Mode `remove` takes gas away;
  `push_out` blows outward from the shape and `ride_push` is the share of a moving source's speed the gas picks up.
- The defaults of all of these leave older scenes as they were. Flame vorticity and `push_out` need the simkit engine.

### Next to Blender's settings

Compared with the Blender manual's pages on gas domains, flows, effectors and the Principled Volume (December 2026). We have
its resolution, time scale, step limits, border sides, gravity, buoyancy by density and heat, vorticity, dissolve, burn
rate, flame smoke and vorticity, noise, start and end frames, inflow, outflow and one-off gas, initial velocity, and the
volume shader's color, density, anisotropy, blackbody and emission. Fires sized in kW and burning with oxygen have no
counterpart there. What Blender has and we do not yet:

| Blender | Here |
| --- | --- |
| Guides: another domain or an effector steers the flow | No guiding |
| Emit from a texture or particles | Any model, painted areas and flying pieces, broken up by noise; no texture on the amount |
| Force field weights per type, effector collections | Wind and turbulence on the domain, no weights |
| Smoke color per source, mixing in the air | One color per domain |
| Linear dissolve | Exponential only (Blender's "Slow") |
| Lowest flame temperature as a setting | Set by the burning itself |
| Sampling substeps for colliders, planar meshes | One sample a step for colliders; an open sheet needs a Shell first |
| Cache compression, precision and frame offset | One fixed cache format |
| Several gas domains in a scene | One |

A body pushed by the gas feels it at the gas's own speed when `time_scale` is not 1.
Force objects blow at their speed in the gas's own time too, as the domain's wind does.

## Presets, nodes and agent commands

- `gas/presets.py` holds twelve tuned setups: campfire, torch, candle, explosion, smoke column, wreckage fire,
  smoke trail, thruster, spell burst, spell wisp, dust puff, steam vent. `build(preset, name, position, scale,
  detail)` scales lengths by `scale`, speeds by its square root (Froude scaling, so a bigger fire looks the
  same, only slower), and keeps the voxel count unless `detail` changes it.
- Nodes: **Gas Domain** (sides: ground, open, walls), **Gas Source**, **Pyro Preset** (makes a domain named
  after the node plus its sources) and **Gas Solver**. One gas domain per scene for now.
- A Pyro Preset (version 5) has its own controls: smoke, fire strength, turbulence, speed, wind, flame brightness, flame
  tint and smoke colour. The first four and the brightness are factors, 1 is the preset as made. A candle is clean at
  1 and smokes above it. Everything else is on the Gas Domain and Gas Source nodes it can be replaced with.
- **Simulate > Smoke or Fire from Field** (`smoke_from_model`): smoke, mist, fire or an explosion out of the selected field node or My Map.
- A Pyro Preset can be aimed: `aim`, `blast` [m/s], `blast_spread` and `trails` (an explosion out of a doorway). All 0 leaves the preset as made.
- MCP group `gas`: `list_pyro_presets`, `create_pyro`, `export_gas_vdb`. `create_object` also takes
  `gas_domain` and `gas_source`, and `set_coupling` takes mode `field` (cloth in the gas).
- In the app: the command palette lists "Add <preset> (smoke and fire)"; the outliner has a Smoke and Fire
  group; domains and sources have their own property panels.

## Survey: published methods and their licences (December 2026)

Methods with code we may use or port need a licence that allows it; papers without a code licence are
implemented from the paper only.

| Method | What it gives | Code and licence | How we use it |
| --- | --- | --- | --- |
| Leapfrog Flow Maps (Sun et al., SIGGRAPH 2025) | Long-lived vortices in real time; matrix-free AMGPCG projection | [github.com/yuchen-sun-cg/lfm](https://github.com/yuchen-sun-cg/lfm), MIT (C++/CUDA) | Built, opt-in (scripts and gates; fails leapfrog and fine-plume gates): the leapfrog impulse scheme reimplemented on the simkit (Slang), credit kept |
| Particle Flow Maps / Vortex Particle Flow Maps (Georgia Tech, 2024-2025) | Vortex detail that survives hundreds of frames | Papers ([PFM site](https://pfm-gatech.github.io/pfm-website)); code licences not stated | From the papers only |
| Cirrus: adaptive hybrid particle-grid flow maps (2025) | 8^3-tile adaptive grids on one RTX 4090, 512 x 512 x 2048 effective | [github.com/wang-mengdi/Cirrus](https://github.com/wang-mengdi/Cirrus), no licence file | Ideas only (our tiles match its 8^3 layout) |
| Fluid Simulation on Neural Flow Maps (2023) | Compressed long-range flow maps | [neural_flow_maps_code](https://github.com/yitongdeng-projects/neural_flow_maps_code), no licence file | Ideas only |
| MGPCG (McAdams, Sifakis and Teran 2010) | Multigrid-preconditioned CG for large Poisson solves | Paper | Built (`gas/pressure.py`) |
| fVDB (NVIDIA, 2024) | Sparse convolutions on VDB grids for learned upres | Apache-2.0 ([developer.nvidia.com/fvdb](https://developer.nvidia.com/fvdb)) | Candidate for learned upres, trained on our own sims |
| neural-vfx (2026) | Low-res GPU sim plus learned detail, 2D demo | MIT, no weights; author calls it a tech demo | Reference only |
| tinyvdb (2026) | Header-only VDB read/write with Python wheels | Apache-2.0 | Not needed: our own writer covers export |

## Aiming past Houdini Pyro

Already: GPU sparse solve from the start, multigrid projection, physically scaled buoyancy, bit-repeatable
runs, one engine shared with storms and spells. Planned in later phases: flow-map advection (vortices that
last), combustion with real heat release and expansion, two-way coupling with debris and cloth, learned
upres trained on our own sims, NanoVDB quantized caches, and art direction with Warp's autodiff.

## Phases

1. **Gas core (PR 77):** sparse grid, advection, buoyancy, vorticity, MGPCG pressure, sources, VDB export.
2. **Combustion (built):** fuel, burn, flame, heat release, expansion, soot, turbulence.
3. **Coupling (built):** rigid and animated boxes push the gas; gas drags debris; sources ride on bodies;
   domain wind; cloth samples the gas velocity. Mesh colliders (characters) and ZOZO cloth in gas come later.
4. **Preset nodes (built):** twelve presets, Gas Domain/Source/Pyro Preset/Gas Solver nodes, MCP commands,
   app panels and palette entries.
5. **Look (built):** `export_baked_gas` (File > Export > Smoke and Fire Sequence: copies the VDBs the bake process wrote, nothing steps in the app) or `export_gas_sequence` (steps the open scene) writes `gas_####.vdb` + `pyro.json`; `orrunfx-blender <folder>` runs
   `render/blender_pyro.py`: soot as a warm grey forward-scattering volume, fire as Cycles blackbody emission at the
   simulated temperature (air temperature added back) scaled by `flame`. The `pyro-look` workflow simulates
   campfire, explosion and smoke column at detail 2 on the RTX 4090 (RunPod fallback) and renders 1080p stills.

### Shading gotcha

Principled Volume's *Density/Temperature Attribute* fields multiply the node's inputs by grids of those names.
We wire the grids in through Attribute nodes, so those fields are cleared; leaving "temperature" set squares the
temperature (millions of kelvin) and blows the fire out to white at any intensity. Blackbody intensity 1 is
physically accurate; `--flame` (default 6) brightens it for the dim key light.
