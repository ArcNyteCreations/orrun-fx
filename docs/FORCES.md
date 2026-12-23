# Force objects

Add > Force puts a **Wind**, **Fan**, **Whirlwind**, **Whirlpool**, **Turbulence**, **Magnet**, **Push**, **Drag**, **Spring** or
**Bend** in the scene. Every simulation near it
feels it, with nothing to wire: solid bodies and broken pieces, cloth, hair, sand, snow and mud, water, smoke and fire.
It is an object like any other: move and turn it with its handles, keyframe its numbers, copy it, let it ride on a box.
A force points along its own Z, drawn as an arrow in the viewport; it never shows in a render.

In the network it is a **Force** node wired into a **Force Solver**; particles in a simulation zone take the same Force
nodes through **Feel Forces** (there a force that rides on a box stands where its own position says). In code: `create_force`, `list_force_presets`, then `set_param` and `set_keyframe`.

| Setting | What it does |
|---|---|
| Ride on | A rigid or animated box it moves with; position and rotation are then in the box's own frame |
| Shape | Wind only. everywhere; beam: a jet that keeps its momentum, so it slows as it widens; ball |
| Speed | Of the air. A vortex has it at its radius; negative turns the other way |
| Reach | Beam, vortex and magnet: where it has faded to nothing (0: no end) |
| Gusts | Share of the speed that comes and goes, in swirls of Gust size |
| Grip | 1 is real drag. More moves heavy things too |
| Stir | Carries the body of water or sand along, which no real air can: a whirlpool |
| Strength, Boost | Magnet: its magnetisation in tesla, and a factor on its pull |
| Also pulls | Magnet: objects taken for iron besides iron and steel ones: sand as iron filings, water as ferrofluid |
| Push | Acceleration [m/s²] away from what it acts from; below 0 it draws in. Heavy and light things move alike |
| Acts from | Push and spring: a point, a line (its axis), a plane (square to its axis), or, for a push, one direction everywhere |
| Stiffness, Rest length | Spring: its pull per metre [1/s²], and how far off it lets things sit |
| Damping, Quadratic drag | Slowing by a share a second [1/s], and by speed times speed [1/m]. On Drag, Push, Spring and Magnet |
| Bend | How fast the path of a moving thing turns round the axis [rad/s] |
| Gusts stay in the world, Churn | On: moving the force moves it through its gusts; off: it carries them along. How fast the gusts change by themselves |
| Slip | Cloth: how freely air passes along the surface. 0 drags it along, 1 only pushes square to it |
| Falloff shape | How distance is measured: sphere; tube (along the axis, and across it); cone (along the axis, and the angle to it) |
| Near, Falloff, Far | Whole up to Near, then `1 / (1 + metres past Near) ^ Falloff`, nothing past Far (0: no end) |
| Near, Falloff, Far across | The same across a tube [m] or cone [degrees] |
| Side | Both sides of it, only in front, or only behind |
| Weights | How strongly named objects feel it: `flag 0.5, crate 0, * 2`. `*` is everything else; below 0 turns it round. For moving air it is a share of its speed |
| Moves, Turns | Whether solid bodies are pushed along, and whether they are spun |
| Seed | Another pattern of the same noise |
| Felt by | One switch per kind of simulation |

## How each simulation takes it

Wind, vortex and turbulence are moving air (`coupling/forces.py`; the same formulas for the GPU in `simkit/shaders/forces.slang`).
Each solver drags towards it with the drag it already has:

| Simulation | How |
|---|---|
| Rigid bodies, broken pieces | Quadratic drag on the faces the wind meets, at eight points of the body, so uneven wind turns it |
| Cloth (unified, VBD) | The solver's air drag, relative to the wind. ZOZO and NeDO cannot take it: automatic choice avoids them |
| Hair | Each fibre's own air drag |
| Sand, snow, mud | Drag on grains (Schiller and Naumann) that lie loose; the inside of a heap is sheltered |
| Water | Spray in the air is blown; the body of water only turns with Stir. On open sea and rivers this goes for the full water round things, not for the drawn sea or a river's height map |
| Plants | Moving air only: trunks bend, branches sway, leaves flutter (docs/PLANTS.md "Wind"). Needs a Wind in Plants node, which *Move in the wind* adds |
| Smoke and fire | The gas is brought to the wind's speed in about a tenth of a second, then flows round walls by itself |

Things inside simulated smoke feel the smoke's own air, which already carries the wind, so nothing is pushed twice. A
force that Smoke is switched off for still pushes them itself, and so does any force where the scene's coupling does not
hand the gas's air to them. No wind reaches solids, cloth, hair or grains under water (Liquid Body water). A breakable that
is still whole is blown as one solid, not piece by piece.

A **magnet** is a bar with two poles. The pull on iron is `M grad|B|`, with `M = 3B/mu0` levelling off at iron's
saturation, 1.71 MA/m. It fades within a few radii, as real ones do; Boost is there for a crane magnet's reach. It pulls
bodies whose material is iron or steel, and what its own Also pulls names. Magnets do not act on each other. Bodies take the
pull as it is at the end of each handover, so pieces settle on a pole instead of overshooting it and being thrown out.

The swirl is the Burgers-Rott vortex with Baker's inflow and updraft; gusts are waves without sources
or sinks. Keyframes are played while the simulation runs; expressions are read at the first frame.

**Push, drag, spring and bend** act on mass, like gravity: every simulation takes the same acceleration, whatever the thing
weighs. Slowing and bending are solved exactly over each step, so no setting of them can blow up. In smoke they act on the
smoke itself, by its density, and leave clear air alone.

## Compared with Blender's force fields

From the Blender manual's list of force field types and settings.

| Blender | Here |
|---|---|
| Force, Charge | Push; a charge that some things flee and others seek is a Push with Weights above and below 0 |
| Wind | Wind, and the Fan's beam, which slows as a real jet does |
| Vortex | Vortex, with inflow and lift |
| Magnetic | Bend. The Magnet here is another thing: it pulls iron |
| Harmonic | Spring, with rest length and damping |
| Turbulence | Turbulence, and Gusts on wind and vortex |
| Drag | Drag, linear and quadratic |
| Fluid Flow | Nothing to add: smoke carries what is in it already |
| Shape: Point, Line, Plane | Acts from |
| Falloff: Sphere, Tube, Cone; power, min and max distance, Z direction | Falloff shape, Falloff, Near, Far, the three across settings, Side |
| Noise amount, seed, size, Global | Gusts, Seed, Gust size, Gusts stay in the world |
| Affect Location, Rotation | Moves, Turns |
| Wind factor | Slip, on cloth |
| Effector weights per object | Weights, and the Felt by switches |

**Known gaps:**

- **Curve Guide**: nothing leads things along a curve. Particle zones have a curve force node.
- **Texture** fields, driven by an image or a noise texture.
- **Lennard-Jones** and **Boid** fields, which are for particles acting on each other.
- **Surface** and **Every Point** shapes: a force cannot come from a mesh's surface or from its points.
- Particles cannot send out a force themselves.
- **Absorption**: walls do not shelter things from a push. Smoke does flow round walls, so wind on smoke is sheltered.
- **Gravity** has no weight per object. A Push that acts in one direction, with Weights, does the same job.
- **Effector collection**: a simulation cannot be limited to a named group of forces, only a force to named objects.
- Bend does not act on smoke.
- A name in Weights or Also pulls that matches no object is ignored without a warning.

Falling rain and snow (they have the weather's wind), flesh, metal sheets and the old SPH fluid do not feel forces yet.

## Checks (`tests/coupling/test_forces.py`)

| Check | Limit |
|---|---|
| GPU and numpy formulas agree, for every type, zone and weight | 1e-4 of the peak |
| Push away from a point, line, plane, or one way; falloff against its formula | 1e-6 |
| Spring's swing against `cos(wt)`; where it settles with a rest length | 0.04 m of 0.5; 1 cm |
| Drag against `e^(-ct)` and `1 / (1 + k v t)` | 5 % |
| Bend: a circle of radius speed over rate, closed after a turn | 3 cm of 0.5 m; 5 cm |
| Weights 0.5, 0, -1 and 2 on four boxes | 5 % |
| Cloth (both solvers), sand, water and hair under a push twice gravity, at weight 1 and a half | rises; hangs still |
| Wind along a sheet with Slip 1 against Slip 0 | 5 % |
| Box in steady wind against the exact speed under quadratic drag (both rigid solvers) | 3 % |
| Magnet far off against two point poles | 2 % |
| Hanging cloth leans as drag against weight says (both cloth solvers) | 10 % of the angle |
| Loose grains in an updraft: the wind less their terminal speed; inside of a 12 cm heap moves in 3 m/s (stronger wind wears it away) | 10 %; 1 mm |
| Whirlpool: water turns the right way and keeps its volume | 2 % |
| Smoke in a fan's beam against the fan's speed | 15 % |
| Wind on a crate under water against the same crate on dry land | 5 % |
| Whole breakable of 60 pieces against a box of its size | 25 % |
| Steel drawn to a strong pole stays within a piece's size of it | 0.12 m |
| Twice the handovers; resuming a saved run | 5 %; bit for bit |
