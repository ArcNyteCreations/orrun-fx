# Force objects: wind, vortex, magnet

Add > Force puts a **Wind**, **Fan**, **Whirlwind**, **Whirlpool** or **Magnet** in the scene. Every simulation near it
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
| Felt by | One switch per kind of simulation |

## How each simulation takes it

Wind and vortex are moving air (`coupling/forces.py`; the same formulas for the GPU in `simkit/shaders/forces.slang`).
Each solver drags towards it with the drag it already has:

| Simulation | How |
|---|---|
| Rigid bodies, broken pieces | Quadratic drag on the faces the wind meets, at eight points of the body, so uneven wind turns it |
| Cloth (unified, VBD) | The solver's air drag, relative to the wind. ZOZO and NeDO cannot take it: automatic choice avoids them |
| Hair | Each fibre's own air drag |
| Sand, snow, mud | Drag on grains (Schiller and Naumann) that lie loose; the inside of a heap is sheltered |
| Water | Spray in the air is blown; the body of water only turns with Stir |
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

Falling rain and snow (they have the weather's wind), flesh, metal sheets and the old SPH fluid do not feel forces yet.

## Checks (`tests/coupling/test_forces.py`)

| Check | Limit |
|---|---|
| GPU and numpy formulas agree | 1e-4 of the peak |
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
