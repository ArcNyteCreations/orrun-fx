# Destruction

Solids that break, bend and crumple: concrete walls that crack and fall in chunks, glass that shatters
from the point of impact, timber that splinters, stone that splits into slabs, welded and bolted parts that
tear loose, and ship hull plating that dents and folds. Everything here is free and open (our own code in
Slang on Vulkan, plus manifold3d, Apache-2.0), runs on the CPU and on an RTX card, and is driven
from the node graph, the command API and MCP like every other effect.

Roadmap: phase 2 "Rigid destruction" and the destruction rows of [FEATURE_PARITY.md](FEATURE_PARITY.md).
Modeling for it: [SIM_READY_MODELING.md](SIM_READY_MODELING.md).

## How it works

```
 solid (box or closed mesh) ──fracture──▶ pieces + facets ──▶ rigid bodies (convex proxies)
                                                   │
                                                   └──▶ glue bonds (strength = material x facet area)
 every rigid substep:  contacts, glue and joints in one solve (colour by colour) ──▶ break check
```

**The rigid solver** (`rigid/`, `simkit/shaders/rigid.slang`) is augmented vertex block descent (Giles, Diaz and Yuksel
2025), written from the paper: each body solves its own 6x6 system against its contacts, bonds and joints, colour by
colour, and the forces that hold (multipliers) carry over from step to step. Results repeat bit for bit. Files saved
before format 24, and machines without a Vulkan device, use Newton with the glue solve after it, as described under
"Newton" below (`settings.rigid_engine`: `slang` or `newton`). Loose bodies whose masses are within 10x of each other get
4 iterations a substep, and 12 substeps a frame instead of 24 while no other sim is in the shot; all others get 8 and 24: a
heavy body on a light one needs them. 512 loose boxes take 7.7 ms a frame on a 4080, against 5.6 for Newton.

### 1. Material fracture (`destruction/fracture.py`)

A closed solid is cut into Voronoi cells with exact mesh booleans (manifold3d). Cells are cut nearest plane
first and planes beyond the cell are skipped, so a cut is exact and close to linear in the piece count. A
hollow or bent solid is fine: cells that fall apart into several bits become several pieces.

How the seeds are laid out decides the look:

| Style | Seeds | Looks like |
| --- | --- | --- |
| `voronoi` | spread evenly | plain chunks |
| `concrete` | crowd round the impact; some bring a cluster of small seeds | big chunks with crumbs, rough near the hit |
| `glass` | on rings and straight spokes round the impact, one layer through the pane | radial shards, small at the hit and long away from it |
| `wood` | cells measured in a space squashed along the grain | long splinters along the grain |
| `stone` | cells measured in a space stretched across the bedding | flat slabs |

`auto` takes the material's own style. Squashed spaces are affine maps, so cuts stay flat and every piece
of a convex solid stays convex.

**Broken faces** are subdivided and pushed in and out by noise (`detail`, a share of the piece size). The push
at a point is one smooth function of where the point is, along its crack's normal, fading to nothing at every
crease, so the two sides of a crack move together whatever their triangles are: glued neighbours fit exactly
before they break. Broken faces are flagged, so renders give them the material's inside look.

**Collision proxies:** each piece collides as the convex hull of its flat-cut shape, pulled in by 2 mm
(`padding`) so glued neighbours do not touch. Renders use the detailed pieces.

### 2. Breakable glue (`destruction/glue.py`)

Touching pieces are glued at their shared facet; pieces resting on the ground or the tank floor are glued
to it (`anchored`). Each bond locks position and rotation, solved together with the contacts. Bodies are split into
colour groups that share no bond or contact, so a colour is one kernel launch with no races, and a run gives the same
result every time. Scenes with bonds take steps of at most 1/1152 s.

Each bond keeps its Lagrange multiplier, so the force it carries is known. A test hangs two cubes and reads both weights to within 2 %, and one bond off centre and reads its lever-arm torque to within 2 %.
A bond breaks when it is pulled apart past `tensile x area`, crushed past `compressive x area`, sheared past
`shear x area` or bent past `tensile x area^1.5 / 6`. Loads spread through the network by themselves, so
cracks run: the bonds near a hit break, their neighbours take the load, and the break travels until the
load drops below what the bonds hold. Every break is recorded with its substep and why it failed.

Bond stiffness is the real one (`E A / L`), softened together per object only as far as the solver needs to
converge. That keeps loads splitting between bonds in proportion to their real stiffness: a big facet
carries more than a sliver. With rigid bonds the split would follow the order they are solved in.

Strengths are the bulk material's (table below). A wall of fist-sized concrete chunks therefore takes the
force a real wall would. `strength` scales them per object. Pre-fractured pieces make strength depend on piece
size (bigger facets hold more), as in every pre-fracture tool; crowd pieces round the hit with `impact_focus`
for an easier, more local break.

| Material | Density | E | Tensile | Behaviour | Style | Sound |
| --- | --- | --- | --- | --- | --- | --- |
| concrete | 2400 | 30 GPa | 3 MPa | crumble | concrete | concrete |
| brick | 1900 | 15 GPa | 2 MPa | brittle | concrete | stone |
| stone | 2700 | 50 GPa | 8 MPa | brittle | stone | stone |
| glass | 2500 | 70 GPa | 40 MPa | brittle | glass | glass |
| cast_iron | 7200 | 100 GPa | 200 MPa | brittle | voronoi | iron |
| timber | 600 | 11 GPa | 40 MPa | splinter | wood | wood |
| oak | 750 | 12 GPa | 90 MPa (9 across the grain) | splinter | wood, 8:1 splinters | wood |
| pine | 500 | 9 GPa | 60 MPa (4.8 across the grain) | splinter | wood, 10:1 splinters | wood |
| steel (solid) | 7850 | 200 GPa | 600 MPa | ductile | voronoi | steel |
| plasterboard | 700 | 2 GPa | 1 MPa | brittle | concrete | plastic |
| sheet_steel, aluminium, titanium | | | | ductile | (crumple, phase D4) | |

Oak and pine glue by the grain (`cross_grain`): a facet whose face runs along the fibres splits at a tenth of the
strength of one that cuts across them, so wood cracks open along the grain first (docs/FIELD_MODELING.md, F3b).

A bond never pushes harder than it can hold: inside the solve its impulse is capped at its strength, and a bond
that reaches the cap breaks. Without the cap the substep in which a bond fails would still apply the full,
too-large force and fling its pieces.

**Newton (`rigid_engine: newton`).** There a bond is an XPBD constraint (Müller et al. 2020) solved right after
Newton's own rigid step, and its force is `lambda / dt^2`.

**Energy.** Newton's XPBD averages contact corrections over each body's contacts (Jacobi). With few iterations
that hands energy and momentum to small pieces squeezed between a heavy body and their glued neighbours: a
concrete wall of 60 pieces hit by a 210 kg block at 9 m/s gained 30 % energy at 8 iterations. Scenes with
breakables therefore run the rigid solver at 32 iterations (`BREAKABLE_ITERATIONS`); the same hit then ends
with no more energy than it started with (anchored wall: 8.5 kJ before, at most 8.6 kJ after, falling as pieces
settle). Unglued boxes in the same hit gain about 7 %, a limit of Newton's contacts that D5 checks again on
the GPU.

Measured on the CPU (`tests/destruction`): a 1.2 x 0.2 x 1 m concrete wall in 25 pieces stands still under
its own weight; a 210 kg steel block at 2, 4, 8 and 16 m/s breaks 4, 11, 18 and 48 of its 91 bonds.

### 3. Constraint networks (`destruction/joints.py`, D2)

A joint says how two parts are held together and how hard they are to pull apart, as in
[SIM_READY_MODELING.md](SIM_READY_MODELING.md). Parts are rigid boxes and breakables; `"world"` holds a part
in place, and `"wall/12"` names one piece of a breakable. Joints are bonds of the same glue solver, so they
report their loads and break the same way.

| Kind | Bonds | Breaks |
| --- | --- | --- |
| weld | a seam of bonds every `spacing` along where the parts touch (default: 12 along the seam) | each bond at `force_per_metre` x its share of the seam, so a seam unzips from where it is loaded |
| bolt, nail | `fasteners` (or one per `spacing`, else 4) spread along the contact | each at `break_force` (pull-out and shear); they pop one by one as the rest take the load |
| glue, fixed | like a weld, `break_force` shared | peels (glue is also weak in compression) |
| hinge | one bond at `point` that turns about `axis` | the pin shears at `break_force` or bends off at `break_torque` |
| ball | one bond, free to turn | at `break_force` |
| slider | one bond, free along `axis` | at `break_force` |
| piston | a slider that may also turn about `axis` | at `break_force` |
| spring | one bond of `stiffness` N/m, slowed by `damping` N s/m | at `break_force` |

Without a `point`, a joint goes where the parts touch (within 1 % of the part's size). A breakable joins
through its pieces nearest each bond, so a panel bolted along its top edge tears off with its top pieces.
Fasteners and weld bonds have steel-like stiffness, softened per joint like glue, so load shares between bolts
follow their positions: a load hung off one end of a bolted plate pulls the end bolt out first, and the row
unzips (tested). A strength of 0 never breaks.

A hinge, slider or piston takes **limits** (`limited`, `lower`, `upper`: degrees or metres from where it starts) and a
**motor** (`motor_speed`, and `motor_force`, the most it pushes with; speed 0 is a brake). `enabled` turns a joint off, and
`pass_through` lets the two parts go through each other while it holds. What a stop or motor pushes with counts towards
breaking the joint. In the app, Simulate > Join to Nearest Solid makes a joint, and each joint of the selected solid has a
section in its Lens. `set_joint` and `join_nearest` do the same from a script. They need the Slang solver.

**Sim-ready USD import** (`destruction/usd_import.py`, command `import_sim_ready`): Mesh prims with
`PhysicsCollisionAPI` become breakables (whole, or pre-fractured by `orrun:pieces`), with the structural
material named by the `orrun:preset` of their physics material and its `physics:density`. A part without
`PhysicsRigidBodyAPI` is held to the world. `PhysicsFixedJoint` (`orrun:jointKind` weld, bolt, nail, glue,
fixed; `orrun:fastenerCount`, `orrun:fastenerSpacing`, `orrun:breakForcePerMetre`), `PhysicsRevoluteJoint`,
`PhysicsPrismaticJoint` and `PhysicsSphericalJoint` become joints with `physics:breakForce` and
`physics:breakTorque`; the joint sits at `physics:localPos0` in body0's frame. Thin or ductile metal parts
(`orrun:form` shell, `orrun:behaviour` ductile) are listed as skipped until the crumple solver (D4). Y-up and
`metersPerUnit` are handled.

### 4. Debris, dust and sound (`destruction/debris.py`, `destruction/sound.py`, D3)

Every glue break throws out small chunks (grit, shards, splinters: too small to be rigid bodies) and dust, from
the break, with the broken pieces' velocity there plus a burst that grows with how hard the bond was loaded.
Chunks fly, bounce off the ground (restitution 0.3) and come to rest by friction; dust is slowed by air, barely
falls, and fades over 4 s. A breakable's `debris` and `dust` scale the amounts (3 chunks and 24 dust points
per break, times the material's dustiness: plaster 2, brick 1.2, concrete 1, stone 0.6, timber 0.25, glass 0).
They run on the GPU in fixed pools (deterministic) and do not push the pieces back.
The viewport draws them; caches write them as animated `Points` prims `breakDebris` (with each chunk's width)
and `breakDust`, which pyro will take as a smoke source.

`destruction_sound` simulates the shot and hands every piece and rigid box to the physical sound engine
through the same bake as the Blender bridge: each broken piece rings with its own shape, in the acoustic
material of its structural material (or its `sound_material`); impacts, slides and rolls come from how the
pieces move, plus a ground slab that rings too. A 20-piece concrete wall hit by a steel block renders 2 s
(25 impacts, 50 slides, 18 stems) in about 30 s on a CPU.

### 5. Metal sheets that dent and fold (`destruction/crumple.py`, `solvers/metal_shell.py`, D4)

Hull plating is a `metal_sheet`: a flat plate (`size`, `thickness`, `material` sheet_steel, aluminium or
titanium) meshed into triangles `resolution` across, placed by `position` and `rotation`. Its own solver,
`metal`, is an XPBD thin shell (Macklin 2016 compliance form, with accumulated multipliers so the stiffness
does not depend on the iteration count):

- **Stretch:** each edge holds its length with compliance `1 / (E t)`; past 1 % strain its rest length
  follows (the sheet stretches for good).
- **Bend:** each pair of triangles holds its fold angle (discrete shells). The raw discrete-shell stiffness is
  2.8 times too stiff on real triangle meshes, so every sheet is bent onto cylinders in three directions at
  build time and each hinge is scaled until the mesh stores the plate's own energy `D kappa^2 A / 2`. The same
  bends give each hinge's angle per unit curvature, so a hinge yields exactly where the plate reaches its yield
  curvature `2 sigma_y / (E t)`; past it the rest angle follows (the dent stays) and the plastic work is
  counted.
- **Welds:** `welded` edges (all, none, or any of left, right, top, bottom) clamp their two outer rows of
  vertices (one row alone acts as a hinge). Each welded vertex lets go when its force passes
  `weld_strength` N per metre of seam (0 = never), so a hard hit tears a plate out of its frame.
- **Steps:** 192 substeps a frame and 16 iterations; small steps converge better than more iterations.
  Positions are kept about the sheets' middle so float32 keeps sub-micron steps.

Checked against theory: a clamped 2 mm steel strip sags under its own weight within 30 % of plate theory, and
stays elastic; a 62 kg steel block at 6 m/s leaves a dent that stays, and the steel hardens as it stretches (yield 250 MPa rising to 400 MPa at 25 % strain) so the dent spreads into a funnel instead of a tight cup.

Rigid boxes and breakable pieces hit the sheets through the coupler (rule `rigid -> metal`, lagged two-way,
added on its own when a scene has sheets): the sheet is pushed out of the boxes with friction, and the force
it took goes back to the rigid bodies next sync step, so a plate slows a ram. Animated boxes push one way.
Mesh sheets (thin metal parts from fields, `shape="mesh"`) are stiff enough that this hand-off fed energy in,
so there the touching solids also move inside the sheet's small steps and feel each push at once; the sheet
adds back to each solid what its own solver has not felt yet (docs/FIELD_MODELING.md, F3c-2).
`destruction_sound` adds a crumple stem per dented sheet (`sheet_<name>/crumple.wav`): the sound engine's
crumple synthesis (`audio/modal/crumple.py`) turns the fold history into snaps that ring the plate's own modes.
Caches write each sheet as an animated, double-sided `Mesh` (`customData orrunfx = "metal_sheet"`, with
`primvars:orrunfx:thickness` for the renderer).

### 6. Real shapes for fluid, cloth and metal, and the gate (D5)

Colliders handed between solvers (`BoxColliders`) can now carry each collider's real convex shape as face
planes (`planes`, `plane_range`). The rigid solver sends them whenever it has breakable pieces (boxes as six
planes, pieces as their hulls), so fluid particles fill the empty corner of a wedge-shaped shard, cloth drapes
over its slope, and metal sheets are pushed by the piece itself, not its bounding box. Cloth mirrors every
piece as a kinematic convex hull; before this a scene with cloth coupled to a rigid solver that had
breakables failed on the collider count.

The **destruction gate** (`python -m orrunfx.destruction.gate`, preset `destruction_gate`, "Hull hit") is a
section of a ship's hull hit twice: a 9.75 kg steel slug at 10 m/s punches through a glass partition (a plain
annealed pane, `strength` 0.1) whose shards fly into a cloth curtain hanging behind it, and a 31 kg block at
9 m/s dents a 2 mm steel hull plate welded all round. It checks that the glass shatters round the hit and is
not knocked out whole, shards reach and push the curtain, the curtain stays pinned, the plate dents for good
and stops the block, the rigid bodies gain no energy, nothing goes NaN, and the breaks throw out debris. On a
CPU (1.5 s simulated): 40 of 100 glass bonds broken with 15 pieces still standing, 23 shards through, the
curtain pushed back 60 cm, a 19 cm dent, no energy gained, about 3 s a frame.

### 7. The film layer (`docs/plans/destruction-film.md`)

What a shot needs on top of the first break. Every setting below is off in older files and on version 1 nodes; a
**Breakable v2** node (what the app adds now) starts with `shards` 400 and `breaks` 1.

| Setting | What it does |
| --- | --- |
| `shards` | small shards per square metre of crack. They are spheres to the solver (`rigid/shards.py`), hit the pieces' real hulls and each other, pile up, and are drawn as chips of the material. They take the place of `debris` |
| `dust_cloud` | dust from the same cracks as real smoke (`gas/dust.py`): it goes into the scene's gas domain, or one is made for it. It takes the place of `dust` |
| `breaks`, `max_pieces` | how often a piece may break again where it is hit, and the room kept for the parts |
| `bend` | how far glue gives, as a share of a piece's size, before it lets go |
| `rebar`, `rebar_size` | a grid of steel bars inside. They yield, bend and hold chunks to the wall |
| `cracks` | drawn lines, in its own coordinates: `{"lines": [[[x, y, z], ...]], "strength": 0.4, "size": 0}` |
| `spots` | weak and strong places: `[{"at": [x, y, z], "radius": 0.2, "strength": 0.3, "pieces": 10}]` |
| `active_from` | held still until this frame |
| `fissure` | a crack that runs along a path (below) |
| `tear`, `tear_size` (metal sheets) | how far the metal stretches before it rips, times its own; the smallest triangle a rip is cut with |

**The dust cloud is off by default** because it is a gas simulation: on a CPU a frame takes about 1 s without it and over
12 s with it. The slab a fissure makes has it on.

**Breaking again** (`rigid/breaker.py`, `destruction/cuts.py`). When a contact presses a piece harder than a lump of its
size bears (Hiramatsu and Oka's point load: tensile strength = 0.9 F / d²), the substeps are undone, the piece is cut
round the hit, its parts take over its motion, and the substep is taken again. So what hits a wall meets breaking pieces.
A blow on something small and stiff is over in a fraction of a substep, and glue only feels the substep's average: the
glue of a piece the blow cracked is weakened by average over peak. That is why a steel slug goes through a pane it used to
bounce off; a slow press or a hit on big blocks hardly changes. The list of cuts is all a checkpoint, cache or render
needs to make the same parts.

**Fissures** (`destruction/fissure.py`). Simulate > Ground Fissure from This Frame, the Ground Fissure node, or
`create_fissure(target=..., start=...)`. The crack starts on a frame you set (animate the stomp, and give the frame the
foot lands on) and runs along a curve you can edit to its last point. The front frees glue and pieces as it passes and
gives each one push; from then on it is only physics. Ground further from the path than `reach` stays held.
To have something fall in, make the crack wider than it: a solid wider than the crack rests on both edges.

**Cracks where you draw them** (`destruction/cracks.py`). Simulate > Draw a Crack, then drag a line over the solid (X takes
the last line away); with a Field Spline and a breakable selected it follows the spline. From a script:
`crack_along("wall", points=[...])`. A line goes straight in from the surface, or round a corner with it. Pairs of piece
centres mirrored across it put the pieces' borders on it, within about half a small piece, and the glue there holds 0.4 of
the usual (`strength`), so the line opens first: a steel block at 6 m/s opened all of a line across a concrete wall and 2 %
of the rest. `size` sets the pieces beside it. Lines are kept in the solid's own coordinates, so they move, turn and scale
with it. A line has no width and no time: it is a weak place, not a cut. Not together with a fissure.

**Effects where things hit** (`core/hits.py`, `core/hit_nodes.py`). Simulate > Effect Where Things Hit, or
`effect_at_hits("sparks", of="sword", against="shield")`. The shot is played on a private copy, and points on every thing's
surface are followed along their way against the other's surface, in four smaller steps a frame, so a blade that crosses a
post within one frame is caught at its place and moment. It works for things moved by keys, by the simulation, by a
character and, when named, for any mesh or field node with what it hangs on. *Sparks* is a subnet: a Hits node (a point per
hit with `frame`, `speed`, `N`, `v`), Burst from Hits inside a simulation, then air, gravity, streaks and glow. *Dust* and
*Explosion* put a Gas Source at each of the hardest hits. A Hits node also feeds an Energy Surface's Hits, so a force field
ripples where it is struck. The hits are kept on the node, so every replay and render is the same; after changing the shot
use Find Hits Again (dust and explosions are made anew instead). Cloth, water and soft bodies are not looked at. The speed of
a simulated thing is that of the frame before, about 0.2 m/s low for something falling.

**Tearing metal** (`destruction/tear.py`, after Pfaff et al. 2014, written from the paper). Where a sheet is stretched
near what the metal bears and still pulled, its triangles are split; past it the sheet opens along the edge nearest to
square with the pull. A 40 m/s slug rips through a 2 mm plate and leaves slower; at 6 m/s it only dents it. Sheets that
can tear take 768 small steps a frame, so they cost more than ones that cannot.

A crack runs on from its tip more easily than a new one starts, and new ones start well apart, so a plate opens in a few
long cracks with folded flaps. Metal that can tear does not ring on after a hit: each part's shaking dies out within a few
frames, while its flight and spin are left alone. Crumbs of under 12 triangles are not drawn. Final renders draw a bent
sheet on the smooth surface through its corners (Loop subdivision), so it has no flat facets.

Parts that start slightly inside a neighbour (cracks are rough) ease out at 0.1 m/s at most, so nothing is thrown from a hole
after the hit.

Slabs of ground barely move as a crack runs, so there the air driven out of the crack lifts the dust (`gas/dust.py`).

**In renders** broken faces have the material's inside (stones in concrete, rings in wood, layers in stone), and shards,
dust, bars and torn sheets are drawn with motion blur, also for a piece that broke while the shutter was open.

**In USD** pieces that broke again, shards, bars (`/World/breakRebar`) and torn sheets are written per frame.

### In the app, the graph and the API

- **Nodes:** Breakable (a box-shaped solid with all its settings), Fracture (sets piece count, style, impact and
  rough faces for every breakable on its wire), Glue (strength, anchoring, on/off). Breakables go into the
  Rigid Solver with the rigid boxes, so pieces and boxes hit each other.
- **Commands / MCP:** `create_object(kind="breakable", ...)`; `shape="mesh"` with `source` (OBJ, USD, glTF) or
  inline `points` and `triangles` breaks a modeled solid (it lives in the scene until meshes travel on graph
  wires). `get_scene_stats()["rigid"]["breakables"]` gives pieces, bonds and broken bonds;
  `list_materials()["structural"]` the materials. `add_joint`, `remove_joint`, `list_joints` (with bonds and
  broken bonds per joint) and `import_sim_ready` build constraint networks.
- **Metal sheets:** `create_object(kind="metal_sheet", ...)`, then `set_param` or the Properties panels
  (Transform, Metal, Welds, Sound); the palette has "Add metal sheet". `get_scene_stats()["metal"]` gives each
  sheet's dent (`out_of_plane` m, `max_fold` and `total_fold` rad, `bend_energy` J, `plastic_stretch`) and the
  broken welds. They live in the scene, not the node graph, until meshes travel on wires.
- **Viewport:** pieces are drawn as they move, with broken faces in a darker tone. Every joint bond that still
  holds shows as a small cross in the accent colour; it vanishes when it breaks. The status bar counts broken
  bonds.
- **Caches:** `export_cache` writes each piece as an animated mesh with its broken faces in a GeomSubset named
  `interior`.

### Next to Blender

Checked against Blender's manual (Rigid Body World, Rigid Body, Rigid Body Constraints, Cell Fracture), 2026-12-23.

| In Blender | Here |
| --- | --- |
| Mass, friction, bounciness | `density` (mass follows the shape), `friction`, `bounce`: the bouncier of two decides, meetings under 0.2 m/s do not bounce |
| Damping, start deactivated | `move_damping`, `turn_damping` (share lost each second, as in Blender), `asleep`: until something touches it |
| Dynamic, animated | `active_from` lets a solid go on a frame; animated boxes |
| Substeps, solver iterations | `rigid_substeps` (at least), `rigid_iterations`; 0 picks them |
| Constraints: fixed, point, hinge, slider, piston, spring, motor | joints of those kinds, plus weld, bolt, nail and glue |
| Breakable at a threshold, disable collisions, enabled | strengths in N and N m, `pass_through`, `enabled` |
| Cell Fracture: source limit, noise, scale, recursion, margin, interior material | `pieces`, `seed` and `detail`, `style` and `grain`, `breaks` (where it is hit, during the shot), not needed, the material's own inside |

Known gaps:

- No exact sphere, capsule, cylinder or cone, and no deforming shape: a mesh solid collides as the convex hulls of its pieces.
- A Rigid Box has no rotation: use a Breakable with one piece.
- No generic joint (its own limits and springs on each of six axes); hinges have no spring of their own, only a motor or brake.
- No collision groups, and no speed for the solid simulation alone.
- `active_from` holds a solid still until its frame; it cannot take over from keyframes with their speed.
- Cracks follow drawn lines, but cannot be seeded from particles or child points: `spots` and `impact` place the finer pieces.
- Joints from USD come without their limits.
- These settings do nothing in scenes from before format 24, which keep the Newton solver.

## Phases

One pull request per finished phase.

| Phase | What | Status |
| --- | --- | --- |
| D1 | Material fracture (styles, rough broken faces, proxies), breakable glue in the rigid solver, nodes, commands, caches, viewport | **Built** |
| D2 | Constraint networks: hinges, ball and cone-twist joints, springs (soft glue), welds along seams and bolts that pop one by one; sim-ready USD import (UsdPhysics joints with `physics:breakForce` / `breakTorque`, `orrun:` materials) | **Built** (cone-twist limits later) |
| D3 | Impact debris and dust: secondary chunks and dust points emitted where bonds break, feeding pyro later; breaking pieces drive the sound engine; pieces as colliders for fluid and cloth with their real shapes | **Built** except real-shape colliders for fluid and cloth (moved to D5, with the coupler work) and debris ticks in the sound |
| D4 | Plastic metal crumple for hull damage: an elastoplastic thin-shell solver (stretch and bend yield, rest shape that remembers dents, tearing along welds) for sheet steel and aluminium plating, driving the sound engine's crumple synthesis (`audio/modal/crumple.py`, `shell.py`) | **Built** (tearing through the plate itself, sheet-to-sheet contact and USD shell import later) |
| D5 | Destruction gate: a hull section breaks apart on impact while a strapped-in pilot is thrown about; cloth collides with debris through the coupler (ROADMAP phase 2 gate) | **Built**: real-shape colliders for fluid, cloth and metal; glue solved inside the rigid solver's iterations; gate passes on CPU (the strapped-in figure waits for the character solver to take rigid hits) |

## Known limits (now)

- The ZOZO cloth backend still takes only scripted colliders (no rigid pieces yet); the VBD backend has them.
- Fast, small bodies can still pass through thin parts between rigid substeps (24 a frame): keep a part
  thicker than a body's travel in one substep (speed / 576 s at 24 fps).
- `debris` chunks only meet the ground, not the pieces; `shards` meet both and each other. Neither makes a sound of its
  own yet, and neither pushes the pieces back.
- Shards, breaking again, bending, bars, spots with a fissure and the dust cloud need the Slang solver (a Vulkan device).
- Cloth meets the pieces there were at the start, not parts that broke off later.
- Pieces are convex hulls of their cells for collision; a piece of a hollow solid that is not convex collides as its
  hull.
- The first pieces exist from frame 0; `breaks` cuts further where a hit lands. `impact` crowds the first ones round a
  hit point that is known.
- Glue is swept inside the rigid solver's iterations, between its contact passes (otherwise a fast body pushed
  one small glued piece aside every substep and went through a pane unbroken). Bonds between parts that also
  touch then hold against that contact too, so their force readings run 5 to 20 % over the load they carry and
  they break a little early. Filtering contact between bonded parts until they break is the fix to come.
- Glue snaps unless `bend` is above 0.
- Metal sheets rip only with `tear` above 0. Torn flaps meet solids at their corners, and sheets do not hit each other or
  themselves yet; a torn sheet's USD has no velocities. Sheet parts
  in a sim-ready USD are still skipped on import. The metal solver runs on the host's step loop (no frame graph).
- Joints are made to the nearest solid; picking the two parts in the viewport comes later.
- A weld across a whole face is laid along the face's longest direction (a seam), not round its edge.
