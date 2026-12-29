# Energy effects

Shields, portals, beams, lightning, magic, shock waves and black holes, built from nodes and drawn by our own renderer:
in the still Rendered view and in final renders. Lit and Solid views show their points, curves and outlines, and windows as flat faces;
so does the Rendered view while it moves, for windows.
Glowing game windows (status, level up, warnings) have a page of their own: [WINDOWS.md](WINDOWS.md).

## Ready effects

**Add > Effects** (or the palette, or `create_effect` from a script) adds one as a subnet: ordinary nodes with
the main settings on the subnet itself. Open it to change how it works.

| Effect | What it is | Main settings |
|---|---|---|
| Black hole | Bends the light of everything round it; glowing disk, stars | size, disk axis, temperature, streaks, motion shift |
| Energy shield | See-through shield whose pattern ripples where it is hit | size, colour, pattern, rim, hits a second |
| Portal | A round opening that shows another place, with a burning edge | both places, size, edge colour and brightness, sparks |
| Energy beam | Glowing core, arcs round it, sparks where it lands | from, to, colour, thickness, arcs, sparks |
| Lightning | Branching bolts that strike again and again | from, to, branches, strikes a second |
| Shockwave | A blast that spreads, bends the view and throws dust | size, start, duration, strength |
| Flock | Many small things flying as one round a path, a dart on each ([Flocks](#flocks)) | path, how many, size, speed, personal space, wander |
| Magic spell | A turning circle of light with sparks winding up from it | size, colours, brightness, wildness |

```python
fx = create_effect(kind="portal", position=[0, 0, 1], size=1.0)
fx["params"]                                   # setting -> the node.param behind it
set_node_param(name=fx["nodes"]["edge_glow"], param="strength", value=30)
```

## Building your own

**Effect Output** is always drawn, in the viewport and in renders, whatever node is displayed. End each effect with one.
A final render says so in its notes when an effect is broken and missing from the picture. A displayed node whose geometry
goes on into an output is drawn once.

- **Black Hole, Star Sky.** One black hole a scene. It does not spin, and light bends exactly as around a real one that
  does not. *Motion colour shift* is off by default, as in the film: on, the side of the disk that comes toward the
  camera turns bright and blue. Light that falls on objects (diffuse light and shadows) goes straight; only what the
  camera, mirrors and glass see is bent.
- **Portal.** Place the opening and the place it shows. What is seen has real depth, and light passes through. The node
  has no look of its own: wire its **Edge** (a closed curve) or **Surface** (a disc just in front) into any other
  nodes for a rim or a film over it, or leave them off for a clean opening. *Both ways* makes the far end an opening too.
- **Energy Surface.** Turns any faces into a sheet of light: pattern, rim, a bright line where it touches things,
  distortion of what is behind it. *Distortion* shimmers like hot air; *Lens* bends light smoothly towards the middle of a
  tube or ball. For a bent-light frame wire a portal's **Edge** into Curve to Mesh, then Energy Surface with Brightness 0 and a Lens.
  *Colours from points* multiplies its colours by the
  points' `Cd`, so one sheet can have many; the ready [windows](WINDOWS.md) use it.
  **Shell** makes the shape to wire in for anything else: a skin round an object (a field goes through Shape to Mesh first), a
  ball round each particle, a tube round each curve. Points wired into **Hits** send out rings.
- **Glow.** Makes points and curves shine, and light what is near. **Gas Glow** does it for simulated smoke and fire (all gas domains share the first one's),
  **Gas Glow (Nodes)** for gas built with nodes.
- **Curves.** Curve Shape, Lightning, Resample Curve, Trim Curve (animate *To* and it draws itself), Curve to Points,
  Curve to Mesh.
- **Particles.** Particle Source, forces, Step Particles and Particle Kill inside a simulation zone. **Particle Turbulence** gives
  the look of sparks and embers, **Curve Force** winds them round a path, **Particle Streaks** draws their flight.
- **Glare** (Render settings): bloom and star streaks on the finished picture. Off by default.

Effects are plain geometry, so Merge, Transform, groups and zones work on them: `pscale` (radius, m), `Cd` (colour),
`glow` (light given off), `v` (m/s, for motion blur), and the prim attribute `effect` for sheets, holes and portals.

## Flocks

**Boids** makes particles steer round each other: birds, fish, insects, a magic swarm. It goes in a simulation zone
before **Step Particles** (with gravity there at 0; the flock does its own falling). The ready effect **Flock** is all of it
wired up, with a plain dart on each boid: wire any other shape into the copies in its place.

- **The rules**, each with a strength (0 is off): Separate, Match direction, Stay together, Follow path, Goal, Avoid, Avoid
  Collision, Follow Leader, Average Speed (with Wander and Level) and Fight.
- **What to wire in:** *path*, any curve, followed the way it is drawn (a closed one goes round; at the end of an open one they
  mill about); *goal*, what they head for; *avoid*, what they flee from; *collider*, shapes they go round and cannot pass
  through (unless *Deflectors* is off); *leader*, something to follow in place of the first boid. All of them may move.
- **On land:** turn on *Allow Land* and they walk on the ground and the collider shapes; with *Allow Flight* too, they land
  at a goal that lies on the ground and take off for one in the air or out of fear. *Jump Speed* lets them reach a goal above
  them, *Allow Climbing* lets them crawl over the goal.
- **Rule Evaluation:** *average* mixes the rules by strength; *fuzzy* takes the first in *Rule order* that wants a change;
  *random* gives each boid one rule. *Only in the air* and *Only on land* name rules that hold only there.
- **Teams and fights:** give points a whole number `team` (Attribute Create); a team flocks together. **Boids Fight**, before the
  flock node, makes teams attack or flee by strength of numbers and lose `health`.
- **Shapes on them:** in **Instance on Points**, *Faces its motion* says which side of the shape points the way it goes; it leans into
  turns (*Banking*). This works for any points that have a `v`.

They move by `v`, so forces wired in before the flock node push them. Attributes they carry: `heading`, `up`,
`flock_state` (0 air, 1 land, 2 climbing, 3 falling), `flock_path` (how far along the path, 0 to 1). It runs on the processor: 3,000
boids take about 0.05 s a step. Every setting next to Blender's: [plans/flocking.md](plans/flocking.md).

## Point code

**Point Code** runs small code on every point. **Point Noise**, **Point Math** and **Point Remap** are the same thing
with sliders.

```python
d = length(@P)
@P += normalize(@P) * 0.2 * sin(8 * d - 5 * time)     # ripple
if @age > 0.5 * @life:
    @Cd = mix(@Cd, vec(1, 0.2, 0), 0.1)
@pscale = $a * (0.5 + rand(@id))
```

- `@name` is a point attribute, made when first assigned. `$a $b $c $d` are the node's own sliders (keys and expressions
  work on them). A plain name is a local value.
- `time frame dt index count pi tau e` are given. Vectors have 2 to 4 numbers: `vec(1, 2, 3)`, `.x .y .z`, `.r .g .b`.
- Functions: `sin cos tan asin acos atan atan2 exp log sqrt pow abs sign floor ceil round fract mod min max clamp mix step
  smoothstep fit length distance dot cross normalize rotate rand rand3 noise noise3 fbm curl temperature where`.
- Give `rand` something fixed for the point, like `@id` or `index`: a computed number can differ in its last digit
  between the graphics card and the processor, and then `rand` differs completely.
- The code can only do arithmetic; it cannot open files or run anything else.

## How point nodes run

A chain of point nodes becomes one program on the graphics card, and the points stay there between nodes. They are read
back only when a node that needs them on the processor asks. Without a Vulkan device, or with fewer than 2,000 points, the same
code runs in NumPy. Both use 32-bit numbers and agree to one part in ten thousand or better.

`ORRUNFX_POINTS=cpu` or `gpu` forces one; `ORRUNFX_POINTS_MB` (a quarter of the card, 1 to 4 GB) limits the graphics memory kept for them.

The particle nodes that existed before (Step Particles, Point Force, Particle Vortex, Particle Drag, Particle Source, Particle Kill) have a
new version that runs this way. Scenes saved earlier keep the old one until **Upgrade node**. Points that share their
geometry with gas always use the old code.

## Limits

One black hole a scene, without spin. Up to 6 volumes, counting smoke, node gas and fog. Glow painted on a model
lights the scene only by chance hits, so a small bright spot is noisy. Blender export does not carry energy surfaces, portals or black holes.
