# orrun-fx agent guide

orrun-fx is a GPU simulation engine for film VFX with a node graph on top. You drive it through its MCP tools; anything an artist can do in the app, you can do here. This guide says how to work with it well. The reference at the end lists every tool and node, generated from the code, so it is always current.

## Working with the artist

When the orrun-fx app is open you work on **the scene the artist is looking at**: they watch each change land,
see your calls in their Agent panel, and can undo any of your edits (they show as "Agent: …" in their
history). The `live_status` tool says whether you are live or on a private headless scene; `attach_live` moves
you onto the app's scene. So:

- Do what you were asked, at the size you were asked. A question or a check needs reads, not edits; build a
  whole scene only when asked to.
- Don't call `new_scene` or `load_scene` on a live scene unless asked: it replaces the artist's work (they can
  undo it, but it is a surprise). Say what you changed, so they can find it.
- If a call is refused because the artist paused agents, stop and tell them; don't retry.

## Look at your work

You can see the scene, not only read numbers. Every picture tool saves a PNG and hands you the picture, plus a
caption with the frame and what is in it. Look after each meaningful change; it catches what numbers hide (a box
inside another, cloth through a body, a splash that never happens).

- `dump_ui()`: the app's screen as text (panels, buttons with on/disabled/focus, fields, sliders, open menus and
  dialogs). About a thousand tokens, exact, and much cheaper than a picture: read it to find and check controls,
  and take a picture only when the look itself matters.
- `capture_view()`: exactly what the artist sees in the app: their camera, their frame, their selection.
- `scene_image(view="persp")`: the scene now, with every object named next to it; views persp, front, side, top.
- `contact_sheet(frames=24, shots=6)`: runs the simulation forward and shows evenly spaced frames in one grid.
  The best way to judge motion: does the light box float, does the cloth settle, does the strap hold?
- `compare_images(before="...", after="...")`: two pictures side by side and the changed pixels lit up. Take a
  `scene_image` before and after an edit and compare their paths to check the edit did what you meant.
- `graph_image()`: the node graph, with problems outlined in red.

Matching a photo: `photo_match(picture)` makes a camera for it; stand it roughly right with `aim_camera`, then `photo_known(points=[{"px": [x, y], "at": [X, Y, Z]}])`
or lines, or `photo_solve(skyline=True, any_direction=True)` to go by the terrain. `photo_outline(name, clicks=[[x, y]])` traces a thing (`same_colour=True` for
everything alike), `photo_solve(skyline=True, shoreline=name)` also finds the place by a lake's edge, `photo_paint(outline)` paints it on the terrain as a map, and
`photo_picture()` shows how it all lies. Details: docs/PHOTO.md.

Shots are cameras made of nodes: `create_camera(shot="giant", subject="troll")` adds a ready one (`list_shots`), `direct_camera` adds
steps to it (`[{"do": "move", "move": "push in", "amount": 2}]`), `focus_camera` sets what is sharp, `cut_to_camera` cuts and `render_takes` renders every camera from one
simulation. Moving a camera never re-runs a simulation. Settings: `set_view_settings` (guides, safe areas) and `set_render_settings`.

Characters wear skins made of nodes: `new_character("mira", seed=4, people={"elf": 1, "european": 2})` draws a person (`list_peoples`), `character_skin`
lists the sliders with the node each one is, `set_character_skin("mira", {"tone": 0.6, "freckles": 3})` sets them and `apply_people` draws another. For one part
of the body, put a skin node with that Part (`skin_tone`, `skin_freckles`, `skin_shine`...) in the chain before `skin_output`. Skin never re-runs a simulation.

After stepping, call `sim_health()`: it gives a verdict (ok, warning, problem), and each issue names the
object, what is wrong (overstretched cloth, open seams, a body through the floor, leaking or compressing fluid,
NaN), the measured value, the limit and a hint for the fix. `contact_sheet` includes it. Long `step` and
`contact_sheet` calls send progress notifications, and in the app the artist sees a progress bar.

Pictures are capped at 1568 pixels on the long edge. A front or side view is easiest for judging heights and
contact; persp for the overall look.

## Units and axes

- Metres, kilograms, seconds. **Z is up.** Gravity defaults to (0, 0, -9.81).
- Density in kg/m³: water is 1000. A rigid box lighter than the fluid floats, heavier sinks.
- Frame rate defaults to 24 fps. `step(frames)` advances whole frames; solvers substep inside.

## How a scene is made

A scene is **cooked from a node graph**:

```
source nodes (Rigid Box, Breakable, Fluid Block, Tank)  →  modifiers (Array, Transform, Randomize, Merge, Set Density,
    Fracture, Glue)
    →  solver nodes (Rigid Solver, Fluid Solver)  →  Output
```

- Wires carry typed data. `objects` wires carry bodies, fluids and tanks. `solver` wires go from a solver's `state` to the Output's `solvers`. `coupling` wires go from one solver's `coupled out` to another's `coupled in`.
- A node does nothing until a path of wires reaches the Output.
- A source node's id is the name of the object it makes. Array copies are named `name.001`, `name.002`, …
- Coupling between solvers is what makes bodies float, sink and splash. Without a `rigid_solver → fluid_solver` coupling wire, boxes fall through the water as if it were not there.

Two ways to build, and you can mix them:

1. **Object tools** (quick): `new_scene`, `set_tank`, `create_object`, `set_param`, `translate_object`, `set_coupling`. These edit the matching nodes and wire new objects to their solver for you.
2. **Node tools** (procedural): `describe_node_types`, `create_node`, `connect`, `disconnect`, `set_node_param`, `delete_node`, `describe_graph`.
3. **Geometry tools** (attributes and groups): geometry nodes (Grid, Box, Sphere, Line, Scatter, Attribute Create/Randomize/Promote/Delete, Group Create, Blast, Transform Geometry, Merge Geometry, Objects to Points, Copy to Points), read back with `describe_geometry` and `get_geometry`.
4. **Viewport tools**: `set_node_flag` (display, bypass, template), `get_node_status` (which node is broken, which change over time), `get_handles` and `move_handle` (drag a gizmo as an artist would; animated values get a keyframe).
5. **Assets**: `create_asset` packages nodes as one reusable node with promoted parameters (saved to the asset library), `explode_asset` unpacks one to edit it, `list_assets`, `describe_asset`, `install_asset` (load a .orrunasset file), `save_asset`.
6. **Subnets** (one graph, grouped): `create_subnet(nodes, label)` puts nodes in a network of their own, `describe_subnet(net)` shows one level as the editor does, `promote_param(net, "node.param")` shows an inner setting on the subnet, `explode_subnet` unpacks. Assets open in place with `edit_asset(node)` and close with `finish_asset_edit(net, save=True)` (the next version, for that node only). `node_help(type)` is the help card (with an example network).
7. **Versions**: nodes keep the version they were made with; `get_node` shows `version` and `latest_version`, `upgrade_node` moves one to the newest version (only when the user wants the new behaviour).

## Rules that save time

- **Read before you write.** Call `describe_graph` (or `describe_scene`) before editing an unfamiliar scene, and `describe_node_types` or `describe_params` before guessing a parameter name or range.
- **Every edit is checked.** If an edit cannot work (wrong socket type, a loop, a value past its limits, a node left with nothing wired into it), it is refused with the reason and **nothing changes**. Read the message and fix that one thing.
- **Insert a node in one step.** `create_wired_node(type, source=..., output=..., target=..., input=...)` adds a node on an existing wire; `insert_node` puts an existing node on one. (By hand: wire the source into the new node first, then onward, then `disconnect` the old wire; wiring the output first is refused because the new node would have nothing wired into it.)
- **Copy, paste and swap.** `copy_nodes` gives a clipboard of nodes and the wires between them, `paste_nodes` adds it (one undo step, taken names count on); `swap_node` changes a node's type keeping its name, wires and shared settings; `delete_nodes` removes several at once.
- **Organise for the artist.** `set_network_box(title=..., nodes=[...])` frames related nodes, `set_sticky_note(text=..., rect=...)` leaves a note, `set_wire_dots` routes a long wire. They never re-run anything.
- **In the app, a breaking edit is kept.** The node turns red; the command's result carries `broken` (node and reason) and `graph_status` keeps it until it is mended. On its own engine an agent's breaking edit is refused as before.
- **Objects made by a node are edited on that node.** `set_param` on `box.002` is refused and names the Array that made it; change the Array (or the source box) instead.
- **Undo is cheap.** `undo` and `redo` step through every change; `get_history` lists them.
- **Layout is free.** `set_node_layout` never re-runs the simulation.
- **Check what the cook did.** `graph_status` lists the nodes that re-cooked and any warnings (for example a solver ignoring objects that are not its kind).

## Running and reading results

- `build` makes the simulation at frame 0; `step(frames=N)` advances it and returns stats. Editing the scene resets the simulation; step again afterwards.
- `get_scene_stats` returns, per rigid body, its `position` and velocity, and for the fluid its particle count and `surface_height`.
- Particle spacing sets detail and cost: 0.1 m is a fast preview, 0.04 m is the default, 0.02 m is detailed and much slower. Preview coarse, then refine.
- To keep results: `start_recording`, step, then `export_cache(path)` writes USD (`.usda`): rigid bodies as transforms, fluid as points, characters' skin as animated meshes, cloth with its stitches and fasteners; `hero=True` adds each garment's thick shell (hems, seam ridges, pattern UVs) and fabric surfels for close-ups.
- `save_scene(path)` writes a `.orrun` file the app opens; `load_scene(path)` reads one.

## Sound

Rigid boxes ring with physically based impact sound (modal synthesis from their real size and material).

- `render_sound(seconds=2.0, out_dir="...", materials={"crate": "steel"})` simulates the rigid bodies from frame 0 and writes one 48 kHz stem per box, `mix.wav`, `events.json` (every impact, slide and roll, for foley) and REAPER `markers.csv`. Stems are 32-bit float, in pascals at 1 m; normalise in your DAW. Pass `listener=[x, y, z]` for distance and delay. Hits also click and thud the floor (its own stem; `floor_material="wood"` for a hollow floor, `floor=False` for none), slides and drags scrape, and `room="room"` (or booth, workshop, hangar) adds `mix_room.wav` with a preview reverb. For the real set, bake an impulse response with `acoustics_bake` and pass its WAV path as `room` (works for `strike_panel` and `crumple_sound` too).
- `list_sound_materials` lists the acoustic materials (steel, glass, wood, ceramic...). Give a box one with `set_param(name="crate", param="sound_material", value="wood")` or a Sound Material node in the graph; boxes left on `auto` get the material nearest their density.
- `object_modes(name="crate", material="steel")` lists a box's pitches (Hz) and ring times, a quick check before a full render.
- Sheet metal needs no scene. `panel_modes(width=1.2, height=0.8, thickness=0.004, material="steel", edges="clamped")` lists a panel's pitches; `strike_panel(width=1.2, height=0.8, thickness=0.004, strikes=[{"time": 0.0, "at": [0.1, 0.0], "speed": 4.0, "mass": 0.5}], room="hangar")` renders it being hit (debris on a hull plate). `edges` is clamped (welded in a frame), pinned or free (a loose sheet); `radius` curves it. Heavy strikers thump, light ones ping.
- Hull plating: `create_object(kind="metal_sheet", name="hull", position=[0, 0, 1], size=[1, 1], thickness=0.002, material="sheet_steel", welded="all", weld_strength=0)` is a plate that dents, folds and tears out of its welds (weld_strength in N per metre; 0 never lets go). Rigid boxes and breakable pieces hit it on their own. `get_scene_stats()["metal"]["sheets"]["hull"]` gives the dent (`out_of_plane` m, `max_fold` rad, `bend_energy` J); `destruction_sound` adds its crumple stem. Keep `resolution` at 0.05 m or coarser for quick looks.
- `crumple_sound(frames_file="sheet.npz", material="steel", thickness=0.001)` renders metal crumpling from a mesh animation (`frames`, `faces`, `fps` in an .npz); with no file it crushes a demo sheet. It writes `crumple.wav` and `crumple_events.json` (every snap).
- Small chunky objects ring very high (a 6 cm glass cube is above hearing range); thin plates and long bars ring low. That is physics, not a bug.

## Characters

Anatomical characters are built from the inside out: a skeleton (Meta's MHR), bones, muscles and fat as a signed-distance field, and skin that slides over it with fat jiggle. Two kinds of tools:

- **Package tools** (`char_*`, groups `char_body`, `char_look`, `char_model`) make and edit character packages: versioned USD folders in metres, Z up, A-pose. `char_create_stub_character(out_dir="...")` makes a small test arm in a second; `char_create_mhr_character(out_dir="...")` the full body (it needs the MHR assets). Call `char_validate(path=...)` after every change and fix what it reports. `char_list_commands` describes them all. Look tools that fit or render splats need torch and gsplat; without them they say so.
- **In the scene**: `create_object(kind="character", name="hero", params={"package": path, "keys": [{"time": 0.0, "pose": {}}, {"time": 1.0, "pose": {"lowerarm01.L": [0, 0, 70]}}]})` puts a package in the scene. Keys pose the skeleton with joint-local XYZ Euler degrees on top of the rest pose and blend smoothly; the skin and fat follow. `tier` is hero (full sim), background, crowd or far. After `step`, `char_skin(name="hero")` reports the skin (frame, bounds, slide); `export_cache` writes it as an animated mesh.
- Characters are one way for now: cloth, rigid bodies and fluids do not push them.

## Recipes

### The gate scene: boxes of three densities in a tank

```
new_scene(preset="fluid_tank_gate", params={"spacing": 0.06})
step(frames=48)
get_scene_stats()        # light floats near the surface, neutral hovers, heavy rests on the floor
```

### A tank from scratch

```
new_scene()
set_tank(lo=[0,0,0], hi=[1.2,0.6,1.0])
create_object(kind="fluid_block", name="water", params={"lo":[0,0,0], "hi":[1.2,0.6,0.4], "spacing":0.06})
create_object(kind="rigid_box", name="crate", params={"position":[0.6,0.3,0.7], "half_extents":[0.08,0.08,0.08], "density":600})
set_coupling(source="rigid", target="fluid", mode="lagged")
step(frames=48)
```

### A row of floating boxes, procedurally

```
create_node(type="array", name="row", params={"count": 5, "offset": [0.2, 0, 0]})
connect(source="crate", output="objects", target="row", input="objects")
connect(source="row", output="objects", target="rigid_solver", input="objects")
disconnect(source="crate", output="objects", target="rigid_solver", input="objects")
```

Add variety with a Randomize node after the Array (`seed`, `position` jitter, `density` spread as a fraction). The same seed always gives the same result, and adding more copies never moves the ones already there.

### Geometry with attributes: scattered boxes of random size

Geometry wires carry points, primitives (faces and lines) and their attributes, as in Houdini. Attribute and
group nodes change them; Copy to Points turns points into rigid boxes for a solver.

```
create_node(type="grid", name="ground", params={"size": [2, 2, 0], "center": [0, 0, 1]})
create_node(type="scatter", name="pts", params={"count": 50, "seed": 1})
connect(source="ground", output="geometry", target="pts", input="geometry")
create_node(type="attribute_randomize", name="sizes", params={"name": "pscale", "min": [0.5, 0, 0], "max": [1.5, 0, 0]})
connect(source="pts", output="geometry", target="sizes", input="geometry")
create_node(type="group_create", name="left", params={"name": "left", "mode": "bounding box", "lo": [-9, -9, -9], "hi": [0, 9, 9]})
connect(source="sizes", output="geometry", target="left", input="geometry")
create_node(type="attribute_create", name="steel", params={"name": "density", "value": [7800, 0, 0], "group": "left"})
connect(source="left", output="geometry", target="steel", input="geometry")
create_node(type="copy_to_points", name="boxes")
connect(source="steel", output="geometry", target="boxes", input="geometry")
connect(source="boxes", output="objects", target="rigid_solver", input="objects")
```

Read any node's attributes, like the app's Spreadsheet, with `describe_geometry(node)` (counts, attributes, groups,
bounds) and `get_geometry(node, element="point", group="left", start=0, count=100)`. Works on nodes that are not
wired to the Output yet, and on object nodes (one point per object). Copy to Points reads `pscale`, `scale`,
`density`, `v`, `name` and `sound_material` from the points. Group fields take a name, numbers like `0-9 20 40-60:2`,
or `!name` for everything else.

### Hard-surface parts from fields: a hull with a filleted bore

Field nodes model solid parts with exact shapes and seams that cannot fail: `seam` is sharp, round (a fillet of
`radius`), chamfer or smooth. Field to Mesh turns the field into closed polygons; each face's `shape` attribute
names the field node that made it (a bore's faces belong to the cutter). Keep the thinnest wall at least two or
three cells across (cells = longest side / `resolution`).

```
create_node(type="field_box", name="hull", params={"size": [1.2, 0.6, 0.4], "corner_radius": 0.02})
create_node(type="field_cylinder", name="port", params={"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0]})
create_node(type="field_boolean", name="cut", params={"mode": "subtract", "seam": "round", "radius": 0.015})
connect(source="hull", output="field", target="cut", input="a")
connect(source="port", output="field", target="cut", input="b")
create_node(type="field_to_mesh", name="hull_mesh", params={"resolution": 96})
connect(source="cut", output="field", target="hull_mesh", input="field")
describe_geometry(node="hull_mesh")
```

### Greebles, panel lines and lattice infill from fields

Field Copy to Points puts a copy of a field on every point (sized by `pscale`, aligned to `N`); Field Curve
makes a tube along lines, which Field Groove uses as the guide for panel lines; Field Lattice is an endless
infill: intersect it with a part.

```
create_node(type="field_capsule", name="pod", params={"length": 1.2, "radius": 0.35, "rotation": [0, 90, 0]})
create_node(type="field_to_mesh", name="pod_proxy", params={"resolution": 32})
connect(source="pod", output="field", target="pod_proxy", input="field")
create_node(type="scatter", name="pod_points", params={"count": 50, "seed": 3})
connect(source="pod_proxy", output="geometry", target="pod_points", input="geometry")
create_node(type="field_box", name="greeble", params={"size": [0.04, 0.03, 0.03], "corner_radius": 0.004})
create_node(type="field_copy_to_points", name="greebles", params={"spin": 180})
connect(source="greeble", output="field", target="greebles", input="field")
connect(source="pod_points", output="geometry", target="greebles", input="points")
create_node(type="field_boolean", name="pod_detail", params={"mode": "union", "seam": "round", "radius": 0.004})
connect(source="pod", output="field", target="pod_detail", input="a")
connect(source="greebles", output="field", target="pod_detail", input="b")
create_node(type="field_to_mesh", name="pod_mesh", params={"resolution": 96})
connect(source="pod_detail", output="field", target="pod_mesh", input="field")
describe_geometry(node="pod_mesh")
```

### Animate a parameter: keyframes and expressions

Any number parameter can change over time. A vector is keyed one component at a time.

```
set_keyframe(node="crate", param="position", component="z", frame=0, value=1.0)
set_keyframe(node="crate", param="position", component="z", frame=24, value=0.2, interpolation="ease")
set_expression(node="crate", param="density", expression="800 + 200 * sin(F / 8)")
set_expression(node="crate", param="velocity", component="x", expression='ch("crate.position.z") * 0.1')
get_animation(node="crate")          # keys and expressions per channel
evaluate_param(node="crate", param="density", frame=12)
```

Expressions know F (frame), T (seconds), FPS, value (the keyed value), pi, e, maths and shaping functions
(clamp, lerp, fit, smoothstep, noise, rand) and ch("node.param[.x]"). Nothing else runs, so ask for a function
that is missing instead of trying to import one. Simulations start from the values at frame 0; geometry nodes
(and get_geometry with frame=) follow the frame.

### Flags, status and handles

```
set_node_flag(node="crate", flag="display")             # the viewport shows this node
get_node_status(frame=0)                                # errors, nodes waiting on them, time-dependent nodes
get_handles(node="crate")                               # the gizmos: kind, parts, where they sit
move_handle(node="crate", handle="position", part="z", by=[0, 0, 0.1])
move_handle(node="crate", handle="size", part="+x", to=[0.3, 0, 0])
```

A handle drag sets the parameters it drives in one undo step; a keyed channel gets a key at `frame`, a channel
with an expression is refused.

### Package nodes as an asset

```
create_node(type="sphere_mesh", name="pebble", params={"radius": 0.2})
create_node(type="transform_geometry", name="squash", params={"scale": [1, 1, 0.5]})
connect(source="pebble", output="geometry", target="squash", input="geometry")
create_asset(nodes=["pebble", "squash"], name="Pebble", promote=["pebble.radius", "squash.scale"], save=False)
list_assets()
```

The asset node replaces the nodes, wired the same way; its parameters are the promoted ones. Package again
under the same name to make version 2 (old nodes keep version 1 until `upgrade_node`).

### Reuse things: the library

```
create_object(kind="rigid_box", name="old_crate", position=[3.0, 0.0, 0.25], half_extents=[0.25, 0.25, 0.25])
library_save(name="Old crate", kind="object", objects=["old_crate"], tags=["prop", "wood"])
library_search(words="crate", kind="object")
library_place(ref="light:golden_hour")
library_search(words="barrel", kind="model")
library_uses()
```

Look here before building something from scratch; `online=True` also searches the free materials. `library_place` is one undo step and says what it made.
Ready-made models (`prop:wine_barrel_01`: furniture, tools, food, castle parts, animals) stand at their real size with their front towards -y;
placing one downloads it the first time.
Saving under a used name makes version 2; copies already in scenes keep theirs. Respect `look_only` items:
they are references and cannot be placed.

### Change how two solvers interact

```
set_coupling(source="rigid", target="fluid", mode="lagged")   # two-way, one substep late: cheap and stable
set_coupling(source="rigid", target="fluid", mode="one_way")  # boxes push water; water never pushes back
remove_coupling(source="rigid", target="fluid")
```

### Destruction: solids that break

A `breakable` is a solid (a box, or a modeled closed mesh) that is cut into pieces before the shot in its
material's pattern (concrete chunks, glass shards, wood splinters, stone slabs), with touching pieces glued
together. The glue carries the real loads and breaks where a hit, a fall or the weight above pulls, crushes,
shears or bends it past the material's strength, so cracks run on their own. Strength is the real material's
times `strength`; lower it for an easier break. More pieces near the hit (`impact` with `impact_focus`) also
break more easily. A modeled solid breaks too: `"shape": "mesh"` with `"source"` (an OBJ, USD or glTF file) or
inline `"points"` and `"triangles"` (a closed surface).

```
create_object(kind="breakable", name="wall", params={"position": [0, 0, 0.5], "half_extents": [0.6, 0.1, 0.5],
              "material": "concrete", "pieces": 40, "impact": [0, -0.1, 0.6], "impact_focus": 1.5})
create_object(kind="rigid_box", name="ram", params={"position": [0, -0.6, 0.6], "half_extents": [0.15, 0.15, 0.15],
              "density": 7800, "velocity": [0, 10, 0]})
step(frames=24)
get_scene_stats()   # rigid.breakables.wall: pieces, bonds, broken
```

The Fracture node sets piece count, style, impact and rough faces for every breakable on its wire; the Glue
node sets strength and anchoring. `list_materials()["structural"]` lists the materials. Caches export every
piece as a mesh, with its broken faces in a GeomSubset named `interior`.

Joints hold parts together and break at their strength: weld seams (`force_per_metre`), bolts and nails that pop
one by one (`fasteners`, `break_force` each), glue, hinges (`axis`), ball joints, sliders and springs. Without a
`point` a joint goes where the two parts touch. `import_sim_ready(path=...)` reads a sim-ready USD model: its
parts, physics materials and UsdPhysics joints with their break forces.

```
create_object(kind="rigid_box", name="beam", params={"position": [0, 0, 2.0], "half_extents": [0.5, 0.05, 0.05], "density": 7800})
create_object(kind="rigid_box", name="sign", params={"position": [0, 0, 1.85], "half_extents": [0.5, 0.05, 0.1], "density": 7800})
add_joint(name="hold", a="beam", b="world", kind="weld", point=[0, 0, 2.05])
add_joint(name="bolts", a="sign", b="beam", kind="bolt", fasteners=4, break_force=2000)
step(frames=24)
list_joints()   # per joint: bonds and broken
```

Hinges, sliders and pistons (a slider that also turns) take limits and a motor: `limited=True, lower=0, upper=90`
(degrees, or metres when they slide), `motor_speed` and `motor_force`. `pass_through=True` lets the two parts overlap,
`enabled=False` turns a joint off. `set_joint(name, {...})` changes one; `join_nearest(name, kind)` joins a solid to what
it touches. Solids take `friction`, `bounce`, `spin`, `move_damping`, `turn_damping` and `asleep` (still until touched).

Breaks throw out debris chunks and dust (a breakable's `debris` and `dust` scale them; caches write them as
Points). `destruction_sound(seconds=2)` renders the sound of the shot: every broken piece rings with its own
shape and material.

### Garments, straps and hardware

Cloth objects (`garment`, `strap`, `hardware`, `animated_box`) are scene objects, not graph nodes yet. Materials come from `list_materials` (sheets such as cotton, denim, leather, nylon_webbing; rigids such as brass, steel, plastic). A garment is flat sewing-pattern panels plus seams; see the `cloth_gate` preset for a full tunic.

```
list_materials()
create_object(kind="strap", name="belt_tail", params={"start": [0.3, 0.3, 0.9], "end": [0.3, 0.3, 0.7], "material": "leather"})
create_object(kind="hardware", name="buckle", params={"position": [0.3, 0.3, 0.694], "half_extents": [0.02, 0.004, 0.004], "material": "brass"})
attach(object="belt_tail", where="start", target="world", length=0.02)   # riveted patch: holds bending
attach(object="belt_tail", where="end", target="buckle")                   # the buckle hangs on the strap
set_settings(params={"cloth_backend": "auto"})   # per contact group: zozo (Hero) unless it needs two-way coupling (vbd, Fast)
cloth_plan()                                      # groups, tier + reason each; set_param("belt_tail", "pin", "zozo") pins a group
```

Edit a garment's flat pattern with the pattern tools, the same commands the app's 2D pattern window sends (each is one undo step, and a refused edit changes nothing). Start with `describe_pattern(garment=...)`: every panel's outline, its numbered edges (edge i runs from point i to point i + 1) with lengths and what each is sewn to, and every seam with a check (matched, gathered, twisted?). Then `add_panel` (an outline, or a shape: rectangle, ellipse, polygon), `insert_pattern_point` / `delete_pattern_point` / `move_pattern_points` (later edges are renumbered and seams, darts, notches and pins follow), `bend_edge` or `set_edge_curve` for curves, `add_dart`, `add_hole`, `add_fold`, `add_notch`, `add_seam` / `remove_seam` / `flip_seam`, `duplicate_panel(mirror="u")` for a left/right pair and `set_panel` for fabric, name, layer or placement. To put panels on the body before sewing, `arrangement_points()` lists named points around the torso, neck, arms and legs, and `arrange_panel(garment, panel, point)` puts a panel's centre there, facing out and wrapped round that part (`wrap=False` keeps it flat, `offset` slides it up or down). Seams can show real stitching: `list_stitch_styles()` then `set_seam_stitch(garment, index, style="leather_cord")` (overrides: color, diameter, spacing, pattern, inset, gap; style "none" makes it plain again). `list_fastener_styles()`, `add_fastener(garment, panel, at=[u, v], kind="rivet"|"grommet"|"stud"|"spike")`, `set_fastener` and `remove_fastener` place hardware on a panel; a grommet punches a hole for lacing and a rivet with `to=[panel, u, v]` joins two layers. To work the cloth in 3D: `add_tack(garment, a, b)` and `attach(object, where)` take points anywhere on a panel as "panel@u,v" (pattern metres) or on an edge as "panel:edge:k"; `pinch(garment, points)` catches a run of points to each other (a tuck); `drag(object, where, points)` pulls a point along world positions one frame apart and re-simulates to the current frame; `rip_seam(garment, index)` unpicks a seam and leaves frayed threads (`remove_fray` tidies them); `add_fold(..., end_angle=)` makes a fold whose angle changes along it; `rip_seam(..., start=, end=)` unpicks only part of a seam. `place_hardware(garment, where, node)` puts a field-modeled buckle or badge on the cloth, pinned to it. Grade with `add_size(garment, name, scale=[1.04, 1.02])`, `set_size` and `remove_size`. To see a pattern, `pattern_image(garment)` draws its panels with numbered edges and coloured seams (`suggestions=True` adds auto sewing's guesses dashed). `auto_sew(garment)` proposes seams (each free edge paired with the one across from it where the panels sit on the body, facing it, with a matching length), best first with a score and a reason; `apply=True, min_score=` sews them as one undo step; arrange the panels first, and check its picks against `pattern_image`, since collars and hoods with many short neck edges are where it guesses worst. `trace_pattern(garment, image, width)` turns a picture (a scanned pattern sheet, a garment laid flat on a plain background) into panels with straight and curved edges, `width` being the picture's real width in metres; rename the pieces, then `auto_sew` and `arrange_panel`. Nothing here needs AI; an agent that can see adds judgement. Results carry `warnings` worth reading.

A real character body comes from InsideOut: `import_character(path=...)` takes the character's folder, a package's root `.usda`, or a shot `.usda` that animates it, adds its collision proxy as a `mesh_collider` (skinned with UsdSkel at every time code), and returns its measurements (height_cm, mass_kg, bmi, age_years) and bounds, so you can place garments on it. A moving body needs the zozo backend.

A strap threads through a buckle frame (`shape="frame"`, a ring `bar` wide with its slot along local z) by being laid through it with `path`, the points it passes between `start` and `end`. On the zozo backend it then slides through by contact friction: pull the tail (attach it to an animated box) and the strap tightens. Don't let the strap start touching the frame. For a latch give the strap `holes` ([[distance from start, size], ...]) and the frame a `prong` (its width) where a hole sits in the frame; to release on cue, use a separate fixed piece through a hole with `keys` that swing it out. A `snap` joins two points (a, a_where, b, b_where: a garment's "panel:edge:k", a strap's "start" or "end", or a free hardware piece as b) at `engage_time`, or without one when they come within `distance`; `release_time` opens it again (zozo backend).

```
create_object(kind="hardware", name="slide_buckle", params={"position": [0, 0, 1.0], "half_extents": [0.022, 0.01, 0.003], "material": "steel", "shape": "frame", "bar": 0.005, "fixed": True})
create_object(kind="strap", name="threaded_strap", params={"start": [0, 0, 1.24], "end": [0, 0, 0.815], "across": [1, 0, 0]})   # straight through the slot; add "path" to fold it back
```

A modeled piece (a D-ring, a clasp, a plate) comes from a closed OBJ, USD or glTF/GLB mesh and is placed by its own origin: give `"shape": "mesh"`, `"source"` (the file), `"scale"` (file units to metres, e.g. 0.01 for centimetres; USD is read in metres) and a rigid `"material"`; `"prim"` picks a mesh in a USD file (a prim path) or a glTF file (a node or mesh name); glTF is turned from Y up to Z up. A mesh with holes is refused with the number of open edges.

To dress an imported character instead of the mannequin, add `"character": "<its name>"` to the outfit spec; a character imported from a shot is dressed on its first pose and the shot plays once the outfit is sewn on.

To dress a character, describe the outfit; check the plan first when the wording is loose:

```
plan_outfit(description="a knee-length linen tunic with long sleeves, a leather belt with a brass buckle and a pouch, and a wool cloak")
dress(description="a knee-length linen tunic with long sleeves and a wool cloak", name="kestrel", motion="sway")
step(frames=48)
```

`dress(outfit=...)` takes the plan's `outfit` after you edit it. `dress` reports the words it ignored ("boots: not supported yet"). From a picture, look at it and write the outfit spec
yourself (pieces: top with an optional stand collar or hood, skirt or trousers (`pants`), cape, belt with items pouch,
sheath, canteen); `plan_outfit` returns the spec's JSON Schema as `schema`, so you can fill in every field. Calling
`dress` again with the same name replaces the outfit, so edits are re-sewn cleanly ("add a hood": set the top's
`hood` to true and dress again).

The cloth backend: `zozo` is the ZOZO contact solver (hero quality: real leather stiffness, cloth never passes through cloth; colliders must be keyframed `animated_box` objects). `vbd` is faster and couples two ways with rigid bodies. Garments sew themselves during `sew_time` (gravity and friction off) before they fall onto the body.

### Set acoustics: how a room sounds

The `acoustics_*` tools bake how a set sounds, from the same scene the film uses: every surface is tagged with what it is made of (the sim-ready `orrun_preset`, or the Blender material name such as `Concrete_Wall`), cameras are listeners and Speaker objects are sources. Export a .blend with `acoustics_export_blend`, check `acoustics_status` for labels that fell back to `generic` and fix them with `acoustics_set_material`, then `acoustics_bake` writes impulse responses (mono, stereo, binaural and first-order ambiX WAVs, 48 kHz) and a report with T30, EDT and C50. `acoustics_convolve` places a dry line or foley in the room. `acoustics_estimate` is instant and needs no ray tracing:

```
acoustics_box(lo=[0, 0, 0], hi=[8, 6, 3], material={"floor": "wood_floor", "ceiling": "plaster", "walls": "brick"})
acoustics_place(kind="source", name="actor", position=[2, 2, 1.6])
acoustics_place(kind="listener", name="camera", position=[6, 4, 1.5], ahead=[-1, 0, 0])
acoustics_estimate()
```

Baking needs Steam Audio (Apache 2.0, downloaded once by `acoustics_fetch_steam_audio`). Ray tracing is stochastic, so tails differ slightly run to run; reverb times agree with the Eyring estimate within about 25 % in closed rooms (very live rooms come out shorter).

### Foley from sim events

`foley_spot` turns a shot's sound events (hits, scrapes, splashes from the events export) into a cue sheet; `foley_render` makes every sound with Stable Audio 3 Small SFX (or a folder of recordings with `generator="library"`), places each on its exact sample and writes stems, a mix and `foley.otio` for DaVinci Resolve. Pass `room_ir` (a WAV from `acoustics_bake`) to put the foley in the set. `foley_build_dataset` and `foley_train_plan` prepare the foley LoRA; source folders need a licence.json allowing commercial use and AI training.

### Voice kit: dialogue and creatures

`voice_lines` processes a scene's line sheet with the characters' voice profiles: the cast's takes are levelled to -27 LUFS, creature takes are converted to their reference voice (MeanVC) and run through their effects chain, background lines are spoken by Qwen3-TTS; it writes per-character stems and `dialogue.otio` for DaVinci Resolve. `voice_fx` tries a chain on one take (presets `large_creature`, `small_creature`, `growl`, `hollow`, `radio`, or a dict: `pitch_semitones`, `formant_ratio` under 1 for a bigger throat, `growl`, `breath`, `sub_octave`, `pedalboard` effects). `voice_design_reference` makes a creature's reference voice from a description, once. `voice_a2f_importer` gives the Blender lip-sync importer's path and ARKit names. Keep the film's character names out of anything committed to a public repository.

### Film sound assembly: a first mix

An assembly file (JSON) lists a scene's inputs on buses D (dialogue), M (music) and E (effects): `otio` timelines from foley or the voice kit, `lines` + `voices` or `events` (rendered for you), plain `file`s and `music` cues. `assembly_render` mixes it (room reverb, music ducked under dialogue, loudness targets, -2 dBTP limit) and writes D/M/E stems plus `<name>.otio` for DaVinci Resolve. For a change the user asks for, pass their words to `assembly_change` ("make the crash louder"); if it can't place them, look at `assembly_elements` and send an exact `assembly_edit`. Each change is saved in the file; `assembly_undo` takes it back. Check `warnings` in the result.

### Smoke and fire

Smoke, fire, explosions and magic vapour come from the gas solver: one `gas_domain` (the box of air; only busy parts cost memory) and `gas_source` emitters, added to whatever scene is open. `create_pyro` makes a ready-made, tuned setup. Temperatures are kelvin above the air; fuel burns once it is hotter than the domain's `ignition`.

```
list_pyro_presets()
create_pyro(preset="smoke_column", name="smoke", scale=0.25)
create_object(kind="rigid_box", name="lid", params={"position": [0.3, 0.0, 1.2], "half_extents": [0.1, 0.1, 0.1], "density": 300})
set_coupling(source="rigid", target="gas", mode="lagged")   # boxes push the smoke; the smoke drags the boxes
step(frames=24)
get_scene_stats()
```

Then `export_gas_vdb(path=".../smoke_0024.vdb")` writes the frame as OpenVDB (density, temperature, fuel, flame, velocity) for Blender or any renderer. For a frame sequence, `bake(end=N)` writes each frame's gas VDB beside the cache, then `export_baked_gas(folder=..., start=1, end=N)` copies them with `pyro.json` (nothing steps in this process; `export_gas_sequence` steps the open scene instead). A source can ride on a moving box (`attach_to`, or `create_pyro(..., attach_to="wreck")`) to trail smoke; `set_coupling(source="gas", target="cloth", mode="field")` lets cloth blow in the gas and the domain's `wind`. Voxel size sets detail and cost: halve it and the work grows about eight times.

### Energy effects: shields, portals, beams, lightning, magic, black holes

`create_effect` adds a ready effect as a subnet of ordinary nodes, drawn in the viewport and in every render. Its reply names the nodes behind the main settings (`params`); change them with `set_node_param`, or open the subnet and rewire it. `docs/EFFECTS.md` covers the nodes for building your own: `black_hole`, `portal`, `energy_surface`, `glow_look`, `gas_glow`, `point_code`, `particle_step`, `curve_shape`, `lightning`, and `effect_output`, which makes a chain show beside whatever node is displayed.

```python
list_effects()
fx = create_effect(kind="portal", position=[0, 0, 1], size=1.0)
set_node_param(name=fx["nodes"]["edge_glow"], param="strength", value=30)   # any setting in fx["params"]
```

`create_effect(kind="flock")` is a flock on a path: the node `flock` steers particles round each other, things to avoid, goals and leaders (`docs/EFFECTS.md`, Flocks). To put another shape on each boid, disconnect the dart from `fx["nodes"]["copies"]` and connect yours to its `things`; its setting `face` says which side of the shape is the front.
### Piles, reference pictures and cables

`settle_objects` lets objects fall until they lie still and leaves them there: real contact, so nothing floats or overlaps. Put things roughly over a table and settle them, instead of working out heights. `drop_copies` makes a pile from a few objects. Check `still`, `gap` and `overlap` in the reply. `add_reference_pictures` stands pictures round a place to model against. `hang_cable` and `hang_on_cable` string ropes, cables and chains, with lanterns or washing. More: `docs/PLACING.md`.

```python
basket = library_place(ref="prop:wicker_basket_01", position=[0, 0, 0])["nodes"][0]
apple = library_place(ref="prop:food_apple_01", position=[1, 0, 0])["nodes"][0]
drop_copies([apple], count=12, on=basket, random_size=0.1)
line = hang_cable([-3, 0, 3], [3, 0, 3.2], kind="rope", sag=0.4)
hang_on_cable(line["id"], hang="bulbs", count=10)
add_reference_pictures({"front": "refs/front.png", "side": "refs/side.png"}, height=1.8)
```
Sparks, dust or an explosion where things hit each other: `effect_at_hits(kind="sparks", of="sword", against="shield")` plays the shot, finds each hit's frame and place, and sets the effect off there. After changing the shot, `find_hits(node=...)` refreshes its Hits node. `crack_along(name="wall", points=[[x, y, z], ...])` draws the line a breakable breaks along.

### Taps, hoses and drains

`create_tap` brings water in or takes it out: tap, hose, shower, burst, spring (a box kept full), drain, pump. It is a Water node with `flow` set to `inflow` or `outflow`, and it joins the scene's full water (not a river). Water leaves along the shape's own Z.

```python
list_tap_presets()
create_tap(preset="tap", name="tap", position=[0, 0, 0.8], litres=0.5)
create_tap(preset="hose", name="hose", attach_to="arm", position=[0, 0, 0.1], rotation=[0, 0, 0])   # rides on a box
set_keyframe(node="tap", param="on", frame=48, value=0)   # shut it; litres, speed, lo, hi, rotation play too
create_tap(preset="drain", name="plughole", position=[0, 0, 0.03])
water_from_model(node="jug", use="inflow", litres=2)   # any field model: use="body" fills it, "outflow" drains through it
smoke_from_model(node="statue", effect="fire")   # smoke, fire, mist or explosion out of a model; a My Map node: mist off a drawn shore (skin=3 keeps to its rim)
pour_from_model(node="jug", material="sand", litres=2, lasts=4)   # sand, powder_snow, packed_snow, mud or jelly; use="body" fills it
```

### Game windows in the scene: status, level up, quests, warnings

`create_window` adds a glowing window as a subnet of ordinary nodes: kinds and looks from `list_windows`. Texts, rows, bars and timing are settings on the nodes its reply names; `move_in_window` and `take_from_window` rearrange it. `docs/WINDOWS.md` has the marks for texts (`[b]`, `[gold]`, `:heart:`, `{a}`) and rows (`Name | value`, `# heading`, `> note`, `---`, `12 -> 15`).

```python
w = create_window(kind="level_up", look="system", position=[0, 0, 1.4])
set_node_param(name=w["nodes"]["gains"], param="rows", value="Strength | 12 -> 14\\nAgility | 17 -> 20")
set_node_param(name=w["window"], param="start", value=10)       # opens at frame 10 and writes itself
bar = add_to_window(window=w["net"], part="bar", params={"label": "Health", "value": 80})
set_keyframe(node=bar["node"], param="value", frame=30, value=80)
```

### A film out of several shots

`story_new` starts a story, a file of its own beside the scenes. Cards play one after the other; texts and sounds stay with a card or with the
story. `story_options()` lists every setting. Look with `story_picture` before `story_export`: only missing scene frames are rendered, and
`draft=True` is quick. `docs/STORY.md` has the rest.

```python
story_new("film.orrstory", width=1280, height=720)
story_add(text="The Watcher", seconds=2)                       # no file: a title
shot = story_add("street.orrun", first=0, last=47)              # a saved scene
story_add("face.orrun", change="crossfade", change_seconds=0.5)
story_text("Old Harbour, 05:40", card=shot["id"], start=0.3, seconds=1.4)
story_sound("music.wav", volume=0.6, gives_way=9)
story_picture(seconds=3.0, output="look.png")
story_export(draft=True)
```

### Forces: wind, vortex, magnet

`create_force` puts a wind, a fan, a whirlwind, a whirlpool or a magnet in the scene. Every simulation near it feels it with no wiring: rigid bodies, cloth, hair, sand and snow, water, smoke. A force points along its own Z (`rotation` in degrees; `[0, 90, 0]` is +X, `[0, 0, 0]` up).

```python
list_force_presets()
create_force(preset="fan", name="fan", position=[-1, 0, 0.5])
set_param(name="fan", param="speed", value=12)
set_keyframe(node="fan", param="speed", frame=48, value=0)   # keyframes play while the simulation runs
create_force(preset="magnet", name="crane", attach_to="hook", position=[0, 0, -0.2])   # rides on a rigid or animated box
set_param(name="crane", param="pulls", value="sand, ferro")   # besides iron and steel: treat these objects as iron
```

Air moves things by their real drag, so a crate needs a storm and a paper-light box a breeze; `grip` above 1 cheats. `stir` turns the body of water or sand, which real air cannot. Switch simulations off one by one with `solids`, `cloth`, `hair`, `sand`, `water`, `smoke`. For particles in a simulation zone wire the Force node into a Feel Forces node (`force_objects`).

### Weather: clouds, rain, snow, wet ground

One `weather` object per scene. `create_weather` starts from a preset: `rain`, `downpour`, `snowfall`, `blizzard` and `after_rain` need no simulated air and are cheap; `storm_sky` and `clouds` cover the whole sky with ready-made moving clouds and are cheap too; `fair` and `storm` simulate moist air in which clouds grow by themselves (distances in metres, a sky kilometres wide).

```
list_weather_presets()
list_sky_covers()
create_weather(preset="rain", size=12.0)   # flat ground; surface="<field model node>" lands it on a street or terrain
set_param(name="weather", param="fall_rate", value=20)
set_sky_cover(cover="broken")   # moving clouds over the whole sky, not simulated; "none" removes them
step(frames=24)
get_scene_stats()   # weather: snow_depth, puddle_depth, wet, cloud_water_kg, updraught
```

`start_wet` (mm) and `start_snow` (m) set the ground the shot opens on; `time_scale` 60 makes a time-lapse of clouds and piling snow while drops still fall in real time. `fall="clouds"` lets the simulated clouds decide what falls. `lightning` is flashes a minute. `export_clouds_vdb(path=...)` writes the simulated clouds for another renderer.

### Real materials on parts, then simulate them

Wire each part of a field model through a Field Material node (steel, oak, glass, concrete, ...). Every face
then carries `part` and `material`, and `field_to_physical` turns the parts into breakables of their real
materials (wood splinters along its grain), joined where they touch; a thin metal part (the blade) becomes a
metal shell that bends. A stiffer part keeps any overlap. Keep parts above the ground (z 0).

```
create_node(type="field_box", name="sw_blade", params={"size": [0.05, 0.006, 0.8], "center": [0, 0, 1.32]})
create_node(type="field_material", name="sw_steel", params={"material": "spring_steel"})
connect(source="sw_blade", output="field", target="sw_steel", input="field")
create_node(type="field_capsule", name="sw_grip_shape", params={"length": 0.14, "radius": 0.018, "center": [0, 0, 0.93]})
create_node(type="field_material", name="sw_grip", params={"material": "oak"})
connect(source="sw_grip_shape", output="field", target="sw_grip", input="field")
create_node(type="field_boolean", name="sw_sword", params={"mode": "union"})
connect(source="sw_steel", output="field", target="sw_sword", input="a")
connect(source="sw_grip", output="field", target="sw_sword", input="b")
field_to_physical(node="sw_sword", prefix="phys_", resolution=160, pieces=12)
add_joint(name="sw_hand", a="phys_sw_grip", b="world", kind="fixed", point=[0, 0, 0.93])
```

Wood parts burn when a gas domain shares the scene: a fire near them lights them and they feed it.
A modeled piece a garment carries (a buckle, a clasp, a sheathed knife) goes to the cloth solver as hardware
instead: `field_to_hardware(node="clasp", name="clasp_hw", attach="back")` places a closed mesh there with
its cloth material and returns each triangle's look and a light collision copy; `field_to_hardware()` lists
the field nodes. Give it enough `resolution` that thin parts span two cells (it warns when they don't).

Damage that lasts (bullet holes, blade cuts, dents, scorch) goes on a Field Damage node wired after the part,
from a frame on, so the shot plays it back and every mesh made later shows it:

```
create_node(type="field_box", name="plate", params={"size": [1.0, 0.02, 1.0]})
create_node(type="field_damage", name="hits")
connect(source="plate", output="field", target="hits", input="field")
field_shoot(node="hits", origin=[0.1, 1.0, 0.2], direction=[0, -1, 0], calibre=0.009, frame=12)
field_dent(node="hits", at=[-0.2, 1.0, 0.0], direction=[0, -1, 0], radius=0.08, depth=0.015, frame=20)
field_cut(node="hits", points=[[-0.4, 0.01, -0.4], [0.4, 0.01, -0.3]], width=0.006, tool="blade")
field_scorch(node="hits", at=[0.1, 0.01, 0.2], radius=0.05)
field_damage_list(node="hits")
```

`field_damage_remove(node="hits", index=0)` takes one back (no index: all of it). Keep holes at least two
cells wide at the meshing resolution.
After `field_to_physical` on the damaged part, `field_damage_from_sim(node="hits", seconds=2.0)` simulates
the shot and keeps what it did: dents where metal or wood was hit, holes where a bullet went in, scorch where
wood burned (`write=False` only reports them).

## Good practice

- Keep objects inside the tank and above its floor at frame 0; overlapping starts explode.
- Prefer `lagged` coupling. `strong` is reserved for heavy bodies in deep water and is not implemented yet.
- A box with a half size under about the particle spacing barely interacts with the fluid; make it larger or the spacing smaller.
- Use a fixed `seed` in settings and on Randomize nodes for repeatable shots, and `set_settings(params={"repeatable": True})` before recording a cache you need to match exactly later. Scenes run in fast mode by default, which is several times quicker on the GPU but not bit-identical run to run.
- When something looks wrong, read `describe_graph` warnings and `graph_status` before changing numbers.

## Versions and deprecation

- `api_info` returns the app version, the command API version (major.minor), the scene file format and any
  deprecated tools. Within one API major version a tool keeps its name and every argument; new tools and new
  optional arguments come in minor versions.
- A tool on its way out still works for at least two minor app releases. Its description starts with
  `DEPRECATED since orrun-fx X, removed in Y: use Z instead`, and the reference lists it under "Deprecated tools".
  Switch to the replacement when you see it; scripts that check `api_info()["deprecated"]` can do so ahead of time.
