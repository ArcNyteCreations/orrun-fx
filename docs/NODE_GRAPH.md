# The procedural node graph

The graph is how a scene is made. Nodes make objects, change them and hand them to solvers; cooking the graph gives the scene the solvers run.

```
graph  ──cook──▶  scene (tank, objects, coupling)  ──build──▶  simulation  ──step──▶  frames
```

![A row of boxes made with Array and Randomize nodes](screenshots/app-procedural-graph.png)

Code: `orrunfx/core/nodegraph.py`. Commands: `describe_node_types`, `describe_graph`, `graph_status`, `profile_graph`, `create_node`, `delete_node`, `get_node`, `set_node_param`, `connect`, `disconnect`, `set_node_layout`; editing fast (below): `copy_nodes`, `paste_nodes`, `delete_nodes`, `insert_node`, `create_wired_node`, `swap_node`, `set_wire_dots`, `set_network_box`, `delete_network_box`, `set_sticky_note`, `delete_sticky_note`, `move_network_items` (`core/network_edit.py`, `core/network_commands.py`).

## Decisions

| Decision | Why |
| --- | --- |
| **The graph is the source of truth; the scene is its cooked result.** A scene file stores the graph, and the cooked objects beside it. | One place to edit. Old commands (`create_object`, `set_param`, `set_tank`, `set_coupling`) still work: they edit the matching nodes. Scene files from before the graph get the simplest graph that cooks to the same scene. |
| **A node type is one small pure function** registered with `@node`: typed sockets, a parameter schema (limits, units, slider ranges) and `cook(ctx, inputs, params)`. | An artist, a TD or an agent adds a node by writing one function. The UI, the MCP API and validation all come from the declaration. |
| **Data wires and relation wires.** Data wires carry values downstream and may not form loops. Relation wires (coupling) tie two solvers together and may point both ways. | Two-way coupling is a cycle; treating it as data would make the graph uncookable. This is also where constraints between objects will go. |
| **Cooking is cached by content.** A node's key hashes its type, id, parameters and the keys of everything upstream. | Only nodes downstream of an edit recook; moving a node recooks nothing; undo is instant; the same graph cooks to the same scene on every machine. |
| **Edits are checked before they land; in the app a breaking edit is kept.** An edit that cannot be made (type mismatch, loop, a value past its limits) is refused with the reason, and nothing changes. An edit that can be made but leaves a node unable to cook (a missing input on a live path, a group that is not there) is kept in the app: the node turns red with the reason, the scene keeps what the last good cook made, and the result says `broken`. On its own engine an agent's breaking edit is still refused (`Engine.keep_broken_edits`). | Houdini's way: you wire a node in before its input and mend it next, instead of fighting the order. A graph that is not even valid can never land. Each accepted edit is one undo step. |
| **Objects are named by the node that makes them.** A source node's object carries the node's id; Array copies are `name.001`, `name.002`, … | Selections, caches and agents can refer to an object across recooks. A copy knows which node made it, so the UI and errors can point there. |
| **Randomness is keyed by seed and object name.** | Adding or removing other objects never reshuffles the ones already there. |
| **The simulation is rebuilt only when the cooked scene changes.** | Layout edits, loose nodes and no-op edits keep the cooked frames. |

## Node types today

| Group | Nodes |
| --- | --- |
| Objects | Rigid Box, Breakable, Water, Tank |
| Modify | Merge, Transform, Array, Randomize, Set Density, Sound Material, Fracture, Glue |
| Geometry | Grid, Box, Sphere, Line, Objects to Points (see [GEOMETRY.md](GEOMETRY.md)) |
| Attributes and groups | Attribute Create, Attribute Randomize, Attribute Promote, Remove Named Attribute, Group Create, Blast, Transform Geometry, Join Geometry, Scatter, Copy to Points |
| Fields (hard surface) | Cube, Sphere, Cylinder, Cone, Torus, Capsule, Half Space, Lattice; Profile to Shape (extrude or revolve an outline), Curve to Tube (tubes along lines), Copy to Points, Physical Material (real material per part); Boolean, Groove, Transform, Mirror, Array, Radial Array, Shell, Offset, Surface Pattern; Shape to Mesh, Shape Views (the field as bricks, shown as a mesh, splats, points or strands; [UNIFIED_FIELD.md](UNIFIED_FIELD.md) "U2"), Quad Remesh (clean quads, sharp edges as loops, UVs; F6) (see [FIELD_MODELING.md](FIELD_MODELING.md)) |
| Loops and simulation | For Each, Repeat and Simulation zones (start and end), Step Particles, Bake (see [Zones](#zones-loops-and-simulation-node-networks-n4)) |
| Particles and forces | Particle Wind, Particle Fan, Point Force, Particle Vortex, Particle Drag; Particle Source, Particle Attract, Particle Collide, Particle Kill, Advect by Volume (see [Building blocks](#simulation-building-blocks-node-networks-n5)) |
| Gas | Gas Volume, Gas Emit, Gas Advect, Gas Buoyancy, Gas Vorticity, Gas Diffuse, Gas Project, Gas Dissipate |
| Solvers | Rigid Solver, Fluid Solver |
| Values and materials | Formulas on `value` wires, material looks, light copies, volumes, curves, text, functions, lists, bundles and file readers ([VALUES.md](VALUES.md)) |
| Output | Output (one per graph) |

One `objects` wire can carry any mix of rigid bodies, fluids and tanks. A solver takes its own kind from what arrives, uses tanks as colliders and warns about the rest.

## How a node looks

Each node tells its story on its face (node networks phase N1, `render/node_look.py`; the app's
`app/node_editor.py` and the headless `graph_image` paint with the same code):

- **One look at every zoom** (owner, 2026-12-27). Zoomed out, a node shows the same things, smaller: its name and
  type, its sentence, up to three key settings as drag-scrub fields (click to type, Esc cancels), a preview drawn off
  the UI thread (**P** toggles it; off by default on nodes slower than 50 ms), its sockets, counts and cook time.
  Never add a simpler version for far out. Settings and the preview take the free room below a node; a selected node
  shows all of them, and Tidy leaves room for all. A graph with thousands of nodes on screen draws them over a few
  repaints (`_CardCache`, `PAINT_BUDGET`), so the wheel never waits.
- **The sentence** comes from the node type's `summary` template (`@node(..., summary="Breaks each block into ~{pieces} pieces")`,
  see `core/node_story.py`): `{name}` writes a setting with its unit, `{name:pos}` a place, `[...]` drops out when
  a setting inside is empty and `{?name}` keeps it only when a switch is on. `describe_graph` and `get_node_status` return the same sentence for agents.
- **The footer** shows the counts the node made (points, faces, objects, pieces), its own cook time and a lamp:
  filled = kept in memory, ring = kept on disk, amber = cooking, red = broken.
- **Sockets** are shaped by type: circle geometry, square objects, diamond field, hexagon solver, ring coupling.
  Wires grow thicker with the count they carry (log scale), show a count pill when long or hovered, fade when
  empty or bypassed, and coupling wires are dashed. A dot runs along a wire only while its node cooks.
- **Hold I** over a node for its info card: the result at the current frame, size, attributes with their ranges,
  groups, cook time and share of the graph, why it cooked and where it is kept (`Engine.node_info`).
- Graph positions are saved as before; the editor spreads them (`SPREAD`, 2.0 × 2.4) on screen so the larger
  cards do not overlap older layouts. The scene format is unchanged.

## Flags and badges

Every node with geometry or objects has three flags, drawn as B T D slabs in its header (click a slab, or select
the node and press the hotkey). A flag that is on is a grey slab with an amber mark:

| Flag | Slab | Key | What it does |
| --- | --- | --- | --- |
| Bypass | B | Q | The node passes its first matching input through unchanged, as if it were not there; it dims and says so. Solvers and the Output cannot be bypassed. |
| Template | T | W | The viewport also shows the node as a faint purple wireframe, for reference. Any number of nodes. |
| Display | D | R | The viewport shows this node's geometry or objects (faces, edges, points, object boxes). One node at a time; the simulation still comes from the Output. |

A node that does not cook gets a red edge and its reason in place of its sentence; a node waiting on a broken node
upstream says which one. Agents use `set_node_flag(node, flag, on)` and `get_node_status(frame)`; flags are saved
in the scene file and undo like any edit.

Viewport lines for these overlays are drawn as screen-space triangles of a fixed pixel width scaled by the screen's
device pixel ratio, so they stay visible on a 4K screen (core-profile OpenGL only promises 1 px lines).

## Editing (node networks N2)

| Do this | Keys and gestures | Command (one undo step) |
| --- | --- | --- |
| Copy, cut, paste with the wires between the nodes, settings, keys and flags | Ctrl+C, Ctrl+X, Ctrl+V (at the mouse) | `copy_nodes`, `paste_nodes`, `delete_nodes` |
| Duplicate next to the originals | Shift+D | `paste_nodes` |
| Put a node on a wire | drag an unwired node onto a wire (it lights up) | `insert_node` |
| Add a node already wired | drop a wire on empty space: the add menu shows only nodes that take it; Tab with one node selected | `create_wired_node` |
| Change a node's type, keeping its name, wires and shared settings | Shift+S | `swap_node` |
| Route a long wire | double-click a wire for a reroute dot, drag it, double-click it to remove it | `set_wire_dots` |
| Frame related nodes | Shift+O: a network box around the selection, name it at once; drag its name to move what it holds, ▸ folds it to a bar (its wires meet the bar), the corner resizes it; drag a node far out to take it out, into a box to put it in | `set_network_box`, `move_network_items` |
| Leave a note | Shift+P: a sticky note at the mouse, open for writing (Esc or a click elsewhere keeps the text) | `set_sticky_note` |
| Line nodes up | Tab menu > Align in a Row / Column | `set_node_layout` |
| Find a node by its name or kind, also inside groups | Ctrl+F; Return goes to it (Ctrl+K searches nodes too) | none |
| Tidy the graph: left to right, short wires, no overlaps; boxes and notes keep their nodes | L, for the selected nodes or all | `move_network_items` |

Boxes, notes and dots are drawing aids saved in the graph (`graph.boxes`, `graph.notes`, `graph.links[].via`,
scene format 7) that never cook, so they keep the simulation. Each carries an optional `net` key for the subnet it
lives in (node networks N3). X or Delete removes selected boxes, notes and dots; their nodes stay.

## Networks: subnets and help

Node networks N3 (plan: the "Node networks: audit and plan" doc). There is **one graph**, no separate SOP/DOP
contexts: a subnet only groups part of it into a network of its own (`core/nets.py`).

- **Subnet node.** Select nodes and press **Shift+C** (or Ctrl+G, or *Collapse into Subnet* in the Add menu):
  they move into a subnet that takes their place, drawn as a card with a second card behind it. *Subnets and
  assets › Subnet* in the Add menu makes an empty one. Its sockets are the wires that cross its edge (named by
  the inner socket) plus the open ends inside, so the network keeps flowing; drop a wire on its body to pick
  which input inside it feeds.
- **Enter goes in, U comes back up** (a double-click goes in too). Inside, the **path bar** on top says where you
  are (`Scene › Harbour › Sea wall`, how many nodes, the cook time) and each name is a click back up. Wires from
  outside come in from the **Subnet Inputs** rail on the left; wires that leave go to the **Subnet Outputs** rail.
  A wire drawn from the left rail is the real outside wire. New nodes land in the level you are looking at.
- **Promoted settings.** Drag a setting's name from an inner node's Lens onto the subnet (or onto the path bar
  while inside it): it shows in the subnet's Lens and changes the inner node. Right-click it there to put it in a
  group (a heading in the Lens), rename it or take it off. **Unpack** puts the nodes back on the level above.
- **Assets** open in place: see [ASSETS.md](ASSETS.md#look-inside-and-edit-in-place-node-networks-n3).
- **Help card (F1)** over a node: what it does, the sentence it writes with default settings, its sockets and
  settings, and an example network (*Add example* drops it in, one undo step). It is the same card agents read
  (`node_help`, and the node reference in the skill), from `core/node_help.py`.
- **Full view.** *Full view* in the Graph drawer (or Ctrl+Space over it) gives the network the whole view between
  the two L bars and the Lens; the shot shows in an inset (bottom left) that follows the display flag. *Drawer* (in
  the path bar or the drawer) goes back. The drawer's 25 % height was too small for a real network.
- **Scene format 8** stores `graph.nets` and a node's `net`. Cooking, cache keys and node ids ignore both, so
  making, entering or unpacking a subnet never recooks.
- **Agents:** `create_subnet`, `explode_subnet`, `set_subnet`, `move_to_subnet`, `promote_param`,
  `set_promoted`, `unpromote_param`, `describe_subnet(net)` (one level as the editor shows it, each subnet with
  the inner `[node, socket]` behind its sockets), `graph_image(net=...)`, `node_help`, `add_node_example`.
  `describe_graph` lists every node with its `net`.

## Zones: loops and simulation (node networks N4)

A **zone** is a start node and an end node paired by a zone wire, with the nodes wired between them as its
body (`core/zones.py`). *Add › Loops and simulation* adds both at once; agents use `create_zone(kind)`. The
Graph draws a zone as a tinted region with a header (`FOR EACH PIECE · 384 runs · 0.9 ms each`), not the
pairing wire. The graph stays one DAG, so keys, copy/paste, subnets and undo work as for any nodes.

| Zone | What one pass gets | What the end gives |
| --- | --- | --- |
| **For Each** | a piece (by a prim or point attribute's values, or connected parts when the attribute is empty), a point, a primitive, an object, or a copy of everything | every pass merged |
| **Repeat** | the last pass's result (the input on the first) | the last pass's result |
| **Simulation** | the state at the frame before (what is wired in at and before the start frame) | the state at this frame |

- **`I` in an expression** is the pass (for each: the piece number; repeat: the pass; simulation: the step).
- **For-each passes run side by side** on the evaluator's pool when every body node is pool-safe, and each
  pass's nodes are cached on their own (`zones.CACHE`, `ORRUNFX_ZONE_CACHE_MB`, default 1024): changing a node
  near the end of the body recooks only it and what follows, in every pass. At most 100 000 passes.
- **Simulation zones** step `substeps` times a frame (`Ctx.step` seconds each; **Step Particles** moves points by
  `v` under gravity and drag). States are kept per frame by the zone's identity (everything upstream of it,
  keys and expressions included), so scrubbing back is instant and stepping on runs one frame; any upstream
  edit starts over. Nodes outside the zone that the body reads are cooked at each step's frame.
- A body node read from outside the zone, or shown with the display flag, gives the first pass. Zone starts and
  ends cannot be bypassed. Zones nest.

**Bake** keeps frames *From frame* to *To frame* of what is wired in on disk: *Bake Frames* in the Lens or
`bake_node(node)`. Once baked it reads those frames back and nothing upstream cooks there (outside the range it
is live). *Delete Bake* / `clear_node_bake` goes back to live; an undo of it brings the setting back but not the
files, and the node then says to bake again. Files: the node cache format for geometry plus JSON for objects,
in the node's *Folder*, else `ORRUNFX_BAKE_DIR`, else `<user cache>/orrastra/bakes`.

Held until the unified field (U1/U2) lands: zones that loop over fields, and fields inside a simulation zone.

## Simulation building blocks (node networks N5)

Forces, gas microsolvers and particle operators are plain geometry nodes, made to sit in a simulation zone's
body, so a custom effect (a spell, a portal, embers off a torch) is built from parts instead of a fixed solver.

**Gas on the geometry wire** (`core/gas_nodes.py`). *Gas Volume* starts an empty sparse box; each voxel of its
active 8³ tiles is a point in the group `gas`, with `voxel` (grid place), `vel` (flow through its low x, y, z
faces: the solver's staggered velocity), `pressure` and one float per channel (`density`, `temperature` above the
air, any name). Detail attributes `gas_origin`, `gas_dx`, `gas_size`, `gas_closed`, `gas_channels` say the grid.
So zones, Bake, Merge, the spreadsheet and the viewport carry gas with no new wire type, and particles can share
the geometry. The microsolvers run the gas solver's own kernels, one step each (they need a Vulkan graphics driver):

| Node | Does | Solver step |
| --- | --- | --- |
| Gas Emit | smoke, heat and a push from a sphere, a box or a ball round every particle; opens the tiles under it | emit |
| Gas Advect | moves tiles to the gas (plus one round), carries flow and channels (MacCormack; *Keep mass*: flux form) | advect |
| Gas Buoyancy | hot gas rises (exact ideal-gas lift), heavy smoke sinks | forces |
| Gas Vorticity | vorticity confinement, masked to smoke and heat unless *In clear air too* | forces |
| Gas Project | multigrid-preconditioned pressure solve; walls from *Walls* | project |
| Gas Diffuse | spreads channels, or `vel` (viscosity); explicit, substepped to stay stable | (new: `gas_diffuse`) |
| Gas Dissipate | exponential fade | decay |

Emit, Advect, Buoyancy, Vorticity, Project in a zone gives the gas solver's step (checked to 1e-3 of the peak
over four steps in `tests/core/test_n5_sim_nodes.py`). Limits: 16 M active voxels a gas; no colliders inside the
gas yet (field and mesh colliders are field-to-solver work, held for the unified field).

**Particle forces** (`core/particle_nodes.py`): *Particle Wind* (grip toward an air speed, optional seeded gusts), *Particle Fan* (a cone of
air that fades with reach and toward its edge), *Point Force* (pull or push, smooth falloff), *Particle Vortex* (swirl round
an axis, pull in, lift), *Particle Drag* (exact `exp(-rate dt)` decay). Each changes the `v` of the points in its *Group*
and, with *Push the gas* on, the gas's face velocities at each face's own place, so one Vortex spins sparks and
smoke together.

**Particle operators** work on points outside the gas group: *Particle Source* (a rate that holds exactly at
any steps a frame; from a ball, a wired surface (area-weighted, *Out of the surface* speed along normals) or its
points; gives `id`, `v`, `age`, `life`, `pscale`, group `particles`), *Particle Attract* (damped spring to a place
or the nearest, same-number or same-id point of a goal), *Particle Collide* (the step's move tested against the
ground and a wired mesh's faces: bounce with friction, stick or kill; sets `hit`, `hitN`; put it after Step
Particles), *Particle Kill* (when old, on a hit, outside a box, or at a random rate), *Advect by Volume* (drag
toward the gas's flow, trilinear from the faces). *Step Particles* ages `age` and leaves gas voxels in place.
Random choices are seeded by the node's seed, its id and the time, so a simulation repeats exactly.

## Limits for now

- One solver of each kind and one tank reach the Output.
- On its own engine (no app), a wire on a live path must have its input connected before the edit is accepted; use `create_wired_node` or `insert_node` to insert a node in one step.
- Scene settings (frame rate, gravity, device) live on the scene, not in the graph.

## Where it goes next

1. **Geometry on the wire.** Done for points and polygons with attributes and groups ([GEOMETRY.md](GEOMETRY.md)); volumes and GPU kernels next.
2. **Time.** Keyframed and expression-driven parameters are done ([ANIMATION.md](ANIMATION.md)); nodes after the solvers (mesh the fluid, cache, export) cooked per frame are next.
3. **Error states.** Done for badges: a broken node is named and the nodes after it marked ([Flags and badges](#flags-and-badges)). Edits that break a node are kept in the app, the node red with the reason ([Editing](#editing-node-networks-n2)).
4. **Subgraphs and assets.** Group nodes, expose parameters, save as a reusable preset node (the "spell" presets).
5. **Per-pair coupling and constraints** as relation wires between objects, not only between solvers.

Cooking runs on the parallel evaluator (independent branches on a thread pool, no recursion limit, cancel and
timings) and works headless with `orrunfx-graph cook|profile`: see [GRAPH_EVALUATOR.md](GRAPH_EVALUATOR.md).
