# Field modeling (hard surface from signed distance fields)

Model hard-surface parts (machines, pods, armour, props, buckles, buildings) by combining **fields** instead of
editing polygons. A field gives, for any point in space, the signed distance to the surface: negative inside,
positive outside. Shapes, booleans, fillets, chamfers, panel lines and patterns are small formulas on fields, so
they never fail the way mesh booleans and bevels do. Polygons, splats and simulation colliders are all made *from*
the field, at whatever detail the shot needs.

Status: **phase F1 built**: field nodes in the node graph, a narrow-band mesher, and field nodes shown in the
viewport and Spreadsheet. F2 to F8 (F8 is sculpting) and the field-in-simulation phases FS1 to FS6 are planned below.

## Where we start from

The field maths already exists in the character core: `splatchar.model` ([characters/field-modeling.md](characters/field-modeling.md)),
built and tested in the character project and moved into this repo. It has exact primitives, booleans with sharp,
smooth, round (fillet) and chamfer seams, grooves, shells, offsets, mirrors, arrays, radial arrays, surface patterns,
2D profiles (extrude, revolve), polygon cages, edge bevels that follow their faces, gestures (pull, bevel, cut,
loop cut on the picture), owner tracking ("which shape made this pixel"), a dense dual-contouring mesher, a GPU
(Warp) evaluator and mesher benchmarked on the 4090, and crease-aware splat output. Its own reality check
listed what was missing: no node graph or app UI, a dense mesher that runs out of memory on fine detail, and
nothing for simulation.

Orrun FX does not rewrite any of that. The field nodes build `splatchar.model` recipes, and this work adds what
the reality check found missing.

Code: `orrunfx/fields/model.py` (`FieldModel`, the value on a field wire), `orrunfx/fields/mesh.py` (narrow-band
mesher), `orrunfx/core/field_nodes.py` (the nodes).

## What is new here

1. **Fields are part of the procedural graph.** A `field` wire (orange) carries the exact formula tree, never a
   voxel grid. Change a fillet radius and only the nodes after it re-cook; the same graph cooks to the same mesh
   on every machine; keyframes and expressions on any field parameter work like on every other node.
2. **Every face knows which node made it.** Each recipe node is named after its graph node, and the mesher writes
   the owner of each face to a `shape` attribute. Materials, sim-ready tags, selections and groups survive
   booleans, which mesh booleans lose. A face cut by a subtract belongs to the cutter, so a bore or a cut face can
   get its own material (a machined finish, the broken inside).
3. **Narrow-band meshing, inside a memory budget.** The mesher reads the field once per block of 8 x 8 x 8 cells
   and skips every block that is further from the surface than it is wide, then works through the remaining blocks
   in chunks. Memory and time follow surface area, not volume. Edges stay sharp the same way as before (exact
   crossings, exact normals, a least-squares vertex per cell), and the result matches the dense mesher face for
   face. Measured on one CPU core, filleted hull with a bore:

   | Resolution | Triangles | Time | Extra memory |
   | --- | --- | --- | --- |
   | 128 | 69k | 0.4 s | 93 MB |
   | 256 | 284k | 2.0 s | 190 MB |
   | 400 | 706k | 5.2 s | 393 MB |

   The dense mesher needs 2.1 GB for the same box at 400. A request over 60 million near-surface samples is
   refused with a message instead of running out of memory.
4. **One truth for look, splats and physics** (F3 to F7): the render mesh, the splat cloud and the solver's
   collider all come from the same tree, so they never drift apart.

## Nodes (F1)

| Kind | Nodes |
| --- | --- |
| Shapes | Field Box (corner radius), Field Sphere, Field Cylinder (edge radius), Field Cone, Field Torus, Field Capsule, Field Half Space |
| Combine | Field Boolean: union, subtract, intersect; seam sharp, round (fillet), chamfer or smooth, with a radius. Field Groove: panel lines along a guide field |
| Change | Field Transform (move, rotate, uniform scale), Field Mirror, Field Array, Field Radial Array, Field Shell, Field Offset, Field Surface Pattern (knurl, ripples, bumps) |
| Output | Field to Mesh: closed polygons with point `N` and prim `shape`, `shape_id` |

Every shape has a centre and a rotation (degrees about X, then Y, then Z), and its sizes in metres. Field Boolean
takes one field in **A** and any number in **B**; each B is combined with the result in turn, so every cutter
gets its own seam. With nothing in B it passes A through.

Field nodes have display and template flags like geometry nodes: the viewport and the Spreadsheet show a quick
64-cell mesh of the field (made once per change). Field to Mesh is where the final resolution is chosen.

### Field to Mesh

| Parameter | Meaning |
| --- | --- |
| Resolution | Cells along the longest side of the bounds (8 to 600). |
| Sharp edges | On: vertices go where the surfaces meet, so corners stay sharp. Off: everything is softly rounded. |
| Faces | Triangles (split on the diagonal closest to the surface; follows sharp edges best) or quads (half as many faces). |
| Bounds | Auto (the field's own box) or a box from Min to Max. A boxed mesh is clipped by the box and stays closed; its cut faces have `shape` = `bounds`. A half space needs a box. |

The output is closed, manifold and wound outward when every feature is at least about two cells across. Thinner
walls (a 1 mm shell at 2 mm cells) break into pieces: raise the resolution, or mesh a smaller box. A grid that
would need over 60 million samples near the surface is refused with a message.

### Decisions

| Decision | Why |
| --- | --- |
| Memory is a design limit, not an afterthought: the wire holds only the formula (kilobytes), meshing is narrow-band and chunked, previews are small and cached once per change. | Artists should never think about resolution while modeling, and a hero mesh must not need a workstation's RAM. Each phase's gate includes a memory number. |
| Build on `splatchar.model` instead of a second field engine. | It is tested (blind agent test, Blender head-to-head, 4090 benchmark). One engine means characters, hardware and props share every fix. |
| The wire carries the recipe; recipe node ids are graph node names. | Graph names are unique, so merging upstream recipes is safe, and the names are what `shape` shows on the mesh. |
| Field Transform wraps its input in a one-child union carrying the transform. | The recipe already supports transforms on operations (the GPU path too), so nothing new in the maths. |
| Only uniform scale. | Non-uniform scale breaks the distance property that meshing, offsets and shells rely on; use a shape's own sizes. |
| The narrow-band test uses the field's Lipschitz bound (`Recipe.lipschitz`) and a two-cell margin. | Round, chamfer and groove seams can overestimate distance a little; the bound keeps every surface block. |
| A field node's viewport form is its brick store, traced on the GPU in every view mode (no mesh); the Spreadsheet and node previews list one point per surface cell of its 96-cell quick store (P, N, shape, part, material, inside, scorch). | Display and template flags draw bricks; the mesher runs for export only (Field to Mesh). |

## For agents

```
create_node(type="field_box", name="hull", params={"size": [1.2, 0.6, 0.4], "corner_radius": 0.02})
create_node(type="field_cylinder", name="port", params={"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0]})
create_node(type="field_boolean", name="cut", params={"mode": "subtract", "seam": "round", "radius": 0.015})
connect(source="hull", output="field", target="cut", input="a")
connect(source="port", output="field", target="cut", input="b")
create_node(type="field_to_mesh", name="hull_mesh", params={"resolution": 160})
connect(source="cut", output="field", target="hull_mesh", input="field")
describe_geometry(node="hull_mesh")
```

## Feature names (Edit mode, M1)

Edit mode works on **named features**, never on indices, so a hand edit re-applies when anything upstream
changes. The contract (one spelling for every feature; `fields/features.py` writes and reads it):

| Feature | Name | Example |
| --- | --- | --- |
| Part | the shape's node id in the recipe (its owner) | `hull`, `pin_cut` |
| Face | owner + role: `+x -x +y -y +z -z` on boxes (in the shape's own frame); `+z -z` caps and `wall` on cylinders; `side` on cones; `surface` on spheres, capsules and tori | `hull.+z`, `pin.wall` |
| Edge | the two faces that meet there, sorted as text and joined by `\|` | `hull.+x\|hull.+z`, `hull.+z\|hull.-y`, `pin.+z\|pin.wall` (a rim) |
| Corner | a box's owner + its three signs, in x y z order | `hull.+x+y+z` |
| What an op made | the op's id is the owner: `hull_edit:3`, a loop cut's pieces `hull_edit:3-1`, `-2` | `hull_edit:1.+z` (the face an inset made) |

- **One spelling.** Edge names are always sorted (`hull.+z|hull.-y`, not `hull.-y|hull.+z`); a name in any other
  order does not resolve. `features.edge_name(a, b)` builds it.
- **Lineage.** When an op splits a part (a loop cut), the old names move to the piece that now carries them
  (`hull.+x` lives on the last piece). The op list keeps a rename table at cook time, so later ops still read
  `hull.+x`.
- **Geometric anchor.** Every op stores where its feature was (`anchor: {p, n}`). If the name is gone upstream
  (the part was renamed), the cook uses the feature of the same kind at the same place (within 2 % of the part's
  size and 5°) and shows the op as **moved**; nothing else ever guesses.
- **Red and blocked.** An op whose feature is gone, or whose edit no longer fits (an inset wider than its face),
  turns **red** with the reason and changes nothing; ops on what a red op made are **blocked by op N**; every
  other op keeps working. Repairs: rebind to the nearest feature, disable, move, remove, roll back from here,
  insert the next op at N (`field_edit_repair`).
- Shapes that are helpers (`:bounds`, ids holding `/`, half spaces, profiles) have no features.
- **Poly cages (M2).** A cage's faces carry their own names in the cage (`names`): a promoted primitive keeps its
  roles (`hull.+z`), faces an op makes are `hull.<op id>#k` and the group `hull.<op id>` names them all. Edges
  are the two faces joined by `|` (sorted); a corner is every face meeting there joined by `|` (three or more
  names), or the box corner name on a promoted box (`hull.+x+y+z`). Dissolves add rename entries, so later ops
  still find what they aimed at.

## Phase plan

One pull request per phase, merged automatically when CI is green, with screenshots after every phase that
changes the UI.

| Phase | What | Done when |
| --- | --- | --- |
| **F1 Fields in the graph** (built) | Field wire; shape, boolean, groove, transform, mirror, array, radial, shell, offset and pattern nodes; narrow-band dual contouring with `shape` per face; display/template flags and Spreadsheet on field nodes; docs and agent reference. | A rotated box keeps its corners within 1% of a cell, a round seam measures its radius, a filleted bore is closed with every bore face labelled by the cutter, and the narrow band samples under a fifth of the grid. |
| **F2 Profiles, details, greebles** (built) | Field Profile (extrude a drawn outline into a slab, with rounded edges, or revolve it like a lathe; concave outlines work); Field Curve (a round tube along every line: pipes, cables, and panel lines as the guide of a Field Groove); Field Copy to Points (a copy of a field on every point, sized by `pscale`, turned by `rot` or aligned to `N`, with a seeded random spin: greebles, rivet rows, bolt patterns; each copy is evaluated only near itself through a cached grid, so 200 or 20,000 copies cost one evaluation of the child, exact near every copy and never an overestimate far away); Field Lattice (gyroid, Schwarz P, cubic struts; endless, intersect it with a part for infill). Meshing got faster on the way: safeguarded false-position root finding, a closed-form vertex for flat cells, value culling in booleans, normals and triangle splits without extra field evaluations. Not built: quaternion `orient` (use `rot` or `N`) and emboss profiles (Field Surface Pattern and Field Groove cover them for now). | A pod hull with panel lines from curves, an infill lattice and 200 greebles cooks and meshes under 10 s at 256 cells. **Result:** 10.4 to 11.7 s on a 4-core cloud container (31 s before the speed work), 1.84M triangles; a speed limit checked strictly on the nightly machine. The 3 mm panel lines and 1 cm lattice walls are under two cells wide, so about 0.4% of edges are shared by four faces (two sheets through one cell); the mesh is still closed and consistently wound. F7 splits those cells. |
| **F3a Materials and physical parts** (built) | Field Material node (material from the structural library, now with oak, pine and solid steel; solid or shell; thickness; grain in the part's frame, 0 0 0 = its longest side). Tags ride through every boolean: Field to Mesh writes `part` and `material` on each face; the innermost Field Material wins. `field_to_physical` (Simulate > Make Physical Parts from Field) meshes each part on its own as a breakable of its material, with world grain; where parts overlap the stiffer material keeps the overlap (the steel tang carves its slot in the oak grip); touching parts are joined. Metal stays one rigid piece and shell parts are skipped until F3c. | A sword (steel blade and tang, oak grip, oak guard) becomes three breakables and two joints; faces carry their part and material; the grip's slot matches the tang. Measured on today's grain-stretched Voronoi wood fracture, 24 pieces per part: grip median splinter aspect 4.0 (by mass) with 99% within 15° of the grain, guard 3.9 and 100%. The shape numbers are at the gate's edge, but the pieces are flat-sided convex cells and bonds are as strong across the grain as along it: F3b adds anisotropic glue and fibrous crack fields. |
| **F3b Wood that splits along its grain** (built) | Structural materials get `cross_grain` (glue across the grain as a share of along it: oak 0.1, pine 0.08) and `fibre` (how much longer than wide splinters run: oak 8, pine 10; also stretches the noise on broken faces along the grain, so they show fibres). Bond strength per facet follows its normal against the grain: a face along the fibres splits at `cross_grain`, a face across them snaps at full strength and resists sliding 2.5 times more. Timber and every other material keep their old even glue. | A field-made oak post: median splinter aspect 5 or more by mass and at least 80% within 15° of the grain (measured 5.1 and 100% on the sword grip); struck end-on by a steel block, its first cracks are all along the grain (a timber post breaks across too). |
| **F3c-1 Metal that bends** (built) | A metal part thinner than a quarter of its width (or any part marked shell) becomes a metal shell on its own mid-surface: a grid in the plane of its two long axes, each point moved to the middle of the solid, thickness measured (a shell part's own thickness wins). New sheet materials `steel` and `spring_steel` (yield 1.2 GPa); `MetalSheet` takes `shape="mesh"` with points, triangles and held points. Shells are held where they meet other parts (a tang in its grip) and ignore contact with the solids they start inside. Mesh sheets run many small solver steps (6144 x 1 instead of 192 x 16): Gauss-Seidel passes carried bends along a long blade too slowly, so it was 16 to 75 times too soft. Parts under transforms now mesh where they sit. | A 0.72 m spring-steel blade (50 x 6 mm) held at the tang with gravity sideways swings to about twice its 4.2 mm beam-theory sag and rings at 9.6 Hz (theory 9.5 Hz); a blade through its wooden grip and guard stays within 2 mm at rest. |
| **F3c-2 Solids against shells** (built) | Solids touching a mesh shell move on inside the shell's small steps and feel each step's push at once. Their own solver still feels the push one sync step late, so the shell adds back what it has not felt yet (velocity, position, and the half step a steady force falls short). A point found inside a solid leaves no faster than the solid comes on, plus 0.5 m/s, instead of being fired off at depth / step. Plates (`shape="plate"`) keep their old contact. | A 1.8 kg block hitting a welded 3 mm steel plate at 4 m/s leaves at about 2.9 m/s (it left at 22 m/s once the shell was stiff, 8.9 m/s before); a 4 m/s bat on the sword blade swings the tip 25 cm and back without blowing up. Held shells move with their holder: a sheet's held points that start in (or within 3 cm of) a solid follow the heaviest such solid, which carries the sheet's mass (ForceBatch.added_mass) and takes its weight and the pushes it gives other solids; the solid's own steps ease from where the sheet last saw it to where its solver puts it, instead of jumping. Pieces of different solids whose hulls start overlapping (a grip's socket round its guard fills in when collided by its convex hull) no longer collide with each other. | A dropped sword falls as one piece at g (blade and wood within 3 mm of free fall after two frames, blade straight); before, the blade hung in the air and the grip and guard flew apart. **Gap:** the held sheet's twist on its holder is not handed back (a light grip under a long blade rocked unstably); joints holding the holder still carry it. |
| **F3c-3 Wood that burns** (built) | Structural materials carry how they burn: char rate (EN 1995-1-2: pine and timber 0.65 mm/min, oak 0.5), ignition near 300 C, and about 15 MJ/kg from their burning gases; stone, glass and metals never burn. Breakable pieces of such a material (a field part tagged oak or pine included) hand the gas solver their burn table with their shapes. The gas lights a piece once the air at its surface is as hot as its ignition point; a lit piece chars inwards at its rate, gives fuel into the air at its surface at the rate its charred wood would release (rho * H_c * char rate per square metre, in the gas solver's fuel units), and keeps that air at ember heat (950 K) so its gases light there; the combustion burns it into flame, soot and heat, which lights its neighbours. It burns until its char front reaches its middle. Scenes with burnable wood and a gas domain couple rigid to gas on their own. | A pine plank held over a match catches within 8 frames, chars about 10 microns a second (0.65 mm/min) and keeps a flame after the match goes out; a stone beside it never lights; a concrete plank in its place leaves no flame. Not yet: char weakening the glue and lightening the pieces (FS1), a burn speed control for shots that need hours in seconds, embers glowing in renders. |
| **F3 gate: the sword** (passes) | `tests/destruction/test_sword_gate.py` (nightly, about 6 minutes on a CPU): the field-modeled sword, held in a vise by its grip, a torch under the guard for half a second, a 1.8 kg block swung into the blade at 4 m/s. | The blade tip is pushed 24 cm, swings back past straight and rings down with no lasting stretch; all 8 oak pieces of grip and guard catch and keep a flame after the torch is out; the tang's held points never tear out. |
| **F3d Field to Hardware** (built) | `field_to_hardware` (Simulate > Make Cloth Hardware from Field): the field's surface as cloth hardware (Hardware, shape "mesh"), closed and outward, its origin at the attach point (middle of the back (+y), front, top, bottom, left or right side, the centre, or a point). The piece's cloth material is the rigid material holding most of its surface (steel, aluminium, titanium, wood; others count as plastic, with a note). The answer gives each triangle's look (Principled v2 names from look/) and a closed collision copy under a triangle budget (480 by default), made by meshing the field again more coarsely. It warns when a part is thinner than two cells. With no node it lists the field nodes. The piece stores both (new optional Hardware fields, agreed with the cloth thread): `points`/`triangles` are the collision copy the solver reads, `render_points`/`render_triangles` the fine mesh, `looks` and `face_look` (look index per render triangle) for renders and USD. | A slotted plate comes out watertight with its volume within 15%, its origin on its back face, and a closed collision copy under 480 triangles; a sword keeps steel and oak looks per triangle; the 6 mm blade at 9 mm cells is flagged. |
| **F3 Real materials on every part** | Any part of a model, a field node or a group of mesh faces, gets a real-world material from the Orrun FX library (steel, aluminium, oak, pine, glass, concrete, leather, ...), its form (solid or shell), thickness, **grain direction** (wood, and bedding for stone; set in the part's own frame so it turns with the part, defaulting to the part's long axis), and joints to its neighbours, as in [SIM_READY_MODELING.md](SIM_READY_MODELING.md) (approved, until now only a guide). Field Material node and a Material panel in the app (pick a part in the viewport or the Shapes list, choose a material, set thickness; the AI can suggest but the panel stands alone); tags ride on `shape` through every boolean, cut faces tagged as interiors; a wall-thickness measure from the field flags thin parts as shells. A new Physical Part node turns a tagged model into simulation objects, each material choosing its solver: brittle and splintering parts become breakables (destruction fracture and glue); wood breaks like wood: pieces are cut from the part's own field by **crack fields** (fibrous surfaces stretched along the grain, booleaned with the part and meshed by the narrow-band mesher), so splinters are long, curved and concave in the simulation itself, not flat Voronoi cuts with render-only roughness as today; the cut faces inherit the part's material and grain through `shape`; and new anisotropic glue makes bonds across the grain far weaker than along it (oak: about 10 times in tension), so cracks run and peel along the fibres instead of snapping across them, thin metal becomes a metal shell built from the part's own mid-surface (today's metal sheets are flat plates only), flammable parts become burning solids that feed fuel and heat into the smoke and fire solver from their surface and char as they burn (new: the gas solver has no burning solids yet), and joints (weld, bolt, pinned tang) become destruction joints between parts of different solvers. USD export and import carry the same tags. | **Sword gate:** a sword modeled with fields (steel blade and tang, oak handle and guard pinned to the tang) is struck against a post and then set alight: the blade bends and springs back (or keeps a set past yield) without breaking, the handle splinters under the blow into long fibres that follow the grain (pieces weighted by mass: median length at least 4 times their width, and at least 80% with their long axis within 15° of the grain; the cracks open along the grain before any break across it), the splinters and handle burn with flame and smoke for at least 3 s while the steel does not, and the tang stays joined to the guard throughout. Checked by numbers (blade tip deflection and residual bend, splinter shape and alignment, fuel burned per material, joint intact) and by a rendered contact sheet. |
| **F4 Live GPU view and direct editing** | Field nodes drawn in the viewport by sphere tracing the exact tree on the GPU, depth-composited with meshes and lit like Lit mode, at full frame rate; slider drags update the GPU program's numbers only; viewport handles for sizes, rotation and seam radius (drag the fillet itself); click the surface to select the node that made it (owner tracking); the gestures (pull, bevel, cut, loop cut) as viewport tools; a Shapes list (solo, hide, reorder). UI monkey test covers the new tools. | Editing a 50-shape part stays at 60 fps on the 4090 and 30 fps on a laptop GPU. |
| **F5 Splat output** | Field to Splats node on top of the crease-aware surfel export (`model_to_splats`): colour and roughness per `shape`, splats written for the splat pipeline and the renderer. | A filleted part renders as splats with edges as sharp as the mesh at the same pixel size. |
| **F6 Clean topology** (built, see "F6" below) | Well-made quad meshes from a field, for animation, UVs and hand editing, not a dense triangle soup. A cross field (the directions quads should follow) comes from the field itself: exact principal curvature directions from its second derivatives, snapped to sharp edges and to the boundaries between `shape` regions, which the field knows exactly. Quads are then laid out along that cross field (field-aligned parametrisation, after Instant Meshes, BSD-3, and QuadriFlow, MIT; our own code, checked against theirs as a baseline), vertices are projected back onto the exact surface, and sharp edges and seams become edge loops. Controls: target face count or edge length, density by curvature, loops kept around chosen shapes (holes, bolts). UV seams placed on sharp edges and shape boundaries, then unwrapped. | On the gate set (filleted hull with bores, L bracket with chamfers, pod hatch with panel lines, a revolved knob): at least 95% quads and 90% of vertices with four edges; at least 98% of every sharp edge's length lies on mesh edges; distance to the true surface under 0.2% of the part's size (95th percentile); 95% of quad corners between 60° and 120°; no flipped or degenerate faces; UV stretch within 10% for 95% of the area; and a 5,000-quad result from a 400-cell field in under 30 s using under 2 GB. Blender's QuadriFlow remesher and Instant Meshes run on the same set as references. |
| **F6b Regular quads** | F6 kept, made as regular as QuadriFlow on smooth and flat areas: singularities placed on caps and round bores, whole-number edge counts between parallel creases, 3/5 pairs cancelled off creases (see "F6" below). | Valence 4 at least 97% on all four gate parts (knob 96%); no 3/5 pair on a flat face; a full loop round every bore; one singular point at most at a cap centre; corners 60-120 at 98%; no triangles; F6's sharp, distance, flip, closedness and time lines kept. |
| **F7 Scale and quality** | Narrow-band meshing on the GPU (Warp, reusing `model/gpu.py`); adaptive cells (fewer faces on flat areas); split vertices in cells crossed twice (thin walls); mesh to field (import a model and keep editing it with fields); crack fields for glass (curved conchoidal shards), concrete and stone, and shards colliding by their own fields instead of convex hulls. | Hero mesh at 1024 effective cells under 5 s on the 4090 in under 4 GB of GPU memory; cloth drapes over a field with no mesh in between. |

### Fields and the brick store (unified field U1)

The unified material field ([UNIFIED_FIELD.md](UNIFIED_FIELD.md)) stores each object as a brick store
(`orrunfx.unified.bricks`): a sparse tree of 8 x 8 x 8-cell bricks with the distance, surface tiles (colour,
roughness, metal, normals) and custom channels. A field model goes in with `BrickStore.from_field(model, cell)`
(its own Lipschitz bound decides which bricks it may skip), and a brick store answers the field interface
(`distance`, `gradient`, `bounds`; `lipschitz` is a number on it), so the narrow-band mesher and anything else that takes a field
model reads it as one. The hard-surface edges and corners a field model makes stay sharp in the store: the cells
an edge passes through keep 2 or 3 planes (found from the model's gradient, about 10 bytes a cell), where plain
8-bit corners would round them off within a cell. The Field Views node makes one from any field and hands on a
view of it (U2, `unified.views`: the dual contouring mesh with those edges kept sharp, splats, particles or
strands); the Field Quad Remesh node turns it into clean quads (F6, below). Because U1 is the direction, F5 (splat output), F7 (scale and quality: mesh to field, adaptive
cells) and F8 (sculpting) are on hold until they can build on the brick store instead of beside it: F8's sculpt
layers are the store's `offset` layers (a signed displacement in the object's bricks, with opacity, tags and an
optional bone frame), its "finer bricks only where detail was brushed" is the store's levels, and F7's "mesh to
field" is the store's mesh import (`unified.materials.import_parts`, an approximate distance until an exact mesh
distance is in the core).

### Field sculpting (F8)

Organic detail (creatures, faces, rock, worn edges) is sculpted in Orrun FX on fields, not in Blender and
imported. A sculpt is clay that sits beside the exact hard-surface nodes in the same graph.

| Phase | What | Gate |
| --- | --- | --- |
| **F8 Field sculpting** | A Sculpt node holds layers of clay stored as a sparse field: small bricks of voxels only near the surface, finer bricks only where detail was brushed (an 8 x 8 x 8 tile tree, the same layout as the thin band in FS2), so pores cost memory only where there are pores. Brushes: add, carve, smooth, crease, inflate, pinch, flatten, grab and snake hook, with stamps and alpha textures, falloff curves, spacing, lazy mouse. Pen pressure and tilt (tablet events) drive radius and strength. Symmetry across any plane or radially. Layers: each stroke goes on a layer with its own strength slider, mask, blend (add, carve, replace) and on/off, and layers combine with the same seams as Field Boolean. **Bold part:** a layer can be sculpted *onto* any field node, exact or sculpted, and is stored relative to that surface (offset along its normal in its own frame), so changing the box, the fillet radius or the creature's base shape later keeps the sculpt attached instead of breaking it. Brushes run on the GPU (Warp) and the viewport shows strokes live through the F4 sphere tracer. Undo per stroke stores only the bricks it touched. Outputs are the same as every field: narrow-band mesh, clean quads (F6), splats (F5), material and grain tags per layer (F3). | A scripted session replays 2,000 recorded strokes (a creature head with skin folds, scales and pores, plus a carved armour plate made from exact nodes): peak memory under 1.5 GB with detail down to 0.2 mm where brushed; each brush dab under 10 ms on the 4090 and under 33 ms on a laptop GPU; symmetric strokes match their mirror within 0.5 voxel; undoing all 2,000 strokes returns the start field exactly; changing the base shape's size keeps every stroke attached within 0.5 voxel; mesh, quads and splats agree with the sculpt within one voxel. UI monkey test covers every brush, layer action and pressure input. |

### Fields in simulation (FS1 to FS6)

Fields can change during a shot in ways polygons cannot. Two rules keep memory small:

- **Exact edits stay formulas.** A dent, a bullet hole, a sword cut or a scorch is a small recipe node added at
  a time (a few hundred bytes each), so a thousand of them cost almost nothing and stay exact at any resolution.
- **Free-form change lives in a thin band.** Melting, erosion and growth change the surface in ways no formula
  describes. They are stored as a sparse correction on top of the formula, only in 8 x 8 x 8 tiles within a few
  cells of the surface (the same tile layout as the smoke solver and OpenVDB). Memory follows the surface that
  changed, never the volume.

Order: FS1 and FS2 come right after F3 (they need its materials), the rest after F4.
Tora chose (Dec 13) to build the F4 viewport tools before FS2.

**FS2 (built so far): melting.** The thin band is `splatchar.model.band.BandStore`: a distance correction in
8 x 8 x 8 vertex tiles (7 cells each, border vertices shared and kept equal), 0 outside every tile, read through a
`band` recipe node over the exact formula. `fields/melt.py` moves the surface in at the speed the heat can melt
the part, v = q / (rho (c (T_melt - T_start) + L)), as a level set (d_t = v |grad d|, the jet heating each face by
its projected area, the whole heated column carrying the recession so a pit keeps going). Each band vertex owns
one cell; the volume it gives up leaves as liquid drops of the same mass. Materials gained melting point, specific
heat and latent heat (steel, cast iron, aluminium, titanium; wood burns instead). The **Field Melt** node holds
torches (at, direction, power, radius, start, end), runs them one frame at a time (jumping to a frame gives what
playing does) and outputs the banded field plus a drops point cloud (mass, birth, temperature); commands
`field_torch` and `field_melt_report`. Measured (tests/core/test_field_melt.py): melted mass = energy / energy
per kg within 0.3%; solid lost (1 mm grid count) = liquid made within 0.6%; a 1 m bar at 2 mm cells under a
minute of torch keeps a band of a few hundred KB.

**FS2 erosion.** The same band, driven by a water jet's stagnation pressure: wear speed = erodibility x
(pressure - critical pressure), new on the structural materials (sandstone added; brick, concrete, stone; a look
calibration: a 20 m/s jet cuts sandstone at about a millimetre a second, granite fifty times slower). The
**Field Erode** node holds jets (at, direction, speed, radius, start, end, and at_end to sweep the nozzle) and
outputs the worn field plus sediment grains of the same mass; command `field_jet`. Only vertices within reach of
the deepest front so far are touched, so a deep pit keeps a thin band. Measured: a jet swept diagonally across
sandstone cuts a groove centred on its path (within 4 mm) and nothing past its ends; grains weigh what the stone
lost (within 5% on a 1 mm count); sandstone wears over 20 times faster than granite. The live view traces the band
too: its tiles go to the GPU as two 3D textures (an index box of tile slots and an atlas of 8 x 8 x 8 tiles) and
the shader samples them trilinearly (one band per traced field).

**FS2 follow-ups: liquid, fire, acid.**
- *Melted metal pours into the fluid solver.* Field Melt's new **Liquid until** (s) makes its drops output hold
  every drop up to that time on every frame, each with its birth time (its own run, so the field on screen is not
  reset). The new **Liquid From Points** node (`fluid_emitter`) turns points with mass and birth into a fluid
  whose particles enter the SPH solver at their birth times: each drop adds its mass to a running total and a
  particle is born each time the total passes one particle's mass, so the liquid equals the melt within half a
  particle; a drop worth several particles spreads them a spacing apart; a particle that would be born on a live
  one moves to the nearest free spot (or waits a frame). The solver keeps buffers for every particle the run will
  have and launches over the live ones; a frame with births asks the scheduler to record its frame graph again.
  For that run part-drops wait between frames instead of leaving as one small drop per tile per frame (the
  drops-so-far output keeps its old behaviour). Command
  `field_pour(node, seconds)` wires it up. Measured: 20 g of steel melted by a 10 kW torch becomes 20 g of
  liquid (within 0.2%) that pours in over the burn and lands on the tank floor.
- *Fire melts parts.* `GasHeat` reads the gas solver's temperature next to the wall (the hottest voxel within one
  voxel) and heats it by convection plus the flame's radiation, q = h (T_gas - T_wall) + e sigma (T_gas^4 -
  T_wall^4), h = 25 W/m^2 K and e = 0.1 (a flame tens of cm thick is optically thin; the solver's hottest gas
  then gives about 0.27 MW/m^2, a jet fire's flux). Sources without a direction (gas, an acid bath) heat every
  vertex of the band from the surface point over it, one cell out, so a pit keeps going as under a torch.
  `field_heat_from_sim(node, seconds, every)` simulates a private copy of the scene and writes the gas
  temperature around the part, averaged over each window, as `gas` heat entries (integer voxels, whole kelvin).
  Measured: under a 1,200 K layer an aluminium plate goes down at front_speed(q) (within 0.3 mm over 160 s)
  and the plate outside the gas does not move; a 1 s fire from the gas solver melts an aluminium plate above it.
- *Acid.* Materials gained `acid_rate` (m/s at strength 1; a look calibration with steel at about a millimetre
  a minute; aluminium and iron fastest, cement paste next, sandstone and brick slowly, granite and titanium
  barely, glass and wood not at all). Field Erode takes `acid` sprays (a spot like a jet, with strength 0..1,
  sweepable) and `acid_bath` entries (everything below a level, optionally inside a box). Dissolved material
  makes no drops or grains. Command `field_acid`. Measured: a bath eats every wetted face by acid_rate x
  strength x time and nothing above the level; sprayed for 8 s, aluminium goes deeper than steel, steel
  goes its acid_rate x time (within 15%), and titanium barely marks.
- Not yet: the fluid solver holds one liquid (a melt and a water tank cannot share a scene), and eroded grains
  stay points (no sediment solver). Cooling and freezing came with FS3.

**FS3 (built): welds, hardening, ice, morphs** (`fields/fuse.py`, tests/core/test_field_fuse.py).
- *Welds.* **Field Weld** (`field_weld`, inputs A and B, time-dependent) joins two parts by a round seam (exact
  circular fillet) of radius s x min(2 sqrt(alpha t), half the thinner part's thickness): alpha = k / (rho c) of
  the softer metal, t the time since they touched, s a smoothstep of the contact temperature from 0.6 of the
  melting point (forge welding starts) to the melting point. The contact temperature is the effusivity-weighted
  mean of the two parts' temperatures (e = sqrt(k rho c)). The parts are taken to stay at their temperatures
  while they touch (no weld pool). Materials gained `conductivity` [W/(m K)]. Measured: two 2 cm steel plates in
  a T, 0.5 mm apart, at 1,500 K for 2 s mesh as one closed piece whose seam lies on its circle within one cell;
  at 600 K the gap stays open.
- *Hot liquid cools and sets.* A Fluid Block or Liquid From Points with **Hardens as** (a metal, or ice for
  water) and a **Temperature** carries enthalpy per particle in the SPH solver (latent heat holds it at the
  melting point while it freezes). Heat moves between particles by Cleary and Monaghan's SPH conduction; a
  particle short of neighbours (walls count as full) is open to the air by its share of a flat surface's
  shortfall and loses heat by convection and radiation there; particles on the floor and walls lose it by
  contact (W/(m^2 K), walls at the air temperature). A particle that has given up half its latent heat is solid
  and stays where it set, a wall for the liquid still moving. Measured: a 12 mm aluminium pool on a 600 W/(m^2 K)
  floor (Biot 0.04) is half set at the lumped energy balance's time within 10%, and its latent heat is gone at
  t1 + t2 within 10% of L.
- *Set liquid becomes a part.* **Field From Liquid** (`field_harden`) turns frozen particles (wired points with
  mass and `frozen` time, or the rows `field_harden_from_sim(node, seconds)` writes after simulating a private
  copy of the shot) into a solid part frame by frame: the particles are spread on a grid (cubic spline, two
  spacings) and the surface is placed where the solid holds exactly the mass at the solid's density, so metal
  shrinks as it sets (liquid aluminium 2,375 kg/m^3 to 2,700). Stored in the same band tiles. Measured: volume
  within 1% of mass / density, one closed piece.
- *Ice.* **Field Ice** (`field_ice`, optional water input) coats a part colder than 0 C in ice as thick as the
  one-phase Stefan solution gives (s = 2 lambda sqrt(alpha_ice t), lambda e^lambda^2 erf lambda = Ste / sqrt(pi)),
  or a set thickness; wired water points cap it at their mass over the area they wet (Gaussian spread). The coat
  is the part's distance moved out by the local thickness, kept in band tiles over an offset of the part; its
  faces belong to a shape of its own (recipe `band` gained `owner`) tagged with the new material `ice` (look
  `ice`). Measured: a 12.9 mm coat (10 min at -20 C) on a statue of a rounded plinth, a ball and a ring follows
  the statue's surface within 0.12 mm at 2 mm band cells.
- *Morphs.* **Field Morph** (`field_morph`, key Amount to animate) is the new recipe kind `morph`:
  (1 - t) a + t b - shift, with shift found by bisection on a grid so the volume is (1 - t) V_a + t V_b.
  Measured: ball to bar and ball to cube within 0.05% of the volume at t = 0.25, 0.5, 0.75 (up to 15% off
  without keeping it). The live field view falls back to the mesh for morphs (no GPU op yet).
- Not yet: welds from the simulation's own contacts and temperatures (today the node is told when and how hot),
  the liquid setting against field parts as moulds (FS4 colliders: built, below), and frozen particles giving their shape to
  the field while the shot plays (the command bakes it).

**FS4 (built): fields as colliders** (`fields/collider.py`, `solvers/field_collider.py`, `coupling/field_sdf.py`,
tests/core/test_field_collider.py).
- A **Field Collider** scene object (Simulate > Use Field As Collider on the selected field node, or the command
  `field_collider(node, part, cell, thickness, friction, temperature, position)`) names a graph node (and
  optionally one Field Material part). Liquid, smoke and cloth collide with it by default (rules field -> fluid,
  gas, cloth, one way, unless the scene sets its own); cloth then uses the VBD backend (ZOZO does not read
  fields yet). It is placed by `position`/`rotation` or animated by `keys` like an animated box.
- The part's signed distance is sampled once into a sparse NanoVDB volume (`wp.Volume`, 8^3-voxel tiles: a
  band of `max(3 cells, 2 x thickness)` round the surface plus every tile inside; default cell = longest side /
  256), filled on the device by the recipe's compiled program, or from the CPU recipe in fixed 2x2x2-tile groups
  for kinds the program lacks (damage, bands). Consumers make one trilinear lookup per point and part
  (`field_query`: distance + gradient; a cheaper distance-only read first rejects points that are clear), so
  there is no mesh and no BVH, and a 200-cutter part costs what a box costs.
- **Changes while the shot plays.** The node is read again at every frame. When only root damage changed (holes
  and dents added or taken away), only the tile groups round those edits are refilled; anything else samples
  the part again into a new volume. Cloth that slept on the part wakes when it changes.
- **Liquid** (`k_field_push`): particles kept `radius + thickness` out, leaving with the part's velocity and a
  Coulomb slide. **Moulds:** a part with a `temperature` takes heat from liquid within half a spacing of its
  skin at the fluid's wall contact coefficient (`contact`), as the tank walls do, so poured metal sets against
  a field mould. **Smoke** (`gas_rasterize_fields`): cells whose centre is inside are solid, faces take the part's
  velocity. **Cloth** (`k_field_push_free`): every free vertex is pushed out to its own radius + thickness after
  each substep.
- Measured (4-core CPU container): a 200-cutter slab sampled at 3 mm; water resting on it never goes inside by
  more than half the 4 mm skin; per fluid step the field costs 0.37 ms against 1.74 ms for the same part as a
  triangle mesh collider (3,000 particles at rest on it); a 6 cm bullet hole that appears at frame 6 lets the
  water through: frame 6 is simulated with it open (one local refill, no full resample); 4 mm cells on a 200-hole plate
  read the exact distance to a quarter cell at 98% of band points (within a cell at the sharp rims).
- Not yet: rigid bodies against fields (the Newton solver needs an SDF shape: next), ZOZO cloth, welds from the
  simulation's own contacts, field moulds that warm up (their temperature is fixed).

**FS5 (built): inner structure** (`fields/inside.py`, node **Field Inside**, tests/core/test_field_inside.py,
tests/destruction/test_rebar_hang.py).
- **Patterns** (`rings`, `layers`) ride on the part's tag (wire Field Inside after a Field Material): a number
  that grows by one per ring (distance from the pith line / ring width) or layer (distance along the bedding
  normal / thickness). The spec is kept in the frame of the node's input, so a Field Transform after it moves
  the rings with the log. Field to Mesh gives every point an `inside` value: faces a cut made belong to the
  cutter's shape, but their points lie in the part, so a saw cut shows the log's rings. Field to Physical puts
  the pattern on the Breakable (`inside`, JSON in its own frame); its broken faces carry the value per point in
  the viewport (Solid: pale wood with darker latewood bands at the end of every ring) and in USD
  (`primvars:inside`, vertex), so a renderer's inside shader can draw rings.
- **Rings guide cracks.** Wood with rings is cut on a polar seed grid round the pith: neighbours in a band are
  split by planes through the pith (radial checks), neighbouring bands by planes that fall on whole rings
  (ring shakes), slices along the pith snap it across. Glue on a radial split holds 0.8 of the cross-grain
  strength, on a ring boundary 0.6 (look calibration, not measured).
- **Structure** is real geometry in the recipe. `ribs`: the part minus (the part shrunk by the wall, minus a
  row of rib slabs along the axis), the part's tag moved up so it owns the ribs; spacing 0 = a hollow chamber.
  `rebar`: bars on a grid across the part at the given spacing, each kept under its concrete cover over its
  whole length (a round column drops its corner bars), cast in (the part minus the bars, then the bars), each
  bar its own steel part. `core`: one bar of its own material along the middle, flush with the ends, so a cut
  cable end shows the core. Field to Physical meshes bars as exact prisms (however thin) and joins each to the
  concrete with a `fixed` joint whose strength is the fib Model Code 2010 bond of ribbed bars (2.5 sqrt(f_ck):
  13.7 MPa for C30) over the bar's surface, with a bond point every half piece, so every piece a bar runs through
  hangs on it.
- Gates: a log broken in two shows every ring on its split faces, each ring line within one cell of the ring
  field; a 1.2 m beam with four 16 mm bars cast into walls, its concrete glue broken, keeps 96% of its mass in
  place after a second (0% with no bond); a hull cut open shows 9 ribs, each within one cell of its place.
- Not yet: field meshes in the viewport do not draw the `inside` stripes (broken pieces do), layers do not
  change how stone breaks beyond its bedding grain, stirrups and bent bars, bars that bend or yield (they are
  rigid bodies), melting through a core.

**FS6 (built): growth** (`fields/grow.py`, node **Field Grow**, command `field_grow`, tests/core/test_field_grow.py).
- **One layer per growth**, in the order listed (rust always lowest: it grows out of the steel). Each layer is a
  `band` recipe node over the part's exact formula (its outer surface), owned by a speck shape tagged with the
  layer's material (`rust`, `ice`, `frost`, `moss`, `salt`, `quartz`, all new structural materials with looks),
  minus the layer under it. So Field to Physical makes each layer a part of its own (it adds its mass) and the
  colliders read the grown shape. Rust also eats the steel back through a band of its own.
- **Stateless in time.** The thickness at each band vertex is a closed formula of the shot time, the conditions
  and the surface under it (normal, the material of the part there); nothing is carried from frame to frame, so a
  jump to a frame gives what playing does, and the tiles' content id is the same on every machine (tested in a
  fresh process). The surface under each band vertex (distance, normal, material) is cached on the field, so
  playback only redoes the formulas.
- **Rates.** Rust: ISO 9224:2012 loss = r_corr t^0.523 with r_corr from the ISO 9223:2012 corrosivity of the air
  (node Corrosivity C1 to CX) times the material's `rust_rate` (1 for steel and cast iron, 0 for the rest); the
  rust stands at 3x the steel's volume (2 to 4 measured), its density keeps the iron (FeOOH / Fe). Ice: ISO
  12494:2017 accretion, w V cos(wind angle) reaching a face, no more freezing than h (273.15 - T) / L (wet,
  heat-limited growth); faces turned away get none; warm or dry air gives none. Frost: deposition h_m (rho_v,air -
  rho_v,ice(T_part)) with Chilton-Colburn h_m and Murphy and Koop (2005) vapour pressures, at 200 kg/m^3. Moss:
  damp (70%+) air above freezing, on wood, stone, brick and concrete, thicker on faces turned up (rate and cap are
  look calibrations). Crystals: salt cubes or quartz prisms with pointed caps from seed points (wired in, listed
  or scattered by a seed), a cluster per seed, length growing at `rate`. Any kind takes `rate` (m/s) by hand and
  `time_scale` (world seconds per shot second, 3.15e7 = a year a second).
- Gates (all met): ice at 5 mm a minute is 5 mm within 10% on every face after a minute (coat mass within 2% of
  the rounded-box offset); rust only on steel-tagged parts (the oak handle next to it untouched) and the rust
  mass over the steel eaten = FeOOH / Fe within 5%; a quartz cluster of 20 crystals keeps every stored tile
  within the band of the new surface; frames repeatable and order-free.
- Not yet: growth that reads the scene (ice from the fluid solver's spray, frost from a gas temperature field,
  shade from the lights), icicles (gravity-fed drips), salt crust from drying brine, live GPU view of more than
  one band (a grown part shows its mesh).

**F6 (built): clean quads from the brick store** (`unified/quadmesh.py`, node **Field Quad Remesh**,
tests/unified/test_quadmesh.py, `python -m orrunfx.unified.quadmesh` writes docs/unified/f6/gate.json).
- Input: a U1 brick store (and the exact field when there is one). Level-0 dual contouring gives the dense
  surface; creases come from the store's sharp-edge planes (two planes more than 35 degrees apart; a corner needs
  three independent ones), with a dihedral fallback where a cell has no planes.
- Cross field: one global smoothest 4-direction field (a sparse complex solve, creases as fixed directions,
  pulled towards principal curvature where it is strong), polished by a few Instant-Meshes-style sweeps. Quad
  size: a conformal scale field (the harmonic partner of the cross field's angle), so rings of quads round a
  revolve keep their count instead of growing a seam of 3/5 vertices; `conformal` 0 turns it off.
- Positions: 4-PoSy lattice on a cluster hierarchy, coarse to fine, crease vertices held on lattice lines through
  the crease; the sweep runs as a Warp kernel (CPU here, same float64 order as the numpy reference, tested equal).
- Extraction and cleanup: lattice graph, faces by angular walk, doublets and odd faces merged, leftover triangles
  paired by walking quad strips to each other, flipped and needle faces collapsed, then tangential relaxation with
  Newton projection onto the exact surface and crease snapping. Layout `auto` uses half the vertices and one
  subdivision step (all quads, valence 96-97%) unless two creases run closer than two edges (panel lines,
  chamfers), where subdivision would cut across them; `regular` and `fine` force either.
- UVs: seams on sharp edges and shape boundaries, LSCM then ARAP per chart, charts split when stretch is over 10%,
  shelf packing that turns charts but never mirrors them.
- Output geometry: quads (a triangle where one is left), point `N`, point group `crease`, prim `shape`, vertex
  `uv`, prim `chart`.

Gate (4-CPU cloud box, no GPU, 400 cells, about 5,000 faces; all pass):

| Part | Quads | Valence 4 | Sharp length on edges | Distance p95 | Corners 60-120 | Flipped / degenerate / open edges | UV stretch ok | Store + remesh | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hull with bores | 100.0% | 96.0% | 100.0% | 0.11% | 96.4% | 0 / 0 / 0 | 100.0% | 8.5 + 4.3 s | 841 MB |
| L bracket, chamfers | 99.7% | 95.4% | 99.9% | 0.05% | 97.4% | 0 / 0 / 0 | 99.9% | 12.4 + 7.6 s | 893 MB |
| Pod hatch, panel lines | 99.2% | 96.2% | 98.7% | 0.14% | 98.5% | 0 / 0 / 0 | 100.0% | 14.3 + 8.7 s | 944 MB |
| Revolved knob | 100.0% | 97.6% | 99.6% | 0.02% | 96.9% | 0 / 0 / 0 | 100.0% | 17.0 + 5.6 s | 891 MB |

Measured after U2 merged with U1's fixed sharp-edge planes: the knob no longer shows false thin features, so it
takes the subdivided layout too (valence 4 93.6% -> 97.6%). Corner cells next to a corner can carry three planes,
so each cluster of corner vertices keeps one (the tip). The subdivided layout is used only when its coarse layout
has about 1,000 faces or more (coarser, it missed a box corner). Faces that fold back on themselves are dropped,
strip pairing never doubles an edge, and UV seams also run where faces fold more than the crease angle (a coarse
mesh can cut across a crease instead of following it).

Seconds vary by about 20% between runs on this shared box. The 30 s line is for the remesh from a 400-cell
field (4-9 s); building the U1 store from the exact field first takes another 8-17 s (13-23 s together), which is U1's to speed up. The slow test checks the remesh with `assert_fast` (strict on nightly runs).
A closed surface (no open or doubled edges) is now part of the gate: the first judge sheets showed a small hole on
the hull, from face walks that cross themselves at a lattice twist; cleanup now cuts those into simple loops.

References on the same dense surface at 5,000 faces (`docs/unified/f6/references.py`, references.json; dev only,
needs `pynanoinstantmeshes` and `bpy`, not shipped):
- Instant Meshes (pure quad mode): more regular (valence 4 at 97-99%, corners 98-99.5%) in about 3 s, but it
  loses sharp edges (bracket 82%, hatch 39%, knob 82% of their length on edges), misses the distance line on
  three parts (0.26-0.65%) and flips 26 faces on the hatch.
- Blender QuadriFlow (sharp edges marked at 35 degrees, vertices closer than 1e-4 merged first, which Blender
  requires): hull 99.3% valence 4, 0.09% distance, 21 s; hatch 99.2% valence but 89% sharp and 3 flipped;
  it refuses the bracket (not manifold after the merge) and fails on the knob.
- So F6 is the only one that passes the gate on all four; the references are more regular on valence. Gaps: the
  lattice size is not snapped to the spans between creases (QuadriFlow's integer step), so a flat face whose
  length is not a whole number of edges gets a 3/5 pair; and a coarse field (under about 6 cells an edge) loosens
  every line (tests at 200 cells hold looser guards). The knob is at 26 s of the 30 s budget here; GPU sweeps are
  the next speed step.

Judge round on the comparison sheets (2026-12-14, owner asleep, three judges: artist, geometry researcher,
pipeline lead; sheets and numbers in project files orrun-fx/judges/2026-12-14/f6-quads/): two of three said ship
F6 as it is, with regularity as the next phase; the artist would hold it for a short regularity pass. Taken: ship,
then **F6b Regular quads** with this gate on the same four parts at 400 cells: valence 4 at least 97% (knob 96%);
no 3/5 pair on a flat face and at most 2 irregular vertices in any disc of 4 edges on flat faces and caps; a full
concentric loop round every bore with no valence 6+ within 2 rings; at most one singular point at a circular
cap's centre (four at most per cap); corners 60-120 at 98%; no leftover triangles; sharp length, distance,
flips and closedness no worse than F6; no part over 1.15 times its F6 time. Their ranked methods: singularity
placement on caps and bores (merge close same-sign singularities), integer spans between parallel creases (round
the edge count between creases by adjusting the size field), then pair cancellation of 3/5 pairs off creases; a
full QuadriFlow-style min-cost flow only if those stall. Hot spots: knob cap centre, bracket hole ring and joint,
hull bores and flat sides, hatch panel-line crossing.

**F4 (built so far, in Solid shading):**
- **Field view** (`app/field_store.py`; was the live recipe trace, replaced Dec 14 so no field is ever meshed for
  the view). The displayed field node, and every template-flagged one, is baked into a U1 brick store (a quick
  bake of 96 cells across without edge planes at once and on every handle-drag frame, then the full bake of 256
  cells with sharp-edge planes on its own thread) and the store is packed into three textures: every brick of
  every level as a 9 x 9 x 9 slot of 8-bit distances (`BrickStore.apron`: the 9th corner from the neighbour or the
  coarser level, so hardware trilinear reads a cell as the store does), a per-level index of slots, and the
  level-0 sharp-edge records. One GLSL shader marches each pixel of the bricks' box (finest level with a brick at
  the point; coarser levels give a safe clamped step), bisects the sign change, takes the normal from a
  tetrahedron of samples and writes the true depth. The same march draws Solid, Heatmap, Color and Debug; Wire
  (brick-grid lines about 16 across, sharp creases where edge planes meet, outlines, on up to 4 layers); X-ray
  (every layer, see-through); and Lit (the film's key light, sky and shadow map, and the shadow map's depth pass).
  Picking and the groom skin march the same bricks on the CPU (`ray_hit`). The mesher (`fields/mesh.py`) runs only
  for export: Field to Mesh, Blender, USD. Rendered is Orrun Render's Warp view (FR5). Tests: the packed textures
  read like the store; the traced pixels match the CPU march (IoU > 0.97); with the mesher patched to raise,
  every view mode draws cage, surface pattern, damage and scatter recipes. Still to do: per-part material
  colours in Solid (the old mesh coloured faces by Field Material) and the Inside rings on cut faces.
- **Handles** for every field shape, in the shape's own turned frame: sizes, lengths, radii, the
  half-space offset, and the fillets (a box's corner radius, a cylinder's rim radius: drag the dot down
  the side).
- **Click to select:** a Select click on the field names the shape node that made that surface (traced
  exactly on the CPU) and shows its handles.
- **Gestures** (`fields/gestures.py`). Each is a viewport tool (Ctrl K: Field pull / bevel / slot /
  loop cut tool), an agent command (`field_pull`, `field_bevel`, `field_slot`, `field_loopcut`) and one undo
  step, and each changes ordinary graph nodes:
  - Pull resizes the shape that owns the face, and its opposite face stays put. On a cutter, the cut
    shrinks.
  - Bevel sets the seam of the Field Boolean that joins two shapes, or a box's or cylinder's own corner
    radius. Its profile (round, chamfer or smooth; Ctrl K "Bevel profile", or C while Bevel or Bevel Edge
    is on) goes with every drag. A box or a cylinder bevels all its own edges, round or flat; one from an older scene can
    only round them all, so there a chamfer takes just that edge (a Field Edge Bevel, as Bevel Edge makes).
  - Slot adds a cutter shaped like a ball end mill's cut (a box with round ends and a round bottom) to the
    subtract, or a new subtract after the node.
  - Loop Cut splits a sharp box into two joined boxes.

**F4b BoxCutter / MESHmachine parity (Tora, Dec 13; right after F4).** Only the real tools are built. Anything
fields give for free is left out: fuse, unfuse, refuse, change width, unchamfer, unbevel, boolean cleanup,
stashes, normal transfer, symmetrize (the Mirror node is exact) and edge flow. Every fillet and seam stays a
live number, so there is nothing to repair. The scope:
- **Draw Cut** (built): `field_draw_cut` and the Draw Cut tool. Drag a box (corner to corner), a circle or
  n-gon (centre to rim), or a lasso on a face. The drawing plane lines up with the axes of the shape that made
  the face, and the outline snaps to a grid on the face. In the view the cut then stays live (see "Live cutter"
  below); the command makes it in one go. The outline is used in one of these modes:
  - cut: a pocket, exactly the depth deep;
  - join: a boss;
  - slice: cut, and keep the piece as its own node;
  - inset: a panel line along the outline (Field Groove);
  - make: a new part, wired to nothing.

  The outline is a new Field Outline node, so it stays editable, and its size shows while you drag. BoxCutter's
  knife mode is left out: it only adds topology, and fields have none.
- **Live cutter** (built, `app/cut_mode.py` over `fields/live_cut.py`; plan and gates in docs/plans/live-cutter.md).
  After the drag the real cut shows and follows the mouse, with its sharp edges as soon as the mouse rests. One undo
  step on confirm. One Field Outline node (version 2) holds the whole cutter.

  | Key | While the cut is live |
  |---|---|
  | mouse | what was picked last: the depth, or a size, place or turn (Shift fine, Ctrl whole millimetres). Pull the depth up past the face and the box rises as a block; push it back in and it cuts |
  | X, J, A | cut / slice / inset, join, make |
  | B, Q, C | corners, floor bevel, round or flat |
  | T, V, wheel | wall only, copies in a line or a ring, how many |
  | 1, 2 | mirror across the part's middle |
  | R, G, E | turn, move, depth again |
  | O (or E twice) | raise only the cutter's top, to clear what stands above the face |
  | Z | raise or sink the whole cutter |
  | L | on a cutter pulled back up: the one before it |
  | Tab | pause, to look round |
  | click, Enter, Space | done; Space before any depth is set cuts right through |
  | Esc, right click | give up |

  While dragging the shape: C the next shape, X J A the mode, Alt from the centre, Shift square. With Draw Cut on, L
  pulls a cutter back up: the one whose cut is under the mouse, else the picked one, else the last. Ctrl+double-click
  puts the last cut in again where the mouse is, and Y takes its outline as the custom shape. Agents have
  `field_draw_cut` with `style` and `through`, `field_cut_open` and `field_cut_edit`.
- **Edit Bevel** (built): point at any bevel or fillet we made. Drag changes its width, C switches round and flat,
  Delete takes it away (`field_bevel_at`, `field_bevel_edit`; `fields/bevel_edit.py` finds the owner by asking which
  bevel, taken away, moves the surface there).
- **Bevel every edge** (built): Ctrl K, or `field_bevel_all`. A Field Filter with flat or round bevels on every outside
  edge or inside corner. The flat ones are kept as planes, so their rims are sharp (`fields/bevels.py`).
- **Plugs** (built): `field_plug`, `field_plugs` and the Plug tool. Click a face to drop a detail part from
  the library (vent, bolt, rivet, hole, panel, handle). It is sized in metres, lined up with the face and
  snapped to the grid, and its parts become ordinary shape nodes joined to or cut from the part.
- **Mirror, array, radial** (built): `field_repeat` inserts the existing Field Mirror, Array or Radial node
  after the shown part (Ctrl K).
- **Single-edge bevels** (built): `field_bevel_edge` and the Bevel Edge tool round or chamfer one straight edge
  only, held in a new Field Edge Bevel node. An edge between box faces or cylinder caps keeps following them
  when the shapes change (splatchar's edge cutter). Any other edge is frozen in place, as a sliver cut inside
  a box along the edge.
- **Panel lines** (built): `field_panel_line` and the Panel Line tool cut a groove that follows a stroke
  from point to point, or that runs right round the part, square to the stroke (Loop). The groove is a Field
  Groove guided by thin walls or by a plane.
- **Live dimensions** (built): every tool drag shows a small tag beside the cursor (and the status bar): the
  cut's size and depth, pull distance, bevel radius, and slot, loop cut and panel line length measured on the
  surface.
- **GPU tracing of drawn outlines and panel lines** (built): the GPU program spells a 2D profile out edge by
  edge (no vertex buffer; up to 2,000 points), extruded or revolved, and runs grooves, so Draw Cut n-gons,
  lassos and panel lines stay in the live traced view instead of the preview mesh.
- Gate (passes, tests/core/test_f4b_gate.py): a sci-fi panel in 12 steps and a gun receiver in 9, each meshed
  closed, in a timed scripted session, close to the step count of the same models made with BoxCutter.

  Pull and Bevel preview live while you drag. Still to come in F4: the Shapes list on Stage, and a home
  for the tools in Stage's Model verb (this is UI thread work).


**FS1a (built):** the Field Damage node keeps a list of timed edits (JSON on the node, a few numbers each):
`cut` (a round-ended tube along points: bullet holes, gouges, blade, chisel and carving strokes), `dent` (the
surface pushed in along a direction by a depth over a radius, exactly that deep at its centre, with a 15%
raised lip that tapers to nothing at 1.6 radii) and `scorch` (a mark of strength 0 to 1; meshes carry it as
the `scorch` face attribute). Each edit appears from its frame on, so a shot plays it back; meshes are made
once per damage state. Tools: `field_shoot` (sphere traces to the surface: straight through the first wall, or
a blind hole with a round bottom), `field_cut`, `field_dent` (snaps onto the surface), `field_scorch`,
`field_damage_list`, `field_damage_remove`; each is one undo step. In the character core's recipe these are a
`damage` node: cuts are split into pieces four radii long on a sparse grid (sorted cell keys, memory follows the
number of cuts) and are exact within the thickest cut's radius of a cut (a lower bound beyond, which keeps the
sign right and never claims more room than there is); dents move the points read from the child, and the
field's Lipschitz bound is measured from the dents' stretch. A hole's wall keeps the part's own material.
Gate (tests/core/test_field_damage.py, run alone as a speed test): 1,000 9 mm holes and 50 dents on a 1 m
plate 2 cm thick re-mesh at 256 cells in 2.7 s on a 4-core container, the damage costs under 1 MB, and holes
clear of other holes and dents are within 0.31 cell of the bullet's size (9 mm holes are 2.2 cells across;
under two cells dual contouring cannot hold a hole). Splats (F5) and field colliders (FS4) see damage when
they land, since both read the same field.

**FS1b (built):** `field_damage_from_sim(node, seconds)` simulates the shot on a private copy and writes what
it did to the parts of a Field Damage node's field that went to simulation with Field to Physical (matched by
name: a breakable called after the part, with or without a prefix), each edit in the part's rest frame from the
frame it happened. Hits come from the contact finding the sound engine uses (`events_from_motion`):
- **dents** on ductile parts (metals: yield stress, or 0.6 of the tensile strength) and wood (crushed across
  the grain at a quarter of its crushing strength). The energy a hit takes out along its normal (half impulse
  times closing speed) is shared between the two sides by how soft they are, and pushes in a dish of volume
  E / flow stress, 0.15 deep per radius, no wider than half the smaller body (then deeper, up to half its
  radius). Brittle parts break instead. Touches under 0.5 m/s and dents under 0.1 mm leave nothing.
- **holes** where a small fast body hits (calibre under 3 cm, over 80 m/s: rigid bodies are capped at
  100 m/s). Its line is its centre and velocity at the start of the step it hit in, because a bullet crosses
  its path inside one frame. It goes through when its kinetic energy beats shearing a plug out of the wall
  (0.6 x ultimate strength over the plug's side, pi d t, across half the thickness); otherwise it leaves a blind
  hole that deep.
- **scorch** on every piece that caught fire, from the frame it lit, stronger the deeper it charred.

Tests (tests/destruction/test_field_sim_damage.py): a 1.7 kg steel hammer at 12 m/s dents a steel block on
top, under where it landed; a 44 g slug at 95 m/s (199 J against about 127 J for the plug) goes through 15 mm
of pine; a pine plank over a match is scorched from the frame it lit. Not yet: metal shells (their dents
already live in the crumple solver's mesh), hits on wood weakening its glue, char lightening pieces.

| Phase | What | Gate |
| --- | --- | --- |
| **FS1 Lasting damage** (FS1a built) | Impacts from the rigid, destruction and metal solvers, and tools (bullet, blade, chisel, torch), write timed edits into the part's field: holes and gouges subtract, dents push in with a raised lip, scorch and soot go on a surface layer, carving follows a stroke. Every later frame, mesh, splat and collider sees the damage; edits are listed per part and can be removed. | 1,000 bullet holes and 50 dents on a hull plate: under 50 MB extra; re-meshing a damaged hull at 256 cells under 3 s; holes are exactly the bullet's size within 0.5 cell; mesh, splats and collider agree on every hole. |
| **FS2 Melting and erosion** | Heat from the smoke and fire solver (or a torch), acid or flowing water removes material through the thin correction band at a rate set by the part's material (melting point, latent heat, hardness). Melted metal becomes liquid particles in the fluid solver with the same mass; eroded stone becomes sediment or dust. | A steel bar under a torch melts and drips: solid mass lost equals liquid mass made within 2%; the band stays under 300 MB at 2 mm cells for a 1 m bar; a sandstone cliff under a water jet wears into a groove that follows the jet, under the same memory limit. |
| **FS3 Morphing and fusing** | Two hot parts that touch weld into one by a smooth union whose radius grows with temperature and time; a melted part re-solidifies where it cools; freezing liquid becomes an ice field that follows the surface it coats; any two fields can morph over time with volume kept. | Two hot plates weld into one closed solid (one piece, no gap) with a fillet matching the weld temperature; ice coating a statue follows its surface within one cell; a morph keeps volume within 1%. |
| **FS4 Fields as colliders** | Liquid, smoke, cloth and rigid solvers ask the field for distance and normal directly, on the GPU, with no mesh in between; colliders update instantly when the field changes (damage, melting). | Liquid, smoke and cloth against a 200-cutter part with no mesh: no particle or cloth vertex inside the part by more than half its collision thickness; at least as fast as the mesh collider it replaces; a hole cut mid-shot lets liquid through on the next frame. |
| **FS5 Inner structure** | Parts carry interior fields: wood rings and grain, rebar and aggregate in concrete, layers in stone, hollow chambers and ribs in hulls, a core in a cable. Breaks, cuts and melting reveal the right inside on the new faces, and inner parts act physically (rebar holds broken concrete together as joints, rings guide wood cracks). | A log broken in two shows rings on its cut faces where the ring field says (within one cell); broken reinforced concrete hangs on its rebar; a cut hull shows its ribs. |
| **FS6 Growth** | Rust, ice, frost, moss, salt and crystals grow outward from the surface over time at rates from the material and the scene (only steel rusts, ice grows where it is cold and wet), stored in the thin band; growth adds mass and changes collisions. | Ice grows 5 mm per minute evenly within 10%; rust only appears on steel-tagged parts; a crystal cluster grows from seed points without memory beyond the band; frames are repeatable on every machine. |

The AI is an optional helper throughout: every node and parameter works from the UI alone, and agents use the
same nodes through `create_node` and `set_node_param`.

## Seams, deforms and filters (modeling build, 2026-12-21)

Plan and acceptance: docs/plans/modeling-build.md. Every op below keeps the field a distance bound (sampled
|grad| at most 1.05, measured by `fields/filters.measure`), so ray tracing and bricks never overshoot.

### Field Boolean seams

`seam` on Field Boolean: sharp, round, chamfer, smooth (as before) and the hg_sdf modes **columns** (round flutes
along the seam), **stairs** (flat steps), **pipe** (a tube along the seam), **engrave** (a V cut), **groove** (a
channel) and **tongue** (a raised rib); `radius` sizes them, `steps` (default 4) counts columns and stairs. numpy
(`splatchar/model/sdf.py`), Warp and the Rust core agree within 1e-5 m (`tests/unified/test_combine_modes.py`).

### Deforms

Recipe kind `deform` (`splatchar/model/deform.py`); the field is evaluated through the inverse map and divided by the
local stretch, so it stays a bound. Nodes (`core/deform_nodes.py`):

| Node | What it does |
| --- | --- |
| Field Simple Deform | bend, twist, taper or stretch along an axis (Blender's Simple Deform) |
| Field Wave | a travelling sine along an axis |
| Field Lattice Deform | a Bezier lattice (counts, offsets per control point, margin) |
| Field Texture Displace | displace along the normal by value noise or an image |
| Field Shrinkwrap | pull onto a target field, with an offset |
| Field Curve Deform | bend a field along a Field Spline (docs/CURVES.md) |

The compiled core evaluates these, sweeps, welds and NURBS surfaces (docs/NATIVE_CORE.md); numpy stays the reference.
The Warp evaluator still falls back to numpy for them.

### Field Filter and field health

**Field Filter** (`fields/filters.py`): fillet (rounds inside corners only), round, chamfer and chamfer_inside (flat
bevels with sharp rims, `fields/bevels.py`), smooth (MBO steps: gaussian and
redistance), laplacian, gaussian, median and redistance, over a band of the field on a grid of `cell` (0 picks one),
written back as a band store. Version 2 (new nodes; Upgrade an old one) stores fillet, round and the blurs as the new
surface's own distances, joined with the field by min, max or set (`band` with `op`): a correction to a field with a
crease carries the crease's kink through the fillet. A fillet round a post is within 0.07 mm of the exact arc at 4 mm
cells (version 1: 1.1 mm), and every corner it does not round stays exactly the field's. **`field_health(node, cell, frame)`** reports volume, area, |grad| statistics and the
Lipschitz excess, the field health check that replaces Blender's mesh-repair tools (BLENDER_PARITY section 7).

## Parity

| Need | Blender 5.3 | Houdini 22 | Orrun FX |
| --- | --- | --- | --- |
| Non-destructive booleans with fillets | Boolean + Bevel modifiers; bevels fail on hard cases, broken cutters give wrong results silently | VDB from polygons, VDB combine, VDB smooth (voxel, soft edges) | Exact field booleans with round and chamfer seams; cannot fail; sharp edges kept (F1) |
| Know which part made a face after booleans | Face sets survive only some modifiers | Attributes on VDBs are lost | `shape` on every face (F1); sim tags ride on it (F3) |
| A real material per part that drives every solver | Rigid body mass only; fracture and fire are separate add-ons | Per-solver setup by hand (RBD material fracture, Pyro sources) | One material per part picks fracture, bending or burning and the joints between them (F3) |
| Polygons out | Already polygons | Convert VDB (marching cubes; rounds sharp edges) | Narrow-band dual contouring, exact crossings and normals (F1); GPU (F7) |
| Clean quad topology | QuadriFlow remesh (ignores sharp edges unless marked) | Quad Remesher is a paid plug-in | Feature-aligned quads from the exact field, sharp edges and shape boundaries as edge loops (F6) |
| Panel lines, patterns, greebles | Add-ons, manual | Procedural, voxel-based | Grooves and patterns (F1), curves and point instancing (F2) |
| Live preview while editing | Modifier stack re-evaluates the mesh | Re-voxelise | Quick mesh (F1); GPU sphere tracing of the exact tree (F4) |
| Splats out | None | None built in | Crease-aware surfels (F5) |
