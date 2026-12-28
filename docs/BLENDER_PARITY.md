# Blender parity map: what Orrastra has, lacks and where the rest would live

Date: 2026-12-20. Status: working inventory, not a roadmap commitment.

## 1. Purpose, sources and legend

The owner wants Orrastra to reach feature parity with Blender over time. This page is the honest list: what Blender
offers, what Orrastra already has, what it lacks, and where each missing piece would sit in the Orrastra UI.

**Rule from the owner: do not copy Blender exactly.** Each missing feature gets an Orrastra home that fits the Stage
look (two glass Ls, edit box beside the object, Lens with tabbed trays, panels pinned to one edge, one bench per verb).
Where Orrastra does the same job in a different way, the row says "Different" and does not count as a gap.

Sources:

- Blender main branch, Python UI files `scripts/startup/bl_ui/*.py` (every panel and the properties it draws) and
  `source/blender/makesrna/intern/*.cc` (modifier and constraint lists, brush and scene settings). Cloned shallow and
  sparse on 2026-12-20. File contents were treated as data.
- Cycles panels live in the Cycles add-on, which is not in `bl_ui`. The Cycles rows below come from the shared RNA
  names and from memory of the add-on, so treat those rows as lower confidence.
- Orrastra side: `src/orrunfx/core/params.py`, `core/commands.py`, `api.pyi`, `app/main_window.py` (Lens `PANELS`),
  `app/stage/window.py` (verbs), `app/stage/bench.py`, and the feature docs in `docs/`.
- `docs/FEATURE_PARITY.md` is the older checklist (Houdini, Nuke, Blender by feature). This page is per-property and
  per-panel, and covers the Blender side only. It does not replace that page.

Reading the code is not the same as running the app. Where a doc says "built" but the Stage verb bar still shows
the verb as "not ready yet" (Sculpt, Rig, Paint, Light in `stage/window.py`), the row says so.

| Status | Meaning |
| --- | --- |
| Have | Works in the app or the command API today. |
| Partial | Some of it works, or it works for some object kinds only. The note says what is missing. |
| Missing | Nothing found. The note names the Orrastra home. |
| Different | Orrastra does the same job with another concept (fields, bricks, nodes). Not a gap. |
| Field needed | A polygon-only feature in Blender that does a real job (not a repair). Owner rule (2026-12-20): it needs a unified-field equivalent, so it is a gap to build. The note proposes the field form. |
| Not needed | Exists in Blender only to repair polygon problems (normals, splits, cleanup). Owner 2026-12-20: we do not copy these; fields get their own health tools instead (section 7). |
| Not planned | Out of scope, with the reason. |
| Undecided | Might be out of scope. The owner has not said, so this page does not guess. |
| Unverified | Could not confirm either way from the repo. Needs a check in the running app. |

Orrastra words used below:

- **Field model**: a solid described as a signed distance field in bricks. It is not a mesh. Mesh output (Field to
  Mesh, Quad Remesh, USD, Blender) is for export and for other tools.
- **Lens**: the schema-driven settings card. It opens only on request (edit box, selection chip, toolbar).
- **Tray**: one tab of the Lens for one area (Object, Transform, Relations and so on). Proposed in section 5; today
  the Lens has per-kind sections (`PANELS` in `main_window.py`) and a Find page.
- **Bench**: a verb's remembered layout: which panels are open, pinned and how big.
- **Graph**: the node network (Simulate verb, Graph drawer, Graph full view).

## 2. Per-object properties (Blender Object tab)

Blender panels: Transform, Delta Transform, Relations, Collections, Instancing, Motion Paths, Visibility, Viewport
Display, Line Art, Shading, Light Linking, Custom Properties.

Orrastra today has no single "object" with a universal transform. Each object kind (rigid_box, breakable, liquid_body,
garment, gas_source and so on) has its own parameters (`SPECS`, `SCENE_SPECS`). The Lens shows them as sections
(Transform, Material, Fracture...). There is no multi-select yet (UI_DESIGN, "Many selected").

### 2.1 Transform and relations

| Blender property | Blender panel | Status | Orrastra note and home |
| --- | --- | --- | --- |
| Location | Transform | Partial | `position` on most kinds, `center` on gas sources, `lo`/`hi` on domains. Not one field for all kinds. Home: Transform tray. |
| Rotation (Euler XYZ) | Transform | Partial | `rotation` exists on breakable and metal_sheet only. Home: Transform tray. |
| Rotation mode (quaternion, axis angle, Euler orders) | Transform | Missing | Home: Transform tray, a small mode switch. |
| Scale | Transform | Partial | `scale` on breakable, `size` on metal_sheet, Transform and Field Transform nodes. No scale on rigid_box. |
| Dimensions | Transform | Partial | `half_extents` is the box size. Home: Transform tray. |
| Lock location, rotation, scale | Transform | Missing | Matters once a universal transform exists. Home: Transform tray, a lock icon per axis. |
| Delta location, rotation, scale | Delta Transform | Missing | Low value without a universal transform. Home: Transform tray, collapsed group. |
| Parent | Relations | Partial | Weld on rigid boxes, `attach_to` on gas sources, rig bodies and joints, composition references. No general parent. Home: Relations tray. |
| Parent type (object, bone, vertex, vertices) | Relations | Partial | Rig bones and hard bind bind parts to bones. Vertex parenting: Field needed (parent to a surface point of a field, tracked through its deformation). Home: Relations tray. |
| Parent inverse matrix | Parent Inverse Transform | Missing | Follows from parenting. Hidden in Orrastra; the app keeps world position on parenting. |
| Tracking axis, up axis | Relations | Different | Rig `aim` joint does this. Home: Constraints tray. |
| Pass index | Relations | Missing | Needed for render passes and masks. Home: Relations tray. |
| Camera lock parent | Relations | Missing | Home: Relations tray. |
| Collections (membership) | Collections | Missing | Scene Map and Find list objects flat. Home: Relations tray plus Find page groups. |
| Collection specials (instance, exclude) | Collections | Missing | Same as above. |
| Light linking, shadow linking | Light Linking | Have | Visibility tray: Lit by, Shadows from. |
| Shadow terminator settings | Shading | Missing | Renderer setting. Home: Visibility tray. |
| Shading: shade smooth, auto smooth angle | Shading | Different | A field has no facets. Mesh export smoothing is set at Field to Mesh. |

### 2.2 Instancing, motion paths, custom properties

| Blender property | Blender panel | Status | Orrastra note and home |
| --- | --- | --- | --- |
| Instancing: none, vertices, faces | Instancing | Different | Array, Radial Array, Copy to Points, Scatter, Field Copy to Points nodes. Home: Instancing tray as shortcuts that make those nodes. |
| Instancing: collection | Instancing | Missing | Needs collections. Composition references are the nearest thing. |
| Align to vertex normal, scale by face size | Instancing | Partial | Copy to Points can use point attributes. Unverified for normals. |
| Motion paths: calculate, range, step, display | Motion Paths | Missing | The Curves editor shows channels, not 3D paths. Home: Motion paths tray, drawn in the shot. |
| Custom properties | Custom Properties | Partial | Node attributes and promoted asset parameters exist. No free-form per-object properties. Home: Custom props tray. |
| Line Art (usage, intersection, crease, mask) | Line Art | Undecided | Only matters for Grease Pencil line work. Home if kept: Render bench. |

### 2.3 Visibility

| Blender property | Blender panel | Status | Orrastra note and home |
| --- | --- | --- | --- |
| Selectable | Visibility | Missing | Home: Visibility tray, and an eye and lock column in Find. |
| Surface picking | Visibility | Missing | Home: Visibility tray. |
| Show in viewports | Visibility | Partial | Display flag on nodes hides or shows a result. Not per object. Home: Visibility tray. |
| Show in renders | Visibility | Missing | Home: Visibility tray. |
| Ray visibility: camera | Visibility | Have | Visibility tray. |
| Ray visibility: diffuse, glossy, transmission, volume scatter | Visibility | Have | Visibility tray; not for loose grains, points and gas. |
| Ray visibility: shadow | Visibility | Missing | Home: Visibility tray. |
| Ray visibility: raycast (EEVEE) | Visibility | Not planned | EEVEE is not an Orrastra renderer. |
| Holdout | Visibility | Missing | Needed for compositing in Blender. Home: Visibility tray. |
| Shadow catcher | Visibility | Missing | Cycles object setting. Home: Visibility tray. |
| Light probe visibility (volume, sphere, plane) | Visibility | Not planned | EEVEE feature. |
| Grease Pencil lights | Visibility | Undecided | Depends on Grease Pencil. |

### 2.4 Viewport display

| Blender property | Blender panel | Status | Orrastra note and home |
| --- | --- | --- | --- |
| Show name | Viewport Display | Partial | The edit box and hover box show the name beside the object. Always-on labels: Missing. Home: Viewport display tray. |
| Show axes | Viewport Display | Missing | Handles show on selection. Home: Viewport display tray. |
| Wireframe, all edges | Viewport Display | Partial | Wire view mode is planned (UI_DESIGN "Viewport shading"), scene-wide. Per object: Missing. |
| Texture space | Viewport Display | Field needed | A field texture space: the box (or projection frame) that procedural and painted textures map through, kept with the field so it moves and deforms with it. Home: Materials tray. |
| Shadow | Viewport Display | Partial | Lit mode draws shadows scene-wide. |
| In front | Viewport Display | Missing | X-ray view mode is planned, scene-wide. Home: Viewport display tray. |
| Display as (bounds, wire, solid, textured) | Viewport Display | Partial | Field Views node shows a field as mesh, splats, points or strands. Home: Viewport display tray for the same choice per object. |
| Bounds (box, sphere, cylinder...) | Viewport Display | Missing | Home: Viewport display tray. |
| Object colour | Viewport Display | Partial | Colour view mode is planned (flat colour per object or solver). |

## 3. Object data, modifiers, physics, constraints, materials, world and render settings

### 3.1 Object data by type (Blender Data tab)

| Blender type | Status | Orrastra note and home |
| --- | --- | --- |
| Mesh: vertex groups | Different | Groups exist on geometry nodes (point, vertex, prim groups, `docs/GEOMETRY.md`). Fields use named shape parts. Home: Data tray. |
| Mesh: shape keys | Missing | No blend shapes on objects. Characters have sliders and muscle keys. Home: Data tray (Animate bench). |
| Mesh: UV maps | Partial | UVs are made by Field Quad Remesh (F6), with your own seams (`uv_seam_add`) and a packing check (`uv_report`); the UV layout box in Retopo mode (U). No hand UV moves. (docs/UV_RETOPO.md) |
| Mesh: colour attributes | Different | Paint layers on bricks. |
| Mesh: attributes, face maps, normals | Partial | Geometry attributes and Spreadsheet exist. Custom normals: Not needed (a polygon shading repair; field normals are exact). |
| Mesh: remesh, texture space | Different / Field needed | Field to Mesh and Quad Remesh. Texture space: Field needed (see Viewport Display). |
| Curve and surface (NURBS, Bezier, poly) | Partial | Field Spline (Bezier, poly and NURBS with weights, order and knots, handles, radius, tilt, taper, twist, circle/rect/custom profiles) drawn in Curve mode; Field NURBS Surface (sheet, tube, sphere, torus or your own net, exact distance), its points edited in Curve mode (docs/CURVES.md). Trimmed surfaces and NURBS file exchange Missing. |
| Curve geometry (extrude, bevel, taper, fill) | Partial | Field Profile extrudes or revolves an outline. |
| Text object | Missing | No 3D text. Undecided whether needed. |
| Metaball | Different | Fields blend shapes with smooth Boolean. Not a gap. |
| Light: point, sun, spot, area | Partial | `Light` in `look/` (watts, metres, degrees). The Light verb is "not ready yet" and there is no light object in the Lens. Home: Light bench, Data tray. |
| Light: power, colour, radius or size, spot size and blend, sun angle, specular, shadow, custom distance, nodes | Partial | Power, colour, temperature, size, spread, spot, IES, pictures and patterns, Cast Shadow, camera visibility, the light's share of diffuse, glossy and transmission, and Portal are there (Lamps panel, [RENDERING.md](RENDERING.md#lamps)). Gels, flaps, blockers and Solo come on top. Missing: node trees on a lamp other than those, Soft Falloff, Custom Distance. |
| Light probe | Not planned | EEVEE feature. |
| Camera: focal length, sensor, clip, shift, type | Have | Camera Body and Lens nodes ([CAMERAS.md](CAMERAS.md)). |
| Camera: depth of field (focus object or distance, f-stop, blades, rotation, ratio) | Have | Focus node. |
| Camera: safe areas, passepartout, background images, composition guides | Have | Cameras panel > The view. |
| Camera: stereoscopy | Have | 3D Pair node. |
| Empty: display type, size, image | Missing | No empties. Locators for parenting would come with parenting. Home: Model bench, Add menu. |
| Volume: grids, render, display | Partial | Gas and pyro write NanoVDB and VDB export. Import of a VDB as an object: Unverified. |
| Armature: bones, bone collections, display, inverse kinematics | Partial | Rig mode has bones, chains, mirror, IK and FK. Bone collections and display options Missing. Home: Rig bench, Data tray. |
| Armature: pose library | Partial | `char_rig_save_pose` and `char_rig_apply_pose` for characters. |
| Lattice | Have | Field Lattice Deform (Bezier FFD of a field, docs/FIELD_MODELING.md "Deforms"). |
| Point cloud | Partial | Geometry points and splats. Splats are import and export only. |
| Curves (hair) | Have | Hair, fur and groom (`HAIR.md`). Home: Groom bench. |
| Speaker | Different | Sound engine (`AUDIO.md`, `SOUND.md`) with sound materials. |
| Grease Pencil | Undecided | 2D drawing in 3D. No sign of it in the repo. |
| Force field object | Have | Wind, Fan, Point Force, Vortex, Drag nodes. See 3.3. |

### 3.2 Modifiers (every Blender modifier type)

Orrastra has no per-object modifier stack. The Graph does the job: nodes on a wire, not a list on an object. The
proposed Nodes/Modifiers tray (section 5) would show the chain of nodes that feeds the selected object as a short
list, so an artist can add "Mirror" to an object without opening the Graph.

| Blender modifier | Status | Orrastra equivalent |
| --- | --- | --- |
| Armature | Have | Rig bind (`rig_bind`, `rig_bind_auto`), soft weights. |
| Array | Have | Field Array (a count, or as many as fit a length), Field Radial Array (a full ring or part of one), Array node. |
| Bevel | Have | `field_bevel`, Bevel edit tool; `field_bevel_all` for every edge, round or flat; Edit Bevel changes any of them later. |
| Boolean | Have | Field Boolean (never fails), Boolean sculpt brush; Draw Cut stays live like BoxCutter. |
| Build | Missing | No build-up animation. Home: Animate bench. |
| Cast | Missing | |
| Cloth | Have | Garments, ZOZO solver (`CLOTH.md`). |
| Collision | Have | `mesh_collider`, `field_collider`. |
| Corrective Smooth | Missing | |
| Curve (deform along curve) | Missing | |
| Data Transfer | Partial | `rig_weight_transfer` only. |
| Decimate | Different | Field to Mesh target face count, Quad Remesh. |
| Displace | Have | Field Texture Displace (noise or an image), Field Surface Pattern, Offset, sculpt stamps. |
| Dynamic Paint | Missing | |
| Edge Split | Not needed | Repairs smoothed polygon shading. A field's hard edges are in its shape. |
| Explode | Partial | Fracture and breakable objects (`DESTRUCTION.md`). |
| Fluid | Have | Fluid, liquid, gas and MPM solvers. |
| Hook | Missing | |
| Laplacian Deform | Missing | |
| Laplacian Smooth | Missing | Smooth sculpt brush is the nearest. |
| Lattice | Have | Field Lattice Deform. |
| Mask | Partial | Blast node with groups. |
| Mesh Cache | Unverified | Cache and USD import exist (`CACHE_FORMATS.md`). |
| Mesh Deform | Missing | |
| Mesh Sequence Cache (Alembic, USD) | Built | File Geometry node: USD, Alembic, glTF and FBX files that move along the timeline (`INTERCHANGE.md`). USD layers and references: `COMPOSITION.md`. |
| Mesh to Volume | Different | A field already is a volume. |
| Mirror | Have | Field Mirror (any plane, across another object, either side kept), sculpt mirror. |
| Multiresolution | Different | Brick resolution. Sculpt works on bricks. |
| Geometry Nodes | Have | Graph, zones, attributes, scatter. Bundles and closures are "Add" in `FEATURE_PARITY.md`. |
| Normal Edit | Not needed | Polygon shading repair. |
| Ocean | Partial | Add > Ocean: a simulated piece of open sea with the sea drawn round it (`LIQUID.md`). Setting by setting: `LIQUID.md` "Against Blender". |
| Particle Instance | Partial | Copy to Points. |
| Particle System | Partial | Particle nodes (`Step Particles`, source, attract, collide, kill). |
| Remesh | Have | Field Quad Remesh (F6). |
| Screw | Have | Field Profile with revolve. |
| Shrinkwrap | Have | Field Shrinkwrap (onto a target field, with an offset). |
| Simple Deform (twist, bend, taper, stretch) | Have | Field Simple Deform; Field Wave too. |
| Skin | Different | Field Curve tubes, creature fields. |
| Smooth | Partial | Smooth brush. |
| Soft Body | Partial | MPM jelly, cloth pressure. No dedicated soft body solver. |
| Solidify | Have | Field Shell, Offset. |
| Subdivision Surface | Partial | Cage subdivision with crease weights (opt-in cage). Fields are smooth already. |
| Surface (for Dynamic Paint) | Not planned | |
| Surface Deform | Missing | |
| Triangulate | Different | Export step. |
| UV Project, UV Warp | Missing | Home: Data tray (UV). |
| Volume Displace | Missing | |
| Volume to Mesh | Have | Field to Mesh. |
| Warp | Missing | |
| Wave | Missing | |
| Vertex Weight Edit, Mix, Proximity | Partial | Rig weight tools (`rig_weights`, `rig_weight_probe`). |
| Weighted Normal | Not needed | Polygon shading repair. |
| Weld | Partial | Merge By Distance in Edit mode; Glue node. Different: Field Weld Bead and Field Spot Weld make real weld geometry (docs/WELDING.md). |
| Wireframe | Missing | Could be a Field Shell with Surface Pattern. |
| Grease Pencil modifiers (31 types: Armature, Array, Build, Color, Dash, Envelope, Hook, Lattice, Length, Lineart, Mirror, Multiply, Noise, Offset, Opacity, Outline, Shrinkwrap, Simplify, Smooth, Subdivide, Texture, Thickness, Time, Tint, Weight Angle, Weight Proximity) | Undecided | Depends on Grease Pencil. |

### 3.3 Physics

| Blender area | Status | Orrastra note and home |
| --- | --- | --- |
| Rigid body: active and passive | Have | `rigid_box` with density, velocity. Solver `rigid`. Home: Physics tray. |
| Rigid body: collision shapes (box, sphere, capsule, cylinder, cone, convex hull, mesh) | Partial | Boxes; any mesh as a Breakable in one piece (its convex hull) or many (hollows kept). No exact sphere, capsule, cylinder or cone. |
| Rigid body: mass, friction, bounciness, margin, damping, deactivation | Have | Density, friction, bounciness, move and spin damping, starting spin, Starts asleep (`DESTRUCTION.md`, "Next to Blender"). The margin is the solver's own (1 mm). |
| Rigid body: kinematic, animated | Have | `animated_box`. |
| Rigid body constraints (fixed, point, hinge, slider, piston, generic, spring, motor) | Have | Rig joints: hinge, ball, slider, screw, spring, piston, gear, rack, belt. Between solids: fixed, weld, bolt, nail, glue, hinge, ball, slider, piston, spring, with limits, motors and strengths. Generic (a limit and spring per axis) Missing. |
| Rigid body world (gravity, substeps, iterations, speed, cache) | Partial | `Settings` (gravity, fps, seed, sleep, solid steps and iterations). A speed for the simulation alone is Missing. |
| Cloth: stiffness, damping, pressure, shrinking, collisions, self-collision, pinning | Have | Garments with fabrics, pressure, shrink, layers, contact offset. Beyond Blender (`GARMENT_PARITY.md`). |
| Cloth: property weights (vertex group maps) | Missing | |
| Soft body | Partial | See Soft Body modifier above. |
| Fluid domain: liquid | Have | FLIP and liquid solver (`LIQUID.md`). |
| Fluid domain: gas, fire, smoke | Have | Gas domain with fire, buoyancy, vorticity (`PYRO.md`). |
| Fluid flow and effector objects | Have | the Water's inflow, `liquid_points`, `gas_source`, colliders. |
| Fluid: whitewater, foam, spray, bubbles | Partial | Listed in `FEATURE_PARITY.md` section 6. Status of each Unverified. |
| Fluid: mesh generation, particles, cache, adaptive domain | Partial | Cache and VDB export exist. Adaptive domain Unverified. |
| Particles: emitter | Partial | Particle Source node. |
| Particles: hair | Have | Hair and groom. |
| Particles: render as (object, collection, path, halo) | Partial | Copy to Points covers instances. |
| Particles: boids | Have | Flock (Boids), Boids Fight ([EFFECTS.md](EFFECTS.md#flocks)). |
| Particles: children, physics types (keyed, fluid) | Missing | |
| Force fields: wind, vortex, drag, force (point) | Have | Wind, Vortex, Drag, Point Force, Fan nodes. |
| Force fields: turbulence, magnetic, harmonic, charge, Lennard-Jones, texture, curve guide, boid, smoke flow, fluid flow | Missing | Home: Physics tray, "Add force" list. |
| Force field falloff (shape, power, min/max distance) | Unverified | |
| Collision settings (damping, friction, thickness, stickiness) | Partial | Friction on colliders. |
| Dynamic Paint | Missing | |
| MPM (sand, snow, mud, jelly) | Have | Not in Blender. |
| Fracture and destruction | Have | Not in Blender core. |
| Acoustics, sound | Have | Not in Blender. |
| Physics cache (bake, free bake, disk cache) | Have | Bake, cache formats, `node_cache_info`. |

### 3.4 Constraints (every Blender constraint type)

Orrastra has constraints in three places: rig joints (hinge, ball, pin, aim, IK, gear, driver), welds and `attach`,
and relation wires in the Graph (coupling). There is no general "constraint on any object" stack.

| Blender constraint | Status | Orrastra equivalent |
| --- | --- | --- |
| Action | Missing | |
| Armature | Different | Bind to bones. |
| Camera Solver, Follow Track, Object Solver | Undecided | Part of motion tracking. |
| Child Of | Partial | Weld, `attach_to`. |
| Clamp To | Missing | |
| Copy Location, Copy Rotation, Copy Scale, Copy Transforms | Partial | Rig `driver` coupling with expressions (`ch("boom") * 0.5`). |
| Damped Track, Track To, Locked Track | Partial | Rig `aim` joint. |
| Distance Limit | Partial | Joint limits and rig `pin`. |
| Floor | Missing | Colliders do this physically. |
| Follow Path | Missing | |
| Geometry Attribute | Missing | |
| Inverse Kinematics | Have | `rig_ik`, `rig_ik_fk`. |
| Limit Location, Limit Rotation, Limit Scale | Partial | Joint limits on rig joints. |
| Maintain Volume | Missing | |
| Pivot | Missing | |
| Shrinkwrap | Missing | |
| Spline IK | Unverified | `rig_chain` may cover it. |
| Stretch To | Missing | |
| Transformation | Missing | |
| Transform Cache | Partial | USD time-sampled layers. |

### 3.5 Materials, shader nodes and textures

| Blender area | Status | Orrastra note and home |
| --- | --- | --- |
| Principled BSDF (base colour, roughness, metallic, IOR, subsurface, transmission, coat, sheen, emission) | Have | `look.Material` uses Blender's input names. OpenPBR in `look/openpbr.py`. Home: Materials tray. |
| Skin: subsurface, specular, coat, sheen, thin film on a character | Have | Skin nodes ([SKIN.md](characters/SKIN.md)); Blender has no tone, freckle or mole controls. Missing: anisotropic rotation, subsurface anisotropy. |
| Material library by physical name | Have | `LIBRARY` (cotton, leather, steel, concrete, glass, skin). Better than Blender here. |
| Per-part material on a model | Have | Field Material node. |
| Material slots on an object | Different | Per-part materials. |
| Shader node graph (custom shaders) | Have | Material Output and the look nodes in the Graph ([VALUES.md](VALUES.md)). |
| Shader nodes: input, texture, colour, vector, converter, shader mixes | Have | One node or setting for each; the list is `tests/data/blender_nodes.txt`. |
| Procedural textures (noise, Voronoi, Musgrave, gradient, wave, checker, brick, magic) | Have | Blender's numbers, in materials, on geometry and in volumes ([VALUES.md](VALUES.md)). |
| Image textures and UV mapping | Partial | Paint layers, `paint_project_image`. No UV editing. |
| Displacement, bump, normal map | Partial | Surface Pattern. Unverified for render. |
| Volume shaders | Partial | Gas volumes are rendered with their own shader. |
| Hair BSDF, toon, glass, translucent, refraction as separate BSDFs | Partial | Principled covers glass and translucency. Hair BSDF in the renderer is "next" (`FEATURE_PARITY.md`). |
| Material settings (blend mode, backface culling, shadow mode, pass index, viewport display) | Missing | Home: Materials tray. |
| Texture painting | Have | Paint on bricks (`PAINT_ON_BRICKS.md`), layers, masks, smart materials. Paint verb "not ready yet" in Stage. |
| Material preview, asset thumbnails | Partial | The Library's pictures (`LIBRARY.md`); saved things keep the view at saving. |

### 3.6 World, render, output, view layer and scene

| Blender setting | Status | Orrastra note and home |
| --- | --- | --- |
| World: colour or sky, HDRI | Have | `look.World` const, gradient, hdri. Home: Light bench. |
| World: Nishita or Hosek sky, sun position, atmosphere | Missing | Atmosphere and star nodes are planned (`ROADMAP.md`). |
| World: volume, mist, ambient occlusion | Missing | |
| Render engine choice | Different | Orrastra Render, Cycles via Blender export, Lit viewport. Not EEVEE. |
| Samples (render, viewport), denoise | Have | `spp`, `denoise` in `RenderSettings`. |
| Adaptive sampling (noise threshold, min samples, time limit) | Have | Same fields. |
| Light paths (max bounces) | Have | `max_bounces`, and per-type bounces, caustics and clamps in Render Settings > All settings. |
| Motion blur (shutter) | Have | `motion_blur`, `shutter`. |
| Depth of field | Have | Focus node, see camera. |
| Film: transparent, filter size, overscan | Have | Render Settings > All settings. |
| Colour management (view, display, look, exposure, gamma, working space) | Have | AgX, sRGB, ACEScg (`look/`). Curves and white balance Missing. |
| Volumes, hair, simplify, performance, bake settings | Missing | Home: Render bench, Render tray. |
| Output: resolution, frame range, frame rate | Partial | Width, height, fps. Percentage and frame range Unverified. |
| Output: file format, path, EXR layers | Have | The output's ending ([CAMERAS.md](CAMERAS.md#files)). |
| Output: video encoding | Have | Video endings, codec and quality settings. |
| Output: stereoscopy, metadata | Have | `stereo_files`, burned-in text. Post-processing stays in Blender's compositor. |
| View layers | Missing | Composition layers are scene layers, not render layers. Home: Render bench. |
| Render passes (combined, depth, normal, position, mist, AO, shadow, emission, environment) | Unverified | |
| Cryptomatte, AOVs, light groups | Missing | Home: Render bench, passes tray. |
| Freestyle | Not planned | Line art, undecided. |
| Scene units (system, scale, length, mass, time) | Partial | Metres and millimetres in Edit mode. No unit scale setting. |
| Scene gravity | Have | `Settings.gravity`. |
| Keying sets | Missing | Home: Animate bench. |
| Scene audio | Different | Sound engine. |
| Scene custom properties | Missing | |

## 4. Editors and tools

### 4.1 3D view modes

| Blender mode | Status | Orrastra note and home |
| --- | --- | --- |
| Object mode | Have | Select, move, add, delete, outliner (Find). Multi-select Missing. |
| Edit mode (mesh) | Different | Edit mode on fields, with an opt-in poly cage (`EDIT_MODE.md`). Model bench. |
| Edit mode (curve, surface, lattice, metaball, text) | Partial | Curve mode edits Field Splines (docs/CURVES.md). Surface, metaball, text Missing; lattice is a node param. |
| Sculpt mode | Partial | Built (`SCULPT_MODE.md`), but the Sculpt verb is "not ready yet" in `stage/window.py`. Sculpt bench. |
| Vertex paint | Different | Colour layers on bricks. |
| Weight paint | Partial | `rig_weight_paint`, soft weights. Rig verb "not ready yet". |
| Texture paint | Partial | Paint on bricks. Paint verb "not ready yet". |
| Pose mode | Have | Rig pose and character keys (Animate verb). |
| Particle edit mode | Partial | Groom brushes (Groom verb is lit). |
| Grease Pencil draw, edit, sculpt, weight, vertex | Undecided | |
| Mode switching (Tab, pie) | Partial | Modes follow the verb. No Tab pie. |

### 4.2 3D view tools (toolbar)

| Blender tool or feature | Status | Orrastra note and home |
| --- | --- | --- |
| Select box, circle, lasso, tweak | Partial | Click select. Box, lasso and multi-select Missing. Shelf tool row on Model. |
| Move, Rotate, Scale, Transform gizmos | Have | Handles (`HANDLES.md`): move, box, radius, scale, rotate, vector. |
| Annotate | Missing | Home: Layout bench, a review note on the shot. |
| Measure | Have | `field_measure`. |
| Cursor (3D cursor) | Unverified | |
| Add primitives (cube, cone, cylinder, UV sphere, ico sphere, grid, circle) | Partial | Field primitives: Box, Sphere, Cylinder, Cone, Torus, Capsule. Add menu on the main L. |
| Snapping (increment, vertex, edge, face), pivot, orientation | Partial | Snap pie in Edit mode (increment, vertex, edge, face) and pivot pie. Scene-wide snapping and orientations Unverified. |
| Proportional editing | Have | `O`, falloffs (Edit mode). |
| View navigation (orbit, pan, zoom, fly, walk, frame selected, local view) | Partial | Orbit, pan, zoom, frame. Fly, walk and local view Unverified. |
| Shading modes (wire, solid, material preview, rendered) | Partial | Solid (MatCap), Lit, Debug today. Wire, X-ray, Heatmap, Color planned. Rendered after Orrastra Render is promoted. |
| Overlays (grid, floor, outlines, statistics, face orientation, normals) | Partial | Overlay toggles in the view legs. Normals and face orientation Missing. |
| Gizmo toggles | Partial | |
| Clipping region, view-through camera, camera to view | Partial | Camera in the bottom arm. Details Unverified. |
| Orthographic views, auto perspective, numpad 5 | Have | Front, side, top and free views (docs/UI_DESIGN.md "Split areas"). |
| Quad view | Have | Ctrl+Alt+Q: top, front, right and your own view (docs/UI_DESIGN.md "Split areas"). |

### 4.3 Edit-mode tools (against Blender's mesh edit toolbar)

| Blender tool | Status | Orrastra note |
| --- | --- | --- |
| Extrude (region, manifold, individual, to cursor) | Partial | Extrude on faces. Individual and to-cursor Missing. |
| Inset | Have | I; O while insetting goes outwards (Outset). |
| Bevel | Have | Ctrl+B, segments, profile shapes; `field_bevel_all` by angle, or corner points only. |
| Loop Cut and Slide | Have | Ctrl+R, wheel count. |
| Offset Edge Slide | Partial | Edge Slide. |
| Knife | Have | K, closes a loop or edge to edge. |
| Bisect | Partial | `field_cut`. Interactive plane tool Missing. |
| Poly Build | Different | Retopo mode: quads drawn on the field's surface, mirror, relax, OBJ/glTF export (docs/UV_RETOPO.md). |
| Spin, Spin Duplicate | Partial | Spin Have. Duplicate Missing. |
| Smooth, Randomize | Missing | Sculpt Smooth covers part. |
| Edge Slide, Vertex Slide | Have | Edge Slide, G G. |
| Shrink/Fatten, Push/Pull, To Sphere, Shear | Partial | Offset and `field_pull`. Others Missing. |
| Rip, Bridge, Merge, Dissolve, Crease | Have | V, Ctrl+E 1, M, Ctrl+X, Shift+E. |
| Fill, grid fill, delete | Have | F, X. |
| Select: all, none, invert, random, linked, loops, rings, similar, checker | Unverified | `field_select` has selection ops. List not compared. |
| Mesh cleanup (merge by distance, recalculate normals, separate, join) | Partial | Merge by distance Have. Separate and join: Field needed (split a field by part or region into objects, and join fields into one store). Recalculate normals and other mesh cleanup: Not needed (field health tools instead, section 7). |

### 4.4 Sculpt tools

| Blender brush or tool | Status | Orrastra note |
| --- | --- | --- |
| Draw, Clay, Clay Strips, Layer, Inflate, Crease, Smooth, Flatten, Pinch | Have | `sculpt/brushes.py`. |
| Grab, Elastic Grab, Snake Hook | Have | |
| Mask | Have | Brush, mask filters (grow, shrink, smooth, sharpen, contrast, invert, clear), mask from cavity / slope / face set, expand, box and lasso gestures. |
| Cloth brush | Have | |
| Boolean, Thickness | Have | Not Blender brushes. |
| Draw Sharp, Clay Thumb, Blob, Fill, Scrape, Multi-plane Scrape | Have | Plus Relax, Edge, Fillet, Thumb, Nudge, Rotate, Twist, Pose, Randomize, Erase (32 brushes in 4 groups). |
| Thumb, Nudge, Rotate, Pose, Slide Relax, Boundary | Missing | |
| Simplify, Dyntopo, Voxel Remesh | Different | Bricks have no topology to rebuild. |
| Face sets | Have | Face sets by gesture or expand; hide/show by set; mask from a set (docs/SCULPT_MODE.md). |
| Trim, Lasso Trim, Line Project, Project, Gestures | Have | Box/Lasso Trim (cut), Line Project, box/lasso mask and hide; Extract, Slice. |
| Mask by colour, auto-masking (topology, face set, cavity, angle) | Unverified | |
| Symmetry (mirror, radial, tiling) | Have | Mirror, radial (2 to 64 copies round X, Y or Z) and tiling. |
| Falloff curve, stamps (texture) | Have | |
| Stroke methods (dots, space, airbrush, drag), stabilize, smooth stroke | Partial | Space stroke, stabilizer (lazy rope) and jitter Have. Dots, airbrush Missing. |
| Brush radius, strength, invert, smooth hold | Have | F, Shift+F, Ctrl, Shift. |
| Layers (sculpt layers) | Have | Layers and tissues. |
| Paint, Smear (sculpt colour) | Different | Paint layers. |

### 4.5 Animation, node, data and file editors

| Blender editor or feature | Status | Orrastra note and home |
| --- | --- | --- |
| Timeline: play, scrub, markers, range | Have | Timeline drawer, mini ruler, `add_marker`. |
| Dope Sheet | Partial | Dope Sheet for characters' keys. Keys on every number parameter live in Curves. Object-level channels Partial. |
| Graph Editor (F-curves, handles, interpolation) | Have | Curves editor: drag keys, interpolation, expressions. Handle types Unverified. Graph full view. |
| Drivers editor | Partial | Expressions with `ch()` references. No driver list editor. Home: Animate bench, Curves tab. |
| Nonlinear Animation (NLA) | Missing | Home: Animate bench, bottom pin. |
| Action editor, shape key editor | Missing | |
| Keying sets, auto-key, onion skinning | Missing | Auto-key Unverified. |
| Pose library, mirror pose | Partial | Poses saved and applied. |
| Motion tracking (movie clip editor) | Undecided | |
| Geometry nodes editor | Have | Graph. Missing node groups listed below. |
| Shader editor | Have | The same Graph: material nodes on `value` and `shader` wires ([VALUES.md](VALUES.md)). |
| Compositor | Not planned | Scope rule (12 Dec 2026): compositing stays in Blender; Orrastra hands it clean renders. |
| Texture nodes | Have | Texture nodes on `value` wires. |
| Node features: groups, frames, reroutes, sockets, wrangler | Have | Subnets, assets, network boxes, sticky notes, wire dots (`NODE_GRAPH.md`). |
| Outliner (hierarchy, collections, filters, drag to parent) | Partial | Find page of the Lens, search. No hierarchy. |
| Properties editor | Have | The Lens (Stage). |
| Spreadsheet | Have | Spreadsheet panel. |
| Image editor, UV editor | Partial | Image view (`view_image.py`). UV layout box (view and checks) in Retopo mode; UV editing Missing. |
| Text editor | Not planned | Script and edit through MCP and the agent panel. Python console: Unverified. |
| Video sequencer | Have | Render > Story ([STORY.md](STORY.md)): shots, videos, pictures and titles in one video with sound. No layers (compositing stays in Blender); the rest it does less is listed there. |
| File browser | Partial | File dialogs. |
| Asset browser and asset libraries | Have | The Library (`LIBRARY.md`): drag in, save with versions, tags, bundles, shared folders. Node assets: `ASSETS.md`. |
| Preferences | Have | `prefs.py`, `PREFERENCES.md`, remappable keymap. |
| Info log, status bar, statistics | Partial | Activity and agent panels, cook state in the bottom arm. |
| Undo history | Have | `get_history`, undo, redo. |
| Add-ons and extensions | Have | One file per node, MCP. |
| Workspaces | Different | Verbs and benches replace workspace tabs. |
| Second window | Have | Second window for extra monitors (stage rules). |
| Command search (F3) | Have | Ctrl+K. |

### 4.6 Geometry-node categories (Blender node menu)

| Blender category | Status | Orrastra note |
| --- | --- | --- |
| Attribute (store, capture, statistics, domain size) | Partial | Attribute Create, Randomize, Promote, Delete. |
| Input (constants, scene time, object info, collection info, bounding box) | Partial | Object nodes. Info nodes Missing. |
| Output (viewer, bake) | Have | Display flag, Bake node. |
| Geometry (join, transform, delete, duplicate, sample, proximity, raycast) | Partial | Merge, Transform Geometry, Blast. Sample, proximity, raycast Missing. |
| Mesh primitives | Have | Grid, Box, Sphere, Line. |
| Mesh operations (extrude, subdivide, dual, flip, split, scale elements) | Field needed | Region extrude, inset, split and scale on field faces and parts in Edit mode; subdivide and dual stay cage-only (opt-in poly cage). |
| Curve nodes (resample, fill, fillet, trim, to mesh) | Missing | |
| Point and instance nodes | Have | Scatter, Copy to Points, Array. |
| Volume nodes | Partial | NanoVDB nodes (`FEATURE_PARITY.md`). Mesh-to-volume Different. |
| Material nodes | Partial | Field Material. |
| Texture nodes | Have | Texture nodes on `value` wires. |
| Utilities (math, vector, rotation, compare, switch, random) | Partial | Expressions language (`clamp`, `lerp`, `fit`, `smoothstep`). No math nodes. |
| Zones (simulation, repeat, for each) | Have | `docs/NODE_GRAPH.md` zones. |
| Bundles, closures | Missing | "Add" in `FEATURE_PARITY.md`. |
| Field nodes (SDF boolean, offset, shell, pattern) | Have | Better than Blender here. |

## 5. How the UI expands

Rule: fit features to Orrastra, do not copy Blender. The Stage look stays: the shot first, two glass Ls, an edit box
beside the object, the Lens on request. New features arrive as trays, benches and nodes, never as a Blender-style
properties editor with 20 icon tabs.

### 5.1 The Lens grows a column of tabbed trays

Today the Lens shows per-kind sections (`PANELS` in `main_window.py`: Transform, Material, Fracture...). The proposal
is one tray per area. A tray is a tab. The Lens shows only the trays that apply to the selected object. Common
settings stay on the object kind's first tray; everything else is one tab away.

| Tray | Holds | Shown for |
| --- | --- | --- |
| Object | Name, kind, visibility toggles, pass index, lock | Every object |
| Transform | Location, rotation, scale, dimensions, locks, delta | Objects with a pose |
| Relations | Parent, parent type, collections, aim target | Every object |
| Visibility | Selectable, viewport, render, ray visibility, holdout, shadow catcher | Every object |
| Viewport display | Name, axes, wire, in front, bounds, display as, colour | Every object |
| Instancing | Array, Copy to Points, collection instance shortcuts | Meshable objects |
| Motion paths | Range, step, show in shot | Animated objects |
| Custom props | Free properties, promoted asset parameters | Every object |
| Data | Type data: light, camera, volume, armature, UVs, shape keys | By kind |
| Nodes / Modifiers | The chain of nodes feeding this object as a short list; add, bypass, reorder | Every object |
| Materials | Look material, per-part material, shader graph entry | Meshable objects |
| Physics | Solver, rigid body, cloth, fluid, forces, collision | Objects with a solver |
| Constraints | Aim, copy, limit, IK, follow path | Every object |

Rules for trays:

- The filter field above the trays searches all trays. A hit lights the tray tab and scrolls to the field.
- Trays hold nothing that the edit box already shows. The edit box keeps its few fields (name, type, a few scrub fields,
  quick actions).
- A tray can be dragged out and pinned to one window edge, as a tab in one glass frame (section 5.2).
- Every field keeps the keyframe, expression and changed marks (UI_DESIGN, parameter pane).
- Fields that need a graph (shader, modifiers) show a one-line summary and an "Open in Graph" button, not a full editor.

### 5.2 Benches hold the pinned panels

`stage/bench.py` already gives each verb a bench: one pinned frame at the right or bottom edge, the shot keeps at least
60 %, nothing pins below 1600 px width. Missing panels are placed like this:

| Verb (bench) | Panels it would pin | Missing areas it takes |
| --- | --- | --- |
| Model | Lens trays, Find, UV panel (bottom), Spreadsheet | Collections, parenting, empties, curves, UV editing |
| Sculpt | Brush panel, Parts (face sets), Layers | Missing brushes, face sets, mask filters, symmetry options |
| Dress | Pattern (existing), Fabric | Property weights for cloth |
| Groom | Brushes, Hair settings | Particle types, children, force fields on hair |
| Rig | Bones, Weights, Constraints | Bone collections, constraint trays, pose library |
| Animate | Dope Sheet, Curves, NLA strip view, Drivers | NLA, shape keys, keying sets, onion skin, motion paths |
| Simulate | Graph (full view), Physics tray, Cache | Force field types, soft body, dynamic paint |
| Paint | Layers, Brush, Masks | Material settings, texture painting tools |
| Light | Lights list, World, Light tray | Light object data, sky, IES, light linking, gobos |
| Render | Render settings, Passes, Output, Colour | Passes, AOV, Cryptomatte, view layers, film, DOF |
| Terrain | Terrain tools, Ocean | Ocean (as water, Add > Ocean), landscape (the Terrain page; setting by setting: `TERRAIN_ROCK_PARITY.md`) |
| Layout | Collections, Camera, Scene map | Collections, camera objects, annotate |

Two verbs are in the list of twelve but not yet in the verb bar: Terrain and Layout (the bar has ten verbs, with Model
today playing Layout's role). Adding them is a UI decision for the owner.

### 5.3 Heavy work uses Graph full view

Shader graphs, modifier-like chains and driver networks are node work. They open in Graph full view (the Graph
drawer at full size) with the same node editor. The Lens tray shows a summary and a button. No second node editor
is built for shaders: the Graph gets shader nodes as another node group.

### 5.4 Missing area to Orrastra home

| Missing area | Home | Notes |
| --- | --- | --- |
| Universal transform, locks, delta | Transform tray | Needs one pose per object, a core change. |
| Parenting, collections | Relations tray, Find groups | Format change: a scene-format migration. |
| Visibility and ray flags | Visibility tray | Needs Orrastra Render support. Pass to Cycles via USD. |
| Viewport display per object | Viewport display tray | Wire, X-ray and colour view modes come first. |
| Motion paths | Motion paths tray | Drawn in the shot as cyan data. |
| Custom properties | Custom props tray | Reuses promoted parameters. |
| Light and camera objects | Light bench, Data tray | Data already in `look/`; UI is the gap. |
| Shader graph | Graph full view, Materials tray | Largest single gap. Reuse `look.Material` as the default node. |
| Modifier-like deformers (Bend, Twist, Taper, Lattice, Hook, Shrinkwrap, Warp, Wave) | Nodes / Modifiers tray, node group "Deform" | Field Transform already gives the rigid case. |
| Constraints beyond joints | Constraints tray | Built on the rig joint solver. |
| NLA, shape keys, keying sets, onion skin | Animate bench | Dope Sheet gets an NLA mode. |
| Force field types | Physics tray, Simulate bench | More nodes next to Wind, Vortex. |
| View layers, passes, AOV, Cryptomatte | Render bench | Needed to hand clean renders to Blender compositing. |
| UV editor | Model bench, bottom pin | Image view panel already exists. |
| Curves, text, empties | Model bench Add menu | Undecided priority. |
| Multi-select, box select | Model bench | Marks are built (UI_DESIGN, "Many selected"). |
| Collections of objects | Find page, Relations tray | Same format change as parenting. |
| Grease Pencil, video editing, motion tracking, Line Art | Undecided | Owner decision needed. |

## 6. Summary

### 6.1 Counts per area

Each row of the tables in sections 2 to 4 counts once. Rows group related Blender features, so a "Missing" row can
stand for several settings. Counts are a guide to where the gaps are, not a feature total. 315 rows in all.

The counts were taken before the owner's rule on polygon-only features (2026-12-20): ten rows were then
re-tagged: "Field needed" (texture space, separate/join, region mesh operations, surface-point parenting; treat as
Missing) or "Not needed" (custom normals, Edge Split, Normal Edit, Weighted Normal, mesh cleanup: polygon repairs).

| Area | Have | Partial | Missing | Different | Not planned | Undecided | Unverified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2.1 Transform and relations | 0 | 6 | 10 | 2 | 0 | 0 | 0 |
| 2.2 Instancing, motion paths, custom properties | 0 | 2 | 2 | 1 | 0 | 1 | 0 |
| 2.3 Visibility | 0 | 1 | 8 | 0 | 2 | 1 | 0 |
| 2.4 Viewport display | 0 | 5 | 3 | 0 | 1 | 0 | 0 |
| 3.1 Object data by type (Blender Data tab) | 2 | 10 | 7 | 5 | 1 | 2 | 0 |
| 3.2 Modifiers (every Blender modifier type) | 13 | 12 | 19 | 5 | 4 | 1 | 1 |
| 3.3 Physics | 14 | 8 | 4 | 0 | 0 | 0 | 1 |
| 3.4 Constraints (every Blender constraint type) | 1 | 6 | 10 | 1 | 0 | 1 | 1 |
| 3.5 Materials, shader nodes and textures | 4 | 5 | 3 | 1 | 0 | 0 | 1 |
| 3.6 World, render, output, view layer and scene | 6 | 5 | 10 | 2 | 1 | 0 | 1 |
| 4.1 3D view modes | 2 | 5 | 1 | 2 | 0 | 1 | 0 |
| 4.2 3D view tools (toolbar) | 3 | 8 | 2 | 0 | 0 | 0 | 1 |
| 4.3 Edit-mode tools (against Blender's mesh edit toolbar) | 7 | 6 | 2 | 0 | 0 | 0 | 1 |
| 4.4 Sculpt tools | 8 | 1 | 4 | 2 | 0 | 0 | 2 |
| 4.5 Animation, node, data and file editors | 11 | 8 | 5 | 1 | 2 | 2 | 0 |
| 4.6 Geometry-node categories (Blender node menu) | 5 | 6 | 4 | 0 | 0 | 0 | 0 |
| **Total** | **76** | **94** | **94** | **22** | **11** | **9** | **9** |

Reading the counts:

- Most of Blender's per-object settings (section 2) are Missing. The cause is one fact: Orrastra has no universal
  object with a transform, parent, collection and visibility. Each solver kind has its own parameters.
- Physics, sculpting, hair, cloth and fields are strong: many rows are Have, and several go beyond Blender.
- Modifiers are mostly Different or Missing because the Graph replaces the stack. The missing ones that matter are
  the deformers.
- Several areas are built but not lit in the Stage verb bar (Sculpt, Rig, Paint, Light). Those count as Partial.
- Nine rows are Unverified. Run the app and check them before planning work on them.

### 6.2 Biggest gaps, ranked by effect on the UI

1. **A universal object**: one transform, parent, collection, visibility and custom-property set for every object kind,
   shown in the Object, Transform, Relations, Visibility and Custom props trays. Needs a scene-format migration.
2. **Light and camera objects**: the data is in `look/`, but the Light verb is "not ready yet" and cameras are one
   eye, target and fov. Depth of field and ray visibility depend on this.
3. **Shader graph**: no custom materials beyond Principled and the physical library. Needs shader nodes in Graph full
   view and a Materials tray.
4. **Deformers and constraints**: Bend, Twist, Taper, Lattice, Hook, Shrinkwrap, Warp, Wave and the copy, limit and
   follow constraints. They take the Nodes / Modifiers and Constraints trays.
5. **Animation tools beyond keys**: NLA, shape keys, keying sets, onion skin and motion paths. They take the Animate
   bench and the Motion paths tray.
6. **Render outputs**: view layers, passes, AOVs, Cryptomatte, film and depth of field, needed to feed Blender's
   compositor. They take the Render bench.
7. **Selection and organisation**: multi-select, box select, collections, an outliner hierarchy.
8. **UV editing, curves and text**: Model bench additions.
9. **Force field types and soft body**: more nodes beside Wind and Vortex.
10. **Owner decisions**: Grease Pencil, motion tracking and Line Art are Undecided and cost the most to
    add. They should be decided before any UI space is reserved for them.

### 6.3 What to do next

- Check the 9 Unverified rows in the running app and update this page.
- Pick the universal object (gap 1) as the first UI build: it unblocks the first five trays and needs a format
  migration (`SCENE_FORMAT.md`).
- Keep this page in step with `FEATURE_PARITY.md`. If a row here is Have and that page says Add, fix whichever is wrong.
- Mockups of the trays should go through the judges before any code, as for the other Stage panels.

## 7. Field health: examine and fix unified fields

Owner 2026-12-20: we do not need Blender's polygon repair tools, but we do need tools to examine and fix fields.
Blender has nothing to copy here; this is the list to build. Home: a HEALTH tray in the Lens (per object) plus a
Health view mode on the right leg (the whole shot), each finding clickable to frame it.

| Check | What it finds | Fix |
| --- | --- | --- |
| Distance health | Bricks where the stored distance is not a true distance (gradient length far from 1, the Lipschitz bound broken), which makes rays overshoot or stall | Re-distance (redistance pass on the bricks it reaches), one undo step |
| Holes and leaks | Surfaces that do not close (sign flips with no surface, open shells from imports or scans) | Close (fill by winding number), or mark as a shell on purpose |
| Thin walls | Parts thinner than the finest brick cell, which flicker or vanish at a distance | Thicken to N cells, or raise that region's brick level |
| Brick seams | Steps in distance or colour across brick and level borders | Re-blend the border cells |
| Overlaps and stray bits | Parts inside each other where a union was meant, and small floating islands | Union / delete islands below a size |
| Resolution budget | Where detail is finer than the bricks can hold, or bricks are finer than anything in them | Coarsen or refine by region |
| Paint and material gaps | Paint layers that miss surface cells, parts with no material | Bleed paint, assign default |
| Sim readiness | Fields a solver cannot use as-is (no inside, too thin for cloth collision, unbounded) | Says which and offers the fix above |

Each check is a command (so agents can run it), a picture (the Health view colours the problem cells), and a
number with a pass limit (so gates can use it).

