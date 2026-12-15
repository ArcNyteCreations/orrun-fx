# Hair, fur and creature appendages

Orrun FX grows, simulates and renders hair, fur and every other thing that grows out of a skin:
manes, whiskers, feathers, quills, spines, scales and tendrils. One system covers humans,
animals and monsters. This page is the design and the gate for each phase. Code lives in
`src/orrunfx/hair/`.

North star: a creature walks through wind and rain in a coat, its fur flattens under the
coat and dries back up, its quills rise when it is scared, and the shot renders as soft,
film-quality splats in Orrun Render or as curves in Cycles. The human UI does all of it
without AI; an agent can drive the same commands.

## The big choices

| Choice | What we do | Why |
|---|---|---|
| One model for every appendage | Every appendage is a **fibre**: a rod of points with a cross-section (round, flat ribbon or plate), a taper, a stiffness from a real material, and a rest shape. Feathers are a stiff rachis with a vane; scales are one-segment plates; quills are short, near-rigid rods on a hinge; tendrils are thick soft rods that can curl on command | One groom tool, one solver, one renderer. A monster that is half scales, half fur and has a tentacle beard is one groom, not three systems |
| Groom as fields, not stored strands | The groom is a set of fields over the body: direction (combed by strokes), partings, length, density, clump and curl. Strands are grown from roots by following the direction field and kept outside the body field | Fields work on any body without UVs (our bodies are SDFs), so a groom transfers between a human, a wolf and a monster of the same family. Memory: a groom stores strokes and parameters, not millions of curves |
| Roots are follicles on the skin sheet | Each root stores the skin triangle, barycentric coordinates and offset, like skin splats (`splatchar.splats.bind`) | When skin slides over muscle (anatomical rig), the hair moves with it. Piloerection (hair and quills rising) is a follicle angle, driven by the rig |
| Simulate strands, not cards | Guide fibres run in our own Warp solver: an implicit rod with a ghost rest shape (Augmented Mass-Spring, ICCV 2025) so a groom holds its style, plus a hair-hair grid for volume and friction, plus collisions against fields | Cards cannot clump, part or tangle. The ghost rest shape stops the "hair sags into spaghetti" problem every simple solver has |
| Collide with fields | Body: the anatomical rig's body field (one lookup per point). Cloth: distance to the cloth surface. Gas and wind: sample the gas solver's velocity grid | Field lookups are cheap and exact enough to rest hair on skin without jitter |
| Render as strand-aligned splats | Each segment becomes a thin, long 3D Gaussian along the fibre, with a fibre shading model (R, TT, TRT lobes) and pigment from melanin, as in the renderer's biophysical skin | Soft, film-like hair that sits in the same splat world as the skin, rendered by Orrun Render. Pigment, not paint: a family's hair colour is genetic, like their skin |
| Cycles fallback | Curves out as USD BasisCurves, shaded by Blender's Principled Hair BSDF (Chiang model) with the same melanin values | Final frames today come from Cycles; the fallback is also the reference the splat render must match |
| Render strands are made, not stored | Only guides (thousands) are stored and simulated. Render strands (up to millions for fur) are made each frame from roots, guides and the groom fields, on the GPU, from a hash of the root id | Fur at film density would otherwise need gigabytes per frame |

## Data

`hair.Strands` (in `strands.py`) holds fibres as flat arrays: points `(P, 3)` float32,
`counts` per fibre, a per-point radius and ribbon normal `N` (for flat fibres), per-fibre
`kind`, root triangle and barycentric coordinates, and free per-fibre and per-point extras
(`clump`, `melanin`, `wet`). On a graph wire they travel as a geometry with one open
polyline per fibre and these attributes:

| Class | Attribute | Meaning |
|---|---|---|
| point | `P` | position (m) |
| point | `width` | radius of the fibre at this point (m) |
| point | `N` | ribbon normal: which way a flat fibre (feather vane, scale) faces |
| prim | `kind` | `hair`, `fur`, `mane`, `whisker`, `feather`, `quill`, `spine`, `scale`, `tendril` |
| prim | `root_tri`, `root_uvw` | the follicle's skin triangle (three point numbers) and barycentric position in it, the same binding skin splats use |
| prim | `clump` | which clump the fibre belongs to (-1 for none) |
| prim | `id` | stable fibre id (the render-strand hash and the sim use it) |

Kinds and their physical defaults (`kinds.py`; keratin unless noted):

| Kind | Radius root to tip | Length | Young's modulus | Section | Notes |
|---|---|---|---|---|---|
| hair | 40 to 30 µm | 20 cm | 3.5 GPa | round | human scalp |
| fur | 20 to 8 µm | 2.5 cm | 3 GPa | round | dense, short |
| mane | 75 to 50 µm | 40 cm | 4 GPa | round | heavy clumps |
| whisker | 100 to 10 µm | 6 cm | 3 GPa | round | stiff, tapered |
| feather | 1 mm to 0.2 mm | 15 cm | 2.5 GPa | ribbon (vane 2.5 cm wide) | vane faces away from the skin |
| quill | 1 mm to 0.3 mm | 7 cm | 1.5 GPa (foam core) | round | near-rigid, hinge at the root |
| spine | 2.5 mm to 0.2 mm | 4 cm | 3 GPa | round | dermal spine |
| scale | plate 1.2 cm | 1.5 cm | 2 GPa | plate | one segment, overlaps the next |
| tendril | 6 mm to 1.5 mm | 30 cm | 50 kPa (soft tissue) | round | can curl on command |

## Phases and gates

Each phase is one PR, auto-merged when green. A gate is a script or test that prints numbers
and fails when one is out of bounds. Pod-heavy gates are started by hand only.

### H1: groom core (fields and growth)

`hair/` package: kinds, `Strands`, groom field (direction from comb strokes and a flow,
partings, lift off the skin), root scatter by density, growth by following the field and
staying outside the body, clumping, curl and frizz. Graph nodes **Hair Roots** and
**Groom Fibres** (category "Hair and fur"), so a groom is a graph and every number is a
parameter. Gate `python -m orrunfx.hair.gate`, on a head and on a four-legged creature body:

- follows the field: mean angle between a fibre and the field ≤ 5° (clump and curl off)
- never inside the body: every point at signed distance ≥ -0.5 mm
- partings part: fibres within 1 cm on opposite sides of a parting point away from each other (dot of tangents ≤ -0.5 for ≥ 95% of pairs)
- lengths: arc length within 2% of the asked length (curl off)
- 100k fibres × 16 points grown in ≤ 10 s on one CPU core class machine; peak extra memory ≤ 400 MB
- same seed, same bytes; every kind grows and round-trips through a geometry wire

### H2: fibre solver

Built (`hair/solver.py`, node **Fibre Solver**). One Warp thread runs one fibre. Each substep it
predicts with gravity and air drag toward the wind, then makes a few banded solves of that fibre's
whole implicit system: inertia, bending, style hold, stretch and body contact. The matrix is the same
for x, y and z, has bandwidth 2, and an LDLᵀ solve of it costs O(points). A last root-to-tip pass
then sets every segment to exactly its length.

- **Bending** is the second difference of three points, measured against the groomed one in a frame
  carried down the fibre. Its stiffness is E·I / l³, from the kind's real radius and Young's
  modulus, so the solve is exact for bending (no "more iterations = stiffer" drift, which plain
  XPBD showed: a hair sagged 30× too far).
- **Style hold** is the ghost rest shape of Augmented Mass-Spring: each point is pulled toward its
  groomed place, carried by the root's motion. It is strongest at the root and falls off toward the
  tip. Hold 0 gives pure physics.
- **Roots** clamp the first two points to the follicle's frame. **Bodies** are signed distance grids
  that move rigidly (the node fits the body mesh's motion each frame). The rig's deforming body
  query replaces them when it lands.
- Follow-the-leader's velocity correction is off. It made resting hair creep (108 mm/s p99), and
  without it the solver only ever loses energy.

Gate `python -m orrunfx.hair.sim_gate` (CPU results, Dec 12):

| Check | Limit | Measured |
|---|---|---|
| cantilever tip vs Euler-Bernoulli, 48 segments | ≤ 5% | 0.7% (24 segments: 9% soft, from lumped mass) |
| holds a groom: drift over 3 s after 2 s settling | ≤ 1 mm | 0.29 mm |
| holds a groom: p99 speed at rest | ≤ 2 mm/s | 0.28 mm/s |
| stretch in a ±30° 3 Hz head shake (about 2 g) | ≤ 1% | 0.000% |
| penetration in the shake, lowest 1% | ≥ -0.5 mm | +0.29 mm (worst point -1.0 mm) |
| energy gain, 10 s free swing without damping | ≤ 1% | 0.00% |
| 20k guides × 25 points on the 4090 | ≤ 8 ms per frame | GPU CI test after merge (CPU: 5k guides 356 ms) |

Hair-hair volume (a velocity grid) moves to H7, where it pays for itself with wet clumping and
cloth on hair. Known limit: above about 90 points per fibre, float32 loses the banded solve. Guides
use 16 to 48 points.

### H3: groom tools in the app

Built. Grooming is data: a **Groom Strokes** node holds strokes (brush, radius, strength, points along the
skin) as JSON, wired into Groom Fibres' `strokes` input, so a groom stays editable, is saved as its recipe and
travels to another body. Brushes:

| Brush | What a stroke does |
|---|---|
| comb | fibres near it point along it (bends the groom field) |
| part | fibres point away from it (a parting) |
| length | longer, or shorter with strength below 0 (cut a fringe) |
| density | thins fibres out (drops roots by a stable hash, so it never flickers) |
| puff | lifts fibres off the skin (more lift and volume at the roots) |
| clump | gathers fibres into locks (below 0 loosens) |

- The viewport's **Groom tool** (tool shelf, brush icon) draws a stroke on the skin (ray against the shown or
  template mesh) and sends `groom_stroke` to the selected Groom Strokes node (or the first, or a new one wired
  into the first Groom Fibres). Agents call the same `groom_stroke` / `groom_clear` commands (MCP group `hair`).
  Every stroke is one undo step.
- The viewport shades fibres (Kajiya-Kay, in bands) with a colour from melanin and redness, the same
  pigment parameters Principled Hair reads (H4).
- A stroke regrows only the fibres it reaches: each fibre's path depends only on the field along it, so after a
  comb or part stroke only fibres whose old path came within the stroke's reach are regrown; length and puff
  regrow the roots under the brush; density and clump regrow nothing. The result equals a full regrow
  exactly (test).

Gate `python -m orrunfx.hair.groom_gate` (20k fibres on a head, a scripted session: part the top, comb the
right side forward, cut a fringe, puff the crown, clump the back), 4-core CPU:

| Check | Result | Limit |
|---|---|---|
| parting | 100% of 222 pairs | ≥ 95% |
| lowest point | +0.72 mm | ≥ -0.5 mm |
| follows the field | 0.31° | ≤ 5° |
| fringe length | 0.40 of full | ≤ 0.7 |
| stroke to new fibres (median) | ~0.5 s (0.2 to 0.6 s) | ≤ 0.8 s |

The 100 ms per stroke target for 20k fibres is not met by numpy growth; on a CUDA GPU growth runs in Warp (H3b).

### H3b: growth on the GPU and brush handling

Built. `hair/grow_wp.py` grows fibres in a Warp kernel, one thread per fibre. It uses the same field (flow,
crown flow, comb and part strokes tested against a padded box, lift, volume, hang) and the same RK2 steps with
push-out. The skin is a `wp.Mesh`: exact closest point by BVH, with the smooth vertex normal there. Pushing
modified points back out and finding the skin normals run on the GPU too. Tips match numpy growth within
0.08 mm median (test). It runs for mesh skins when a CUDA device is present. On the CPU, numpy stays faster,
because Warp's CPU launches use one thread. `ORRUNFX_HAIR_WARP=1` forces Warp and `=0` turns it off. The GPU
gate test (`gpu` marker) checks a median of ≤ 100 ms per stroke for 20k fibres.

Brush handling follows the design authority's review:
- a brush circle on the skin follows the mouse, with an inner ring for strength;
- F drags the radius and Shift+F the strength. A click keeps the value; Esc or a right-click cancels;
- Ctrl while stroking inverts the brush: shorten, thin back, unclump, comb the other way;
- Esc or a right-click cancels a stroke;
- a notice appears when the tool makes a Groom Strokes node;
- each strand keeps its own pigment in the viewport.

Shift for smooth comes with the smooth brush. Brushes as separate tools plus a header strip (radius, strength,
falloff) come with the Groom workspace.

### H4: Cycles fallback

Built. `export_hair(node, path, start=None, end=None)` (MCP group `hair`) writes a node's fibres to USD
(`hair/usd.py`, plain text; `.usdc` with usd-core):

- Round fibres become one `BasisCurves`: cubic Catmull-Rom, `wrap = "pinned"` so every curve runs through its
  root and tip, and `widths` per point (diameters, 2 × the fibre radius). Each curve carries `melanin`,
  `melanin_redness`, `kind_index` (into `customData.kinds`) and `displayColor`.
- Flat kinds become a `Mesh` of ribbons facing off the skin (`hair/usd.py` `ribbon_width`). A feather vane
  starts past a bare quill and narrows to the tip; a scale is broad with a rounded tip.
- A simulated groom (Fibre Solver) is written as time samples over `start..end`.

`orrunfx-blender groom.usda` imports it with Blender's USD importer. Curves become Blender hair curves, with
the primvars kept as curve attributes. The curves get **Principled Hair (Chiang, melanin parametrization)**,
with Melanin and Melanin Redness read from each curve's attributes and a little random colour. Ribbons get a
Principled BSDF coloured from `displayColor`. A groom on its own is framed by its bounds, with no glass tank.

Gate:
- the export matches the groom exactly: counts, points within 1 µm, widths and melanin;
- a feather ribbon has zero width at the quill and full kind width mid-vane;
- a simulated groom writes time samples equal to the solver's frames;
- in Blender 5.3 (bpy, CI job "Blender render"), every curve, point (within 10 µm), radius and melanin value
  comes through;
- the material is Principled Hair Chiang with both pigment sockets linked;
- ribbons are not dressed as boxes;
- the animated curves match frame 2;
- a frame renders in Cycles.

Sizes, from a 3,000-hair groom (17 points each): 2.4 MB as `.usda`, 0.65 MB as `.usdc`.

### H5: splat hair

**Direction (Tora, 12 December 2026):** final frames come from Orrun Render, so H4's Cycles path is a test
yardstick, not the product. H5 is the product path, built in two parts with the renderer thread.

**H5a, the fibre splat contract (built).** `export_hair_splats(node, path, start=None, end=None)` (MCP group
`hair`, `hair/splats.py`) turns every fibre segment into one Gaussian:

- centre = segment middle, local x axis = strand tangent, local z = the fibre normal (which way a ribbon faces);
- `scales` = (half segment length, fibre radius, fibre radius), so a renderer can treat a hair row as an exact
  **capsule**, which gives the offset `h` across the fibre that a hair BSDF needs;
- `hair` (n, 5) per Gaussian = melanin, redness (pheomelanin share, the skin pigment model), longitudinal
  roughness, azimuthal roughness, cuticle tilt in degrees. Defaults follow Principled Hair (0.3, 0.3, 2°), with
  smoother whiskers, quills and spines. A NaN row means "not a hair": feather vanes and scales are flat Gaussians
  (wide along the ribbon, thin through it) with an albedo until a ribbon BSDF exists;
- `fibre` and `segment` per Gaussian, `ids` and `kinds` per fibre, so the renderer can tell fibres apart.

Files: `.npz` (one frame; the renderer's tests load it without importing the app) or `.usda`/`.usdc`: a
`ParticleField3DGaussianSplat` prim, the schema the character packages use, with `primvars:orrun:hair`
(float, element size 5, -1 for "not a hair" because USD text has no NaN), `orrun:fibre`, `orrun:segment` and
`splatchar:albedo`. A simulation writes positions, orientations and scales as time samples. Memory: 82 bytes per
Gaussian (26 MB for 20,000 hairs of 16 segments). The renderer's fixture is `tests/data/hair/groom_small.npz`
(400 hairs plus 24 feathers), rebuilt with `python -m orrunfx.hair.splats_fixture`.

Gate: capsule ends equal the fibre points within 1 µm; frames orthonormal and right-handed; pigment equals the
node; NPZ round trip exact; USD read back by usd-core within 1 µm; time samples per frame.

**H5b, the hair BSDF in Orrun Render (renderer thread, next renderer phase after N2).** Agreed with the renderer
thread: hair rows stay in the same Gaussian BVH, but the hit test for a hair row is an analytic ray-capsule
intersection (exact `h`, hard edge); Gaussian falloff stays for far level-of-detail fur only. The BSDF starts
from the near-field microfacet hair model of Huang et al. (EGSR 2022), energy conserving, IOR 1.55. Chiang 2016
(Cycles' Principled Hair) is the yardstick only. Dense-fur multiple scattering in real time goes with the
renderer's light caches (N3). Gates: a white-fibre furnace test within 0.5%, then a 20k-hair groom against the
H4 Cycles render (FLIP and colour difference), with Gaussian count and memory reported.

### H6: creatures

**H6a, fibres that move on their own (built).** Fibre Solver **version 2** (`hair_sim`; old scenes keep
version 1 until upgraded, `tests/data/scenes/format2-hair-sim-v1.orrun`) adds three animatable parameters.
Each one changes the fibres' **rest shape** (`hair/actuate.py`, `FibreSolver.set_rest`), so the fibres get
there by physics and are never placed: a raised quill still swings when the body jolts, and a soft tendril
still sags in air.

- **Raise** (0..1): piloerection. The fibre turns about its follicle, around a hinge axis that lies in the skin.
  It turns from its groomed angle toward the kind's `erect` angle (quill 85°, spine 80°, fur 70°, hair and
  feather 45°, mane and whisker 40°, scale 30°; tendrils curl instead). The skin normal comes from the body at
  each root's triangle. A rig will drive Raise from `piloerection:<region>` once the rig's channels land (A9).
- **Curl** (1/m) and **Curl direction** (degrees about the root; 0 = away from the skin, 180 = toward it): a turn
  of curvature × length at every joint, carried down the fibre with no twist. A straight fibre becomes an exact
  arc.
- Ribbon normals now turn with the fibre: the follicle's turn, then the smallest turn from rest tangent to
  current tangent. So a feather vane stays square to its rachis and does not twist.

Changing Raise or Curl over time keeps one simulation running. Changing a value at a frame that was already
simulated starts the simulation again from its start frame.

Gates (`tests/hair/test_creatures.py`):
- a raised quill's hinge is exact, and the whole quill under gravity is within 2° of its raised rest
  (measured 0.03°; above 75° above the skin);
- a tendril asked to curl reaches its target curvature within 10% (measured 0.3% by 3 s). This runs without
  gravity, because a 5×10⁴ Pa tendril cannot hold its own weight in air;
- feather vanes stay within 5° of square to the rachis, and twist less than 5° between points, in wind;
- a straight fibre curled to k has a discrete curvature of exactly k (0.1%), with its lengths kept;
- an animated Raise rises steadily in one simulation.

**H6b, scales that never pass through each other (built).** The **Scale Layering** node (`hair_scales`,
`hair/scales.py`) goes after the groom, or after posing or the Fibre Solver, and re-layers every frame. Other
kinds pass through it.

- Every scale is a flat plate hinged at its root. A plate that reaches over the next one lies on top of it. The
  order comes from one "upstream" potential, solved by least squares over neighbours so that its gradient
  follows the plates' directions. That makes the order global, with no cycles.
- Plates are settled downstream first. Each one rises about its hinge to the smallest angle (step, then bisect)
  at which its outline clears every plate under it by **Gap**, and every plate under it stays below it. Plates
  only rise; they never sink into the skin and never bend.
- Scales that sit side by side, where no hinge angle could clear them at the roots, narrow to the room they
  have. The limit is **Min width** (default 0.5), and the result is written as `width_scale`, which the USD and
  splat writers read. A scale that would have to pass **Max lift** (60°) stops there and is marked `crowded`.
- **Even spacing** on Hair Roots (new parameter; old files keep random roots) thins four times as many random
  candidates down to the count, removing the most crowded first. Real scales and feather tracts grow in rows,
  not at random.

Gate (`tests/hair/test_scales.py`, a 20 × 20 cm patch of 300 scales):
- the groom alone has crossing plates;
- after layering, no plate crosses another (triangle against triangle), with none crowded and no lift above 15°;
- bent onto a cylinder of radius 10 cm and of 5 cm (concave, which crowds them: 238 and 87 crossings), there
  are 0 crossings, with lifts at most 14°;
- roots and lengths are kept.

A 10 cm sphere with 400 scales also comes out with 0 crossings at rest. Squashing it 15% toward its centre
leaves 4 plates crowded, where the flow converges at a pole, and 3 crossings. That pose is beyond what skin
does. Speed is about 1 s for 300 scales and 9 s for 600 on the CPU (plain Python loops), so a Warp port is
needed before film counts.

**Still to do in H6.** Manes as long heavy clumps move to H7, because a clump that holds together needs the
hair-hair grid. Feather barbs as splats wait for the renderer's ribbon flag.

The original plan for H6 listed: feathers (rachis plus vane that stays flat until ruffled, barbs as splats),
quills and spines (near-rigid, hinged, piloerection from the rig), scales (overlapping, sliding, never through),
tendrils (thick soft rods with curl actuation), and manes (long heavy clumps). Its gates were: scales overlap
in rest and pose with no plate through another; a tendril reaches its curvature within 10%; a raised quill is
within 2°; vanes are within 5° of flat at rest.

### H7: the world touches the hair

**H7a, hair touching hair (built).** The Fibre Solver has three new parameters: **Hair friction**, **Hair
volume** and **Hair squash**. At their defaults (0, 0, 0.25) they are off, and old files behave as before
(`ADDED_PARAMS`). They run a grid pass after every substep (`hair/contact.py`, `HairGrid`). Hair-on-hair contact
is a crowd effect, so it is done on a grid, not pair by pair. Petrovic et al. 2005 and McAdams et al. 2009 are
background for the approach only.

- Points spread their mass, momentum and hair volume onto the grid. The cells sit on a fixed lattice, so they
  are the same cells every substep.
- **Friction** moves each point's velocity toward the grid's local velocity. This keeps momentum exactly and
  only ever removes energy. Clumps and manes move as a mass.
- **Volume:** each point remembers how packed hair was around it in the groom, measured with the same
  interpolation, so a groom at rest has no excess at all. Where hair now packs denser than that by more than
  Squash, points are pushed down the gradient of the excess. The excess is measured in units of the groom's
  typical packing and capped, so a lone tip cannot blow up. Packing is measured against the groom, not as an
  absolute fill, because each guide stands for many render hairs.
- The pass changes velocities only. The next substep's solve moves the points, so lengths, bending and body
  contact stay exact.

Gates (`tests/hair/test_hair_contact.py`):
- the friction pass keeps momentum and never adds energy;
- with contact off, results are bit-identical;
- falling hair (no hold, 1,500 guides): packing at the 95th percentile is under 1.3× the groom (measured 1.21
  against 1.42 with contact off). The densest 1% is at least 15% lower (1.32 against 1.66), and the median stays
  above 0.75 (0.88), so the hair is not blown apart;
- mane clumps in a 4 m/s wind spread at most 80% as much with friction 0.3 (measured 74%: 12.3 mm against
  16.6 mm). Raising friction to 0.5 gives no more, because what is left is spread finer than a 12.5 mm cell.

Cost: the grid pass adds about 40 to 60% to a CPU step. Volume above about 5,000 overshoots, so the UI's soft
range stops there.

**H7b, moving air (built).** Hair joins the shot's shared clock as its own solver, so it can feel the other
solvers. In the graph: a groom goes into a **Hair Object** node (settings: Hold, Stiffness, Damping, **Air drag**,
Still-air wind, Substeps, the H7a hair-on-hair settings; "body" keeps fibres out of the creature), which goes
into a **Hair Solver**; a **Gas Solver** coupled into it with a *field* wire (`set_coupling gas hair field`)
blows on it. The Fibre Solver node stays as it was, for grooming previews.

- *Real air drag.* Each fibre point feels the drag of a thin cylinder of its own thickness and density:
  1/2 ρ C_d d |u| u per length with White's C_d = 1 + 10 Re^-2/3, taken implicitly (fine hair in a gust is drag
  dominated). Feather vanes and scales add a flat plate's drag (C_d 1.2) on the air square to the vane; the
  vane's normal is rebuilt every substep from the fibre's shape in the same carried frame as bending. Air drag
  1 = real air; the old art-directed `drag` (1/s) stays on the Fibre Solver node.
- *Gas air.* Every fibre point samples the gas solver's velocity with the gas package's own sampler (staggered
  faces plus the domain's wind; still air outside busy tiles), read only; the gas code is unchanged. The hair
  does not push the air back (a groom's drag is far below what a gas voxel resolves).
- *Clock.* Like the gas, the hair is called on every handover of the other solvers and steps only its own
  substeps per frame, spread evenly, so adding hair never changes the other solvers' handover rate.
- *Files.* A Hair Object in a scene file is only its settings and a key; the cooked fibres and the body's
  distance field stay in memory (`hair/cooked.py`) and are cooked again when the shot opens.
- *Scale fix.* Each fibre is now solved around its own root, not the world origin, so a creature a kilometre
  away simulates as at the origin (float32 positions there lose the micrometre steps a substep makes).

Gates (tests/hair/test_hair_air.py): a free fibre falling broadside settles at its real terminal speed within
1% (human hair 0.45 m/s, fur 0.20, whisker 1.12); a feather falls face-on at the plate's terminal speed (1.35
m/s, a quarter of its rachis alone) and edge-on at the rachis's; a gas domain's wind and the same still-air wind
give exactly the same shot; a 6 m/s fan combs the fibres facing it 5 cm or more downstream; a groom 1 km from
the origin matches the one at the origin to 0.5 mm.

Known limit: a fibre with no root at all (only in tests) drifts slowly in the float32 banded solve, because a
free rod's bending matrix is near singular; rooted fibres are not affected.

**H7c, cloth over hair, one way (built).** Couple the cloth solver into the hair solver
(`set_coupling cloth hair one_way`). At every handover the cloth hands over its garments and straps as one mesh
(`surface()` on both cloth adapters, read only: points, velocities, triangles, collision thickness; ZOZO's
velocity is the change between its last two frames). Between handovers the mesh moves on with those velocities.
After each fibre substep (`hair/cloth_contact.py`), every free fibre point near the cloth is checked:

- *Crossing.* A ray from where the point started the substep, carried along with the cloth's own motion there (a
  cloth sweeping past a still point crosses it too), to where it is now. A crossing puts the point back on the
  side it came from.
- *Thickness.* Otherwise the point keeps its side, and is held half the cloth's thickness plus its own radius
  plus 0.3 mm off it. Folds and layers never flip a point's side.
- *Velocity.* The point takes the cloth's velocity along the normal and loses `friction` (0.3) of the rest.

Gates (tests/hair/test_hair_cloth.py): a sheet rising at 0.5 m/s through hanging fibres sweeps them up and
lets no free point through until it reaches the roots. A 60 cm square dropped over a head of 25 cm hair drapes
over it; under 5% of the fibre points hanging beside it end up through it (3.6% measured, about 30% without the
contact). "Through" means the fibre, walked from its root, crosses the cloth an odd number of times. The hood is
chaotic (a 0.1 micrometre nudge moves the result several times over, on the CPU as on CUDA), so each hood gate
runs four fixed nudged seeds and every one must pass (#365). The earlier measure (which side of the nearest face a
point is on) misread folds: in one run 43 of 45 "through" points were still under the cloth, and it missed real ones.

Known limit (one way): the cloth presses down to the skin, where real cloth would rest on the hair. Between guides
(150 guides on a head are about 3 cm apart) it reaches the skin and slides under a guide's pinned root, and that
whole fibre is outside. H7c-2 makes it two-way: on the VBD cloth a lagged per-vertex
force from the hair (the cloth thread adds the hook); on ZOZO, which runs whole frames, a second pass against the
hair's volume as an animated collision mesh.

**H7c-2, cloth resting on the hair, two way (built, VBD cloth).** Make the rule lagged
(`set_coupling cloth hair lagged`). Every push also records the momentum the fibre point lost against the cloth,
counting only the speed it came in with (relative to the cloth, before the push) and the friction, never the
position fix, so an overlap found late is not fired back into the cloth as a kick. It is spread on the triangle's
corners, and the mean over the handover goes back to the cloth (`HairSolver.surface_forces` ->
`ClothSolver.set_surface_forces("hair", forces)`), which adds it as an outside force until the next handover.
Resting hair hands the cloth its weight, m g. A guide stands for many real hairs, so the Hair Object's
"Hairs per guide" (`represents`, default 1) scales what it pushes: 150 guides for a head's ~90k hairs is 600. ZOZO cannot take forces mid-frame: the Coupler catches its
`NotImplementedError`, keeps the rule one way and warns once (the two-pass ZOZO route is still to come).
The momentum alone does not hold a hood up: guides are centimetres apart and the cloth drapes between them onto
the skin (#365). So two way, the VBD cloth also collides with the hair's **volume**: at every handover each Hair
Object hands over a closed shell round its fibres (`HairSolver.volume_hulls`, the `hair/hull.py` shell also used
for ZOZO's second pass: an icosphere whose every vertex sits 2 mm outside the farthest fibre point within 12
degrees of it, never inside the scalp) with its velocities, and the cloth keeps a static mesh shape whose points,
bounds and BVH are moved to it (`ClothVBDSolver.set_volume_collider`). Limits: to the cloth the hair is a firm
shell (it does not squash under a heavy hood), and the shell is star-shaped about the body's centre (heads, manes,
bodies of fur; a strand curling back behind itself is wrapped by its outer turn). Hair Object version 2 does this
(`cloth_rests_on_hair`); version 1 nodes in old scenes keep the momentum-only behaviour.
Gates: fibres lying on a still sheet press on it with the weight of their free points, within 10%
(tests/hair/test_hair_cloth_two_way.py); the hood over 150 guides x 600 hairs leaves under 1% of the fibre
points beside it through it on every seed (0 measured on the CPU; 0.9-2.1% before the volume; slow), and no cloth
point ends up more than 1 mm inside the shell.

**H7d, singeing (built).** Couple the gas solver into the hair solver (`field`, as for wind). When the gas carries
temperature (`GasField.temperature`, K above ambient), every fibre point is a thin keratin cylinder heated by
forced convection (`hair/heat.py`, lumped: Biot ~1e-3):
dT/dt = (T_gas - T)/tau, tau = rho c d / (4 h), h = Nu k_air / d, with Nu from Hilpert's cylinder correlation,
floored at the still-air value. In still air a hair has tau of about 0.2 s, so a hair in a flame reaches the
flame's temperature in a fraction of a second and cools as fast once it leaves.
Damage is a rate. Nothing happens below about 200 C, where keratin starts to denature. At about 350 C and
above, a point chars fully in 0.25 s. A charred stretch keeps 40% of its length, kinks (each point its own
fixed direction), darkens toward char in the viewport and stays that way when it cools. The rest shape is
remade only when the char has grown by 0.02 somewhere.
Gates (tests/hair/test_hair_singe.py, slow): hair over a 600 K torch singes and shrivels (median singed fibre
under 70% of its length) and is drawn dark; fibres the heat never reached keep their exact rest length; 140 C
air warms hair but singes nothing.
Known limits: burning hair does not feed fuel or heat back to the gas yet. Char does not make fibres brittle, and
singed tips do not break off.

**H7d, wet hair (built).** Couple the fluid solver into the hair solver with a field wire
(`set_coupling fluid hair field`). The particle liquid shares its positions, velocities and neighbour grid
(`SPHFluidSolver.liquid_field()` -> `coupling.liquid.LiquidField`, read only). For every fibre point and substep,
`hair/wet.py` does the following:
- *Immersion.* phi is the liquid's SPH density at the point over its rest density, and the water velocity is the
  same kernel's weighted mean.
- *Under water.* Archimedes' lift (rho_w / rho_f of gravity: keratin weighs 23% of its air weight) and the thin
  cylinder drag of the air model with water's density and viscosity, both scaled by phi.
- *Wetness.* w soaks to 1 within 0.05 s under water and dries linearly over the Hair Object's "Drying time"
  (`dry_time`, 1200 s by default; 0 never dries). Wet hair carries its own weight of water at w = 1, so it hangs
  heavier with the same stiffness, and the viewport draws it darker.
- *Clumping, in air only.* Under water there is no meniscus, so hair floats loose. In air, water bridges pull wet
  neighbours together. The capillary force (2 gamma per unit length) is tens of thousands of g on a hair, so it is
  a fast position relaxation (5 ms) toward the wet neighbours' centre rather than a force. It moves positions
  only, so it adds no energy. A guide stands for a wisp, so neighbours are other guides within 1.5 times the
  typical root spacing.

Gates (tests/hair/test_hair_wet.py):
- Dipped tips soak while the roots above the water stay dry.
- Under water the hair stays loose.
- Out of the water the tips clump 3.7 times tighter than dry, with the gate at 3x.
- Once dry, the clumps open back to the dry spacing, within 5%.
- Soft fibres held out sideways droop under 40% as far under water as in air.
- Slow test: hair dipped into a simulated SPH pool gets wet below the waterline and stays dry above it.

Known limits: the water is not pushed aside by the hair and does not lose the water the hair carries away.

**H7c-2 for ZOZO, hair side (built).** ZOZO runs whole frames and needs its colliders when its session is built,
so hair pushes back on it over the whole shot in two passes. Pass 1 runs the cloth with the hair one way. The
hair's volume is then baked for every frame (`bake_hair_hull object path frames`, `hair/hull.py`). Pass 2 reruns
ZOZO with that hull as one more animated collider.
The hull is a closed icosphere shell with one topology for every frame and no zero-area triangles. It is
star-shaped about the body's centre: each vertex sits just outside the farthest fibre point within 12 degrees of
its direction, and never inside the scalp.
Still to come, from the cloth thread when it resumes: a per-frame points field on MeshCollider and the ZOZO
keying that reads it.

### H8: fur at film density

Render fibres made on the GPU each frame from guides and the groom fields (never stored),
with screen-size level of detail. Gate: 2 million fur fibres on a creature in ≤ 2 GB of GPU
memory and ≤ 50 ms per frame to make; matching H5's look at the same density.

**H8 (built).** `hair/fur.py`. Only guides are groomed, stored and simulated; the coat is made from them every
frame and never stored.

- **Binding, once.** `bind_fur` spreads the render follicles over the rest skin (triangle + barycentric, like
  guides and skin splats) and ties each one to its 4 nearest guides. The weights fall smoothly to zero at the
  fifth guide, so the blend never jumps when the neighbours change. Length jitter, frizz phase and a
  level-of-detail rank are hashed from the fibre id. 76 bytes per fibre. The Fur node binds on the first
  frame it cooks (like the Fibre Solver's rest body); a pose changes the follicle spread only slightly.
- **Each frame.** Each render fibre blends its guides' shapes. Each shape is first turned by the smallest rotation
  that takes the guide's skin normal to the fibre's own, so the blend holds on curved skin and moves exactly
  with the body. The fibre then gathers toward its nearest guide's strand (clump, rising from root to tip), adds
  frizz in a plane taken from its skin triangle, and keeps off the skin's tangent plane. The inputs are the
  posed skin and the guides now, from the groom or the Fibre Solver. A neighbour guide that points more than
  60 degrees away from the nearest one right now (across a parting, even a freshly combed one) gets no weight.
- **Level of detail by screen size** (stochastic pruning). With a camera, a fibre is kept when its fixed
  hashed rank is under `f = min(1, (projected root spacing / 0.7 px)^2)`, and a kept fibre widens by `1/f`
  (up to 64x), so the coat covers the same area. A fibre kept far away is also kept close up. A fibre
  budget scales `f` down evenly. Follicles off screen (a view-projection matrix with a margin) are dropped.
- **Two engines, one result.** One Warp kernel runs on CUDA. It uploads the binding once and reuses its frame
  buffers, so a frame allocates nothing, and only the made count comes back to the host. numpy works in chunks
  on CPUs. The two agree to 1e-5 m, and the test runs the kernel on Warp's CPU device.
  `ORRUNFX_HAIR_WARP` picks the engine as it does for growth.
- **In the app.** The **Fur** node (`hair_fur`) takes guides (a groom or a Fibre Solver) and the skin they grew
  on, posed or not. Its settings are Fibres, Shown fibres, Clump, Frizz, Length jitter, Density map and Seed.
  The wire carries only the shown fibres: an even pick that widens to cover the same skin. The binding is cached
  per node (the last four Fur nodes) and made again only when the skin topology, the guides' follicles or the spread settings change.
  `export_hair_splats` on a Fur node makes every fibre, not just the shown ones, for Orrun Render. The
  **Hair Object** has **Fur fibres** (`fur`, an added parameter). With it set, the hair solver makes the coat
  from the simulated guides every frame. The viewport shows up to 60,000 of those fibres, coloured, wetted and
  singed by their nearest guide. `HairSolver.fur(name, shown=None)` gives all of them.

Gate `python -m orrunfx.hair.fur_gate` runs on the H1 creature. It uses 2 million fibres on CUDA and 200,000 on
a CPU. Numbers measured on a CPU with numpy:

| Measure | Result | Limit |
|---|---|---|
| Look: fur made from 2,000 guides vs 20,000 fibres grown through the groom field at the same roots, mean / p95 angle | 4.8 / 18 degrees | 6 / 25 |
| Covered area (length x width) vs grown | 0.9% | 5% |
| Lowest point vs the body | +0.13 mm | -0.5 mm |
| Rigid motion (skin and guides moved and turned) | 1e-4 mm | 0.01 mm |
| Level of detail at 40 m: fibres kept, area kept | 31%, within 0.2% | under 50%, 12% |
| Budget overshoot | 2.5% | 5% |
| 200k fibres from 20k guides, numpy (4 cores) | 0.69 s per frame, 130 MB | 6 s and 1 GB per million |

The look error shrinks as guides get denser: the mean is 8 degrees at 1 guide per 20 fibres and 2 degrees at
1 per 2. The 2-million-fibre GPU limits (50 ms, 2 GB) are checked by `test_fur_gate_two_million_on_gpu` (gpu
marker) on the GPU runner. The device memory budget is about 76 B binding + n x 16 B output per fibre: about
400 MB for 2M seven-point fur fibres.

Known limits: the skin keep-out uses each fibre's tangent plane, not the body field, so deep creases can catch
tips. Points per fibre are not reduced with distance yet. Shading the made fur in Orrun Render uses H5's
splats (`fibre_gaussians`); a GPU path straight into the renderer's buffers, which skips the host, is next.

## Coordination

- **Anatomical rig thread**: owns the body field, skin sliding and follicle motion. Hair
  asks it for: a signed distance and gradient lookup of the posed body; the posed skin
  sheet triangles (to move roots); a per-region piloerection value (quills, fur). Hair gives
  back: nothing it needs to read; fibres are an optional load on the skin later.
- **Cloth threads**: cloth gives a surface hair collides with; H7 makes it two-way.
- **Orrun Render**: hair adds a fibre shading model and strand-aligned splats (its R4).
- **Field modeling**: groom fields reuse the field ideas; no second SDF engine.

## Licences and outside tools

H1 to H3 use only numpy, scipy and Warp, already dependencies. The Augmented Mass-Spring
paper is followed from its text (no code used). Blender (H4) is already in
`components.toml`. Any new tool gets a `components.toml` entry in the phase that adds it.
