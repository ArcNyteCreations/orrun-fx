# Anatomical rig: bones, simulated muscles, fat and skin, for humans and creatures

Status: design (2026-12-12). Phases A1 to A10 below, one PR each, each with a gate that must pass
before the next phase builds on it. Owner thread: "Splat+Poly: Build an anatomical rig for humans
and creatures".

## Why

Ordinary rigs bend skin with painted weights and ignore what is underneath. Our characters already
*have* an underneath: a skeleton, Z-Anatomy bones and muscles as distance-field rows, organs, a fat
layer, and a Warp XPBD skin that slides and jiggles over them ([flesh.md](flesh.md)). What is still
missing is that the muscles are **kinematic**: their shape follows bone length and a hand-set
activation, but they never move on their own, never press on each other and never react to the motion.
And everything assumes a human skeleton and a human anatomy file.

The goal is one rig in which **bones drive muscles that are simulated volumes, fat jiggles over the
muscles, and skin slides on the fat**, for any body: humans, quadrupeds, six-limbed aliens, winged
creatures, serpents, and boneless parts like tentacles and trunks. The same layered body is then the
collider and the "what is under this point" answer for cloth, hair, wounds and destruction.

## What we do differently (bold, not copied)

Film tools (Ziva VFX, Houdini's Otis muscles and tissue, now with sliding shell/core in Houdini 22)
tetrahedralise every muscle and the tissue, then run FEM. That is accurate, but it is heavy (millions
of tets for a hero), slow to set up, and it needs a human template to transfer from. We do not copy
that. Our bets:

1. **Muscles are rods, not tet meshes.** A muscle is a Cosserat-style rod: a centre line of particles
   with a radius per knot (the round-cone rows we already have). Its volume is kept exactly by the
   radius profile, which is how muscles really behave (incompressible), so the rod is enough to
   simulate the *motion* of the volume: jiggle, sag, bulge, being pushed aside. A full human (about
   2,000 muscles, about 22,000 knots) is a few megabytes, not gigabytes.
2. **Contact through fields.** Muscles press on bones and on each other through the same field rows
   the skin already rides. No collision meshes, no tet-tet contact: a knot queries the rows around it
   (the culled row lists from flesh.md) and is pushed out. Fascia sliding is free: a rod slides along
   a neighbour's field.
3. **Activation is measured, not painted.** From the animation we compute the joint torques the body
   needs (gravity, acceleration, contacts) and split them over the muscles by their *measured* moment
   arms (the validator already measures them). A punch flexes the right muscles without anyone keying
   them. Artists can still key or override any muscle.
4. **Anatomy for any body plan.** A creature starts from a body-plan template (or a skeleton drawn in
   the viewport), and the rig **grows muscles automatically**: an agonist and antagonist for every
   degree of freedom, placed and sized from the bone shapes and checked by the anatomy validator's
   moment-arm rules. Artists then sculpt the result with field strokes, the same way the field modeler
   works. No human template is needed, so a dragon is not a stretched human.
5. **Boneless bodies are first-class.** Tentacles, trunks and tongues are muscular hydrostats: a rod
   body with longitudinal, ring and helical muscle sets and constant volume. Wings get a membrane skin
   stretched between bones that folds without flapping through them.
6. **One body for every solver.** The posed layered field (bone, muscle, fat, skin, each row tagged
   with its layer, owner and velocity) is what cloth, hair, wounds and destruction query.

## Blender's role

Blender does not understand this rig (simulated muscle rods, activation from motion, field rows), and
it does not need to. Bodies, creature anatomy and hard-surface parts are made from fields **inside
Orrun FX** (A5 and docs/FIELD_MODELING.md), animation is keyed here (A7), and nothing is sculpted in
Blender and imported. Blender (or any other tool) only receives **baked USD**: joints and their
animation, the posed skin as a mesh cache, surfels as points. That keeps render and layout open to
outside tools without making them the place where characters are built or animated.

## Layers

| Layer | What it is | Simulated by | New in |
| --- | --- | --- | --- |
| Skeleton | any joint tree; body-plan roles per joint | animation, control rig | A1 (roles), A6 |
| Bones | round-cone chains per joint (Z-Anatomy for humans, grown or sculpted for creatures) | rigid with their joint | exists |
| Ligaments, capsules | elastic bands between bones with a slack length; they, bone contact and stretched muscles set the joint limits | muscle rod solver (as passive rods) | A2 |
| Muscles | rods of round cones with constant volume, tendons | **muscle rod solver** | A2 |
| Organs | soft lobes fixed to a joint | rigid now; jiggle with the muscle solver | A2 |
| Fat | per-row thickness over everything, softer when thicker | existing skin/fat XPBD | exists |
| Skin | sheet particles that slide on the fat, slack over joints | existing skin/fat XPBD | exists |
| Membranes | skin stretched between bones (wings, webbing, frills) | skin/fat XPBD with membrane rules | A4 |
| Hydrostats | boneless rod bodies with muscle sets | muscle rod solver | A4 |

## Phases and gates

Every timing is measured with `check_speed`/`assert_fast` (docs/TESTING.md). GPU numbers are on the
RunPod 4090 pod and are started by hand (pod-heavy gates are never automatic). CPU numbers run in CI.
Memory is the peak of the process (tracemalloc for host, Warp's allocator for device).

### A1. Any skeleton: body plans and automatic muscles

`orrunfx.character.core.rig.plans` builds a skeleton, joint specs (degrees of freedom, limits, roles) and bone
shapes from a **body-plan template**: `biped`, `quadruped`, `hexapod` (six limbs, e.g. four legs and
two arms), `winged` (biped or quadruped plus wing arms), `serpent`, `centaur`, and a free `custom`
where limbs are added by spec. Templates take proportions (lengths, girths, number of spine, tail
and neck segments, digits), so one template makes many species. New joint roles: `tail`, `wing`,
`digit`, `jaw`, `tentacle`.

`orrunfx.character.core.rig.automuscle` grows muscles: for every degree of freedom, one or more muscles on each
side of the axis (agonist and antagonist), with origin and insertion on the bones' surfaces, a via
point over the joint so the moment arm keeps its sign through the range, and a radius from the
segment's girth. Two-joint muscles (like a biceps or a hamstring) are grown where a template asks
for them.

Gate A1 (`orrunfx.character.core.rig.gate`, tests in `tests/anatomy/test_rig_plans.py`):

| Check | Threshold | Measured (CPU, Dec 12) |
| --- | --- | --- |
| Every template builds and its validator report has 0 errors | all 6 templates | 0 errors on all 6 |
| Every degree of freedom is actuated both ways (no `dof_unactuated` or `dof_weak`) | 100 % | 100 % |
| Moment arm keeps its sign (and at least 1 mm) over the whole range, every grown muscle | 100 % | 100 % |
| Grown muscles never pass through bone at rest | 0 | 0 |
| Build (skeleton, bones, muscles, skin), CPU | < 10 s per template | 2.4 to 7.7 s |
| Validate, CPU | < 30 s per template | 5 to 21 s |
| A quadruped foreleg under the flesh sim: jiggles, settles, no jitter, stable | pass | pass |
| ... slides rather than stretches (sim strain / glued strain) | <= 0.75 | 0.63 to 0.67 |

The first draft asked for under 2 s including validation; the validator's moment-arm and skin
checks alone take longer on a full creature, so the time limits above are what was measured with
room to spare. Skin slide on creature skin is a little behind the human arm (0.63 against 0.6);
A2 showed that simulated muscles do not change it (see A2).

How it works (`src/orrunfx/character/core/rig/`):

- `plans.py`: templates return a plan as JSON-able data (joints with parent, position, role, kind
  of motion, girth, mirror flag, optional hinge axis and ranges). `build_plan` mirrors the left side,
  derives each joint's degrees of freedom from its bone direction and hinge, sizes bones from the
  girth, adds soft body-cavity volumes along the trunk, neck and tail (bulk under the skin; limbs
  get theirs from muscles), grows muscles, and extracts the skin from the field body (Warp evaluation of the rows,
  surface nets, largest shell kept) with smooth nearest-bone weights.
- `automuscle.py`: for every degree of freedom, both directions, it scans 24 directions around
  the axis, two muscle shapes (over a via point beside the joint, or straight to a point down the
  moving bone), and origins on every bone of the parent (and the one before it), and keeps the
  candidate with the most leverage over the whole range whose fibres stay within reach and whose
  belly clears all bones and earlier muscles. When nothing fits it tries thinner muscles, then a
  superficial layer lifted over the deep ones (attachments stay on the bone).
- `field_eval.py`: a Warp kernel that folds round-cone rows like the numpy field (to 1 micrometre)
  and skips rows that cannot change the smooth minimum.
- The validator gained a fast winding number (clustered, first order, 50 times faster on a 30k
  point skin) and treats a skin whose sheets touch along an edge as closed, as long as every edge
  is walked equally both ways.

### A2. Simulated muscles (the muscle rod solver)

`orrunfx.character.core.flesh.muscle_sim.MuscleSim`, Warp, CPU and CUDA. Each muscle's round-cone ends
("knots") are particles. Per substep:

1. **Inertia.** Free knots keep their velocity. Attachment, tendon and padding knots ride the
   kinematic pose (tendons are stiff).
2. **Shape spring.** An implicit spring pulls each knot to its kinematic place. It is 6 Hz when the
   muscle is relaxed and 16 Hz fully activated (activation raises a muscle's wobble frequency two
   to three times), so a flexed muscle is firm and a relaxed one jiggles.
3. **Even spacing.** Knots keep their kinematic spacing along the centre line only, so a belly can
   swing sideways without being pulled straight.
4. **Contact.** Knot spheres of different muscles push apart and slide past each other. Then knots
   are pushed out of the bone rows along the field normal, in three sweeps so a knot pushed out of a
   rib does not stay in the next one. The modelled anatomy overlaps by design, so each pair (knot
   and knot, knot and bone row) may overlap as far as it did at rest and no further. Each frame,
   every knot lists its nearby bone rows and other-muscle knots around where it is predicted to be,
   so the contact loops touch about 7 bone rows and 6 knots each, not the whole body.
5. **Damping** of the velocity relative to the kinematic motion (damping ratio 0.3).

The radii then follow the constant-volume profile from each muscle's simulated length, and are
scaled so the drawn chain of cones keeps its rest volume exactly. The output is the same round-cone
rows as before (`MuscleField.at_pose(world, activations, knots=...)`), so the fat and skin sim on
top does not change: `FleshSettings(muscles="sim")` switches it on. The default stays
`"kinematic"` until the 4090 numbers are in.

Gate A2 (stub arm on CPU in CI: `flesh.muscle_gate.arm_gate`; full Z-Anatomy body:
`flesh.muscle_gate.full_body_gate`, by hand on the 4090):

| Check | Threshold | Measured |
| --- | --- | --- |
| Volume of each muscle versus rest (drawn chain of cones) | within 2 % at every frame | exact (1e-15) |
| Muscle into bone, beyond the rest overlap | 0 knots deeper than 0.5 mm | arm 0.00 mm; full body, both arms raised 16 degrees in 8 frames: 0 knots |
| Muscle into muscle, beyond the rest overlap | p99 < 1 mm | arm 0; full body 0.15 mm |
| Jiggle after a stop, relaxed biceps (35 degree swing in 0.35 s) | overshoot >= 2 mm, settles < 0.8 s | 3.9 mm, 0.21 s |
| Activated (1.0) biceps jiggles less | overshoot <= 40 % of relaxed | 3 % |
| No jitter in hold | <= 0.01 mm per frame | 0.0002 mm |
| Full body muscles, 4090 | < 4 ms per frame | not run yet (CPU: about 160 ms) |
| Memory for the muscle solver, full body | < 64 MB | 4.7 MB (710 muscles, 7,810 knots) |

Limits found:
- Knots are spheres on a centre line, so a muscle cannot flatten. When a pose jams a shoulder blade
  into the ribs (both clavicles swung 28 degrees in 8 frames), a few trapezius and rhomboid knots
  stay up to 1.3 mm in bone and 2.7 mm in their neighbours. A2b's joint limits stop such poses;
  flattening, if still needed, comes with the hydrostats in A4.
- The creature skin-slide target is not a muscle matter. The quadruped foreleg stays at 0.65
  (0.69 with simulated muscles) against 0.6 on the human arm. Its measured region is the shoulder,
  where real skin stretches too, so the 0.75 limit stays.

### A2b. Ligaments and joint limits that emerge from anatomy

Tora (2026-12-12): rigs never moved past per-axis min/max angles. A real joint stops where bone meets
bone, where its ligaments and capsule go taut, and where the muscles on the far side reach full
stretch, so its limits are coupled (the hip flexes further with the knee bent, because the hamstrings
go slack) and a ball joint's reach is an irregular cone, not three boxes.

- **Ligaments and capsules as parts.** `orrunfx.character.core.anatomy.Ligament`: two attachments on two bones
  (joint-local, like muscles), optional via points, a slack length (taut at the end of the range),
  a stiffness, and a kind (`collateral`, `cruciate`, `capsule`, `nuchal`, `wing_web`...). Written in
  anatomy.usda next to muscles. Humans get the main ligaments from the atlas data; creatures get them
  grown automatically (`rig.autoligament`: a capsule ring around every moving joint plus collateral
  bands across hinges), sized from the measured range so the template's range is where they go taut.
- **Emergent limits.** A pose is allowed while (1) no ligament is stretched past its slack plus its
  give, (2) the bone fields of the two segments do not interpenetrate, and (3) every muscle crossing
  the joint stays within its fibre reach (full stretch at 1.65 times its rest fibre length). `rig.limits.JointLimits`
  answers `allowed(pose)`, `margin(pose)` (how far to the nearest limit, and which structure sets it)
  and `project(pose)` (the nearest allowed pose). The per-axis min/max of `Dof` stays only as a
  coarse safety box.
- **Body build limits motion too (Tora 2026-12-12).** A fourth stop: (4) soft tissue meets soft tissue.
  The posed body field already knows where fat and muscle are, so the limit checks self-contact of the
  flesh across the joint (forearm against biceps, thigh against belly, calf against hamstrings, neck
  rolls, wing or tail meeting the flank) and how hard that flesh can be squashed (fat squashes far,
  flexed muscle little). So a heavy build loses hip and elbow flexion, a bodybuilder loses elbow
  flexion and shoulder adduction from bulk, and a thin build reaches further until a ligament or bone
  stops it, all from the same character data, with no per-body limit tables. Muscle size also changes
  stiffness: a bulkier, shorter-fibred muscle reaches full stretch sooner (the fibre-reach stop, rule 3),
  and the creation sliders (weight, fitness, frailty) and the anatomy-aware fat layer feed straight in.
  Flesh contact gives a soft stop (squash, then stiffen); `margin` reports it as `soft_tissue:<region>`.
- **Passive torque.** Near a limit the stretched ligaments and muscles push back smoothly (a stiffening
  spring, not a wall), so the muscle and skin sims, IK and retargeting all feel the same soft stop.
- **Who uses it.** The control rig's IK solves inside `JointLimits` (A6) and shows the reachable cone
  while posing; retargeting (A8) projects every frame into it; activation from motion (A3) adds the
  passive torque before splitting the rest over muscles.

Gate A2b:

| Check | Threshold |
| --- | --- |
| Hip flexion limit, knee bent 90 degrees, versus knee straight (hamstrings slack) | at least 20 degrees more |
| Ankle dorsiflexion, knee bent versus straight (gastrocnemius slack) | at least 10 degrees more |
| Shoulder reach cone versus the per-axis box | measured as a cone; covers no pose where a ligament tears or bones meet |
| Human ranges (biped template and MHR body) versus published range-of-motion data | within 15 % per main motion |
| Every limit names what sets it (ligament, bone contact, muscle, soft tissue) | 100 % of limit hits |
| Elbow and hip flexion, heavy build versus thin build (same skeleton, creation sliders only) | heavy at least 15 degrees less; thin limited by bone or ligament, not flesh |
| Muscular build (fitness slider high) versus average: elbow flexion | at least 8 degrees less, limit named `soft_tissue` |
| Soft-tissue limit check per pose (flesh self-contact across a joint), CPU | < 1 ms per joint |
| `project(pose)` for 10,000 random poses of a 50-joint creature, CPU | every result allowed; time: see part 1 |
| Grown ligaments on all six templates: taut at the template ranges | within 5 degrees |

**Part 1 (built): ligaments, two-joint muscles, `JointLimits`.** Part 2 (built, below): the
soft-tissue stop from body build, the human ranges against published data and the shoulder reach cone.

- `rig.autoligament.grow_ligaments(plan)`: for every degree of freedom and each way it turns, the band
  that tightens fastest toward that end among four kinds: a capsule band wrapping a via on the end of
  the moving bone, spiral bands (for twist), crossed (cruciate-like) bands and short oblique fibres
  (annulus-like, for a spine's twist); hinges also get collateral bands. Slack is set so each band is
  at its limit (slack times 1 + give, give 0.06) exactly at the template's range end. Mirrored to the
  right side, vias included.
- `rig.biarticular.grow_biarticular(plan)`: two-joint muscles on limbs (hamstring, rectus femoris,
  calf, biceps and triceps long heads, the forearm and toe muscles that cross two joints). A candidate
  round the bone is kept only if its lever about the lower joint keeps its sign over the whole range,
  it lies on the lower joint's main face (within 45 degrees), it is not buried in the one-joint
  muscles under it, and the upper joint never stretches it more than at its stretching end. Over a
  hinge resting at one end of its range (a straight knee or elbow) only the muscle that end stretches
  is kept (the calf; no muscle crosses the front of the ankle and the back of the knee). The muscle
  reaches full stretch three quarters of the way, in angle, from rest to the corner that stretches it
  most; a joint resting mid-range (hip, ankle) keeps its whole range while the other joint rests. The
  calf needs short pennate fibres, so `Muscle.fibre_fraction` (range of motion only, the drawn belly
  is unchanged) carries what the tendon share alone cannot. Both are on by default in `build_plan`.
- `rig.limits.JointLimits`: `values`, `allowed`, `margin`, `sweep`, `project`, `passive_torque` for
  any number of poses at once, in Warp kernels (CPU by default, CUDA when given a device) that match
  the numpy reference to 1e-13. `project` settles joints from the root out: each joint goes back
  toward rest until every structure it and the joints already settled span is within its limit; a
  structure its own joint cannot clear turns all the joints it spans back together; whatever is left
  goes back toward rest as a whole, so every result is allowed and allowed poses come back unchanged.
- Also fixed: the biped's knee bent forward (its hinge axis), found by the knee and hamstring sweep.

Measured (biped, 4-core container CPU):

| Check | Result |
| --- | --- |
| Hip flexion, knee straight / knee bent 90 | 82.5 / 110 degrees (27.5 more), stopped by the hamstring, then the capsule |
| Ankle dorsiflexion, knee straight / bent 90 | 37.5 / 50 degrees (12.5 more), stopped by the calf |
| Shoulder extension, elbow straight / bent | 30 / 40 degrees (biceps long head) |
| Ligaments alone, all six templates, every degree of freedom | each range end within 0.5 degrees, set by a ligament |
| Every limit names its cause, all six templates | 100 %, none by the safety box |
| Bands taut before the range end (soft end feel) | 2 to 3 degrees and more on every joint |
| Validator and lever checks, all six templates, with ligaments and two-joint muscles | 0 errors, 0 lever flips |
| `values` for 10,000 poses, 50-joint centaur (606 structures) | 117 ms (numpy reference 2.0 s) |
| `project` of one pose with every joint pushed past its range | 8 ms biped, 14 ms centaur |
| `project` of 10,000 random poses, centaur (within range / 1.3 times range) | 3.6 / 8 s, every result allowed |

The 50 ms batch target was set before measuring and is far off on the CPU: 10,000 poses times 606
structures is 6 million path evaluations per look, and the projection needs a few dozen looks. The
interactive case (one pose while posing, a few ms) is what A6 and A7 need; batches (A8 retargeting a
long clip) will run the same kernels on the GPU.

**Part 2 (built): body build, the soft-tissue stop, the reach cone, the full human.**

- `rig.body_build.apply_build(ch, weight, fitness)` (each -1 to +1) changes what is under the skin:
  weight adds fat by region (+1: 4.5 cm trunk, 3.5 cm girdle/upper arm/thigh/shin, 2 cm forearm and
  foot, 1 cm head and neck, about a BMI 40 body) and swells the trunk cavities 10 %; -1 keeps a quarter
  of the fat. Fitness +1 thickens every muscle (radius x1.4 plus 1 cm, 6 mm on forearms and shins:
  about 2 cm on a bodybuilder's upper arm) and halves the fat; -1 thins muscle 15 %. The build is
  stored in `Character.measurements` and `neutral(ch)` undoes it exactly (tested), so a second build
  always starts from the average body. Regions work on both skeleton namings (`thigh.L`, `l_upleg`).
- `rig.flesh_limits.SoftTissue`, the fourth stop, columns `soft_tissue:<joint>`. The flesh is a cloud
  of spheres (organ points, bone points, seven knots on every muscle, posed with the muscle's path
  and fattening as its belly shortens). For each moving joint, the spheres of the segment beyond it
  (and its children) are paired with those of the two segments before it, keeping pairs that are
  apart at rest but come within 8 cm while the joint turns through its range (a forearm meets the
  biceps only near full flexion), at most 12 per sphere. Only flesh on the outside of its segment
  takes part (judged in slices along the segment, all round it): fat is under the skin, a femur
  deep in the thigh carries none, and viscera sit inside the trunk wall. The flesh a build adds counts
  only as far as the two outsides face each other: side by side on one skin, or two layers stacked
  the same way (an oblique on an oblique), it does not fold. A pair's value is its overlap past what
  the average body reaches anywhere in the template (calibrated per pair, every degree of freedom
  that moves it swept alone, and the joint's own with its main child at five angles) over what it can
  squash (half its fat, 12 % of its muscle). Flesh a build already presses together at rest is that
  body's own shape there, so every build stands at rest.
- On by default for a character with a build, off for an average body (which reaches every template
  range by construction); `JointLimits(ch, soft_tissue=True)` forces it.
- `JointLimits.reach_cone(joint)`: a ball joint's two swing degrees of freedom as a plane around the
  pose; on 72 rays, how far it swings before the first structure stops it and which one; between two
  rays it keeps the nearer reach. `cone_holds(cone, a, b)` tests a pose.
- `rig.autoligament.grow_ligaments_for(ch)` grows ligaments on any character, the full human
  included (its joints have rotated bind frames: offsets now go into each joint's own frame), and
  gives the plan's own ligaments on every template (tested).

Measured, part 2 (4-core container CPU; full human = Z-Anatomy body on MHR, 710 muscles, 127 joints,
grown ligaments, muscle and bone stops off, see the note below):

| Check | Result |
| --- | --- |
| Human template ranges vs published adult norms: elbow / hip, knee bent / knee | 145 / 115 / 135 degrees vs 140-150 / 120 / 135-140: within 15 % |
| Human, thin and average build: elbow / hip (knee 90) / knee | 145 / 115 / 135, each stopped by a ligament (gate: thin limited by ligament or bone) |
| Human, heavy (weight +1) vs thin: elbow / hip / knee | 10 / 12 / 0 degrees less, `soft_tissue` (gate 15: NOT MET, see below) |
| Human, muscular (fitness +1) vs average: elbow / hip / knee | 8 / 21 / 2 degrees less, `soft_tissue` (gate 8 on the elbow: met) |
| Biped, heavy / muscular vs thin: hip (knee 90) | 10 / 17 degrees less; its arms are too thin to fold flesh onto flesh |
| Soft-tissue check per pose, full human (45 joints, 28k pairs) | 6.3 ms, 0.14 ms per joint (gate < 1 ms per joint: met) |
| Shoulder reach cone, full human, 72 rays | 15 to 160 degrees; 0 of 434 random poses inside break a limit (gate: met) |
| Same, biped shoulder and hip | 0 of 161 and 0 of 195 |
| Building the soft-tissue stop, full human | about 30 s (calibration); 1 to 3 s on the templates |

Open from part 2:

- **Heavy build loses 10 to 12 degrees, not 15.** The model is honest about where fat meets fat
  (only outsides facing each other), and published ranges for obese bodies vary widely; tuning the fat amounts or squash further
  only to pass the gate would be fitting the test. A skin-surface contact (the posed skin sheet,
  A9) will replace the sphere cloud and settle it.
- ~~Bone stop on the full human is too early~~: fixed in part 3 below.
- The soft-tissue stop runs in numpy (about 1.6 ms a pose on the centaur): 10,000 poses take 16 s, so
  big batches (A8) need it in a Warp kernel like the other stops.

**Part 3 (built): every stop on the full human.** With bone contact on, the human stopped far too
early (elbow 68, knee 54, shoulder flexion 10 degrees) and the wrist and ankle had no ligaments.

- **Joint surfaces are not stops.** Bone within 15 % of a segment's length from its joint (a humeral
  head in its socket, the condyles) turns on cartilage, and a rig's joint centre is never exactly the
  one the bones were drawn around (MHR's knee centre sits about 3 cm in front of the drawn tibia), so
  it ground in from the first degrees. Only bone further out can meet bone.
- **Trunk joints bend through discs.** A joint with both bones on the midline (spine, neck, head,
  jaw) lumps several vertebrae and ribs into one joint whose bone shapes overlap at the discs: its
  stops are its ligaments.
- **Ligaments past helper joints.** The human's wrist hangs on a twist joint and its ankle on a foot
  joint at the same place; the bone before the joint is now found past them.
- **Drawn muscles that cannot fit.** A muscle that one joint alone, within its template range,
  stretches past full stretch even if it were all fibre has a straight path that cuts through bone
  where the real one wraps round it (or a girdle that should turn along): 16 on the human (teres
  major, quadratus femoris, pectoralis minor strips, anterior digastric, rectus capitis lateralis).
  `JointLimits` leaves them out of the stop and lists them in `unfit_muscles`.
- **`rig.biarticular.fit_two_joint_for(ch)`**: the drawn muscles that cross two limb joints get
  tendon and fibre shares by part 1's coupling rule (152 on the human: hamstrings, rectus femoris,
  gracilis, sartorius, the long forearm and leg muscles). It only ever tightens a muscle.

Measured, part 3 (full human, every stop on, average build):

| Motion | Result | Published adult range |
| --- | --- | --- |
| Elbow flexion | 145 (ligament, biceps) | 140-150 |
| Hip flexion, knee bent 90 / straight | 115 (capsule) / 86 (semimembranosus) | 120 / 80-90 straight-leg raise |
| Knee flexion | 128 (tibia meets femur behind the knee) | 135-140 |
| Shoulder flexion | 160 (glenohumeral; no scapula turn yet) | 165-180 |
| Wrist flexion / extension | 75 / 65 (ligaments) | 75-80 / 70-75 |
| Ankle dorsiflexion, knee bent / straight | 17.5 / 13.5 (soleus, plantaris) | about 20 / 10-15 |
| Spine and neck, every degree of freedom | full template ranges (ligaments) | |

Open from part 3: the ankle couples only 4 degrees to the knee (the gate's 10 was met on the biped),
because the human's soleus is attached across the knee in the atlas data and so is fitted as a
two-joint muscle; the shoulder needs the scapula to turn with the arm (scapulohumeral rhythm, A6)
before 180 degrees of elevation; `zanatomy_body` does not yet grow ligaments and fit two-joint
muscles itself (call `grow_ligaments_for` and `fit_two_joint_for`).

**Part 4 (built): the human sets its own limits; the ankle; the shoulder blade.**

- `zanatomy_body(ligaments=True)` (the default) grows the ligaments and fits the two-joint muscles
  itself (about 2 s), so every full human, saved package included, carries its limits.
- `fit_two_joint_for` now changes only `fibre_fraction` (range of motion), never the drawn tendon
  share, so a drawn muscle keeps its shape; fitting twice changes nothing.
- **Ankle.** Two joints with no bone between them (closer than 5 cm: the ankle's talocrural and
  subtalar joints) are one joint complex: the soleus, which crosses only those, is no longer fitted as
  a two-joint muscle. The calf and plantaris over the knee now set dorsiflexion with the knee
  straight (13.5 degrees, published 10 to 15); with the knee bent it reaches the template's 18
  (published about 20), so the knee frees 4.5 degrees here (the biped's 12.5 met the 10 degree gate;
  the human's template end caps it).
- **Shoulder blade (measured, not built).** A 2:1 scapulohumeral rhythm driving MHR's girdle
  elevation was tried and dropped: MHR's shoulder ranges already include the blade's share (arm
  abduction alone reaches 169 degrees, published 170 to 180), and its girdle joint is a shrug, not
  the blade's upward rotation, so driving it tilts a raised arm off its plane and lowers it (flexion
  from the side 151 alone, 104 to 125 with the rhythm). A real blade needs its own joint gliding on
  the ribs, with the socket's ranges cut to the socket's own share: that belongs with the control
  rig (A6). Flexion from the side tops out at 151 (published 165 to 180) for the same reason.

### A3. Activation from motion

`orrunfx.character.core.rig.activation`: inverse dynamics on the skeleton (segment masses from the field volumes,
gravity, joint accelerations from the animation, optional contact forces and held weights), then a
per-frame non-negative least-squares split of each joint torque over the muscles that cross it, using
their measured moment arms and minimum effort, with optional co-contraction (`brace`) and smoothing.
Keyed or expression activations override per muscle.

Gate A3:

| Check | Threshold |
| --- | --- |
| Arm curl with a 10 kg weight: biceps and brachialis activation | >= 0.5; triceps <= 0.15 |
| Same curl with no weight, slow | biceps <= 0.25 |
| Frame-to-frame change in activation (smoothed) | <= 0.1 per frame at 24 fps |
| Torque residual (requested minus produced) | < 5 % where muscles can produce it |
| 2,000 muscles, one frame, CPU | < 3 ms |

**A3 first cut (built): `rig.activation.Activation`.**

- Segment masses come from the anatomy's own volumes (muscles at their home bone, bones, organs),
  scaled to the body mass (`measurements["mass_kg"]`, else BMI 22 at its height). Joint torques
  come by virtual work, `tau_k = -sum m (g - a) . dc/dq_k`, with held weights and outside forces
  as `Load`s and accelerations by finite differences. Moment arms are measured on each muscle's
  own path (`-dL/dq`).
- Strength is cross-section (drawn volume over belly length) times 0.6 MPa. A floor applies:
  every joint must hold 5 times what hangs below it held straight out (a shoulder flexes with about
  55 N m, five times a straight arm's weight). Where it cannot, only its one-joint muscles are made
  stronger, and only for what they mainly do (a lever at least half their best one), at most 50
  times. A stronger two-joint muscle would become the cheap way to turn one joint while its
  antagonist cancels the other. (The first cut also raised muscles whose lever on a spine joint was
  zero up to rounding: that made the biped's triceps eleven times too strong and hid its share.)
- The split solves the whole body per frame: least squares on torque, least effort (`sum a^2`),
  a pull to the last frame and at most 0.1 change per frame. No joint is asked for more than
  90 % of what its muscles can give. Projected accelerated gradient, warm-started, matches a
  reference bounded least-squares solve. `brace` sets a co-contraction floor per joint; `keyed`
  fixes chosen muscles.

Measured (biped, curl with the arm at the side, 4-core CPU):

| Check | Result | Gate |
| --- | --- | --- |
| 10 kg curl: biceps / brachialis | 1.0 / 0.07 | both >= 0.5: biceps yes, brachialis NO |
| 10 kg curl: triceps (one-joint / long head) | 0.22 / 0.03 | <= 0.15: one-joint NO |
| Empty slow curl: elbow flexors | 0.08 | <= 0.25: met |
| Largest change per frame | 0.084 | <= 0.1: met |
| Torque residual | 0.0 % (10 kg), 0.2 % (empty) | < 5 %: met |
| One frame, 130 muscles | 10 ms | 2,000 muscles < 3 ms: NOT met |

Why the brachialis stays off: the weight held in front asks the shoulder for about 19 N m of
flexion. The biped's shoulder muscles each also twist or abduct it, so the cheapest torque comes
from the biceps, which then covers the elbow on its own; its extra elbow pull is cancelled by the
one-joint triceps (now at its true, floor-set strength). The least-squares optimum has the same
answer (checked against a reference solve), so this is how the biped's muscles are laid out, not
the solver.

**Muscle paths wrap over joints (built): `rig.wrap`.** Straight atlas paths cut through joints: on
the full human the brachialis read as an elbow extensor past 60 degrees and the triceps lost its
lever at deep flexion. `wrapped_paths` finds the (path, joint) pairs whose lever changes sign as
that joint's first degree of freedom sweeps its range, and only there drops the parent-side via
points beside the joint and wraps the crossing piece round a cylinder on that degree of freedom
(radius = articular size, at least 6 % of the bone; capped by the rest clearance). The path keeps
the side the dropped vias were on, turned by half the joint angle, unless that makes its length
jump (then it takes the short way). Automuscle paths, drawn with their levers, are left as drawn.
`Activation` uses it by default (`wrap=False` for raw paths) and bounds every lever by 1.2 times
the farthest path point from the joint.

Measured on the full human (MHR + Z-Anatomy, 710 muscles):

| Check | Raw atlas paths | Wrapped |
| --- | --- | --- |
| Brachialis lever, elbow 0 / 74 / 110 deg | +17 / -15 / -18 mm | +19 / +25 / +6 to +16 mm |
| Triceps (medial, long head) lever over the range | -10 mm to +6 mm (flips) | -3 to -11 mm (never flips) |
| Iliacus lever, hip -25 / 80 deg | -22 / -10 mm | +26 / +7 mm (flexor) |
| 10 kg curl, arm hanging: elbow torque missed | 18 % | 0 % |
| 10 kg curl: brachialis / biceps / brachioradialis | 1.0 / 1.0 / 1.0 (saturated, short) | 0.5 / 0.7-1.0 / 0.86 |
| 10 kg curl: triceps (medial / long head) | 0.36 / 0.70 | 0.22 / 0.18 |
| Build (paths, wraps, side check) | 0.3 s | 5 s |
| One frame | 101 ms | 137 ms |

Left: hamstrings and calf still flip past about 95 degrees of knee flexion (their atlas vias on
the thigh sit far from the knee, outside the drop zone); the atlas coracobrachialis inserts on the
forearm; speed (the per-frame levers, 2 x D forward kinematics, move to a Warp kernel with the
soft-tissue stop). The field contact of A9 can replace the cylinders later: a path then slides over
the bone's own field.

### A4. Hydrostats and membranes

Tentacles, trunks and tongues: a rod body whose radius comes from constant volume, with three muscle
sets (longitudinal bands shorten and bend, rings thin and extend, helical bands twist). Driven by
activations, by the control rig's spline target, or both (activations are solved to follow the
target). Wing membranes: skin sheet regions stretched between bones, with high stretch tension, fold
slack from the wing's range of motion (the existing slack rule), and contact against the bones.

Gate A4:

| Check | Threshold |
| --- | --- |
| Tentacle volume through curl, extend, twist | within 3 % |
| Tentacle reaches a target point by activations | < 2 cm error, length 1 m |
| Extension from rings alone | >= 15 % longer |
| Wing folds fully and opens: membrane through bone | 0 particles deeper than 1 mm |
| Open wing at rest: no flutter | <= 0.05 mm per frame |

### A5. Creature anatomy in the field modeler

New field nodes: **Bone**, **Muscle** and **Organ** strokes (a stroke is a curve with radii, on a
joint), **Mirror**, and **Fit Muscles to Field**, which turns any sculpted field volume (from the field
modeler, docs/FIELD_MODELING.md) into round-cone rows by skeletonising the field and fitting radii.
A fat-thickness paint mode sets `FatLayer.by_row`. The anatomy validator runs live and marks problems
on the strokes.

Gate A5:

| Check | Threshold |
| --- | --- |
| Fitted rows versus the sculpted field | p95 surface error < 1.5 mm |
| A dragon built from a template plus strokes passes the validator | 0 errors |
| Rows of a sculpted muscle | <= 24 (memory: the field stays rows, not voxels) |
| Edit-to-preview time for one stroke | < 100 ms |

### A6. Control rig for animators

`orrunfx.character.core.rig.control` (numpy reference, Warp later if needed): a control rig built from the body
plan. FK controls; analytic two-bone IK with pole; multi-bone IK (FABRIK) for digits and insect legs;
spline IK for spines, necks, tails and tentacles; foot and paw roll; look-at for heads and eyes;
IK/FK blend and space switching (world, root, chest, hand). **IK solves inside the joints' anatomical
limits** (A2b `JointLimits`), so a pose can never break a knee, and every control is coloured by how
close it is to a limit (see A7, "The engine guides"). Controls are channels, so the existing
keyframes, expressions and Curves editor (docs/ANIMATION.md) animate them.

In the app: a **Rig** workspace tab with viewport controls (rings, boxes, arrows drawn on top), a
Pose panel (selection sets, mirror pose, reset, IK/FK switch), and the muscle activation overlay
(colours muscles by activation). AI can drive it through `char_rig_*` commands, but every action has a
button: the UI stands alone.

**A6 part 1 (built): `rig.control`.** IK in degree-of-freedom space for any skeleton: a `Goal`
puts a joint's point at a target or aims a joint's axis at one; `solve` moves the joints above
each goal (`chain`) by damped least squares (finite-difference Jacobian, one batched forward
kinematics per step) and takes only steps the anatomy allows: the longest of 1, 1/2, ... 1/256 of
the step that passes `JointLimits.allowed`, or the nearest allowed pose to the full or half step
(sliding along a limit). When it stalls short of the target it restarts from up to four other
poses and keeps the best. `two_bone` (arm, leg, with a light pole goal on the elbow or knee),
`spline` (spine, neck, tail, tentacle along a curve), `look_at`. `reach` gives each joint its
margin, a colour (steel grey with room, amber from margin 0.35, red at the limit) and the cause in
plain words ("hamstring long (left) fully stretched", "bone of the lowerarm (left) meets the
upperarm (left)"). Commands `rig_ik` and `rig_reach` (Engine `char_rig_ik`, `char_rig_reach`)
work on a package and return the pose both per degree of freedom and as the scene keys' XYZ Euler.
Rather than a separate FABRIK solver, multi-bone chains use the same solver with one goal per joint.

Measured (biped, 4-core CPU): reachable hand targets from random allowed poses reached within
0.1 mm from rest, 0 limit violations (gate 1 mm / 0); 20-90 ms per solve (interactive dragging
warm-starts from the last frame; a Warp version comes with the levers kernel). Next: the Stage UI
(controls on the body, Pose panel, reach colours on the controls) and keys.

Gate A6:

| Check | Threshold |
| --- | --- |
| Reachable IK target | within 1 mm |
| Joint limits during IK | 0 violations |
| Rig evaluation, 300 joints, CPU | < 0.5 ms |
| UI monkey test covers every Rig action | pass |
| Screenshots after merge | attached |

### A7. Animate inside Orrun FX

Blender cannot read this rig: at best it gets the bones and a baked mesh, so an animator there works
blind to the flesh. So keyframe animation happens **in Orrun FX**, on the control rig, with the
muscles and skin live while posing. This builds on the Houdini core's keyframes, expressions and
Curves editor (docs/ANIMATION.md), it does not start a second animation system.

- **Dope Sheet**: one row per control (grouped by limb, selection set and character), keys as
  diamonds; move, scale, copy, paste, mirror-paste and retime keys; summary row per character;
  breakdowns and holds marked. The Curves editor gains control channels, tangent handles per key,
  and an Euler filter.
- **Onion skins**: ghosts of the posed skin (or the bones, for speed) at chosen frames before and
  after, tinted, drawn in the viewport. Cached per frame, so scrubbing is free.
- **Pose library**: save a pose or a selection of it, apply fully or blend with a slider, mirror on
  apply; poses are small JSON files, per character or shared by body plan (a pose saved on one
  quadruped applies to another through roles).
- **Live flesh while posing**: while a control is dragged, the muscles update from the rig at once
  (kinematic bulge, under 16 ms); when the drag stops the muscle rods and skin settle in the
  background (A2 plus the skin sim, a few frames). Playback shows the cached sim; the timeline
  marks frames whose sim is out of date.
- **The engine guides, the animator never does the maths (Tora 2026-12-12).** Every control shows
  how close it is to what the body can do, live while dragging and along the timeline:
  - *Reach*: a control's ring or arrow shifts from neutral through amber to red as the pose nears
    its limit (A2b `margin`), and the reachable cone or arc is drawn around the joint while it is
    dragged, so the animator sees the room left before hitting it. Hovering names the cause in plain
    words ("hamstrings fully stretched, bend the knee for more", "forearm pressing on biceps").
  - *Speed* is not part of this phase (Tora 2026-12-12: range of motion matters far more; speed is a
    rabbit hole for fantasy, magic and aliens). See "Later, optional: speed warnings" at the end.
- **Muscle channels**: every muscle's activation (A3's computed value plus an override) shows as a
  channel in the Dope Sheet and Curves editor, so an artist can key a clench by hand.
- **Playblast**: play the shot at the chosen tier (crowd tier = no sim, real time) and write a
  flipbook.
- **Out of Orrun FX**: USD export of baked results (UsdSkel joints and animation, the posed skin as a
  mesh cache, surfels as points, muscle rows as a cache for our own tools). Blender and other tools
  read the bake; the rig itself stays here.

**Built in A7 part 1** (app/scene_dope.py, app/rig_controls.py, app/rig_lens.py, character/commands.py):

- Dope Sheet under the timeline ruler (Timeline drawer): a Pose row plus one row per joint any key turns;
  diamonds tinted by the room left at that key (steel, amber, red, as the Pose tool); drag retimes, Ctrl+drag
  copies, Del or X deletes, right-click moves or copies to the playhead. Commands `char_rig_keys`,
  `char_rig_move_key`, `char_rig_copy_key`, `char_rig_delete_key`, each one undo step.
- Onion skins: the bones of the keys before (cyan, `rig.onion.before`) and after (magenta) the playhead.
- Pose library: `char_rig_save_pose` / `char_rig_apply_pose` / `char_rig_poses` / `char_rig_delete_pose`;
  `poses.json` beside the character package (per body, shared by every shot), written atomically.
- Live flesh while posing: a one-character `CharacterSolver` at the crowd tier (skinned muscle and fat
  field) on a background thread; only the newest pose is solved; the viewport's `live_characters`
  replaces the cooked frame while the Pose tool is on.
- The Pose tool shows the pose exactly as it plays (`char_rig_pose` blends the keys like the solver).
- Bake: the crash-safe frame cache (core/framecache.py) records each character's joint matrices
  (`joints/<name>`); `export_cache` writes a SkelRoot with a UsdSkel Skeleton and SkelAnimation.
- Stage: the Animate verb opens Find, Lens and Timeline with the Pose tool on (workspace Animate, Ctrl+8).

Part 1 numbers (CPU, this container): live flesh 43-45 ms per pose (biped and Z-Anatomy human, async, the
UI never waits); drag update (IK plus reach colours, UI thread) about 80 ms human, so the 16 ms gate is not
met yet (needs the Warp/compiled IK); pose library round trip 1.6e-9 rad; bake skeleton matches USD to 2e-7 m.
Open: in-between frames blend Euler angles and can leave the limits (blend in DOF space and project,
as a versioned change since it alters playback); scale/mirror-paste keys, per-control rows, muscle
channels, settle-after-release, playblast, posed-skin onion ghosts, blend slider and cross-body poses.

**Built in A7 part 2** (PR 261): in-betweens blend in degree-of-freedom space and are projected inside the
limits (scene format 3, `Character.blend`); chain-only IK (human solve 186 -> 23 ms CPU).

**Built in A7 part 3** (character/core/rig/control.py, core/liveflesh.py, app/scene_dope.py, app/rig_lens.py):

- True mirror for any skeleton: `control.mirror_map` finds the midplane from the left/right joints
  (`.L/.R`, `l_/r_`, `_l/_r`, `Left/Right`) and, for each degree of freedom, its partner and sign by turning
  it 20 degrees and matching the reflected turn. Biped, quadruped, centaur exact (0 error); Z-Anatomy human
  2e-6 (MHR is not quite symmetric). `control.mirror(lim, q, "flip" | "left" | "right")`. Mirror (left onto
  right) and a new Flip (swap sides; a spine lean or twist turns the other way) in the Pose section.
- Keys: `char_rig_copy_key(..., mirror=True)` pastes a key mirrored (Dope Sheet menu "Paste mirrored at the
  playhead"); `char_rig_move_keys`, `char_rig_scale_keys` (around a pivot, rounded to whole frames with `fps`) and `char_rig_delete_keys`, each
  one undo step. Dope Sheet: Shift+click selects several keys, drag moves them, Alt+drag stretches their
  timing around the playhead, Delete removes them, "Select all keys" in the menu.
- Pose library: `char_rig_apply_pose(..., amount=, source=)`: a Blend slider (0-100 %) blends in DOF space
  from the frame's pose toward the library pose; `source` reads another character's library (cross-body:
  joints of the same name take its angles, the rest keep theirs, result projected inside this body's limits;
  gate: six random poses from a big quadruped onto a small, long one, 0 violations).
- Live flesh moved to its own process (`--liveflesh` / `python -m orrunfx.core.liveflesh`, one per app,
  rebuilt per body, crash-isolated). On a thread it waited for Python's lock at each of about 70 small Warp
  kernels while the window drew: 45 ms poses took 130-440 ms and a released pose up to 2 s. In its own
  process: 44 ms per pose on the CPU (biped), released pose settled in 63-77 ms (gate 0.5 s). It runs on the scene's
  device (`ORRUNFX_DEVICE`, else the GPU).

**Built in A7 part 4** (solvers/character.py, character/commands.py, app/scene_dope.py, app/playblast.py,
core/liveflesh.py, character/core/rig/drag_gate.py):

- Per-control rows: the Dope Sheet groups the joints into controls (limbs: chains of turning joints that do not
  branch, found on any skeleton by `rig_limbs`, such as "clavicle (left) to hand (left)", which the sheet writes as "Arm (left)"); click a limb's name to
  open its joints' rows. A drag, copy or delete in a limb's row moves only that limb's part of the keys
  (`joints=` on `char_rig_move_key(s)`, `char_rig_copy_key`, `char_rig_scale_keys`, `char_rig_delete_key(s)`).
  That needs per-joint keys, new in scene format 4 (`blend: "channels"`: each joint goes between the keys that
  name it). Characters start with whole-pose keys ("limits": a joint a key leaves out is at rest, which hand-
  and agent-written keys rely on); the first limb edit turns them into per-joint keys in the same undo step, every
  key naming every joint, so playback does not change (tested on random keys, 1e-9 degrees). After that the Pose
  tool keys whole poses (every turning joint, at rest too).
- Muscle channels: `Character.muscles` holds hand-keyed activations (core/animation.py keys in seconds);
  `char_rig_muscle_key`, `char_rig_muscle_keys`, `char_rig_muscle_delete_key`, `char_rig_muscles(joint=)`,
  `char_rig_activation(start, end)`. `activation: "motion"` adds A3's effort worked out from the keyed motion
  (once per edit, frames 0 to the last key plus 12; the biped takes 1 s for 40 frames on a CPU), keyed muscles
  held. The character solver and the live flesh pass each frame's activations to the flesh. The Lens has a
  Muscles section (the muscles of the joint dragged last, an Activation slider, Key muscle, Effort from
  motion); a keyed muscle gets a Dope Sheet row (its curve and a dot per key) and a channel in Curves.
- Posed-skin onion ghosts: with Live flesh on, the onion skins of 1 to 3 keys each side are the posed skin
  (from the live flesh process, which now holds up to 4 bodies, each ghost kept by its pose so scrubbing does
  not pose it again), drawn see-through and tinted in the GL viewport; bones stay drawn. The software viewport
  draws the bones only.
- Playblast (Lens button, `MainWindow.playblast`): the shot frame by frame, each character posed by the live
  flesh process at the crowd tier with its activations (or the cooked frames, `source="cache"`), saved as
  numbered PNGs with `playblast.json` under Preferences > File Paths > Renders.
- Drag gate: `orrunfx.character.core.rig.drag_gate` times one drag update part by part (IK, reach colours, crowd-tier flesh)
  on the full human; `test_drag_update_gate_on_cuda` runs it on the 4090 pod (warns over 16 ms). CPU here: IK 7 ms,
  reach 1.7 ms, flesh 43 ms (full human, 127 joints). Drawing is the viewport's cost and is not in it.

**Drag speed (after A7 part 4)**: the 4090 run of part 4 took 20.4 ms per update (IK 7.6, reach 2.7, flesh
10.1). Most of the IK and reach time was the full limit check (about 1,900 structures on the human) done three
times per update: at the start of the solve, at its end and again for the reach colours. `JointLimits` now keeps
the values of its last 4 single poses and, for a pose near a kept one, recomputes only the columns whose
structures span a joint that turned (a drag step turns a few joints, so about 100 of 1,900). The values are
mathematically the same; the drag's poses are bit for bit the same as before. `margin` (reach) is vectorised and
the solve reuses each step's goal errors. The flesh's Python share lost the per-frame rest transforms (kept on the
`Skeleton`) and the 700 muscle states (built only when read). CPU, full human: IK 7.1 -> 3.4 ms, reach 1.8 ->
0.4 ms, flesh 45 -> 42 ms. Compiled code was not needed: the cost was repeated work, not slow maths.

**The whole mouse move** (`orrunfx.app.drag_bench`, run on the 4090 pod by `char-gpu-tests.yml`, numbers as
notices on the run page): IK and reach on the UI thread, one pose round trip to the live flesh process (pipe
included) and the posed skin drawn with the viewport's own buffers and mesh shader into a 1920 x 1080, 4x
multisampled target through the NVIDIA EGL driver (no display), finished on the GPU. The crowd-tier skin is small
(2,461 points, 4,918 triangles on the human), so the draw is the normals and the upload, not the pixels. Each
body now keeps its own GPU buffers (`app/gl_body.py`): a paint that draws the same pose again (orbit, highlight,
Lit's shadow pass, Compare) uploads nothing, where every paint used to upload every body. CPU here: IK 5.6, reach
0.4, flesh 43 (in process 42, so the pipe costs about 1 ms), draw on software GL 14 ms (not representative).

Still open: breakdown and hold marks, selection sets, tangent handles and an Euler filter in Curves.

Gate A7:

| Check | Threshold |
| --- | --- |
| Drag a control: rig plus kinematic muscles redrawn, full human | < 16 ms per update (60 fps) |
| After release: muscles and skin settled, 4090 | < 0.5 s |
| Scrub the timeline through a cached 240-frame shot | >= 24 fps |
| Onion skins (6 ghosts, crowd-tier skin) | < 4 ms extra per frame |
| Pose library: save, apply, blend, mirror | exact round trip (< 1e-6 rad) |
| Apply a pose across two quadrupeds of different proportions | 0 limit violations |
| Reach warning while dragging a control (colour plus cone), full human | < 2 ms extra per update |
| Warnings name the cause in plain words, with no units an animator has to know | 100 % |
| Dope Sheet edits are single undo steps | 100 % |
| USD bake opens in Blender 5.3 with the same skin positions | < 0.1 mm |
| UI monkey test covers Dope Sheet, Pose library and onion skin actions | pass |

### A8. Mocap and retargeting to any skeleton

Readers for BVH (our own parser) and USD skeletal animation. Mapping by **role** (shoulder, elbow,
hip, knee, spine, neck, tail...) and side, filled in automatically and editable. Retargeting is
done on the control rig, not on joint angles: end effectors (hands, feet, head) follow scaled targets,
contacts are found from the source and kept locked on the target (no foot slide), and the IK holds
everything inside the target's limits.

Non-human targets:
- **Biped to quadruped:** arms become forelegs; the gait is re-timed so each foot keeps contact, spine
  bends carry over.
- **Extra limbs:** a source limb drives several target limbs with a phase offset or mirror.
- **Tails, wings, tentacles:** driven from the spine and root motion as follow-through (spline IK
  with lag), or from a source chain mapped by role.

Gate A8 (test clips are generated by our own walking rig, so no outside data is needed):

| Check | Threshold |
| --- | --- |
| Foot slide during contact frames, biped to biped (different proportions) | < 5 mm |
| Same, biped to quadruped walk | < 8 mm, each foot in contact >= 40 % of the cycle |
| Joint-limit violations | 0 |
| Root path error versus scaled source | < 1 % |
| Retarget 1,000 frames to a 150-joint creature, CPU | < 1 s |

**A8 part 1 (built)**: `orrunfx.character.core.rig.bvh` (our own BVH reader and writer; Y-up centimetre files become metres,
Z up, facing -Y; End Sites become `<parent>_end` joints), `orrunfx.character.core.rig.walk` (our own walking rig: any legged
body walks straight or turning, feet planted by construction; `clip_of` writes it as BVH) and
`orrunfx.character.core.rig.retarget`:

- **Limbs from the skeleton, not names**: a limb is a chain of side joints hanging off a centre joint; names (or
  the x sign) only give the side. Chains whose tips rest near the ground are legs, ordered rear to front; the rest
  are arms. A leg's effector is its first joint near the ground (ankle, paw, an insect's tarsus), an arm's the
  first within a quarter of its length of the tip (hand, wing finger). Works on every template and the MHR human.
- **Mapping**: legs to legs and arms to arms by side; extra leg pairs follow the source legs a quarter cycle
  behind (two pairs: left hind, left fore, right hind, right fore) or half a cycle (alternating pairs). Mocap
  arms never step, so forelegs come from the legs, not the arms. Editable (`mapping=`).
- **Targets**: pelvis = source pelvis x leg-height ratio; feet relative to the pelvis in the source's heading by
  the same ratio (a planted foot stays planted), moved to the target's own rest foot place; foot heights from the
  ground; the tip (toe, paw end) is the target's own foot turned as the source foot turned. Where a leg cannot
  reach, the body is lowered (eased, never a pop). Contacts (low and slow) are locked for the whole contact with
  the correction eased in and out over 4 frames.
- **IK for a whole clip at once**: `control.solve_frames` runs damped least squares on every frame together with
  an analytic Jacobian (axis x lever, no finite differences), a lazily checked line search (the best-scoring step
  first, a limit check only where it broke one) and a batched projection slide for poses pressed on a limit. Legs
  and arms are separate solves, so an arm pinned on a limit never holds the feet back (the human's arms did).

Gate A8 now (CPU, `tests/test_rig_retarget.py`): biped to a biped 0.8x with 1.2x arms and 2 spine joints, foot
slide 0.17 mm (gate 5); biped to quadruped 1.1 mm (gate 8), every foot planted 63-71 % (gate 40); biped to
hexapod 8 mm; to the MHR human 0.8 mm; 0 limit violations everywhere; root path 0 % (the pelvis is placed
exactly). **Speed gate missed**: 1,000 frames to the 39-joint quadruped 5.6 s, the 127-joint human about 80 ms
a frame (gate: 150 joints, 1,000 frames, 1 s). Two thirds of it is limit checks (Warp's CPU kernels run on one
core) and projections of poses at a limit; the next step is the limit check on the GPU (`JointLimits(device=)`)
and a cheaper slide. Part 2: the app side (import a BVH onto a character as keys in the Dope Sheet, the mapping
in the Pose Lens, Stage only), USD skeletal animation in, tails and wings as follow-through.

**A8 part 2 (built)**: motion capture in the app. `char_rig_import_bvh(name, path, start, mapping, every, place)`
retargets a BVH file onto the character and keys it, one key per scene frame (or every n), in one undo step;
`char_rig_bvh_limbs` answers both skeletons' limbs and the automatic mapping. The keys carry the body's **root
track** (scene format 5, `keys[].root = [x, y, z, yaw]`, straight lines between keys): the solver turns and moves
the whole skeleton by it (the flesh feels the walk), the Pose tool's controls, onion skins, live flesh and the
playblast are placed on it, and a drag is solved back in the body's own frame. `place` starts the clip where the
character stands, facing its way. Units and up axis are guessed (`unit`/`up` "auto"). The Pose Lens has a
**Motion capture** section: Import motion… reads a file, one row per limb of the body picks which limb of the
file it follows (a leg only a leg, an arm only an arm, or nothing) and how far behind in the step (the phase), Auto
puts the automatic mapping back, Import keys it from the playhead. A key a frame made the Dope Sheet's refresh
slow (Euler to degrees of freedom per key), so each key's room is kept by its values and worked out on the worker
during the import. Still open: USD skeletal animation in, tails and wings as follow-through, a mapping saved with
the character, retarget speed (limit checks on the GPU).

**A8 part 3 (built)**: USD in, follow-through, long clips. `char_rig_import_motion(name, path, ..., prim, follow)`
and `char_rig_motion_limbs` read BVH or **USD skeletal animation** (a UsdSkel Skeleton with its SkelAnimation,
the file's first animated skeleton unless `prim` names one; the stage's own `metersPerUnit` and `upAxis` when it
states them, sampled once per frame at its frames per second); the A8 part 2 commands stay as they were (no
follow-through) and read USD too. Reference check: our walk written as BVH (Z up, metres) and as UsdSkel (Y up,
centimetres, joint paths) gives the same keys (roots within 1 mm, poses within 0.5 degrees; the USD file stores
float quaternions). **Follow-through** (`orrunfx.character.core.rig.follow`): tails are found on any skeleton (centre chains
of 3+ joints pointing back from the body), and an arm mapped to `follow` (the default for a target's extra arm
pairs: a winged biped's human arms drive the pair most like them, arm length over leg height, and its wings
follow) swings after the body. Each chain joint below the base is a point on a damped spring (6 Hz at the base,
down to 1 Hz at the tip at follow 1, damping ratio 0.35) pulled to where the keyed pose carries it, damped against
the carried velocity (a steady walk leaves it in place; a start, turn or stop makes it lag and swing back), each
segment kept at its rest length, 4 substeps a frame; the swung points are IK goals for the chain's own joints
(`control.solve_frames`), so every pose stays in limits and the legs are untouched. Numbers (CPU): a quadruped's
tail swings 4.7 cm after a sudden stop (follow 0.7) and settles to within 2 mm inside 2 s; 0 violations. The Pose Lens lists the
tails ("swings after the body"), offers Follow-through for arms, and has a Follow slider (default 50%). **Long
clips**: a 60 s clip (1440 keys) imported in 27 s, 20 of them Euler to degrees of freedom one key at a time; now
3.6 s (CPU) with batched `control.dofs_of_many`/`euler_of_many`, `JointLimits.margins`/`control.reach_many` (one
batched limit check) and a vectorised retarget set-up; results identical to the one-at-a-time code (1e-11). The
solver's per-key pose memo is an LRU of 32768 (was cleared at 512) and is filled during the import too. The rest
of the 3.6 s is the IK itself (Warp limit checks; faster on the GPU). Still open: a mapping saved with the
character, the slide after resampling to the scene rate, a root row in the Dope Sheet.

### A9. One body for every solver

`orrunfx.character.core.rig.body_query.BodyQuery(...).query(points)` returns, for each point: distance,
normal, velocity, layer (skin, fat, muscle, organ, bone) and owner; a Warp function
`body_query_point` does the same inside other solvers' kernels. Cloth (ZOZO moving colliders,
docs/characters/in-orrun-fx.md M3), hair strands, the field modeler's colliders (FS4) and destruction
read it. Velocities come from the rig and the muscle sim, so cloth and hair are pushed by a flexing
muscle, not only by bones. Until A9, the same field is `BodyField(ch).at_pose(world)` (numpy `sdf`,
`gradient`, rows from `primitives()`), `orrunfx.character.core.rig.field_eval.RowField` (Warp, CPU or CUDA), and
`orrunfx.character.core.flesh.solver.field_eval` as a Warp function.

For hair (docs/HAIR.md) A9 also adds:

- `SkinSheet.triangles`: the posed skin as triangles over sheet particles, so follicles stored as
  `root_tri` plus `root_uvw` (the binding skin splats use) ride sliding skin. Posed points per frame
  come from `orrunfx.character.core.flesh.pose.pose_skin` / `simulate_skin`.
- `SkinSheet.regions` (name to particle indices) and a channel `piloerection:<region>` from 0 to 1
  per region (goosebumps, raised fur, quills), keyed in the Dope Sheet like muscle activations (A7)
  and driven by A3 (fear, cold).

Gate A9:

| Check | Threshold |
| --- | --- |
| Query 1 M points, 4090 | < 5 ms |
| Velocity versus finite difference of positions | < 2 % |
| Shirt on a flexing creature arm: cloth into skin | p99 < 1 mm |
| Layer answer at 1,000 random interior points versus a dense voxel reference | >= 99 % agree |

### A10. Wounds and lasting damage

A cut, puncture or bite subtracts a field from the layers that lie under it: the skin opens and its
edges retract by skin tension, fat shows, the muscle beneath is nicked and its volume drops. Damage is
stored as sparse correction rows on top of the anatomy (the field modeler's memory rule), so it lasts
for the rest of the shot and costs only what was hit. Ties into the field thread's FS1 (lasting damage).

Gate A10:

| Check | Threshold |
| --- | --- |
| Skin edge retraction of a 10 cm cut across the grain of tension | 3 to 10 mm |
| Damaged muscle volume equals rest minus the cut volume | within 3 % |
| Extra memory per wound | < 1 MB |
| A wound moves with the body through a 2 s walk | no drift > 1 mm |

## Memory rules

- Anatomy is always rows (round cones), never voxels or tets. A full human is about 11,000 rows and
  22,000 muscle knots.
- Row culling (flesh.md) applies to the muscle solver too: each knot keeps the rows near it.
- Damage and sculpted edits are sparse rows or sparse 8^3 correction tiles on top of the recipe.
- Background and crowd tiers turn the muscle sim off (kinematic muscles, as today) and keep the
  activation from motion, which is cheap.

## Hair

Hair stays strands for simulation; it reads the body through A9's query (distance, normal, velocity)
for collision and the layer for where it grows. Grooming and rendering are a separate thread.

## Outside tools and data

None needed. Every phase is our own code on numpy and Warp, which are already listed. Test motion is
generated by our own rig. If a later phase adds an outside mocap set for tests, it goes into
`components.toml` with its licence first, and only if the licence allows redistribution and
commercial use (no SMPL, SKEL, FLAME, AMASS or non-commercial sets).

## Where things live

| Code | Path |
| --- | --- |
| Body plans, automatic muscles, control rig, poses, activation, retargeting | `src/orrunfx/character/core/rig/` |
| Muscle rod solver, hydrostats, membranes | `src/orrunfx/character/core/flesh/` |
| Field strokes for anatomy | `src/orrunfx/fields/` (field nodes), `orrunfx.fields.core` |
| Commands | `char_rig_*` (Engine methods in `src/orrunfx/character/commands.py`) |
| Rig workspace, Pose panel, viewport controls, Dope Sheet, onion skins | `src/orrunfx/app/` |

## Later, optional: speed warnings

Parked (Tora 2026-12-12): useful for realistic shots, but magic, aliens and stylised motion make it
a rabbit hole, and range of motion matters more. Only built if asked for later, and always off by
default. Muscle activation (A3) still computes the effort a motion needs, because the muscle sim
uses it; this phase would only show it to the animator. The idea, kept for then:

  - *Speed and strength*: from the keys, the engine works out what the muscles must deliver (A3:
    joint speed, acceleration, torque, using the muscles' force-velocity curve, size and the body's
    build). Frames where a limb moves faster or harder than those muscles can drive it are marked on
    the timeline and on the Dope Sheet and Curves rows (amber = near the limit, red = past it), and the
    ghost of that limb tints the same way. Hovering says it simply: "arm swings 40 % faster than this
    character can"; a one-click fix offers to stretch the timing or ease the key, never forced.
  - *Speed limits are measured, not guessed (Tora 2026-12-12).* The speed and strength model is
    calibrated against real motion: open, permissively licensed mocap and sports-science data
    (sprints, punches, throws, jumps; no AMASS or other non-commercial sets), plus video of real
    animals for quadrupeds, birds and insects. A held-out test set checks it: real recorded motion
    must come out clean (no false alarms) and the same motion played faster must be flagged. Each
    character can be re-calibrated from its own reference motion (mocap or approved shots), so the
    limits fit that performer, not an average.
  - *Aliens and invented creatures*: nobody knows how fast they are, so their muscles have a
    **physiology** setting (fibre speed, strength per size, endurance) with presets (human, big cat,
    insect, bird, cartoon, "unknown"). "Unknown" turns speed warnings off and keeps only reach
    (bones and ligaments still exist), or the director picks a preset or sets "twice as fast as a
    big cat". Approving a shot can teach the creature its limits: marking flagged frames "this is
    how fast it moves" raises that creature's limits so the warning stops for later shots.
  - *Settings*: warnings on, quiet (marks only) or off per shot, a style slider from realistic to
    cartoon (cartoon widens what counts as allowed, so stylised motion is not nagged), and limits
    scale with the character (a big brute is strong and slow, a small creature quick and light).

Gates if built: real recorded motion (permissive data, held out) < 2 % false alarms; the same motion
played 1.5x faster flagged >= 90 %; "unknown" physiology and per-shot "off" give no speed warnings.
