# Rigging: shared skeleton and animation core (foundation PR)

Owner ask 2026-12-21 16:14 UTC: "a huge design choice ... a cohesive actionable plan here to not have to go back
and fix later"; go 16:21 UTC. Long plan and review log: project files `orrun-fx/rigging/PLAN.md`; gap list
`orrun-fx/rigging/RESEARCH.md`. This file is the in-repo contract the PR is verified against.

## Goal
Make the two decisions that are expensive to reverse once: ONE skeleton schema for characters and mechanical rigs,
and ONE animation core (keys, curves, evaluation at any time) that every consumer calls. Everything after (Animate
bench, constraints, shape keys, retarget, physics ghost, sims coupling) builds on these without rework.

## Today (main 7639d9f)
- Three pose systems: mechanical Rig Pose channels (frames, JSON text param), Character `PoseKey` (seconds, Euler,
  smoothstep), node `anim` keys (frames) plus `AnimatedBox` keys (seconds).
- Joint identity differs per source (rig free-form ids, MHR `l_uparm`, Anny `upperarm01.L`); no Bezier handles;
  rig/character channels never reach the Curves editor; sims have no velocity or dirty-range interface.

## Decisions
- **D1** `orrunfx.skeleton`: numpy-only schema in core; no `splatchar` import (layering test). Adapters map rig specs,
  splatchar `Skeleton`, MHR, Anny and BVH onto it. MHR joints are the character template.
- **D2** Joint = name, parent, bind (4x4, world, column vectors), DOF list (`rx/ry/rz/tx/ty/tz`, axis in bind frame,
  min, max, rest), roll, side (`L/R/C` attribute, never parsed at use), collection, props, inherit flags, rotation
  order (default `R = Rz Ry Rx`, as all Euler code today). Loop joints, gears, drivers stay a separate constraint
  list; solvers are not merged.
- **D3** Bone surfaces, muscles, organs attach by joint name + bind-frame offset (`Attachment`). One
  `Skeleton.rename_joint` rewrites every reference. Real bone shapes stay real.
- **D4** One animation store, **frames internally**, fractional frames allowed. Channel path `<owner>/<target>`.
  Key = old list `[f, v, interp]` or dict `{f, v, i, hl, hr, ht, e}`; ONE key helper (`orrunfx.anim.keys`) reads
  both and writes dicts only when a key carries handles/easing (else the list, so old files stay byte-identical).
  Interp: constant, linear, smooth, ease, bezier, and easing families (sine, quad, cubic, quart, quint, expo, circ,
  back, elastic, bounce, with in/out/in_out). Extrapolation hold/linear/cycle/cycle_offset/bounce. Modifiers:
  cycles, noise, stepped, limits. Layers (replace/add, weight). Seconds only at the edges; fps on the scene.
- **D5** One evaluation interface: `anim.evaluate(store, t)` and `anim.velocity(store, t)` (analytic from the curves,
  central difference only where a projection or modifier makes it non-analytic), `skeleton.world(skel, pose)`
  -> (J,4,4). Pure and deterministic at any sub-frame time, no hidden state. Stable joint order.
- **D5b** Character posing keeps its projection: owner post-step `pose_projection` (limits/channels modes).
- **D6** `anim.dirty_range(before, after)` -> frame range per channel (previous key to next key, widened by modifiers,
  extrapolation and layers). The shared sim cache consumes it.
- **D7** Weights: per-vertex (<=8) and `WeightGrid` both reference joints by skeleton index. Corrective store schema
  (`skeleton.CorrectiveSet`): driver DOFs, basis, displacement; zero at rest by construction.
- **D8** Old `rig_*` / `char_rig_*` commands stay as wrappers (API 1.x freeze). New typed commands `skel_*`, `anim_*`.
- **D9** Scene format v20 + migration, never in place: `Character.keys` (seconds) -> channels in frames
  (`<character>/<joint>.rx|ry|rz`, `root.x|y|z|yaw`), smoothstep -> `ease`, root -> `linear`; muscle keys
  seconds -> frames. Old readers stay. Old files in `tests/data/scenes/`.
- **D10** Agent-first: every gesture is a typed command.
- **D11 (section 9)** `skeleton.attach_to_body(skel, body)` binds our joints, limits and bone/muscle attachments to an
  imported body through shared joint names; the body's rest mesh comes out byte-identical.

## Scope: ONE PR, two internal stages
**Stage A (core; hard gate before B; flag owner if it runs past ~8 agent days):**
1. `orrunfx.skeleton`: schema, Euler/matrix math, forward kinematics, rename, mirror, attachments, correctives
   schema, `attach_to_body`, adapters (rig spec, splatchar-like skeleton duck-typed, MHR, Anny, BVH).
2. `orrunfx.anim`: key helper, curves (Bezier/easing/extrapolation/modifiers), layers, store, `evaluate`,
   `velocity`, `dirty_range`, fps/time helpers. `core/animation.py` keeps its API and delegates.
3. Every key writer goes through the key helper.

**Stage B (rewire):**
4. Scene format v20 migration + old fixture scenes + compatibility views.
5. Consumers read through the core: CharacterSolver `pose_at`/`root_at`/`activation_at`, Rig Pose node, cloth/
   motion-blur velocity entry point, dope sheet / Curves editor read-through of rig and character channels.
6. New `skel_*` / `anim_*` commands; old commands as wrappers; API stubs; docs (SCENE_FORMAT.md, RIG_MODE.md,
   ANIMATION.md); UI monkey actions for anything added to the UI.

## Out of scope (next PRs, in order)
GPU skinning + deforming motion blur; Animate bench (handle editing UI, keying sets, constraints, drivers, pose
tools); shape keys + correctives data fill; NLA, retarget, physics ghost; flesh coupling (sims thread); better
weight copy for imported bodies (skinning quality, import-base phase 2).

## Acceptance (automated gates; each compares to a reference)
- **G1 old scenes:** every file in `tests/data/scenes/` opens; new fixtures (character keys in all three blend
  modes, root keys, muscle keys, partial-joint keys, rig_pose keys) evaluate to the same pose before/after
  migration at 20 sample times incl. sub-frame, to 1e-6. Reference = old code output.
- **G2 mechanical rigs:** existing `tests/core/test_rig*.py` exit tests unchanged (physical mode included).
- **G3 determinism:** evaluate twice identical; curve values match an independent reference implementation;
  analytic velocity vs central difference < 1e-4 relative away from projections/kinks.
- **G3b writers keep handles:** handles survive every writer; fps rescale test.
- **G4 dirty range:** editing one key invalidates exactly [prev key, next key] (widened by modifiers/layers); a
  fake sim cache re-runs only from there.
- **G5 rest identity:** adapters + `attach_to_body` leave attachments and the rest mesh byte-identical
  (`zanatomy_body`-style attachments and one imported body).
- **G6 second method:** clip -> BVH -> read back gives the same pose.
- **G7 contracts:** API freeze snapshot, `api.pyi` drift, new layering test, UI monkey, `character_frames` unchanged.
- **G8:** fresh-subagent verify of the PR against this file, reported in the PR.

## Imported bodies (PLAN.md section 9)
`skeleton.attach_to_body(skel, body)` binds our joints, limits, bone chains, muscles, ligaments and organs to an
imported body through shared joint names. The body's rest mesh comes out byte-identical. Licensed meshes (CC4)
stay private on Obelisk; CI uses MHR/MakeHuman bodies only. Better weight copy (fingers) stays out of scope; the
posed joint test here uses the body's own weights.

## Muscle and bone system (PLAN.md section 10, owner condition 2026-12-21 16:22 UTC)
The schema carries bones (real Z-Anatomy/BodyParts3D `bone_chains`), muscles (origin/insertion joint + bind-frame
offset + `via` points), ligaments, organs, joint limits from anatomy, and muscle activation channels (migrated to
frames). All attach by joint name + offset, survive `rename_joint`, and move with the adapters unchanged (nothing
regenerated or reshaped).
- **M1 attachments follow joints:** every bone chain point, muscle origin/insertion/via and organ point equals the
  rigid joint transform of its stored offset (1e-6) over 20 poses incl. elbow 90 / knee 60 / shoulder 90 / fist;
  and equals splatchar's own posed result for the same pose.
- **M2 existing anatomy gates unchanged:** the splatchar anatomy/grown-skeleton/muscle tests still pass unchanged.
- **M3 limits from anatomy:** the schema's DOF limits and Euler<->DOF path reproduce splatchar `JointLimits.project`
  inputs/outputs exactly on a table of random poses.
- **M4 activation:** muscle keys seconds -> frames; activation values at 20 sample times equal the old evaluation.
- **M5 imported body:** after `attach_to_body`, bones/muscles inside the skin at rest no worse than the reference
  body, rest mesh byte-identical, posed mesh (elbow 90, knee 60, shoulder 90, fist) has no tears (edge stretch
  bounded) and volume change < 2%.
- **M6 round trip:** save/load and rename keep every bone, muscle and organ id; nothing dangles after rename.
- **M7 subtle-layer rule:** the skinned base mesh does not depend on the bone/muscle layers (byte-identical with
  them off); a muscle-layer offset is capped at the subtle-detail tolerance (3 mm).
