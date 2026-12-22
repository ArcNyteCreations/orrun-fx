# Plan: grown bodies P2, the whole skeleton grown from traits

> **SUPERSEDED 2026-12-20.** The grown-body direction (tissue/fat layers, MHR identity, grown skeleton/skin) stopped; the body direction is now: import a base mesh and wrap our rig, MHR kept only for skeleton and weights (see docs/plans/repo-cleanup.md). Kept as history; do not build on it.

Parent plan: [docs/characters/grown/README.md](../characters/grown/README.md) (phase table, P2 row). Thread
"Characters: grow the whole skeleton (P2)", 2026-12-19. Branch `claude/project-thread-2x4fcg`, made from skin
detail (`claude/project-thread-jvzqb3`, a01be53) with data-fitted D1 (`claude/project-thread-upx7n3`, 186fb37)
merged in; both sit on the grown hand (P1, PR 453). One PR for the phase, opened after its bases merge. CPU
builds, gates and real-app shots (the shots are Qt viewport grabs, so no GPU run is needed).

Owner, 2026-12-19 03:19 UTC: "making a full character that works with our character creator", then: "we had a
plan for this, I was asking what the next step after textures was". The next step is P2.

## Goal

Every bone of the body is grown from the character's heritable traits, the way P1 grows the hand: one reference
skeleton (real bone shapes), sized and proportioned per member by traits whose spread and correlations come
from a measured population, and inherited with heritabilities from twin studies. The grown skeleton **is** the
rig skeleton: the rig's joints, limits, muscles' attachments, mocap retargeting and pose tools follow the grown
bones. In the Create panel, moving a body slider regrows the skeleton and the rig body on it, shown at once
through an analytic proxy (under 100 ms), with the full chain refining behind.

## What exists (and is reused)

- `full_body.zanatomy_body()`: Z-Anatomy bones, muscles, organs and fat as round-cone chains on MHR's neutral
  skeleton (127 joints, DOFs, limits), its field body (`body.BodyField`), build sliders (`rig/body_build.py`).
- `grown/hand.py`: the grown hand (bones from OpenHands + Z-Anatomy, `HandParams` from sex, stature, traits).
- `family/` species traits + inheritance rule (`inherit.py`: `k = gain(resemblance, heritability)`).
- `create/` sliders (25, population sigmas) on MHR identity; the Create panel and `create_*` commands.

## Data picked (free for commercial use)

- **Bone shapes**: Z-Anatomy (CC BY-SA 4.0, from BodyParts3D), already shipped as `zanatomy_mhr.json`; finger
  modes from OpenHands (CC BY-SA, P1). Open whole-skeleton shape models found are non-commercial (VSD lower body
  CC BY-NC-SA, Fischer 2023; OSSO; SKEL), so bone *shape* stays one reference body, scaled per segment.
- **Population sizes and correlations**: ANSUR II (US Army 2012, public domain; 4,082 men, 1,986 women, mm).
  Skeletal landmark measures used: stature, cervicale, acromial, trochanterion, iliocristale, lateral femoral
  epicondyle, tibial and lateral malleolus heights, sitting height, acromion-radiale and radiale-stylion lengths,
  hand and palm length, hand breadth, foot length and breadth, biacromial and bicristal breadth, chest depth and
  breadth, head length and breadth, bizygomatic breadth. Fetched from a GitHub mirror of the public CSVs.
- **Heritability**: TwinsUK DXA bone lengths (Chinappen-Horsley et al. 2008, PLoS ONE, CC BY; 3,751 women: spine
  0.65, femur 0.73, tibia 0.65, humerus 0.57, radius 0.68); Belgian twins (Dupae et al. 1982; MZ/DZ intraclass
  correlations -> Falconer h2 = 2(rMZ - rDZ), capped at rMZ: stature, sitting height, biacromial, bi-iliac,
  head length and breadth); stature 0.81 (Perola et al. 2007, as cited there).

## Scope

1. **Reference skeleton data** (`tools/grown_body/`, build-time): every Z-Anatomy bone (left side mirrored,
   CC BY-SA, non-commercial parts excluded as now) in its MHR joint's bind frame, with fitted joint centres and
   hinge axes where the rig needs them (knee, elbow, ankle, wrist, spine, ...). Ships as
   `data/grown_body_bones.npz` (bone meshes are build-time only; the npz holds round-cone chains + a coarse
   bone SDF grid per bone for the field, no triangles).
2. **Skeleton traits** (`grown/skeleton.py`): stature plus segment proportions (sitting height, upper arm,
   forearm, hand (P1's), thigh, shank, foot, biacromial and bi-iliac breadth, chest depth, head length and
   breadth), as population z-scores with the measured correlation (ANSUR II, public domain; sex-specific means,
   SDs and correlation matrix). A member's bone lengths and breadths follow; each bone scales along its own
   axis and across it by its segment's ratios. Joint positions follow from the scaled bones.
3. **Heredity**: each skeleton trait gets its twin-study heritability (stature ~0.8; limb and trunk segments
   and breadths from published twin tables, cited in the data notes); `family` inheritance applies unchanged.
   Gate: simulated families reproduce the input heritability (mid-parent regression slope) within 0.05.
4. **Grown skeleton = rig skeleton**: `GrownSkeleton(traits)` -> `Skeleton` + bone chains; `zanatomy_body`
   gains a `skeleton=` input so muscles, organs and fat ride the grown bones (attachments in bone frames,
   unchanged data); DOFs, limits and retarget read the new joints. Hands are P1's grown hands at the wrists.
5. **Creator**: body sliders `height`, `shoulder_width`, `arm_length`, `leg_length`, `hand_size` (and the
   head-size part of face sliders) map onto skeleton traits; the remaining sliders (girths, face shape) stay on
   the current skin until P3. New commands `grown_skeleton_*`; live drag uses the proxy: per-bone affine scale of
   the current skeleton's chains (no field rebuild), < 100 ms; full rebuild of the rig body on release in the
   worker. A "Skeleton" view in the Character area shows the grown bones. UI monkey gets the actions.
6. **Shots**: real-app shots of the grown skeleton for average woman and man and slider extremes (front, side),
   and a family of four (parents + two children of the same adult age) side by side: `tests/app/grown_skeleton_shots.py`,
   run on CPU (offscreen Qt), no GPU.

## Out of scope

Muscles and fat regrown to fit the new bones beyond riding them (P3), whole-body skin store and body shaping by
drag (P3), the face skeleton's shape modes (skull shape stays the reference scaled; P5 face), age growth curves
and children (no legal child data; adults only), soft-tissue solve (P4), per-bone shape modes from statistical
shape models (only OpenHands' finger modes are free for commercial use; others found are NC: VSD lower body
CC BY-NC-SA, OSSO, SKEL).

## No look loop (owner, 2026-12-19 03:29 UTC: "Let's not get stuck in another hand gate situation")

Every acceptance check below is a CPU number against published data (ANSUR II, twin studies) or an existing rig
test. No judge rounds and no render-and-fix rounds in this phase: the real-app shots are taken once, for the
owner to see the skeleton working in the creator, and anything they raise about looks goes to P3's list unless
it is a bug in the skeleton itself.

## Acceptance

- Population: 8,000 sampled members per sex reproduce ANSUR II means within 0.1 SD and SDs within 10% for every
  skeleton trait, and the trait correlation matrix within 0.05 (max abs element).
- Proportions: average woman and man measured on the grown skeleton (stature from vertex to heel bone, segment
  lengths between joint centres) within 1% of the ANSUR II means.
- Heredity: simulated families (1,500) through the family inheritance rule, at the resemblance where the rule's
  gain equals each own part's heritability, give every measure's mid-parent slope within 0.05 (+ sampling
  allowance 2/sqrt(n)) of its published heritability. (The app's default resemblance 0.5 deliberately keeps
  more than nature, 0.5 + 0.5 h, so a family reads at a glance; unchanged.)
- Rig: the grown skeleton passes the existing rig validator (every DOF has muscles both sides, limits in human
  range), muscles stay attached (every origin and insertion within 15 mm of bone in the reference stays within 20 mm, and 95% move by under 2 mm beyond the body's size change), and the existing rig, retarget and
  pose tests pass on a grown skeleton at slider extremes (-2 and +2).
- Hands: the rig hand takes the P1 hand's length (wrist to middle knuckle within 0.5% of the P1 ratio) and breadth
  (knuckle spread within 5%); the P1 hand is placed on the rig's grown wrist joint, so the two meet by construction.
- Creator sliders (14: height, shoulders, chest, hips, torso, arms, legs, hand, foot; head length, width, height,
  cheekbones, face length): a single slider lands within 0.05 SD of its target over -3..3; any slider but height
  and the two length sliders moves no other slider by more than 0.05 SD; torso and leg length change height (stature
  is their sum) and nothing else; height moves the other sliders as the survey's correlations say. No solve leaves
  a segment shorter than half the reference's (the neck and head height, the ankle height and each two-measure
  slider's split are held). Every preset lands within 0.05 SD of its values.
- Speed (CPU): proxy update < 100 ms; full rig body rebuild < 5 s.
- App: Create panel slider drag on a grown character regrows the skeleton end to end (window test + UI monkey);
  undo restores the previous skeleton exactly.
- Data: every new data file named in `data/NOTICE.md` with its licence; `components.toml` entry for any download
  a build tool makes; no NC data.
- A fresh subagent checks the result against this plan; its report goes in the PR.

## As built (2026-12-19), differences from the scope above

- **Bone shapes:** the Z-Anatomy round-cone chains already carried on MHR's 127 joints are reused and scaled per
  joint, so no `grown_body_bones.npz` was built (same bones, one less data file).
- **Commands:** the app's existing Create area commands (`new_character`, `set_character_sliders`, presets, batch,
  reroll, publish) are now real engine commands that grow characters. They replace the planned `grown_skeleton_*`
  commands, so the panel and the agent API have one way in, not two.
- **Skeleton view:** not built. The bone sheet in the shots (`tests/app/grown_skeleton_shots.py`) shows the grown
  bones to scale. A Skeleton view in the Character area is a follow-up.
- **UI monkey:** no new ops. The existing Create ops now hit the real engine instead of a stub.
- **Components list:** no entry. ANSUR II is a small public-domain table built into the package
  (`grown_body_ansur.json`, NOTICE.md row). Nothing is downloaded at install or run time.
- **Anatomy validator on grown bodies:** the reference body itself has muscle errors (muscle tissue is P3). The test
  checks that growing adds no new kind of error and that no kind gets more than 15% (+3) worse. The exception is
  `muscle_outside_skin` (short woman 50 vs 40), because the skin is the carried reference skin until P3. That
  goes on P3's list.
- **Proportions:** the average member is checked against the survey on the four rig segments, and every one of the
  20 measures is checked through the population and the height-correlation tests.
