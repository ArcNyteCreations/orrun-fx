# Characters grown from anatomy

Bodies grow from heritable traits: traits set the skeleton, tissue is built on the bones, and the skin is its own
sliding layer (a brick store) fitted over that tissue. Posing turns the bones. The skin follows, slides and
presses against itself. The MHR body mesh was temporary and is being replaced, phase by phase.

| Phase | What it delivers |
|---|---|
| P1 | The hand. Bones from CT data, sized by heritable hand traits. Tissue thickness per bone and region. Skin as a fixed-topology sheet fitted to the tissue envelope. The fist posed by the bones, with C3's contact, shell and wrinkles. A shape gate against ANSUR II. |
| **P2 (built)** | The whole skeleton grown from traits, with heredity checked against twin statistics. The grown skeleton becomes the rig skeleton: R2a/R2b, mocap retargeting and pose tools drive these bones and joint axes. Live trait changes in the creator use an analytic anatomy proxy (under 100 ms), with the full chain refining behind it. |
| P3 | Muscles and fat on the whole body, and the whole-body skin store. Body shaping in the creator: drag body regions or use sliders, which change bone length, muscle volume and fat thickness. A small, clamped skin-sculpt layer on top. |
| P4 | Full soft-tissue solve (muscle bulge, fat jiggle), distilled for real time. |
| P5 | Skin detail driven by strain, and the face. Ancestry population priors and alien species through the trait model. |

## Data and licences

P2 adds: ANSUR II (US Army 2012 survey, public domain) for the skeleton's sizes and their correlations, and
published twin-study heritabilities (TwinsUK DXA bone lengths, Belgian twins), in `data/grown_body_ansur.json`.
P3 adds nine ANSUR II girths and weight to that file, and `data/grown_body_tissue.json`: Störchle et al. 2018
(CC BY 4.0) fat per body segment, Sengeis et al. 2019 female/male fat ratios (cited numbers), ANSUR landmark
heights, Siri densities and ECCS lung volume.


| Data | Licence | Use |
|---|---|---|
| OpenHands statistical shape model (CT scans of 10 adults) | CC BY-SA 4.0 | Mean shape and modes of the finger phalanges |
| Z-Anatomy (from BodyParts3D) | CC BY-SA 4.0 | Carpals, metacarpals, thumb, wrist end of radius and ulna |
| ANSUR II hand measures | Public domain (US Army) | Mean and SD of hand length, breadth, circumference, palm length; stature |
| USC Hand MRI dataset (Wang, Matcuk, Barbic 2020; 4 adults) | CC BY 4.0 | The skin field: mean skin level set of real hands in the reference skeleton's rest space |
| MakeHuman base mesh hand (MPFB2) | CC0 | Topology of the internal posing cage only (its shape comes from the skin field) |
| 2D:4D digit ratio | Published means (Manning; Paul et al. 2006 for heritability 0.66) | Reference values |

The bones are bundled in `packages/splatchar/src/splatchar/data/grown_hand_bones.npz` and the skin field in
`grown_hand_skin_field.npz`, with licence rows in that folder's NOTICE.md. They are built by
`packages/splatchar/tools/grown_hand/` (the skin field by `tools/grown_hand/mri/`, see its README). Scans are
build-time inputs: no scan and no mesh of a scan ships.

## How a hand grows (`splatchar.grown.hand`)

1. **Traits to sizes.** `hand_params(sex, stature, traits)`. Hand length follows stature (r = 0.70) plus its own
   heritable part. Breadth follows length (r = 0.55) plus its own part. Then the 2D:4D ratio, three finger-bone
   shape modes and soft tissue. The traits are appended last to the human species, so seeded founders keep every
   older trait's draw.
2. **Bones.** OpenHands modes 2 to 4 shape the phalanges. Index and ring are scaled about their knuckles to the
   digit ratio. The whole hand is scaled to the hand length, then across to the breadth. Joint centres are sphere
   fits on the bone heads, and each joint has its own anatomical hinge axis.
3. **Skin field (`splatchar.grown.skin_field`).** The skin is a measured field, not a mesh: the mean skin level
   set of real hands (MRI), stored once on a grid in the reference skeleton's rest space. A member's skin is that
   field read through the member's own bones. Each bone maps the space around it onto the same bone of the
   reference (frame to frame, stretched along the bone by the length ratio and across it by the hand size), and
   neighbouring bones hand over with smooth weights, so there are no seams. The skin bricks bake from this field
   directly (`grown_hand.FieldDistance`).
4. **Posing cage.** Until P4 solves tissue on the bricks themselves, posing still moves an internal sheet
   (about 1,700 points). It takes its shape from the skin field (moved onto it in small steps and evened out in
   between) and is kept off the bones. It is never what is rendered at rest: the shell maps rays to the rest
   bricks. The older per-bone tissue envelope remains only for contact between fingers and for holding the
   cage off the bones.

## Posing (`orrunfx.character.grown_hand`)

Bones turn rigidly about their hinge axes, carried by their parents. The skin is carried by its binding to the
bones, then refitted to the posed envelope.

**Contact comes from the anatomy.** Each skin vertex belongs to one part (the palm or a digit, from its nearest
bone). Its field is `max(union, (own - other) / 2)`. Where two parts' tissue overlaps, such as a fingertip on the
palm, both skins settle on the surface where the two tissue fields are equal. They meet, flatten against each
other and never pass through, without a mesh contact solve. Round a digit's own base the palm is not "other"
tissue, so the finger still blends into the hand there.

**The fist closes until tissue presses.** Each finger closes (up to 1.25 times C3's fist angles) until the palm's
tissue comes within 2 mm of its middle and tip bones. The thumb reaches over the index and middle fingers' middle
segments with its knuckle lifted 12 mm, so it arches over them rather than lying through them. Its pad stops where
their tissue would come within 2 mm of its bones.

After the fit come three short local passes. A mesh contact pass (3 mm reach) flattens skin folding into itself
in flexion creases. Any skin within 1.2 mm of a bone is moved out. A last contact pass runs on the whole closed
skin after C3's relax and FR9 shell.

## Gates (`python -m orrunrender.bench.grown_hand`)

| Gate | Pass |
|---|---|
| Shape | Hand length, breadth, circumference and palm length within ANSUR II's 1st to 99th percentile for the member's sex. Palm share of hand length within 0.03. 2D:4D within 3 SD. |
| Containment | Skin at least 1.2 mm from every bone, at rest and in the fist |
| Knuckles (fist) | 1.5 to 5 mm of tissue over each metacarpal head, and the valley between neighbouring knuckles at least 1.5 mm deep (the skin's profile from top to top) |
| Fist | Each fingertip pad within 1.5 mm of the palm, and no more than 0.05 mm of skin left inside other skin, checked again on the whole closed skin with a 2 cm search |

Results and labelled whole-hand pictures go to `docs/characters/grown/grown.json`, `rest_hand.png` and
`fist_hand.png`. Tests: `tests/character/test_grown_hand.py` and `packages/splatchar/tests/test_grown_hand_bones.py`.

## The creator (owner's choice, 2026-12-15)

Edits are a shaping stack on the genome and are never baked. L0 is traits. L1 is anatomy deltas, stored as ratios
keyed by anatomy ids, personal by default with a per-edit "make heritable" switch. L2 is skin offsets in rest-skin
coordinates, never inherited. A trait change regrows the bones in about 20 ms (P1 hand). The envelope and skin
refine behind it.

## The whole skeleton (P2, `splatchar.grown.skeleton`, `splatchar.grown.creator`)

Plan and acceptance: [docs/plans/grown-skeleton-p2.md](../../plans/grown-skeleton-p2.md).

- **Measures.** Stature and 19 skeletal measures (segment lengths between ANSUR landmarks, breadths, head sizes)
  with each sex's mean and SD and the survey's correlations. Each measure is its regression on the ones before
  it (stature first) plus its own part (`z = L u`, Cholesky). The own parts `bone_<measure>` are heritable traits
  in the species, each with the heritability that makes the whole measure inherit as twin studies found.
- **Bones.** Every joint's bone (MHR's 127 joints carrying Z-Anatomy's bones) scales along its axis by its
  segment's measure and across by a skeletal breadth; head, jaw, feet and trunk along the world axes; the hand by
  the P1 hand's length and breadth; eyeballs keep their size. Child joints follow their parents' scaled bones and
  the feet go back on the ground. `grow_skeleton(sex, stature, traits)` takes about 3 ms.
- **Rig.** `full_body.zanatomy_body(grown=...)` builds the whole anatomical body on the grown bones (every bone,
  muscle attachment and organ stored in a joint's frame rides that joint's grown bone), so joint limits,
  ligaments, retargeting and pose tools use the grown skeleton. The rest skin is the reference skin carried by
  the bones until P3 grows the skin itself.
- **Creator.** 14 sliders in SDs (height, shoulders, chest, hips, torso, arms, legs, hand, foot; head length,
  width and height, cheekbones, face length) and presets. Height scales the body as the population does; torso
  and leg length make the body taller; every other slider holds the rest. The character's genome (sex, stature,
  traits) is saved in its package and re-derived on every edit. The app's Create area runs these commands
  (`orrunfx.character.creator_commands`): a slider drag previews the grown skeleton's skin at once, the release
  builds and publishes the body (about 2 s) as one undo step.
- **Gates** (`packages/splatchar/tests/test_grown_skeleton.py`, CPU): population vs ANSUR II, proportions,
  stature, heredity, published joint ranges and muscle attachments at size extremes, the hand, sliders, presets.

## Muscle, fat and the body's skin (P3, `splatchar.grown.tissue`)

Plan, acceptance and what was built: [docs/plans/grown-tissue-p3.md](../../plans/grown-tissue-p3.md).

- **Tissue traits.** Nine ANSUR II girths (neck, chest, navel waist, waist depth, buttock, thigh, calf, flexed
  biceps and forearm) follow the 20 skeletal measures in the same `z = L u` chain, so a tall member is also
  broader as the survey says. Their own parts are traits `tissue_<measure>` (heritability 0.6, between twin
  studies' waist and BMI values).
- **Skin.** The reference skin rides the grown bones; each girth region (smooth hats between ANSUR landmark
  heights, the belly as the front of the waist band) moves along its normals until the tape measure (convex hull
  of the section) reads the genome's girths. The creator's live proxy is one solve on the average body's
  Jacobian (~50 ms); the release iterates and re-measures.
- **Fat.** Subcutaneous fat per region from Störchle's men's segment means, times Sengeis' female/male ratio for
  women, times `exp(0.35 x fat level)` (fat level = mean z of the waist, belly, buttock and thigh girths).
- **Muscle.** Each region's muscles scale by what the girth needs beyond the average member's fat (0.6-1.8, the
  rest goes to fat). The skin keeps 1.5 mm over muscle and bone; muscle paths that leave the body are bent under
  the skin with via points, and what still pokes through shrinks.
- **Mass.** Skin volume, fat from area x thickness (SAT = 80% of fat), Siri densities, minus lung air (ECCS).
- **Creator.** A Physique page (Muscle, Body fat, Neck, Chest, Waist, Belly, Hips, Thighs, Calves, Upper arms,
  Forearms) and four presets. In the 3D view, while the Create area shapes a character, a drag on the body moves
  the slider of the region under the pointer, and a Shift drag sculpts the skin (+-8 mm, kept in rest-skin
  coordinates, survives trait changes, never inherited).
- **Gates** (`packages/splatchar/tests/test_grown_tissue.py`, CPU): girths and weight vs ANSUR II for the average
  member and 100 sampled members per sex, fat vs Störchle and Sengeis, the anatomy validator, cover, proxy vs
  release, sculpt clamp, speed.
