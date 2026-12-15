# Characters grown from anatomy

Bodies grow from heritable traits: traits set the skeleton, tissue is built on the bones, and the skin is its own
sliding layer (a brick store) fitted over that tissue. Posing turns the bones. The skin follows, slides and
presses against itself. The MHR body mesh was temporary and is being replaced, phase by phase.

| Phase | What it delivers |
|---|---|
| **P1 (this)** | The hand. Bones from CT data, sized by heritable hand traits. Tissue thickness per bone and region. Skin as a fixed-topology sheet fitted to the tissue envelope. The fist posed by the bones, with C3's contact, shell and wrinkles. A shape gate against ANSUR II. |
| P2 | The whole skeleton grown from traits, with heredity checked against twin statistics. The grown skeleton becomes the rig skeleton: R2a/R2b, mocap retargeting and pose tools drive these bones and joint axes. Live trait changes in the creator use an analytic anatomy proxy (under 100 ms), with the full chain refining behind it. |
| P3 | Muscles and fat on the whole body, and the whole-body skin store. Body shaping in the creator: drag body regions or use sliders, which change bone length, muscle volume and fat thickness. A small, clamped skin-sculpt layer on top. |
| P4 | Full soft-tissue solve (muscle bulge, fat jiggle), distilled for real time. |
| P5 | Skin detail driven by strain, and the face. Ancestry population priors and alien species through the trait model. |

## Data and licences

| Data | Licence | Use |
|---|---|---|
| OpenHands statistical shape model (CT scans of 10 adults) | CC BY-SA 4.0 | Mean shape and modes of the finger phalanges |
| Z-Anatomy (from BodyParts3D) | CC BY-SA 4.0 | Carpals, metacarpals, thumb, wrist end of radius and ulna |
| ANSUR II hand measures | Public domain (US Army) | Mean and SD of hand length, breadth, circumference, palm length; stature |
| 2D:4D digit ratio | Published means (Manning; Paul et al. 2006 for heritability 0.66) | Reference values |

The bones are bundled in `packages/splatchar/src/splatchar/data/grown_hand_bones.npz`, with the licence row in
that folder's NOTICE.md. They are built by `packages/splatchar/tools/grown_hand/`.

## How a hand grows (`splatchar.grown.hand`)

1. **Traits to sizes.** `hand_params(sex, stature, traits)`. Hand length follows stature (r = 0.70) plus its own
   heritable part. Breadth follows length (r = 0.55) plus its own part. Then the 2D:4D ratio, three finger-bone
   shape modes and soft tissue. The traits are appended last to the human species, so seeded founders keep every
   older trait's draw.
2. **Bones.** OpenHands modes 2 to 4 shape the phalanges. Index and ring are scaled about their knuckles to the
   digit ratio. The whole hand is scaled to the hand length, then across to the breadth. Joint centres are sphere
   fits on the bone heads, and each joint has its own anatomical hinge axis.
3. **Envelope.** Distance to each bone minus its tissue thickness (dorsal, palmar, radial, ulnar and tip
   thicknesses per bone). These are blended with a smooth minimum within the palm and within each finger, and
   with a hard minimum between fingers. Capsules add the thenar and hypothenar eminences, webs and interossei.
   The skin contains every bone by construction.
4. **Skin.** A fixed-topology sheet made once on the neutral hand, carried to each member by the bones' affine
   maps, then projected onto that member's envelope with a tangential membrane, so the skin slides rather than
   stretching locally.

## Posing (`orrunfx.character.grown_hand`)

Bones turn rigidly about their hinge axes, carried by their parents. The thumb reaches its goal by CCD. The skin is
carried by its binding to bones, refitted to the posed envelope, then goes through C3's chain: contact (ray
method for whole hands), relax, the FR9 shell and wrinkles. `fist()` closes the fingertips onto the palm with the
thumb across the index and middle fingers.

## Gates (`python -m orrunfx.character.grown_bench`)

| Gate | Pass |
|---|---|
| Shape | Hand length, breadth, circumference and palm length within ANSUR II's 1st to 99th percentile for the member's sex. Palm share of hand length within 0.03. 2D:4D within 3 SD. |
| Containment | Skin at least 1.2 mm from every bone, at rest and in the fist |
| Knuckles (fist) | 1.5 to 5 mm of tissue over each metacarpal head, standing at least 1.5 mm proud of the valleys |
| Fist | Each fingertip pad within 1.5 mm of the palm, and no more than 0.05 mm of skin left inside other skin |

Results and labelled whole-hand pictures go to `docs/characters/grown/grown.json`, `rest_hand.png` and
`fist_hand.png`. Tests: `tests/character/test_grown_hand.py` and `packages/splatchar/tests/test_grown_hand.py`.

## The creator (owner's choice, 2026-12-15)

Edits are a shaping stack on the genome and are never baked. L0 is traits. L1 is anatomy deltas, stored as ratios
keyed by anatomy ids, personal by default with a per-edit "make heritable" switch. L2 is skin offsets in rest-skin
coordinates, never inherited. A trait change regrows the bones in about 20 ms (P1 hand). The envelope and skin
refine behind it.
