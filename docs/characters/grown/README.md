# A person's skeleton grown from traits

Code: `src/orrunfx/character/core/grown/` (`skeleton.py`, `hand.py`, `creator.py`). Plan and acceptance:
[docs/plans/grown-skeleton-p2.md](../../plans/grown-skeleton-p2.md). The rest of "bodies grown from anatomy" (the grown
hand with its own bones and skin) stopped on 2026-12-20 and its code is gone: bodies start from a real base mesh.

Data: ANSUR II (US Army 2012 survey, public domain) for sizes and their correlations; published twin-study
heritabilities (TwinsUK DXA bone lengths, Belgian twins; Paul et al. 2006 for the 2D:4D finger ratio), in
`data/grown_body_ansur.json`.

- **Measures.** Stature and 19 skeletal measures (segment lengths between ANSUR landmarks, breadths, head sizes)
  with each sex's mean and SD and the survey's correlations. Each measure is its regression on the ones before
  it (stature first) plus its own part (`z = L u`, Cholesky). The own parts `bone_<measure>` are heritable traits
  in the species, each with the heritability that makes the whole measure inherit as twin studies found.
- **Bones.** Every joint's bone (MHR's 127 joints carrying Z-Anatomy's bones) scales along its axis by its
  segment's measure and across by a skeletal breadth; head, jaw, feet and trunk along the world axes; the hand by
  its length and breadth; eyeballs keep their size. Child joints follow their parents' scaled bones and
  the feet go back on the ground. `grow_skeleton(sex, stature, traits)` takes about 3 ms.
- **Rig.** `full_body.zanatomy_body(grown=...)` builds the whole anatomical body on the grown bones (every bone,
  muscle attachment and organ stored in a joint's frame rides that joint's grown bone), so joint limits,
  ligaments, retargeting and pose tools use the grown skeleton. The rest skin is the reference skin carried by
  the bones.
- **Creator.** 14 sliders in SDs (height, shoulders, chest, hips, torso, arms, legs, hand, foot; head length,
  width and height, cheekbones, face length) and presets. Height scales the body as the population does; torso
  and leg length make the body taller; every other slider holds the rest. The character's genome (sex, stature,
  traits) is saved in its package and re-derived on every edit. The app's Create area runs these commands
  (`orrunfx.character.creator_commands`): a slider drag previews the grown skeleton's skin at once, the release
  builds and publishes the body (about 2 s) as one undo step.
- **Gates** (`tests/anatomy/test_grown_skeleton.py`, CPU): population vs ANSUR II, proportions,
  stature, heredity, published joint ranges and muscle attachments at size extremes, the hand, sliders, presets.
