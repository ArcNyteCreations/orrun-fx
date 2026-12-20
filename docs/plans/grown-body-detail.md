# Grown body: mid-scale detail (2 mm to 2 cm)

Owner 2026-12-20: the body must look real even in the base render. MHR (all levels) is a population average with no
mid-scale detail: LOD0 lies within 2.2 mm of LOD1 for 99 % of its points (checked 2026-12-20), so a denser MHR level
adds nothing. The detail has to be grown from the anatomy under the skin. The owner chose "anatomy now, ask the friend":
his scan may later check (and, with his written OK, add) detail on bare skin only (her bra and briefs smooth the breast
and groin).

## Goal
The release skin gains the detail a real body shows between the base form and pores, grown from each member's own
anatomy, so it changes with sex, fat and build (and later pose):

1. Skin over bone: clavicles, sternal notch, acromion, ribs (thin members), anterior superior iliac spines, sacral
   dimples, patella and knee, elbow (olecranon), malleoli, spine of the back.
2. Folds and creases: inframammary fold (women), axillary folds, gluteal fold, inguinal crease, umbilicus, neck rings.
3. Tendons and muscle edges through the fat: sternocleidomastoid and clavicular heads, wrist flexor tendons, hamstring
   tendons at the back of the knee, Achilles, deltoid and pectoral borders.

## Method
- Owner 2026-12-20: no cones or rods as a shape source anywhere, least of all at turning joints (knee condyles and
  patella, olecranon, acromion and humeral head slide under the skin). Round-cone chains stay only as collision
  proxies for the live slider preview.
- Bone depths measured, not guessed: skin-to-bone distance at each landmark from the TotalSegmentator CT dataset
  (Wasserthal et al., Zenodo 10047292, CC BY 4.0; 1,228 CTs with bones segmented; skin from the CT itself at the
  air boundary), by sex and BMI, adults only.
- Bones and muscles from their real surfaces (Z-Anatomy / BodyParts3D, CC BY-SA, already the source of our chains),
  not the round-cone chains: round cones grew the "lumpy" hand. Each structure is carried by the member's skeleton.
- Skin target = the structure's surface offset by the member's own soft tissue there (fat thickness per region plus
  skin, published thicknesses); the skin takes only the band-passed part (2 mm to 2 cm) of the difference, so the base
  form stays MHR's and only detail is added.
- Creases are placed by published landmarks (fold height and depth versus fat and breast size) and shaped by the fat
  layer, not hand-drawn.

## Acceptance (CPU, measurable)
- Each detail is present at its anatomical place within published ranges (e.g. clavicle visible on a BMI under 25
  woman, hidden above about 30; inframammary fold depth grows with breast size), and absent where fat hides it.
- No lumps: curvature on the skin outside the listed details does not rise over the MHR base (a lumpiness gate).
- Smooth-field CPU views (sphere-traced skin field) front, side and back for the default woman and man, and a heavy
  and a lean member.

## Out of scope
Pose-dependent wrinkles (P4), pores (the skin model has them), the friend's scan detail until he agrees in writing.

## Status at handoff (2026-12-20 04:00 UTC)

- `tools/grown_body/remote_zip.py` reads single members of the TotalSegmentator v2.0.1 zip (Zenodo 10047292,
  CC BY 4.0) by HTTP range (`list`, `get <members>`); one CT is ~47 MB, ~77 s. Build-time only; nothing shipped.
  Add a components.toml + docs/COMPONENTS.md row before a build step depends on it.
- `tools/grown_body/ct_bone_depth.py <subject dir>` prints skin-to-bone depth (mm) per landmark plus a build
  proxy (anterior fat at L3, waist area). Adults 18-60, neck-thorax-abdomen-pelvis or polytrauma scans,
  10 women + 10 men picked (s0321 s0260 s0174 s0192 s0141 s0070 s0028 s0708 s0639 s0638 / s0224 s0108 s0187
  s0103 s0011 s0625 s0657 s0720 s0662 s0616).
- First result (s0321, woman 60) looks too deep (sternal notch 42 mm, ASIS 62 mm): the body mask (HU > -400,
  hole fill) probably takes in blankets, pads or the table. Fix the mask (e.g. HU > -200 skin edge, drop
  thin low-density shells) and check against a lean subject before trusting numbers. Posterior depths
  (C7, sacrum) are squashed by the table in supine CT: use anterior and lateral landmarks.
- Then: fit depth vs sex and fat, place Z-Anatomy bones at those depths, grow the detail layers.
