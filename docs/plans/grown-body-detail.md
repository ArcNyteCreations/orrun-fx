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
