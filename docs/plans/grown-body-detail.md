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

## Status 2026-12-20 05:12 UTC (bone layer, round 3)

- CT tool fixed. The "too deep" first subject was not blankets: s0321 is a heavy woman (waist 108 cm) whose scan
  starts mid-sternum, so the "sternal notch" was a cut bone end. Landmarks on bones cut by the scan's top or bottom
  are now dropped; HU is smoothed before thresholds (CT noise); waist tape girth at L3 (convex hull) added as the
  build measure; pubic symphysis, back of rib 8 and L3 spinous added (back ones are lower bounds: supine).
- 20 CTs measured; `tools/grown_body/bone_relief/ct_depth_fit.json` = depth vs waist girth (Theil-Sen, 9-17
  subjects per landmark; readings under 3 mm, 5 mm on the back, dropped as arm or table contact; floor = slimmest
  valid reading). E.g. clavicle 6.9 mm flat; sternal notch 8.6 -> 13.8 mm and ASIS 3.7 -> 20 mm from 80 to 100 cm.
- `build_bone_surfaces.py`: all 195 skin-relevant Z-Anatomy bone meshes (real surfaces, 1.5 mm), retargeted with
  build_body's map, stored per MHR joint, carried by the member's grown skeleton (3 MB; not yet in data/).
- `bone_relief/fit_bones.py`: bone groups (ribcage with height taper, pelvis, lumbar, clavicles, scapulae, limb
  bones) moved/scaled/rotated so landmarks sit at the CT depth for the member's waist and nothing pokes out
  (left fitted, right mirrored, midline groups stay on the midline). Default woman: all landmarks within ~1 mm.
- `bone_relief/relief.py`: skin relief = soft-min distance to the bone surface, low-passed by the tissue over it
  (sigma 0.7 x depth), minus its 2 cm trend, fading out where bone lies deeper than 14 mm, capped at 3 mm.
- Views (/mnt/project-files/orrun-fx/characters/grown/p3/detail/): clavicles, sternal notch, scapulae, C7, knees
  read; heavy woman shows almost nothing (right).
- Open: back and belly need the MUSCLE layer (erector groove, rectus, lats): bone alone gives a bony back and
  rib ridges that read as abs on the average man. Band-pass leaves faint halos on the woman's back. Patella reads as
  a plate. Head and hands left out on purpose (face phase; no hand work). Pelvis fit hits its 25 mm travel limit on
  the men (skeleton places the pelvis high). The slimmest random man (waist 68 cm) has skin inside his own
  lumbar spine: tissue layer shrinks skin through bone at extreme sliders (fix in the tissue layer).
- Not yet in the product: the relief is not wired into the skin field (next: a distance wrapper like SexDistance).

## Status 2026-12-20 06:00 UTC (muscle layer, owner steer)

- Owner 05:25 UTC: "don't over do the effects of the bones and fat": they are for subtle detail and for posed
  joints not looking folded. Round 3 (3 mm) showed ribs and hip-point circles on the average man: dropped.
- Muscles: 384 real Z-Anatomy muscle/tendon surfaces carried with the skin weights; superficial ones placed at the
  member's fat depth (tissue model's regional pattern scaled to the CT belly fat at the waist: 7 mm slim woman,
  25 mm average man, 40 mm heavy woman; over bones capped by the CT tissue depth), deeper ones only kept from poking.
  Muscles now cover the ribs.
- Relief: 1 mm cap, only over bones just under the skin (clavicle, sternum, scapula, C7, hip bone, patella, ulna,
  tibia/fibula). Lumpiness gate (rms curvature away from those bones / base body): 1.00 on all four members.
- Next use of the fitted bones and muscles: posing (P4), where they keep elbows and knees from folding.

## Status 2026-12-20 06:30 UTC (tissue-move lumps, owner steer)

- Owner circled lumps on the woman's upper arms (back view) and the lean man's lower belly. They were identical with and
  without the bone/muscle relief: the source is the existing tissue layer's move (LOD4 muscle displacement carried to
  LOD1). Fix in `splatchar/grown/tissue.py`: the move is smoothed on the LOD1 surface at 3 cm (`TISSUE_MOVE_SMOOTH`,
  heat-diffusion solve) before fat relief. Removed part: p99 4 mm (woman), 2.3 mm (lean). Lumpiness gate 1.00 on all
  four members after the fix.
- Comparison sheets now always include the base skinny-waist woman with no detail layer (owner ask).
- "Webbed fingers" in the front view: A-pose hand seen edge-on, fingers stack; separate from above. No hand work (rule).

## STOPPED 2026-12-20 09:36 UTC: owner called a hard pivot

Owner: "The bodies your making all read dwarf or lumpy clay." He is not confident in the grown approach (averaged
real-scan base + fat/tissue layers + blended-in detail) reaching the detail of real 3D scans or artist sculpts.

What was tried in this phase and what it showed:
- CT-measured bone depths (20 TotalSegmentator CTs) and real Z-Anatomy bones and muscles placed inside the body:
  accurate, but as skin relief it either reads bony and lumpy (3 mm) or does nothing visible (1 mm cap).
- Tissue-layer lumps (arms, belly) came from the existing fat/muscle move; smoothing fixed the lumps, not the look.
- Detail transfer from an artist's high-res sculpt (private, never in the repo): registered our woman onto it
  (0.04 mm median), took its 2 mm-4 cm and 2 mm-8 cm bands. Definition improved (spine groove, abs, collarbones) but
  the body still read soft and plain: the gap is the overall FORM (proportions, waist, glutes, shoulders, face) from
  the averaged MHR base, not fine detail.
- Conclusion: an averaged scan shape space plus grown layers gives a statistically plausible but bland, soft body.
  Detail layers on top can't fix form.

Reusable pieces: the CT depth tool + fit (tools/grown_body/ct_bone_depth.py, bone_relief/ct_depth_fit.json), real
bone and muscle surfaces fitted inside a body (bone_relief/), the tissue-move smoothing (tissue.TISSUE_MOVE_SMOOTH),
and the sculpt registration method (articulated pre-pose from skeleton chain weights, then membrane non-rigid fit,
point-to-plane, coarse-to-fine; scripts were scratch, method recorded here). Fitted bones and muscles are still
useful for posing (joints that don't fold).
