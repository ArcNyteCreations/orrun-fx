# Grown bodies P3b: a real-scan base body, female and male

Owner, 2026-12-19 (after the P3 shots): the P3 bodies are "blocky" and "lumpy"; "START from the models that are
closing on photo real and then use them as the base"; male and female with primary and secondary sexual
characteristics, "they can't be an afterthought". Whole body first, no hand or finger work.

## Goal

Every grown member's skin starts from a real-scan body model, fitted to the member's ANSUR II measures, so women
and men have real forms. P3's girth, fat and muscle layer only corrects what is left. Sex characteristics are a
first-class layer from adult-only published data. One whole-body film-mode shot with the heads' skin model before
the phase is called done.

## What exists

- P3 (`grown/tissue.py`): MHR LOD 4 neutral skin (2,461 points) carried by the grown bones, moved per girth region
  to the genome's girths; fat, muscles, mass; Physique sliders, drag, sculpt; CPU gates.
- MHR (Meta, Apache 2.0): LOD 1 mesh (18,439 points, same 127-joint skeleton and frame as LOD 4) and 45 body
  identity components learned from real scans. Checked 2026-12-19: the components carry breasts, hip and fat
  patterns, chest and shoulder shape (`splatchar.mhr` loads them; `mhr-download-assets --lod 1`).
- C1 skin field (`orrunfx.character.stores`): any source on the species' topology bakes into skin bricks
  (Loop limit surface, 1 mm body cell) with the heads' biophysical skin model.

## Data

- MHR LOD 1 + identity components: Apache 2.0, build-time and creator template (bundled or a component entry).
- ANSUR II (public domain): stature, lengths, breadths, girths and depths per sex; women's chest circumference and
  depth are taken at the bust point.
- Sex characteristics (adults 18+ only, no mixed-age sets, free): breast and areola sizes from published adult
  studies; labia majora from Kreklau 2018 pooled adult rows (owner exception); penile dimensions from a published
  adult nomogram (Veale et al. 2015, BJU Int, meta-analysis of adult men). Each number cited; no NC data.

## Scope

1. **Shape fit** (`grown/shape.py`): identity coefficients (45) that make the carried LOD 1 body measure the
   genome's ANSUR measures (stature, segment lengths, breadths, nine girths, chest/waist/buttock depths), with a
   prior on the coefficients. Build tool fits a few hundred sampled members per sex and stores a linear map from
   measures to coefficients (creator proxy); the release refines with a few Gauss-Newton steps.
2. **Residual layer**: P3's region moves, fat and muscles run on top of the fitted body (smaller moves).
3. **Dense skin everywhere**: the grown skin, sculpt, drag, measure and gates on LOD 1; the release bakes it into
   the skin field on bricks. No polygons in the product: the mesh is a template evaluated into bricks.
4. **Sex characteristics layer**: breasts (volume and projection from the fit; nipple and areola from data),
   genitals for both sexes as part of the body surface, sized from the data above, heritable traits.
5. **Shot**: whole-body film mode, woman and man, with the C1 skin (CPU check, then Obelisk 4090, pinned).

## Out of scope

Pose-dependent soft tissue (P4), body hair grooms (later), face (P5), clothing, ageing.

## Acceptance (CPU numbers, no judge rounds)

- Shape fit: average woman and man within 0.25 SD of ANSUR for every fitted measure; 100 sampled members per sex:
  means within 0.3 SD, SDs within 25%, correlations within 0.15 (as P3).
- Coefficients stay plausible: |c| below 3 for 99% of sampled members (inside the scan data's range).
- Women and men separate: a linear classifier on the fitted coefficients alone tells the sexes apart (>= 95%).
- Weight within 7% of ANSUR, SD within 25% (as P3).
- Dense skin smooth: no face fold (dihedral above 120 degrees) introduced by the residual layer.
- Sex characteristics: each sized measure within 0.3 SD of its published adult mean for the average member;
  breasts and genitals are part of the skin (one closed surface, no seams).
- Anatomy validator: no new error kind; muscles through the skin no worse than P3.
- Speed: creator proxy under 100 ms; release under 8 s (LOD 1).
- One whole-body film shot per sex shown to the owner; look notes go to a later list.
- Fresh-subagent verify against this plan, reported in the PR.

## As built (2026-12-19, in progress)

- Base: MHR LOD4/LOD1 identity space bundled as `data/grown_body_mhr.npz` (2.3 MB, Apache-2.0). Anchors per sex
  fitted to ANSUR means (`tools/grown_body/fit_mhr_anchor.py`; women 45 components, men 20).
- Per member: `tissue.member_identity` = anchor + one ridge step (λ 0.3) of the shape regression on what the
  member's own girths and chest miss on the anchor, relative to the average member's miss. Girth miss before the
  tissue layer (12 random members per sex): women 0.84 -> 0.63 SD, men 0.61 -> 0.38 SD. 0.04 s per member.
- Release skin: `tissue.dense_points` (LOD1, 18,439 points) carried + tissue move; `orrunfx.character.grown_body`
  makes the C1 source, the skin field bakes it (the mesh is a build-time guide only).
- Sex characteristics (`splatchar.grown.sex`, `data/grown_body_sex.json`): signed-distance shapes merged into the
  skin's distance (`SexDistance`), placed from landmarks on the member's own skin (breast apex; men's nipples at the
  published internipple distance; the midsagittal section's outline between the legs). Sizes: adult-only
  published means/SDs, heritable `sex_*` traits; values with no source are listed as `modelled` with the reason.
  Tests `tests/test_grown_sex.py` (8): data provenance, average sizes within 0.3 SD, traits move sizes, nipple
  spacing, shapes join the skin, penis length measured on the merged shape.
- Gates re-run on the new base: test_grown_tissue 20, test_grown_skeleton 132, creator + app 16 pass.

Look notes for the later list (not gates): vulva reads small from the front at body scale and needs close-up
shaping; nipples read slightly round-tipped; skin tiles are only sampled on the guide mesh, so the new shapes take
the material's default skin colour (no own pigment yet: areola and genital colour is a P5 skin-model item); the
shapes ride one joint each (posing follow-up); muscle slider has weak visible effect; faces are MHR's mean face.

### Breast form from MakeHuman (2026-12-19)

The tape-measure route could not give the woman a breast: MHR's identity space tops out near 310 cc and flattens
the chest elsewhere. Free unclothed full-body scans with clear consent and licence don't exist, so the owner
chose "free now, bought scans later": MakeHuman's adult (CC0) breast targets give the form.

- `tools/grown_body/build_breast_form.py` carries `maxcup` minus `mincup` (young adult, average muscle and weight)
  onto MHR's LOD1 woman by landmarks (apex on the ANSUR bustpoint), mirrored, faded off the front, and bisects the
  cup weight so the form adds the published mean, 407 cc per breast (Avsar et al. 2010, women 18-26). Data:
  `data/grown_body_form.npz` (10 kB). `tissue.base_points` adds it, fading with sex.
- The woman's anchor is refitted with the form on (ANSUR takes her chest girth and depth over the bustpoints),
  without the old bust and apex terms, plus the body volume of the survey's mean weight (67.8 L, SD 4 L):
  without that term the form at fixed girths cost her 2 kg (62.7 kg, past the 7% gate).
- A whole-body MakeHuman fit was tried first and dropped: its pose and proportions differ from MHR's, and the
  registration left lumps at the collar and shoulders. Only local forms are carried.
- Gates: breast form adds 407 cc +- 20 cc per breast to the average woman, 0 to the man; bust stands 30 mm proud
  of the sternum on the released woman (was 7.6 mm); all 169 tissue, sex, skeleton and creator tests pass.

### Genitals from the owner's reference packs, belly through fat (2026-12-19)

- Owner's paid CGbytes packs (Futalicious G8F, New Gens for V8): licence bans anything extractable, so they are a
  build-time look reference only (owner chose this); never stored in the repo or app. The man's flaccid shaft now
  hangs in a three-segment curve (40/25/15 degrees from down, after the pack's flaccid presets), narrows to a
  neck (0.93) and flares at the corona (1.08); the scrotum hangs 6.2 cm below the root and shows either side.
  Sizes stay on Veale 2015 / Bahk. Close-ups: project files characters/grown/p3/form/male_genitals_before_after.png.
- 3D Scan Store's Business R&D licence was read (owner pasted it): it bans derivatives in a for-sale product and
  in any character maker that exports models, so it can't shape the shipped body.
- `tissue.fat_relief`: the release skin's belly relief blurred over the member's abdominal fat thickness (FAT_BLUR
  1.0; 1.5 erased men's abs): the woman's ab lines go, the man's soften. Chest joints left out (breast form).

### Breast shape from published shape data (2026-12-19, replaces the MakeHuman form)

Owner: the MakeHuman breast read "flat, a little lumpy"; sizes alone make "lumpy dolls", every part needs a shape
source. The breast is now a field shape in the skin field (`tissue.breast_shapes`, merged first in
`sex.SexShapes.apply`, before the areola bumps), not a mesh move:

- Shape (Mallucci & Branford 2012, 100 women): the nipple line splits the breast 45 upper : 55 lower; the upper pole
  runs near straight to the nipple (superellipse power easing from 2 at the nipple to 1.25), the lower pole is a half
  ellipse (full, convex). Joined to the chest by a smooth union 20 mm wide above the nipple and 12 mm below it.
- Owner 20:13 UTC: the volume-solved projection (27 mm) read as "flat pancakes" from the side. Now the published
  43.5 mm projection is kept and the footprint narrows (to 0.81 of the published width and fold distance) to hold
  365 cc. Faces straight forward (a chest-slope yaw came out 54 deg: no published divergence, dropped).
- Sizes: base width and projection (Coltman et al. 2022, CC BY), nipple-to-fold distance and internipple spacing
  (Saudi young-women study, Plast Reconstr Surg Glob Open 2019, CC BY 4.0, ages 20-25), the nipple at the ANSUR
  bustpoint height, volume 365 cc.
- The meshes (LOD 4 for measures and weight, LOD 1 checks) carry the same surface by pushing points out along
  smoothed normals onto the join (`tissue.breast_push`); the dense skin the field bakes is the chest under it, so the
  coarse scan mesh (about 2 cm here) never shapes the breast. A mesh-only move was tried first: a hard shelf.
- Woman refitted to ANSUR with it (body volume SD 2 L). Sex tests pass (volume within 0.1 SD, 45:55 poles and
  convex lower pole, nipple spacing and notch distance within 1 SD); 32 of 35 tissue+sex tests pass.
- FAILING, owed (woman only, since the breasts moved out to the published spacing and took a larger share of the
  ANSUR chest girth, so the fit slims her flanks): weight 62.8 kg vs 67.8 (-7.3 %, gate 7 %); 11 muscle strips
  through the skin (gate 8: latissimus, pectoralis minor, serratus at the armpit, hand lumbricals); live proxy
  3.5 mm 95th percentile (gate 3 mm). Next: an underbust or flank term in the anchor fit.
- Soft: the release took 8 s (limit 5 s) and the live proxy 0.16 s (0.1 s) on this machine.

### A woman, not a man with breasts (2026-12-19 22:10 UTC, owner)

Owner: "still reads as a human male with breasts", "pushing the breasts on over male pecs".
- The scan base's pectoral relief round each breast (1.6 breast radii) is smoothed away with Taubin's shrink-free
  smoothing over the breast's projection (the breast's gland and fat lie over the whole pectoral); the nipple sits
  on the breast's own axis.
- `fat_relief` now covers the whole body: each skin point's relief is blurred over its own region's subcutaneous
  fat (`fat_thickness` by joint: trunk, chest, neck, head, upper arm, forearm, hand, thigh, calf, foot). Women's
  layer is 2-5x men's (Sengeis et al. 2019), so her deltoid and limb edges soften and his stay.
- Left: faint upper-ab lines, sharp breast outline, the bald MHR mean face (head and hair work, later list).
- Gates unchanged from above: 32 of 35 pass; the same three woman gates are owed.

### The woman's form from a real female reference (2026-12-20 01:20 UTC, owner)

Owner 23:48 UTC: hand-shaping the breast is a dead end ("hanging to the sides, malformed"). The owner's friend
supplied two OpenVDB level sets (a realistic sculpt, and a 0.2 mm scan of a consenting 22-year-old woman in a pose
and underwear) with written permission to use them to build the creator, not to export them. Owner: the sculpt is
a clean, non-lumpy base; published data still sets sizes and placement.
- `tools/grown_body/fit_form_reference.py` poses MHR's rest body to the sculpt (wrists, ankles, top) and fits pose
  and the 45 identity coefficients to its surface (10 mm rms gap). Only the 45 numbers are kept
  (`fit_mhr_anchor.FORM_WOMAN`); the files stay private.
- The woman's ANSUR anchor fit now pulls towards that identity (prior 1.5) instead of towards zero; worst |z|
  2.3 (chest breadth). Her breasts, waist and hips are the scan space's own.
- Removed: the analytic breast (`breast_form`, `breast_shapes`, `breast_push`, the field shapes in
  `sex.SexShapes`) and the pectoral smoothing in `fat_relief`. The nipples are found on the form again.
- The scan: posed fit 10 mm rms; unposing it carried her pose creases and the bra band (lumpy), so it is not the
  rest shape. Kept privately for skin detail and as a posing target (turned-head neck muscles, P4).
- Gates: sex tests pass; new `test_breasts_come_from_the_real_form` (bust over the chest wall 10 cm below within
  2 SD of Coltman's 43.5 mm projection, 15 mm more than the man's). Owed (strict xfail): nipple spacing about 15 cm
  scaled vs published 20.3 +- 2.3 (the reference's own); the MakeHuman breast-spacing control sets the default.
  With the face and hand components left at the mean (the first fit pushed them to their bounds: a distorted
  face), all 32 tissue and sex tests pass (weight, muscle strips and live proxy included); spacing owed.
- Film: the denoiser's guide pass drew 16 first hits of the whole frame in one dispatch, past the Windows GPU
  timeout on the detailed skin (device lost on MoonHome twice and on Obelisk): one sample a dispatch on Windows.
- Next: MakeHuman CC0 morph directions as sliders (breast size, firmness/ptosis by Regnault grade, spacing, shape;
  weight, muscle, age), the age switch for the sex layer, the film tool's device-lost crash.

## Default woman = the reference sculpt's build (2026-12-20 01:29 UTC, owner)

`creator.default_genome`: a new woman (no seed) has the sculpt's girths measured on the average woman's skeleton,
as survey z-scores (`REFERENCE_WOMAN_Z`), scaled so none passes 2 SD (the sculpt is thinner than the survey allows:
forearm -3.9 SD). Stature and bones stay at the survey mean; she weighs about 51 kg at 1.63 m (BMI 19).
`Genome(0.0)` stays the survey average for the gates and is reachable with the sliders. A man is unchanged.
Test: `test_default_woman_has_the_reference_build_within_the_survey`.
Ribcage: the woman's anchor was 2.3 SD broad in the chest; `member_identity` now drives a woman's chest breadth and
depth to her own over `IDENTITY_STEPS` regression steps (the man keeps his). Civilian check (CDC NHANES 2017-2018,
women 20-60, weighted; owner asked if the army survey is skewed): civilian SDs of weight, waist and hips are about
twice the army's, and the sculpt's waist and hips sit at the 1.8th percentile of US women. Her full girths would
weigh 44 kg (BMI 16.6), so `REFERENCE_SCALE` = 2.2/3.88 puts her at the WHO healthy floor (BMI 18.5, 49 kg).

## Breast sliders and the age switch (2026-12-20, owner)

Six sliders (`creator.FORM`, physique panel): size, firmness (negative sags), spacing, projection, shape (+ round,
fuller above; - teardrop) and height, from MakeHuman's CC0 breast targets carried onto the real-scan skin
(`tools/grown_body/build_breast_targets.py` -> `data/grown_body_breast.npz`, `tissue.breast_form`). They are own
traits (no survey measure) and a layer on the finished release skin, so girths and mass are measured under them.
At the slider's end (3): the full MakeHuman cup target for size, twice the target for the others (they are subtle).
`Genome.age` (default 30, kept in the package): below `ADULT_AGE` (18) the sex layer is off (no genitals, nipples or
breast form). Tests: `test_breast_sliders_move_a_womans_breasts_only`, `tests/character/test_grown_body_age.py`.
Known: MakeHuman's "volume up" target leaves a soft fold above the breast at +3.
