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
