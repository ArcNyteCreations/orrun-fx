# Skin detail to scan quality

Follows docs/plans/skin-match-scan.md and the real-head-check judge round (project files
orrun-fx/renderer/real-head-check/JUDGES.md). Owner go 2026-12-18 11:04 UTC, fixes in this order: (2) keep the scan's
detail in our skin, then (1) smooth low-poly scans before import.

## Goal

On the same scanned heads, light and cameras, our biophysical skin (melanin/blood maps fitted from the scan colour)
should read as well as the scan's own colour map. Judges gave the scan colour 6-7.5/10 and our skin 3-4.5, because
our skin flattens stubble, lips, redness and freckles, turns brows muddy olive, and the 3D Scan Store head shows
facets.

## Causes found (2026-12-18)

1. Not the renderer. Suspected: the skin walk reads the skin tiles where light enters only, so pigment detail might
   be smeared over the dermal walk. Tested on lavapipe (melanin stripes 0.04 mm and 0.25 mm on a 2 mm skin ball,
   film mode): stripes stay sharp with the entry read (luminance 0.10 vs 0.50), and reading the epidermis at the
   exit point lowered the contrast (the albedo fit assumes the entry read). Renderer left as it is.
2. The fit weighted lightness at 0.35, and most fine detail (stubble, pores, freckles) is lightness. Lee's map:
   high-pass L correlation scan vs fit 0.83 -> 0.99 at full weight.
3. Hair texels (brows, beard shadow: Lee's beard is b* 5.6 vs skin 12-15) lie outside the skin model's colours, so
   the nearest skin is a muddy olive.
4. Lips (Lee: L 47, a* 31) need a thin epidermis (0.01 mm, blood 0.6 reaches dE 2.4); the fit kept 0.06 mm and
   blood under 0.25.
5. One roughness for the whole head.
6. The OBJ to glTF imports write no vertex normals, so the normal map was read against flat face normals (the
   3D Scan Store facets); the 12k-quad geometry is also faceted at silhouettes.
7. Marcus (skin-model run 50265136072, real-head-check/marcus/v2): fit dE 5.2, his colour map is redder than the
   old fit range; render browner and flatter than the scan row (nose and cheek redness gone).

## Scope

1. (Dropped: renderer exit-point read, see cause 1.)
2. Fit (head_check.py): full lightness weight; all six skin values incl. epidermis thickness (kept near the
   default by a cost, so only lips go thin) and blood up to 0.6; hair coverage per texel by unmixing the texel into
   skin + dark hair in linear light (the coverage with the least dE + 2 per unit coverage wins); the rest is skin.
3. Hair as hair: texels with hair coverage grow short dark strands (stubble) or long flat ones (brows, where the
   scan has no brow mesh), density following the coverage ("render what it is").
4. Roughness tiles: T-zone smoother, pore relief from the normal map rougher, lower on lips, higher under stubble.
5. Import: smooth vertex normals (welded over UV seams) and one Loop step for coarse scans (mean edge > 2.5 mm).
6. GPU shots: Lee (MoonHome), 3D Scan Store and Marcus (Obelisk 4090), bio beside scan; 2 judges; sheet in
   project files real-head-check/skin-detail/.

## Out of scope

- Grown heads with no scan (generating melanin/blood maps from traits): own phase.
- Changing the skin model's physics (absorption spectra, layers) or the renderer.
- Eyes, lashes on Lee/Marcus, tear line, specular tuning beyond the roughness map.
- Merging the head-check tooling into the product app.

## Acceptance

- Renderer cause tested and written down (cause 1); no renderer change.
- Loop subdivision keeps UV seams welded (test) and smooth normals are the same on both sides of a seam.
- Fit weighted dE (full L weight) on non-hair texels: mean < 2 on Lee and 3D Scan Store; Marcus reported.
- Rendered bio vs scan on forehead and cheek crops: dE < 3 (Lee, Scan Store); detail measure (high-pass std of L in
  the cheek crop) of bio within 30% of scan.
- 3D Scan Store head: no visible facets (judges) after normals + subdivision.
- Judges (2): bio row within 1 point of the scan row on each head.
- Fresh-subagent check against this plan, reported in the PR. One PR.

## Results (2026-12-18, commit 551e180 + this doc; shots in project files real-head-check/skin-detail/*/final3)

| Acceptance item | Result |
|---|---|
| Renderer cause tested | Done: lavapipe stripe test, entry-point read keeps 0.04 mm stripes sharp; exit-point read lowered contrast and was reverted. |
| Loop keeps seams welded, normals equal across seams | Done: tests/test_head_check_import.py (2 tests). No facets on the Scan Store head in any shot (author look; the judges did not mention facets). |
| Fit dE on non-hair texels < 2 (Lee, Scan Store); Marcus reported | Lee 0.82 met. Scan Store **3.90 missed** (2.19 before the blood/thickness smoothing; the smoothing and lip-only thin epidermis trade fit error for no red blotches, chosen by eye). Marcus 6.83 (his scan colour is beyond the model). |
| Crop dE < 3 (Lee, Scan Store) | Forehead / cheek mean dE: Lee 2.9 / 3.7 (eyes view 2.8), Scan Store 2.7 / 2.9 (eyes view 3.2), Marcus 3.3 / 4.2 (3.6). Met on 4 of 6 Lee and Scan Store crops; crops picked by eye. |
| High-pass std of L within 30% of scan | Met on Lee cheek (+8%), Marcus (-1 to -10%), Scan Store eyes view (-9%). **Missed:** Lee forehead -33%, Lee eyes cheek -27% (met), Scan Store 3/4 forehead -52%, cheek -66% (skin pores finer than the bio roughness/normal detail at that distance). |
| Judges: bio within 1 point of scan | **Not met.** Two judges, bio vs scan: Lee 5.5/6 vs 6/7, Marcus 6/6 vs 7/8, Scan Store 6.5/6.5 vs 8/8.5. Before this phase bio was 3-4.5. Remaining gaps named by both: low chroma variation (cheek/nose flush, ear, under-eye), pale desaturated lips on Scan Store, weak pore contrast on Marcus and Scan Store, even satin specular, Marcus forehead red patch, Lee brows too wiry. |
| Fresh-subagent check, one PR | See PR body. |

Follow-ups (not in this phase): lip saturation with its own material, cheek/nose flush from a smoothed blood map at
lower weight, pore-scale roughness/normal contrast, Marcus forehead patch, specular breakup, range test on dark and
East Asian skin (owner: later).

### Round 4 (commit 74b1ffa; shots in project files real-head-check/skin-detail/{scanstore,marcus}/final4)

Lips are found by position below the nose tip (MOUTH_AT/MOUTH_R) instead of the biggest-patch rule, and blood is held
within +-0.4 (log) of its 1 cm mean. Scan Store lips are saturated pink again with no cheek blotches (thin epidermis
1.5% of the face, fit dE 3.67 vs 3.90); Marcus's forehead patch is gone (dE 6.76 vs 6.83; thin epidermis 0.9%, lips
pinker). Not re-judged. Still open from the judges: cheek/nose flush, pore contrast, specular breakup, Lee's brows.
