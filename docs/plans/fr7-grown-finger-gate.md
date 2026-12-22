# Plan: FR7 finger gate on the real grown finger (rc.1 blocker)

> **SUPERSEDED 2026-12-20.** The grown-body direction (tissue/fat layers, MHR identity, grown skeleton/skin) stopped; the body direction is now: import a base mesh and wrap our rig, MHR kept only for skeleton and weights (see docs/plans/repo-cleanup.md). Kept as history; do not build on it.

Owner made this an rc.1 blocker 2026-12-18 02:55 UTC (judges/2026-12-18/roadmap/VERDICT.md, item 3). Thread
"Characters: real grown-finger FR7 gate". Branch `claude/project-thread-8z4ecl`, built on the grown hand branch
(PR 453, `claude/project-thread-vtbbml`); its PR opens after 453 merges.

## Goal
Today the FR7 finger gate renders a capsule and only proves the renderer matches Mitsuba (skin) and Cycles (hair);
photo statistics are printed for context. After this change the gate renders the **real grown index finger,
posed** (bent through its C3 shell), with **vellus that follows the pose**, in film mode, and compares it with the
three free reference photos (orrun-fx/characters/reference-photos.md). The gate fails unless the finger's texture
statistics sit inside what the real photos show.

## Reference data (picked after research)
- Texture: the three Commons photos the owner chose (CC0 skin macro, CC BY-SA back of hand with vellus, CC BY
  fingertip). No openly licensed calibrated finger macro exists (searched 2026-12-14 and again now).
- Photo scale: fingertip photo calibrated from its ridge period against the published adult ridge breadth
  (about 0.45-0.5 mm); the other two have no scale, so the gate sweeps scale 0.5-2x (sixth-octave steps) and passes on the best.
- Colour: NIST 100 skin spectra (already the skin model's fit, dE 0.76); the photos have no grey card.
- Vellus: dermatology's vellus definition (shaft under 30 um, length under 2 mm, little pigment); no free
  dorsal-hand density data found (Otberg 2004 JID gives sites but not the hand), so density is judged on the
  back-of-hand photo. WHERE (owner 2026-12-18 03:37 UTC + midphalangeal hair studies): back of the hand and arm,
  stopping at the knuckles; never on distal segments or pads; proximal-segment hair (70-80% of N. Europeans) is an
  optional per-character trait, off by default.

## Scope
1. `fr7.finger_photo`: three film shots of the posed grown finger matched to the photos (back of the hand
   at the knuckles with vellus, fingertip pad, dorsal skin close-up). `look_gate.measure` on each render crop (6 mm of skin) and on many crops of its
   photo taken only inside the photo's in-focus skin ROI (not cloth, edges or blur); the photo's own crop-to-crop spread (widened by a fixed margin) is the pass envelope for spectrum band
   shares, spectrum slope, orientation coherence and coarse chroma blotch.
2. Vellus on a posed hand (back of hand, stops at the knuckles; none on fingers): grow on the rest store, carry every curve point through the shell (`to_posed`);
   checks: roots on posed skin, no hair inside skin, hair stays at its lift angle to the posed skin.
3. Colour: reported only (each shot's mean Lab in the stats); the photos have no grey card and the renderer's skin
   colour is already gated against Mitsuba on the capsule, the skin model against NIST.
3b. Found while building: the grown hand's skin field lies up to ~4 mm off its posing sheet, so the renderer
   refused the posed stores (the shell didn't hold them). `GrownHandPose.for_model(fit_field=True)` moves the
   rest sheet onto the field (short, smoothed moves; points where the shell would lose its depth stay), the gate's
   shell reaches further up the forearm, and the back-of-hand store's finest level is cropped to the shot area.
4. Keep the capsule rows (`finger_skin` vs Mitsuba, `finger_hair` vs Cycles) as renderer correctness.
5. Blind A/B page: photo crop vs render crop per shot (reuses `fr7_ab`), for the owner.
6. `gate()` needs every new row green; tests on CPU for the envelope, the pose carry and the gate.

## Out of scope
- Fixing the look itself: if the grown finger fails the photo envelope, that is the honest result; fixes belong
  to the grown hand look thread. Any failing number is reported with which statistic and by how much.
- A Mitsuba/Cycles render of the grown finger (renderer correctness stays on the capsule).
- Whole hand shots; the app's Rendered view (it has no strands or shells yet, so no real-app shot of vellus).
- Absolute photo colour (no grey card).

## Acceptance checks
- CPU tests pass: envelope maths (a crop of the photo passes, a blurred or flat crop fails), vellus pose carry
  (roots on posed skin within 10 um, no tips inside skin), `gate()` fails when a new row is missing.
- One GPU run (4080 or 4090, not polled) writes the report, the three shots and the A/B page.
- The report says per shot which statistics pass and fail; shots go to the owner before merge.
- Verify step: a fresh subagent review of the diff against this plan, reported in the PR.
