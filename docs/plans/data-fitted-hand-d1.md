# Plan: data-fitted hand, phase D1 (layer fits, no render)

> **SUPERSEDED 2026-12-20.** The grown-body direction (tissue/fat layers, MHR identity, grown skeleton/skin) stopped; the body direction is now: import a base mesh and wrap our rig, MHR kept only for skeleton and weights (see docs/plans/repo-cleanup.md). Kept as history; do not build on it.

Parent plan: [data-fitted-humans.md](data-fitted-humans.md) (D1 row). Thread "Characters: data-fitted hand D1
(layer fits)", 2026-12-18. Branch `claude/project-thread-upx7n3`, stacked on D0 (`claude/project-thread-vg4kmm`,
eb451c1) and the finger-gate branch; one PR, opened after those merge. CPU only.

## Goal

The hand's "judged" look constants that D1 owns (board: `python -m orrunfx.character.fit --constants`, plan D1)
are fitted to named measured data, or to a published value, in their own domain, without a render, and each fit
is re-checked by a CPU gate in CI. The inline relief and surface-optics numbers the board lists as gaps move onto
the board as named constants.

## Scope

1. **Regional skin colour, from published colorimetry, through the skin model (no render).**
   - Back of hand vs inner forearm: Xiao et al. 2017 (Skin Res. Technol., CC BY; 960 people in 4 groups,
     spectrophotometer, D65). Fits `blood.hand` and `melanin.tan` (with `SUN`) so the model's Lab shift from the
     forearm matches each group's; each group's forearm colour is first matched by the model's melanin,
     eumelanin and blood. Fit on 3 groups, gate on the held-out 4th (rotated).
   - Palm vs inner forearm: "Variation of skin color in different areas of the body", JSCC 32(1) 1981, table III
     (100 people, L\*u\*v\*). Fits the palm's blood and scatter multipliers; the 11-person table II is the
     held-out check. `EPIDERMIS_SCATTER_M` is checked against the same palm data.
2. **Nail plate size and curvature, from published measures.** Jung et al. 2015 (300 adults, width, length,
   transverse radius per finger) and Murdan et al. (182 adults, transverse radius). The plate's half length
   (share of the distal segment) and half width (share of the finger radius), now inline in `regions.nails`,
   become constants fitted so width, length and W/L match Jung's means scaled by hand length; transverse radius
   (which follows the finger's own curve) is gated against Jung and Murdan.
3. **Relief and colour statistics from the three Commons photos.** A CPU height field of the shipped relief
   recipe (`orrunrender.recipe` functions on a flat patch: ridges, pores, microrelief, creases) shaded with
   a fixed set of directional lights gives luminance crops; their look-gate statistics (octave band shares, slope,
   orientation coherence) are matched to the photo crops' statistics. Uncalibrated photos fix shapes, ratios and
   relative scales, not absolute depth: absolute depth stays tied to literature ranges (ridge height, skin Ra).
   Fit on 2 photos, gate on the 3rd, rotated. The photo statistics are measured once by a build tool and stored
   in a fitted file, so CI needs no download. Fits: the microrelief unevenness, cell size and crease shoulder;
   minutia spacing is checked against its literature density.
   Mottle amplitudes (`mottle.*`) are fitted to the photos' a\*/b\* blotch statistics through the skin model
   (chromaticity is invariant to an unknown light's colour and brightness when taken as a ratio to the crop's
   own mean).
4. **Move inline numbers onto the board**: the microrelief depths and cells in `recipe_maps.generate`, the
   pore/ridge noise shares, and the sebum/sweat/dryness amounts in `skin_maps.generate`, as named constants with
   status and source; the `GAPS` rows for them go.
5. **Board and docs**: catalogue rows updated (status `fitted`, source, note), fitted files in
   `data/fitted/`, new sources in `fit/sources.py`, gates in `fit/gates.py`, run by `tests/character/test_hand_fit.py`.

## Out of scope

Head and face constants (skin-detail thread); posed shape and knuckle bulge (D2); the shared skin model's
constants (`DERMIS_SCATTER`, eumelanin range): a change there needs an owner decision card, offered with numbers,
not made here; any GPU render (the one verify render of the hand comes at D2's end); new photo sources.

## Acceptance

- A1 No D1 constant left `judged` without either a fit or a written reason (data does not constrain it), shown
  on the board.
- A2 Held-out checks: back-of-hand colour on the held-out group within its SD and ΔE00 ≤ 2; palm on table II
  within its SD; relief statistics of the held-out photo inside its crop envelope (the FR7 envelope rule);
  nails within 1 SD of Jung for every finger, transverse radius within 1 SD of Jung or Murdan.
- A3 NIST gate still passes (dE mean ≤ 1); `pytest tests/character/test_hand_fit.py` stays a CPU test (fit gates
  ≤ 2 min added, `check_speed`/`assert_fast` for any speed limit).
- A4 Every new source is in `fit/sources.py` with its licence; nothing non-commercial is fitted to.
- A5 Fresh-subagent verify against this file, reported in the PR.

## As built (2026-12-18)

| | Result |
|---|---|
| A1 | Met. No constant is left tagged D1. Fitted: 6 hand region multipliers, 2 nail sizes, `DERMIS_SCATTER` (owner card) and the default skin. The others carry a reason on the board: no free colorimetry for the nail, knuckle, fingertip, vein and mottle sites (D3, photo colour ratios in a render); no measurement of fold and plate seat geometry (D2, USC MRI); relief values not pinned by uncalibrated photos (D3). |
| A2 colour | Met for the back of hand; palm table II outside its SD (below). Soles keep their old values: no sole data, so the palm fit is not carried over. Back of hand: ΔE00 max 0.81, each group held out max 1.04, \|z\| ≤ 0.7. Palm: table III z 0.01, table II max z 2.40 (v\*; the two JSCC tables disagree with each other by more than their SD), outside "within its SD". |
| A2 nails | Partly met. Length (proximal fold to fingertip, as Jung measures it) within 1 SD on every finger; width within 1 SD except the little finger (1.63 SD); W/L 0.86-0.98. Transverse radius: thumb and little finger miss 1 SD on both Jung and Murdan (closest 1.61 and 1.38): that is the finger's cross-section, which D2 fits. |
| A2 relief | Partly met. Back of hand inside the envelope (max \|z\| 1.36 ≤ 1.5); close-up 1.71 (band 3, coherence) and fingertip 1.82 (band 2, patchiness) outside. No relief value brings them in (sensitivity sweep), and the photos have no scale, so D1 holds the relief at these values (test fails if it drifts worse) and leaves the fit to D3. The photos came from the Commons thumbnail host (3840 px); CI reads the originals. |
| A3 | Met. NIST dE mean 0.68. `tests/character/test_hand_fit.py` stays on the CPU; the nail gate grows the founder once (~12 s). |
| A4 | Met. New sources: Xiao 2017 (CC BY), JSCC 1981 (numbers quoted as facts), Jung 2015 (article text CC BY-NC 3.0: only its measured numbers are used, as facts; owner confirmed 2026-12-18), Murdan (check only). |
| A5 | Fresh-subagent verify: see the PR. |

Not done as planned (scope 3): no relief or mottle value was fitted to the photos. The sensitivity sweep showed
the uncalibrated photos' statistics don't pin them, so there is no photo-statistics fitted file and no rotated
two-photo fit; the relief test downloads the originals in CI and holds the shipped relief at its measured values
(`relief_fit.D1_MEASURED` + 0.15 seed and copy spread; the back of hand must stay inside 1.5). Mottle and the
nail, knuckle and fingertip colours go to D3. The CI gates are looser than A2's wording (nails 2 SD, palm table II
2.5) so that they hold the D1 result, not the target; the table above gives the true numbers.
