# Plan: data-fitted hand, phase D1 (layer fits, no render)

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
   `data/fitted/`, new sources in `fit/sources.py`, gates in `fit/gates.py`, run by `tests/character/test_fit.py`.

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
- A3 NIST gate still passes (dE mean ≤ 1); `pytest tests/character/test_fit.py` stays a CPU test (fit gates
  ≤ 2 min added, `check_speed`/`assert_fast` for any speed limit).
- A4 Every new source is in `fit/sources.py` with its licence; nothing non-commercial is fitted to.
- A5 Fresh-subagent verify against this file, reported in the PR.
