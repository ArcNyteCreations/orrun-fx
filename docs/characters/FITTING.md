> **STALE BANNER (2026-12-21).** Grown-body / anny / tissue-layer work stopped 2026-12-20 (import-base replaced it); read as history. See docs/handoff/CLEANUP_PROPOSAL.md.

# Fitting character looks to data (gate board)

Plan: [docs/plans/data-fitted-humans.md](../plans/data-fitted-humans.md). Code: `src/orrunfx/character/fit/`.

Look and shape values of characters come from measured data, not from tuning by eye. Each value is fitted in its
own domain (colour to spectra, relief to height statistics, shape to scans) and held by a CPU gate; a full
render only verifies.

## The board

```
python -m orrunfx.character.fit               # gates, GPU gates, inline gaps
python -m orrunfx.character.fit --constants   # plus every constant: status, value, source, next phase
python -m orrunfx.character.fit --json board.json
python -m orrunfx.character.fit --refit hand_colour   # re-run a fit, rewrite its data/fitted file (also nail_size)
```

Exit code 1 when a gate fails. The gates also run in CI (`tests/character/test_hand_fit.py`, a few seconds on a CPU).

| Gate | Checks |
|---|---|
| `catalogue` | every upper-case constant in the look modules (`catalogue.MODULES`) is listed with a status and a known source, or named in `NOT_LOOK`; `skin_maps.generate`'s region layer has no inline numbers |
| `fitted_files` | each value in `data/fitted/*.json` is what the code holds |
| `nist_skin` | the skin model, fitted per person to the 100 NIST forearm spectra: CIEDE2000 mean ≤ 1.0, p90 ≤ 1.6, spectral rms ≤ 0.01 (melanin, eumelanin, blood free; the model's constants held, so a wrong `EPIDERMIS_MUSP` fails) |
| `hand_colour` | the region multipliers against Xiao 2017 (back of hand minus inner arm, 4 groups): ΔE00 ≤ 1.5 and \|z\| ≤ 1 shipped and with each group left out; palm minus forearm on JSCC 1981 table III (\|z\| ≤ 0.5, fitted) and table II (\|z\| ≤ 2.5, check) |
| `nail_size` | nail width and length on the grown founder within 2 SD of Jung 2015 (scaled by hand length), W/L 0.8-1.05, transverse radius within 2 SD of Jung or Murdan |

Gates in other jobs are only listed: the FR7 grown finger and the renderer skin walk (GPU), and `relief_photos`
(`experimental/orrun-render/tests/test_relief_fit.py`, CPU, in the renderer tests: the relief recipe made on a flat
patch and shaded, against the three Commons photos' crop statistics, with scale and light azimuth as nuisances).

## Status of a value

`fitted` (a fit to data made it), `measured` (read off data), `literature` (a published value), `judged` (set
by eye: awaits a fit, the board names the phase), `unfitted` (no basis). Look values still written inline in
code are listed as gaps, so nothing is hidden.

## Adding a fit

1. Name the data in `fit/sources.py` (licence, use). Only `use = "fit"` sources with a licence that allows a
   derived model in a commercial product may set shipped values; non-commercial data is never used. Published
   measurements quoted as facts (means, SDs) from an article under a non-commercial text licence are allowed
   (owner, 2026-12-18: Jung 2015); the article's text, figures and data files are not.
2. Fit with `fit.fit(params, residuals=...)` (smooth: least squares) or `method="cmaes"` with a `loss` (noisy:
   seeded renders, Monte Carlo). Parameters are bounded; `at_bounds` says when the data wants more.
3. Put the result in the code constant and in `data/fitted/<name>.json` (`fitted.Fitted(...).save`), mark the
   constant `fitted` in `fit/catalogue.py`, and add a CPU gate in `fit/gates.py` when the fit can be re-checked.
4. When a judge or the owner names a fault, first make it a number (a new gate or statistic), then fix it.

Build tools that download a source (for example `packages/splatchar/tools/grown_hand/mri/download.sh`) run once
at build time; the data does not ship, so they are not app components (`components.toml` lists what the app
itself downloads).
