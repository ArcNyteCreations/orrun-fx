# Plan: data-fitted humans (stop tuning looks by eye)

> **SUPERSEDED 2026-12-20.** The grown-body direction (tissue/fat layers, MHR identity, grown skeleton/skin) stopped; the body direction is now: import a base mesh and wrap our rig, MHR kept only for skeleton and weights (see docs/plans/repo-cleanup.md). Kept as history; do not build on it.

Thread "Characters: plan data-fitted look pipeline" (2026-12-18). Plan only; no code in this phase.
Asked by the owner after the coordinator's estimate: grown hand ~50-60% likely to reach the photoreal bar on
the current process, full human ~25-35%. Owner: "yes, especially if it would speed up development".

## Why the current loop is slow (from the grown-hand record, PR 453)

- 17 judged film rounds (an 18th was dispatched), each a GPU render (~20 min pod, hours queued on Windows) plus a 3-judge score. Scores went
  3-4 → 6 → 5-5.5 and then drifted ±0.5: after round 12 the tweaks were inside judge noise.
- Most big jumps were **bugs found by measuring, not by looking**: an empty nail plate (rounds 2-4), linear
  sRGB written to PNG ("orange skin", all rounds to 10), a bed fit 0.3-0.7 mm off. Each cost a full round.
- The one change fitted to data (layered skin vs NIST spectra: dE 3.4 → 0.36 on 20 subjects in one CPU step; 0.76 over all 100 after
  the shipped build caps) beat every
  by-eye round on colour.
- Hand-set constants pile up with no source: blood x1.6, fold flush x2.5, lip relief x0.25, ridge 12 um.
- Knuckles don't bulge because the skin field only knows the open hand; no amount of shading fixes shape.

Lesson: **fit each layer to its own measurement in its own domain, and render only to verify.** Colour is fitted
to spectra without a render; relief to height statistics; shape to scans. The full render is a final check.

## Goal

Every look and shape parameter of a grown human comes from a fit to named measured data and is held by an
automatic CPU gate in CI with a number. A look fault becomes a failing number, fixed in minutes on a CPU, not
a GPU round and a judge score. The owner looks at posted shots once per phase; judges only at the end of the hand (D2).

## Prior art (researched 2026-12-18; verify licences again before use)

| What | Use for us | Status |
|---|---|---|
| Slang autodiff (SLANG.D, Bangaru et al. 2023); SlangPy (already a dependency, 0.43.1) | Gradients through our own Slang shading, no second renderer | Free (Apache 2.0 w/ LLVM exc.) |
| Mitsuba 3 (BSD-3) | Reference only: checks our gradients and MC skin tables | Not shipped |
| Google/ETH "Practical inverse rendering of textured and translucent appearance" (2025, code on GitHub) | Method: Laplacian-pyramid preconditioning for texture-map fits through path-traced SSS | Read before D3 (research.google/pubs/practical-inverse-rendering-of-textured-and-translucent-appearance) |
| Marquez-Balduque et al. 2026 preprint, lightweight differentiable skin digitisation | Shows per-region skin fits need **known lighting**; RGB only | No code (arXiv 2611.14451) |
| NIST 100 skin spectra (already used) | Skin optics fit target | In use, dE 0.76 (all 100) |
| USC Hand MRI, 4 people x 12 poses (CC BY 4.0) | Posed hand shape, knuckle bulge, held-out checks | Pose 1 used; 2-12 partly |
| TotalSegmentator CT (1,228 people; licence page still to read), Pediatric-CT-SEG (CC BY 4.0) | Trunk/limb bone, muscle, fat, skin layers | Not started |
| Smithsonian CC0 life casts | Shape validation only | Downloaded |
| OSSO (MPI, UK Biobank DXA), SKEL, MANO, SMPL | **Not usable**: non-commercial | Excluded |
| Meta Goliath / Codec Avatars data | Gated by email; licence not stated publicly, treat as non-commercial | Excluded unless verified |

Key limit: our 3 Commons reference photos have **unknown light and camera**. Per-texel inverse rendering from
them is ill-posed. They can drive **statistics** (relief spectrum, chroma blotch scale, highlight shape), not
pixel-exact maps. Pixel-level inverse rendering needs references with known light, which we don't have (and the
owner declined own photos: not re-raised here).

## Scope

1. A **fit harness**: one place where a parameter set, a measurement target, a loss and an optimizer meet,
   writing a fitted-parameters file with provenance (data source, licence, date, loss). CPU first.
2. **Layer fits without rendering**: skin optics (done, folded in), relief/pores/wrinkles to height statistics,
   colour variation maps to photo chroma statistics through the skin model, nail shape to published sizes.
3. **Posed shape from scans**: pose-corrective skin model fitted to all 48 USC scans, held-out gates.
4. **A differentiable slice of the Slang renderer** for what only a render can measure (render-vs-model bias,
   statistics that depend on light transport such as translucency at edges), via Slang `[Differentiable]`.
5. **Gates replace judge rounds**: each fit has a CI gate on CPU/lavapipe; one GPU verify render per phase.
6. **Body extension** to the trunk and limbs with the same harness on CT data (later phase, own plan update).

## Out of scope

Face shape and appearance (separate plan after a data-licence search; no open commercial face-scan set found
yet); the P4 soft-tissue solver (own phase); learned modes across people (needs 50+ subjects); training any
neural network on non-commercial data; new GPU hardware or RunPod spend; changing the shared skin model again
without an owner card.

## Phases (agent days, Opus for core code)

| Phase | Work | Cost | Gate |
|---|---|---|---|
| D0 Fit harness + gate board | `orrunfx.character.fit`: Params (bounded, logged), residual or loss callables, optimizers (least squares for smooth, CMA-ES for noisy ≤30 params); params files `data/fitted/*.json` with provenance; CPU gates run with the character tests in CI and print a board. NIST skin gate on CPU; `look_gate` (GPU, FR7 job) listed on the board | 1.5 | Board lists every hand constant: fitted, measured or marked "unfitted" with no silent ones |
| D1 Layer fits, no render | Relief/pore/ridge/wrinkle params fitted on the brick height field to octave spectra and orientation of photo crops (scale from ridge period 0.47 mm); colour-variation maps (melanin, blood) fitted so the skin model's chroma statistics match the photos; nail size to Jung 2015, curvature to Murdan; replace hand-set multipliers | 2 | Fit on 2 photos, gate on the held-out 3rd (rotate) and on literature ranges (ridge period, Ra); NIST dE ≤ 1 (now 0.76); nail within published SD |
| D2 Posed shape | Finish bone fits in USC poses 2-12 (per-bone NCC search already planned), pose-corrective displacement in bone-local coords as a function of joint angles (mean only, 4 people), knuckle and crease bulge from data | 3-4 | Leave-one-subject-out median surface error ≤ 0.6 mm (scan spread), p95 ≤ 2 mm; knuckle prominence in a fist ≥ 1.2 mm (now 0.1-0.3; bench target 1.5); Greiner girths within 1 SD |
| D3 Differentiable render slice | `[Differentiable]` on the skin film material + layered SSS walk for fixed geometry; SlangPy backward pass; check gradients vs finite differences and Mitsuba 3 on a capsule; first uses: fit away the known ~+2 L render-vs-model bias, fit edge translucency/redness to photo statistics | 3-4 | Gradient error ≤ 5% vs finite differences of our own renderer (Mitsuba 3 only as a sanity check of the forward value, not gradients); render-vs-model dE ≤ 1 on lavapipe capsule |
| D4 Body (trunk, limbs) | TotalSegmentator CT is CC BY 4.0 (read 2026-12-18; only the open tasks' masks); Meta MHR (Apache 2.0, assets included, CPU) as the outer-shape prior; BodyParts3D 2025 (CC BY 4.0); CT pipeline (bone, muscle, fat, skin-and-fat envelope; CT can't resolve epidermis/dermis, those come from the literature) into bone-local thickness model, mean + anthropometric scaling; same harness and gates | 6-10 | Held-out CT median surface error ≤ 2 mm; ANSUR II (public domain) girths within 1 SD after trait scaling |

Total: D0-D2 6.5-7.5 days (the hand; does not need D3). D3 +3-4 and D4 +6-10 are conditional: 15.5-23.5 days
if all are built. **Decision point after D2**: build D3 only if a remaining
fault is one only a render can measure. D4 gets its own plan update.

## How it speeds development

- Today one look fix ≈ one GPU round (20 min pod, often hours queued on the shared 4090) + 3 judge calls.
  With D0-D1 the same fix is a CPU fit and gate in minutes, in CI, no GPU, no judges.
- Faults surface as numbers with a cause (which stat, which region) instead of "looks plastic".
- Fitted files with provenance make each layer reusable for the body and the creator: other people = other
  traits fed to the same fitted models, no new look loop per character.
- Judge rounds drop to one for the whole hand (owner token rules); GPU to one verify render per phase (one-GPU rule).

## What it replaces

By-eye film rounds and per-round judge scores; hand-set look multipliers; the "photo side-by-side gate step 1"
judge rubric becomes the end-of-phase check only. It keeps: the layered skin model, bricks, shells, the Slang
renderer, `look_gate` (absorbed into D0), the FR7 finger gate (the finger-gate thread's design is used as is).

## Acceptance checks for this plan's phases

- A1 Every hand look/shape constant appears on the gate board as fitted (with data source and licence),
  measured, or explicitly unfitted. Zero unlisted.
- A2 All fit gates run on CPU in CI in ≤ 15 min total, using `check_speed` for any speed limit.
- A3 No data or model with a non-commercial licence is used to fit anything shipped. Every fit source is in
  `src/orrunfx/character/fit/sources.py` with licence and use (build-time data, not app downloads, so not in
  `components.toml`, which lists what the app itself fetches; settled in D0). New Python deps (a CMA-ES optimizer,
  Mitsuba 3) are dev/build-tool only, in a pyproject dependency group, never in the shipped app.
- A4 Knuckle bulge and leave-one-subject-out shape gates pass (D2).
- A5 One GPU verify render per phase, rendered by CI. The owner only looks at the shots the agent posts (no
  hand-run tests), before the PR merges. Judges are called only at D2's end and on an owner ask or a real stall.
- A6 If D3 is built: gradient checks pass and it reuses the shipped Slang material code (no second renderer).

## Risks

- 4 MRI subjects: the hand stays a mean; variety comes from anthropometric traits, not data, until more scans.
- Stats can pass while the picture still reads wrong: hence one look per phase, and new stats added when a
  judge names a fault (each judge note must become a number before it is fixed).
- Commons photos are uncalibrated: no pixel-level inverse rendering on them (see above).
- Shared GPU: D3 develops on lavapipe at low resolution; only verify renders use the 4090.
- Must not disrupt the finger-gate thread: D0 builds on PR 453's `look_gate` after that PR merges or on its
  branch, coordinated with that thread. If PR 453 stays open, D0 copies `bench/look_gate.py` in its own PR
  (it is self-contained, 4 tests) and the later merge keeps one copy.

## D0 as built (2026-12-18)

Branch `claude/project-thread-vg4kmm`, on the finger-gate branch (8z4ecl, on PR 453); its PR opens after those.

- `src/orrunfx/character/fit/`: `optimize` (bounded params, log scale, least squares, own CMA-ES), `sources`,
  `catalogue` (85 constants of the skin, nail, relief, region, grown-hand and posing modules: 5 fitted,
  27 literature, 53 judged, 0 unfitted; 5 inline gaps listed; "judged" means set by eye, awaiting D1/D2),
  `fitted` (JSON files with provenance, checked against the code), `gates`, board CLI. Docs
  `docs/characters/FITTING.md`.
- `skin_maps.generate`'s region multipliers moved into `REGION_LOOK` (same values, same order: generator output
  bit-identical on the founder, 22,483 points x 9 channels, checked once with a before/after script, not kept).
- Gates on CPU, run in CI by `tests/character/test_hand_fit.py` (no separate job): `catalogue`, `fitted_files`, `nist_skin` (100 NIST forearms through the harness in ~3 s:
  melanin, eumelanin and blood free per person, the constants held: dE mean 0.75, p90 1.47, max 4.7 on the darkest.
  Leads for D1: eumelanin ends on a bound for 27 people, blood for 10; DERMIS_SCATTER 0.9 scores better (0.68)
  than the shipped 1.21, so it is only weakly held; a change to the shared model needs an owner card).
- `look_gate` stays where it is (orrun-render, run by the FR7 GPU job; `orrunfx` may not import the renderer):
  the board lists it as a GPU gate.
- Not in D0: refactoring the inline relief and surface-optics numbers (listed as gaps, D1 moves them while
  fitting them); the head scan constants (skin-detail thread adds them after its PR); a separate CI job (the gates
  run with the character tests, so no extra CI round).

## D1 as built (2026-12-18)

Branch `claude/project-thread-upx7n3`, on D0 (vg4kmm). Phase plan and acceptance: `docs/plans/data-fitted-hand-d1.md`.

- `DERMIS_SCATTER` 1.21 -> 0.9 (owner card): NIST dE mean 0.75 -> 0.68, p90 1.47 -> 1.20; default skin and the
  renderer's presets refitted to the NIST bands (the same refit at 1.21 gives the old presets back).
- Hand colour fitted to Xiao 2017 and JSCC 1981 (site minus forearm, since the instruments' scales differ from the
  model's); nail length and width fitted to Jung 2015 on the grown founder.
- Relief, ridge, crease and surface-optics numbers named (`RELIEF_LOOK`, `RIDGE_LOOK`, `CREASES`, `SURFACE_LOOK`),
  bit-identical, on the board. Not refitted: the photos' statistics don't pin them (recovery test); the shipped
  relief is inside the back-of-hand photo's envelope, outside the close-up's and the fingertip's (D3).
- Board: 149 constants, 13 fitted, 26 literature, 110 judged (the named dicts count each value); no constant left
  for D1: each judged one names D2 or D3 and why.
