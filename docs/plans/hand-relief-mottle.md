# Plan: hand relief, ridge variation and colour mottling fitted to photo statistics

> **SUPERSEDED 2026-12-20.** The grown-body direction (tissue/fat layers, MHR identity, grown skeleton/skin) stopped; the body direction is now: import a base mesh and wrap our rig, MHR kept only for skeleton and weights (see docs/plans/repo-cleanup.md). Kept as history; do not build on it.

Parent plan: [data-fitted-humans.md](data-fitted-humans.md) (the relief and mottle fits that D1 left to D3:
[data-fitted-hand-d1.md](data-fitted-hand-d1.md), "As built"). Thread "Characters: data-fitted hand relief and
mottling", 2026-12-18. Branch `claude/project-thread-xah6te`, stacked on D1 (`claude/project-thread-upx7n3`), which is
stacked on D0 and the finger-gate branch. One PR for the phase, opened after its base PRs merge. CPU first; the GPU
only confirms, on Obelisk (pinned).

## Why

FR7 grown-finger run 50365211256 (Obelisk, 4090, pre-D1 colours) put the fingertip pad 4 statistics outside the
photo envelope (band4, coherence, chroma_b4, chroma_b8) and the skin close-up 7 (band4, slope, coherence, chroma_b4..32).
Before fitting, the misses were checked on the CPU (2026-12-18, the Commons photos from the thumbnail host):

- **The fingertip envelope is mostly not skin.** `fr7_grown.compare_shot` crops a 3 x 3 grid over the middle 70 % of the
  whole photo at a 15 mm frame. On `Fingertips_macro` that grid holds 3 crops of grey cloth (band4 0.45 there is the
  weave) and 6 that straddle finger edges and the dark background (a\* std 2^3.3-2^4). Its chroma_b4 floor (1.17) is
  set by skin/cloth edges. The close-up grid is mostly out of focus (slope -0.8 to -1.5).
- **Skin-only crops** (inside `relief_fit.ROI`, 9 crops; the fingertip at a 6 mm frame scaled by its ridge period):
  fingertip coherence 0.36-0.63, band4 0.03-0.18, chroma_b4 1.68-2.49; close-up coherence 0.26-0.54, slope -2.3 to
  -1.2, chroma_b4 1.76-2.88. The render (coherence 0.97 / 0.87, chroma_b4 0.33 / -0.85) is still outside these.
- **Frame, light and denoising move coherence a lot.** The shipped relief on a flat CPU patch: coherence 0.48-0.71
  at a 6 mm frame (light across / along the ridges), 0.56-0.87 at 15 mm, and 0.73-0.97 when the 15 mm patch is
  sampled at the render's 538 px and blurred by 1 px (what a 64 spp OIDN denoise does to sub-pixel detail).
  So part of "ridges too regular" is the gate's frame and the render's sampling, not the skin.
- **b\* in the photos is partly shading.** In skin-only crops the b\* variation at the 4 px scale is 41 % (fingertip)
  to 57-74 % (close-up) explained by luminance (highlights on crests and plateaus whiten, furrows darken); the rest
  is colour that does not follow the light. Pigment mottle alone can't close the close-up's gap; its relief and
  sheen have to.

## Goal

The FR7 fingertip pad and skin close-up shots fall inside the photo envelopes of **skin-only, matched-frame** crops, with
the shipped look values that drive them (ridge variation, microrelief, surface sheen, colour mottle) fitted to the
photos' statistics on the CPU and held by CPU tests, and the back of hand kept inside.

## Scope

0. **Fair targets** (gate code is the finger-gate thread's; this thread supplies the evidence and the numbers):
   envelope crops only inside a skin ROI (`relief_fit.ROI`), the render crop inside the pad at the same physical
   frame as the photo crops, the render sampled at least as finely as the photo crop (px per mm). Asked of the
   finger-gate thread 2026-12-18 ~21:05 UTC.
1. **A colour CPU patch, checked against a real render.** `relief_fit`'s flat patch extended to colour: per-texel skin
   values from the `skin_maps` mottle and region layers, their colour through the layered skin model
   (`splatchar.family.skin_optics`, as D1's colour fit), shaded by the relief with a diffuse and a specular lobe at
   the material's roughness, measured with `fr7_grown.stats` (all gated statistics, chroma included). Before it fits
   anything it is compared with a lavapipe film render of the same shot (CPU Vulkan, small).
2. **Ridge variation** (fingertip): ridge period varying over the pad (literature: ridge density differs between the
   radial, ulnar and proximal areas of a print by roughly 10-20 %, Gutiérrez-Redomero et al. 2011), the ridge edge
   wandering at 0.3-1 mm, crest beading (ridge units), breaks and dots. Fitted to the pad crops' coherence, band
   shares, slope and patchiness at the ridge-fixed scale.
3. **Microrelief and sheen** (close-up, back of hand): furrow depth, cell size, anisotropy and the primary-furrow
   network, and the surface roughness the sheen comes from, fitted to the sharp-band close-up crops and the back-of-hand
   crops (scale swept, light azimuth a nuisance, as D1).
4. **Colour mottle**: the `mottle.*` amplitudes and sizes fitted to the photos' chroma that does not follow the
   luminance (b\* and a\* after the part linear in L is removed, per scale), so an unknown light's colour and the
   shading don't set them.
5. **Board and tests**: each fitted value `fitted` in `fit/catalogue.py` with source and note, `data/fitted/` files,
   CPU tests in `test_relief_fit.py` / `tests/character/test_fit.py` (download-free where the photo statistics can be
   stored), docs (`FITTING.md`, this file's "As built").
6. **GPU confirm**: message the finger-gate thread when the fits are on the branch; it re-runs FR7 on Obelisk
   (target pinned, checked 5 min after start and at the expected finish).

## Out of scope

The gate's code (finger-gate thread); the differentiable render slice (D3 proper); face and head; shape and posing
(D2); new photo sources; shared skin-model constants (an owner card if a fit wants them changed); the renderer's
denoiser.

## Acceptance

- A1 The colour patch agrees with a lavapipe render of the same skin on the gated statistics (coherence within 0.1,
  band-share total variation ≤ 0.1, chroma log2 within 0.5) or the difference is measured and corrected for; else it
  is not used to fit.
- A2 With the fitted values the patch is inside the skin-only envelopes (|z| ≤ 1.5, `relief_fit`'s rule) for the
  fingertip, the close-up and the back of hand, checked on held-out crops (fit on 6, check on 3, rotated).
- A3 Fitted values inside their literature ranges (ridge period spread, ridge depth 0.05-0.1 mm, skin Ra) or the miss
  named.
- A4 NIST, D1 colour, nail and relief gates still pass; the new tests stay CPU tests.
- A5 The Obelisk FR7 run on the fair targets: fingertip and close-up pass, or each remaining miss has a measured cause
  on the board.
- A6 Fresh-subagent verify against this file, reported in the PR.
