# Skin match: our biophysical skin vs a scan's own colour

Follows docs/plans/real-head-check.md. Owner go 2026-12-18 08:43 UTC.

## Goal

The real-head check showed the scan's own colour map rendered in Orrun film mode reads as a real person, while the
same head with our layered biophysical skin (fitted per sample to the scan colour) looks pale and waxy. Find why,
and show our skin model can match the scan-colour look on the same head, keeping the fine colour detail.

## Scope

1. Tone: is the gap in the model's colour range, in the fit, in the renderer, or in the scan's colour map?
   CPU only: model gamut vs the three scans' colour statistics vs measured facial skin (Xiao et al. 2017,
   Caucasian forehead/cheek L* 59 a* 12 b* 15), and rendered Lab vs fitted Lab.
2. Detail: fit all skin values that matter (melanin, eumelanin, blood, oxygenation, scatter) per sample, not three
   of six at fixed defaults; brows/stubble texels (outside the skin gamut) treated as hair, not forced into skin.
3. Proof: Marcus (and the 3D Scan Store head) rendered with our skin + fitted maps beside the scan-colour render,
   same light and camera; one GPU run.

## Out of scope

- Generating melanin/blood maps for grown heads with no scan (step 4 of the proposal; its own phase).
- Changing the shared skin model's physics without briefing the owner first.
- Production code changes beyond a fix the renderer needs to honour skin tiles.

## Acceptance

- A written cause for the tone gap, backed by numbers (gamut, fit dE, rendered vs model Lab).
- Fit dE (weighted, mean) under 2 on Lee and the 3D Scan Store head; Marcus reported with how much of his colour
  map lies outside measured skin.
- Rendered skin Lab of the bio variant within dE 3 of the scan variant on forehead and cheek crops.
- Side-by-side sheet in project files real-head-check/skin-match/, posted to the owner.
- Fresh-subagent check against this plan.
