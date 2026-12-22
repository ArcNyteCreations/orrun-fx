---
name: grown-bodies-mri
description: Read before reusing the USC hand MRI pipeline or SAM 2 bone tracing
---
Status: superseded (2026-12-15); hand field merged in PR 453
- USC Hand MRI (CC BY 4.0, cite Wang, Matcuk, Barbic 2020): download server quirk, fresh cookie jar per file (session reuse returns the same file). Scans differ in axes, bit depth and pixel size (s03/s04 undocumented).
- WORKS: SAM 2.1 video predictor seeded with the smallest image-mode mask at a mid-phalanx slice tracks bone along a finger. FAILED: chaining image clicks, negative clicks, intensity-only fitting, 3D thresholds.
- Averaging 4 subjects: use smooth Cauchy-weighted mean (1.5 mm) then 1.2 mm Gaussian; trimmed mean gave lumps/steps, 2.0 mm too soft. Scans carry mould texture ripples.
- Don't name a scratch script profile.py (shadows stdlib). Scans are container-local: re-download.
