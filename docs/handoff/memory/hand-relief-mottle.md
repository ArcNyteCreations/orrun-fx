---
name: hand-relief-mottle
description: Read for hand relief/mottling fit findings and photo-ROI gotchas
---
Status: parked (2026-12-18)
- Gate envelopes used the whole photo (cloth/background crops) so chroma floors were wrong; skin-only ROI crops fixed (tip coherence .36-.63).
- Built: skin_maps.values_at, bench/skin_patch.py, mottle.melanin_1500um 0.5 / blood_1500um 0.7 fitted to a CC BY-SA back-of-hand photo (stats used as facts; flagged to owner).
- Coherence depends on frame/light/denoise; b* in photos is partly shading.
- Local lavapipe cannot render the posed pad shot (OOM >13 GB).
