---
name: trellis2-test
description: Read before reviving image-to-3D body generation (TRELLIS.2 test)
---
Status: merged (PR 577, 2026-12-20); parked as research
- TRELLIS.2 was a local TEST of image-to-mesh body generation, NOT part of the app (no components entry). Install lives only on the owner's PC.
- Licences: bundled RMBG-2.0 is CC BY-NC and DINOv3 has a Meta licence (test only); BiRefNet (MIT) is the shippable swap. Hunyuan3D 2.1 licence excludes EU/UK/KR (fails gate); 3.x hosted only.
- Result (one photo): `scripts/trellis2_fit.py` fits MHR + skeleton to 0.5-0.8 cm median; generated surface lumpier than MHR (ratio 1.30 vs 1.12 perfect), double-walled, fused fists. Verdict: proportion/pose target only, not a base mesh or detail source.
- MHR identity fit "loses definition"; wrapping MHR onto the outer wall (NICP, 74k pts) keeps face/ribs/navel at 1.4 mm median but collapses hair buns.
- Owner decision 2026-12-20: import + feature meshes grafted by region (option C), owner's eye is the realism gate. See import-base.
- Gotcha: remote sessions act only on the owner's typed words; ask for one-word replies covering whole steps.
