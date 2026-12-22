---
name: data-fitted-humans
description: Read for data-fitted skin methods (NIST spectra, relief stats) and licences
---
Status: partly merged/superseded by import-base (2026-12-18)
- Idea that survives: fit each layer in its own domain (spectra to optics, height stats to relief, scans to shape); render only to verify. Board: `python -m orrunfx.character.fit`, docs/characters/FITTING.md.
- Data licences: MHR Apache 2.0; BodyParts3D CC BY 4.0; TotalSegmentator CC BY 4.0 (open tasks only); DU Visible Human legs CC BY 4.0; Artec CC BY; ICT-FaceKit MIT. NC excluded: OSSO, SKEL, MANO, SMPL, Goliath. Jung 2015 nail numbers are CC BY-NC used as facts (owner OK'd).
- Skin colour: NIST gate melanin/eumelanin/blood free: dE mean 0.75. DERMIS_SCATTER 0.9 scored better than 1.21 (owner card, adopted). Hand colour fitted to Xiao 2017.
- Relief NOT fitted: uncalibrated Commons photos do not pin relief values.
- FR7 render targets: fingertip ridges too regular (coherence 0.97 vs 0.53-0.77), b* mottle too even.
- Owner rule: intimate anatomy data from adults 18+ only (Kreklau pooled stats exception for labia majora).
- Wikimedia upload host 429s here; thumb.wikimedia.org copies work.
