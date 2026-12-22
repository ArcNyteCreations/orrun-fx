---
name: texturing-research
description: Read for texturing/paint gap list and AI texturing licence picks
---
Status: open (research done 2026-12-21; owner decisions pending)
- Doc: orrun-fx/materials/TEXTURING-RESEARCH.md (project files; copy into repo if needed). Rec: Substance-style made for fields.
- Gap list (about 16 d as ONE PR, +3 d for P4): Paint window, per-texel layers + symmetry, generators/smart masks, tile refinement, fills, export presets (EXR/UDIM), code-mode completion.
- Audit: P1 built (fill stack, 14 masks, SDF bakes, 10 smart materials, dab brush + projection as commands); no Paint UI, no paint layers/symmetry/eraser; docs/PAINTER_PARITY.md and BRIEF stale.
- AI options: TRELLIS.2 only for shape-conditioned texturing (MIT but nvdiffrast non-commercial dep, 24 GB); Hunyuan3D excluded (EU/UK/KR); licence-clean pick = own projection pipeline (SDXL depth ControlNet) into a field AI layer; Step1X-3D fallback (Apache-2.0, deps unverified).
- Owner answer pending on the 4 decisions at the end of that doc.
