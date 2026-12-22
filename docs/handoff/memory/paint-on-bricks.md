---
name: paint-on-bricks
description: Read for the paint-on-bricks plan, PRs 504/520 and next phase
---
Status: P1 merged (PR 504 OpenPBR phase A, PR 520 paint P1); P2 next (2026-12-18)
- Built: OpenPBR 1.1.2 schema (orrunfx/look/openpbr.py) + lobes in principled.slang; Field Paint node (src/orrunfx/paint/), FCHANNEL "aniso", brushed smart material, textured export.
- Next: P2 Paint window + live Slang brush; P3 AI texturing bake-off (TRELLIS.2 texturing MIT lead; Hunyuan3D-Paint licence excludes EU/UK/KR); P4 paint survives edits/poses; then multi-layer "strata" materials (brief LAYERED-MATERIALS.md).
- Owner wishes: procedural brushed-metal and WELDING brush (research weld bead geometry/heat tint first; see sculpt-bricks).
- Gotchas: SlangPy kernels need ONE global push-constant buffer; orrunfx may not import orrunrender; pillow not a core dep; flatten assemblies before brickset_from_store; paint resolution must be < pitch/3 for fine grooves.
