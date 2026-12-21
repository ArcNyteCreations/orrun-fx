---
name: film-hdri-dof
description: Read for film HDRI world lighting, thin-lens DoF, skin sheen lobe
---
Status: merged (PR 509, 2026-12-17)
- EnvMap + Scene.set_env_map; orrunrender/envmap.py (.hdr reader, Cycles equirect convention; later fixed to Blender 5 convention), importance-sampled (pbrt PiecewiseConstant2D, 3x3 max-filtered density to avoid hot-texel fireflies). LampInfo grew to 128 B.
- FilmRenderer.env_nee=False gives a BSDF-only reference. The FR1 core sees only the average.
- Thin lens: Camera.fstop/focus_distance/sensor_mm; lens samples only drawn when on, so pinhole goldens unchanged.
- Two-lobe skin specular = base lobe + OpenPBR coat lobe.
- Component hdri-overcast (Poly Haven CC0, ORRUNFX_HDRI_DIR); CC0 licence text needed in packaging/release/licence-texts.
- Tests: tests/test_envmap_dof.py (lavapipe), tools/slang/envmap_dof_check.py (GPU).
- Gotcha: the dispatched workflow runs main's steps on the checked-out branch, so the branch must contain recent main.
