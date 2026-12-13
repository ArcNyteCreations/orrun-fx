# Orrun Render: Glossy and Transmission passes (materials thread), Dec 13

## State
- Items 4-6 of the coordinator's list were ALREADY on main (landed inside PR 228): Principled v2 with
  metal/glass/coat/sheen (`principled.py`, gate `test_materials_agree_with_cycles`), the look/ adapter
  (`look.py`: `apply_look`, `material_from_look`, `lamp_from_look`) and the cloth surfel reader
  (`read_cloth_surfels`, PR 151 contract). The light tree (N2b) is on main too (`LightTree` in render.py).
- This phase added the missing EXR passes: `GlossDir/GlossInd/GlossCol`, `TransDir/TransInd/TransCol`.

## How it works (Cycles' light_passes.h)
- `passes` buffer now 8 light slots (`LIGHT_PASS_NAMES`); `deposit(c, bounce, src, group, wd, wg, ...)`
  splits past-camera light into diffuse / glossy / transmission (rest). `split3` snaps float rounding so
  a pass with no closure gets exactly 0 (else the Col=1 fallback lit TransCol on opaque balls).
- First surface: NEE uses each closure's share of the eval (`BsdfEval.f_d/f_g`); later bounces use the
  sampled direction's shares (`BsdfSample.pd/pg`), stored per path (`pw_d/pw_g`). Glass counts glossy
  on the reflection side. Sheen + SSS = diffuse. Principled Hair = glossy (as Cycles).
- Spectral kernel: `deposit4` splits per wavelength, then XYZ.
- Colour passes come from `aov_kernel` (closure weight x albedo: `Closures.col_d/col_g/col_t`,
  `hair.hair_albedo` = Cycles' bsdf_hair_huang_albedo).
- `Renderer.light_passes()` keys renamed: `diff_direct`, `diff_indirect`, `gloss_*`, `trans_*`.
- Cycles reference: `bench.cycles.render_passes` (Blender 5.3 headless writes only Combined into its
  own EXR even in multilayer mode; passes go out through one compositor File Output node each).

## Numbers (CPU, 96x64, 512 spp vs Cycles 5.3)
- Five Principled balls: every colour pass within 0.4%; Col x (Dir+Ind) within 1.4%, except glass ball
  glossy light +5% (its GlossInd moves 5-10% between our seeds: caustic noise).
- Groom (64x64, 128 spp): GlossCol +1/+2/+5% RGB; GlossInd +16% (hair multiple scattering, = the open
  hair gate, item 7).

## Open
- `test_cache.py::test_splat_peeling_cuts_coverage_noise` fails on main too in a plain dev venv
  (TypeError in metrics.flip without the bench extra); not touched.
- Next in this area: Principled on splats in the Cycles reference (build() refuses Gaussians.material),
  anisotropy / thin film / Oren-Nayar not ported, hair gate (item 7).
