# Orrun Render (experimental)

> **2026-12-15: the renderer is Slang only.** The NVIDIA Warp renderer this page grew up with (`render.py`,
> `field_gpu.py`, the light caches, denoiser and splat tracing) is retired; `orrunrender.slang` (`SlangRenderer`
> for the FR1 core, `FilmRenderer` for film mode (both with hair and posed bodies), `render_picture` for the app) is the
> renderer. Warp's pictures of the test scenes are frozen in `tests/data/warp_ref` (`tests/warp_ref.py`) and the
> Slang renderer is checked against them with the same seed. Sections below that describe Warp kernels are
> history: the Slang shaders in `src/orrunrender/slang/` follow them line for line. Simulations still use Warp.

Our own path tracer for **Gaussian splats and polygon meshes in one scene**, first written in NVIDIA Warp.
The goal is to beat Blender Cycles on the shots our film depends on: splat skin close-ups (Cycles renders
SSS on splats black), splats and meshes lit together, and spectral skin. Design, targets and roadmap:
[the design page](https://claude.ai/artifact/Mn8kL1bkNykU59k4HSRrd1).

**Kept separate on purpose.** This folder is its own package (`orrunrender`) with its own tests and its own
workflows (`renderer-tests`, `renderer-bench`), which run only when this folder changes. Nothing in
`orrunfx`, the app or the character code imports it, and the main test suite skips `experimental/`. It
joins Orrun FX only if Tora decides it has earned it (the R8 hero gate). Its benchmark-only dependencies
(`bpy`, `flip-evaluator`) are dev tools, not app components; they go in `components.toml` only if the
renderer joins the app.

## What R0 + R1 do

- **Hybrid trace.** Triangles in a Warp mesh BVH, Gaussians in a second Warp BVH (boxes around each 3-sigma
  ellipsoid). A ray stops at a Gaussian with probability equal to its opacity at the ray's closest point
  (the 3DGRT response); the nearest accepted Gaussian or triangle wins. Each Gaussian is accepted
  independently, so this equals front-to-back compositing in expectation, with no sorting. Shadow rays
  use the exact product of (1 - alpha). Flat 2D surfels (third scale 0) get an exact ray-disc test.
- **Path tracing.** Two-sided Lambertian surfaces, two-sided emissive triangles, constant sky, light
  sampling with MIS (power heuristic), Russian roulette. `max_bounces` counts like Cycles' Max Bounces.
- **Benchmark harness.** `orrunrender.bench.cycles` rebuilds any scene one to one in Cycles through `bpy`
  (surfels as disc meshes whose shader mixes a Transparent BSDF by the same Gaussian alpha), and
  `orrunrender-bench` scores converged agreement (FLIP), equal-time noise (relMSE) and samples per second,
  plus white furnace tests.

## What R2 adds: spectral colour

- `Renderer(scene, spectral=True)` (CLI `--spectral`) carries four wavelengths per path (hero-wavelength
  sampling, 360-830 nm) and accumulates CIE XYZ; `image("srgb" | "acescg" | "xyz")` converts at the end.
  `--exr --space acescg` writes a float OpenEXR tagged with ACEScg chromaticities.
- RGB colours become smooth spectra with the Jakob-Hanika sigmoid-polynomial model, fitted per colour
  (`orrunrender.spectral.uplift`; it matches Mitsuba's spectra within 0.002). RGB lights follow
  Mitsuba's uplift-times-D65 rule; `add_material(..., blackbody_k=2856)` makes a blackbody light
  (tungsten, CIE illuminant A) normalised to the given luminance.
- CIE 1931 colour matching functions and D65 live in `src/orrunrender/data/cie.npz`, exported from
  Mitsuba 3's tables by `tools/export_cie_tables.py`.
- Mitsuba 3 (`pip install mitsuba`, BSD-3), a spectral research renderer, is the accuracy reference:
  `orrunrender.bench.mitsuba` rebuilds mesh scenes one to one (two-sided emitters by a back-facing copy,
  since Mitsuba's area lights shine one way), and `orrunrender-bench` reports CIEDE2000 on a 24-patch
  colour chart under daylight and tungsten.

## What R3 adds: subsurface scattering through splat skin

- `add_material(albedo, subsurface=1, subsurface_radius=(r, g, b), subsurface_ior=1.4,
  subsurface_roughness=1)` and, per Gaussian, `Gaussians.subsurface` / `subsurface_radius`: a random-walk
  subsurface material written to match Cycles' "Subsurface Scattering" node, Random Walk method (van de
  Hulst albedo mapping, rough refractive entry, Dwivedi-guided walk with MIS, diffuse exit). On a test
  sphere it agrees with Cycles within 0.6% per channel. Spectral renders walk each hero wavelength with
  its own mean free path.
- **The walk's boundary is whatever `trace` accepts, splats included.** Surfels with subsurface form a
  closed, outward-facing shell: from outside they are seen only from the front, and a walk stops only
  where it crosses a surfel from back to front. Without that rule the skin's overlapping discs (it is
  several discs deep) trapped walks between layers and the shell came out about 40% too dark.
- **Light choice by distance.** Next-event estimation now picks among up to 64 emissive triangles by
  power over squared distance at the shading point (Cycles' light tree does this and more). On the
  backlit ear this cut noise 7.7x; a real light tree stays in R6.
- B4 `skin` bench scene: a head-sized sphere and a thin ear lit from behind, as meshes (both renderers)
  or as surfel shells (`kind="surfel"`). The bench scores the splat skin against the converged Cycles
  mesh render by mean CIEDE2000 over the skin pixels (target 4: <= 2), and does the same for Cycles
  rendering those surfels as disc meshes.

## Direction from here, and what N0 adds

Tora set the north star on Dec 12: the best renderer for splat digital humans, real time in the viewport
and exact for the final frame, going for new approaches over well-trodden ones (phases N0 to N5 on the
design page: biophysical spectral skin, skin-glued light caches, inverse skin from photos, an unbiased
neural shortcut).

- N0 `orrunrender.realtime` is the real-time harness: 1080p, one path per pixel per frame, frame times while
  the camera orbits, per-frame FLIP against converged renders of the same views, and the time a still
  camera needs to reach FLIP 0.05. `orrunrender-bench --realtime` (on in the `renderer-bench` workflow)
  reports it for the skin, splat-and-mesh and Cornell scenes. Gate for N3: 30 fps, every frame within FLIP 0.10.

## What N1 adds: biophysical spectral skin

Skin colour comes from what is in skin, not from a picked colour and radius.
`SkinParams(melanin, eumelanin, blood, oxygenation, epidermis_mm, scatter)` goes on a material
(`add_material(subsurface=1, skin=...)`) or per Gaussian (`Gaussians.skin`, n x 6, a NaN row = not skin);
`Scene.unit_scale` says how many metres one scene unit is. Presets: `orrunrender.skin.PRESETS`
(very_fair to very_dark).

- Model (`orrunrender.skin`): an absorbing epidermis over a scattering dermis. Epidermis absorption mixes
  eumelanin and pheomelanin with bloodless tissue by melanin volume fraction; the dermis mixes oxygenated
  and deoxygenated whole blood with bloodless tissue by blood fraction; reduced scattering is Rayleigh
  plus Mie. Sources: S. L. Jacques, "Skin optics", Oregon Medical Laser Center News, Jan 1998
  (baseline, eumelanin, scattering, mixing, melanin ranges); S. Prahl, haemoglobin molar extinction
  (omlc.org, tabulated in `data/haemoglobin.npz`, 150 g/L, 64 500 g/mol); C. Donner and H. W. Jensen,
  "A spectral BSSRDF for shading human skin", EGSR 2006 (pheomelanin).
- Rendering: the epidermis is a thin absorbing layer crossed on the way in and out (path length
  thickness / max(|cos|, 0.2)); the dermis uses the R3 random walk with the real extinction and
  single-scattering albedo at each hero wavelength (no van de Hulst mapping). RGB renders are a preview
  that uses 625, 535 and 445 nm for R, G and B (mean CIEDE2000 1 to 7 off the spectral result; worst for
  cyanosis).
- Checked against two independent references on a flat skin half-space: a plain numpy Monte Carlo
  (tests, CPU) and Mitsuba 3's volumetric path tracer with spectral MIS (`volpathmis`) on the same
  coefficients (`bench.mitsuba.skin_slab`, in `renderer-bench`). CPU, all five presets plus blanched and
  cyanotic skin: CIEDE2000 0.19 to 0.40 against Mitsuba (gate <= 1).
- Behaviour tests: tones order by melanin and stay warm; blanching (less blood) loses red; low oxygen
  turns skin bluer; a 4 mm backlit flap glows red; splat skin matches mesh skin within 3%.
- Two walk bugs this found, both fixed. A mesh walk started 0.1 mm under the surface (the ray epsilon),
  a third of skin's mean free path, which read 6 to 16% dark; it now starts within 1% of a mean free
  path. A walk inside a splat shell ignored surfels closer than 0.1 mm and leaked through, which cost
  splat skin 30% of its blue; walk rays now see every crossing.

## What N2 adds: a low-discrepancy sampler

Camera jitter, the hero wavelength, every bounce's light choice and light point, and every bounce's
diffuse direction now come from Owen-scrambled Sobol sequences (Burley, "Practical Hash-based Owen
Scrambling", JCGT 2020), each pixel and each use hashed to its own sequence, like Cycles' default
sampler. Subsurface walks and Russian roulette stay on the plain random stream. CPU, 64x64, error
against a 4096-sample reference: the Cornell box has 3.1x less error at 4 samples and 1.35x at 64; the
splat-and-mesh room 1.3x at 4 and 1.9x at 64; the skin scene is unchanged, because its noise lives in
the subsurface walk.

N2b adds a light tree for scenes with more than 64 emitters (Conty Estevez and Kulla 2018, as in Cycles):
a binary tree over the emissive triangles, split at the power-weighted median, whose nodes carry bounds
and power. Next-event estimation walks it, picking each child by power over squared distance times the
best cosine the shading point can see over the child's bounding sphere; MIS gets the same probability by
walking back up from the light's leaf. Up to 64 emitters, every light is still weighed exactly. New bench
scene `town` (B8): a night street with 400 lamps among houses and a splat bush. CPU, 80x48: 2.7x less
error than picking by power at 4 samples, 3.4x at 16, 3.6x at 64 (about 20% more time per sample),
unbiased to 0.1%.

**Sampler fix (with hair).** Two faults found while building the hair furnace. (1) N2a shuffled each
use's sample index with a nested (Owen) scramble, as Burley 2020 and Cycles do; two uses of one pixel then
see the same Sobol point under two nested scrambles, tied by a fixed bijection per pixel. The index is now
shuffled by a plain random permutation inside each aligned block of 16 points (PBRT's padded Sobol, made
progressive), and each dimension's scramble seed is hashed on its own. CPU, 48x48: Cornell box 10-18%
less error at 4-64 samples than N2a, the splat room unchanged. (2) The subsurface walk seeded its own
random stream with `wp.rand_init(wp.randi(rng))`; Warp's `randi` returns the caller's new state and
`rand_init` takes one more step of the same chain, so the walk replayed the numbers the path used after
it. Every child stream now starts off the chain (`rand_init(seed, offset)`).

## What the hair phase adds: a microfacet hair BSDF

(Hair first came as capsule splats; FR8 below replaced them with strands, curves the tracer hits directly.)
Every fibre hit knows its offset `h` across the fibre and the fibre's tangent. Shading is the microfacet
hair model of Huang, Hullin and Hanika (EGSR 2022), ported for round fibres from Cycles'
`bsdf_principled_hair_huang.h` (Apache-2.0), with the same melanin-to-absorption mapping as Principled
Hair and our own GGX glass albedo table for its energy correction (`scripts/hair_energy_table.py`).
Camera rays use the near-field form (only the part of the fibre the pixel sees); later bounces use the
far field. The spectral renderer turns each melanin's RGB coefficients into a power law in wavelength.

Measured against Cycles' own version, four changes, each with a test:
- **Energy.** Cycles' sampler accepts microfacet samples that leave on the wrong side of their mesonormal
  (its masking term squares the cosine), so white hair gained up to 7% at grazing angles. Rejected here:
  white fibres keep 99.1-99.9% of their light at every angle and roughness tested.
- **TRRT+ evaluation.** Cycles evaluates the tail of internal bounces with a series that disagrees with
  its own sampler by up to 4x for white hair, so light sampling and BSDF sampling see different hair and
  MIS blends two images. Ours evaluates the sampler's own path weight.
- **Measure.** Cycles weights the R, TT and TRT integrands by the tilted mesonormal's projected area
  (and TT/TRT by cos ratios that are only equal for an untilted smooth fibre), the sampler by the
  fibre's projected width; ours use the width everywhere. Light and BSDF sampling now agree within ~2%
  (a faithful port of Cycles' code: up to 2x apart at 60 degrees).
- **Quadrature.** Cycles integrates over `h` with fixed Simpson nodes and a 1/cos(gamma) weight that
  peaks at the fibre's edges; ours integrates over gamma with one jittered node per stratum (unbiased).

Gates: a white furnace of 24 crossing fibres comes back within 0.5% (`tests/test_hair.py`, bench
`furnace_hair_1.0`); bench scene `groom` (20,000 curly strands of 8 straight segments on a head) against
Cycles' Principled Hair (Huang) on the same curves.

## What the materials phase adds: the Principled BSDF and the shared look

- **Principled BSDF v2** (`orrunrender.principled`), ported from Cycles so a material looks the same in both:
  sheen (Zeltner 2022 microfibre), coat, F82-tint metal, rough glass, the dielectric specular layer,
  subsurface (handed to our random walk) and Lambert diffuse, each GGX lobe with Cycles' multiple-scattering
  energy compensation. Cycles' own albedo tables are converted by `scripts/principled_tables.py`. Works in
  the RGB and the spectral kernel; on meshes (`Material.bsdf`) and on surfels (`Gaussians.material`, with the
  splat's colour as base colour).
- **One change from Cycles:** Cycles' rough-glass evaluation counts refraction pairs that no microfacet can
  produce (its own TODO), so light sampling through rough glass sees up to 40% more than BSDF sampling
  carries. Ours checks the pair, and evaluation matches sampling within 3% (`tests/test_principled.py`).
- **Gates:** white furnace for metal, glass, plastic, coat and sheen in the full renderer within 0.2%; the
  `materials` bench scene against Cycles. On CPU each ball is within 0.4% of Cycles, and the whole image
  within 0.05%. The Cycles reference now turns Filter Glossy off: Blender's default of 1.0 blurs glossy
  lobes after a diffuse bounce, which is a bias.
- **Shared look** (`orrunrender.look`): `material_from_look` / `apply_look` read `orrunfx.look` materials
  (objects or their dicts, so nothing imports the app). This covers ACEScg to Rec.709, Radius x Scale, and
  emission x strength. `read_cloth_surfels` reads the cloth writer's USD surfels (`orrun:material` fabric
  names become Principled materials, and `orrun:shell` marks one-sided shell surfels). Lamps map
  since the lamps phase; gradient/HDRI worlds are not mapped yet, and `apply_look` lists them.
- **Kernels per scene:** the path tracer is compiled per feature set (hair, subsurface, light passes,
  Principled), so a scene pays only for what it uses.
- **Thin-walled glass** (`Principled(thin_walled=True)`, OpenPBR's `thin_walled`; film mode only): the surface
  is a thin shell, such as a nail plate, a film of water or a cornea film. What it transmits goes straight through
  without bending, and shadow rays pass it weighted by transmission x (1 - Fresnel) x base colour, so skin under
  a clear nail gets direct light. A solid dielectric only gets that light as caustics, which light sampling can't
  find. Its reflection is the glass lobe's reflection, with air on both sides (no total internal reflection).
  `test_film_thin_walled_plate_lets_the_sun_through`: under a clear 2 cm plate the floor keeps about 89% of the
  sun, against 25% under the same plate as solid glass.

## What the lamps phase adds: Blender's four lamp kinds

- **`Scene.add_lamp`** (`orrunrender.scene.Lamp`) takes Blender's lamps in Blender's units: point and spot
  (watts, radius, spot size and blend), area (watts, rectangle or ellipse) and sun (strength in W/m^2,
  angular diameter). Rotation is the lamp object's quaternion; spot, area and sun shine along local -Z.
  Radiance follows Cycles exactly: sphere lamps P / (4 pi r^2 pi), area lamps P / (area pi) from the front
  only, the sun E / (pi sin^2(angle/2)).
- **How:** point, spot and area lamps become emissive meshes in a BVH of their own, so a ray picks up their
  light where it crosses one and goes on. As in Cycles, lamps never block rays or cast shadows and
  camera rays don't see them (reflections do), while the scene's own emissive meshes still do. Scenes
  without lamps compile without the lamp code (`wp.static`), so they don't pay for it. A spot multiplies its light by Cycles' smoothstep cone. The sun is
  a cone of directions that next-event estimation samples directly (MIS with BSDF rays that reach it).
- **Gates:** floor irradiance under each lamp matches the closed form (`tests/test_lamps.py`). The `lamps`
  bench scene has a spot, a rectangle, an ellipse, a point and a sun around metal and plastic balls. On
  CPU, each lamp alone is within 0.3% of Cycles and all five together within 0.06%.
- **Bug fixed on the way:** the light tree could be handed negative power for one-sided emitters; it now
  always gets |power|.
- **Shared look:** `apply_look` turns `orrunfx.look` lights into lamps (`lamp_from_look`).
- **Next for lamps:** sample sphere lamps by solid angle, as Cycles does; today they are sampled by
  triangle, which is noisier. Lamp colour temperature and area-lamp spread are not mapped yet.

## What N3a adds: radiance caches glued to the surfaces

- **`orrunrender.cache`**: irradiance is cached on the surfaces themselves. Every Gaussian owns an
  entry, and every triangle owns a grid of cells in its own barycentric coordinates, sized by area
  (about 262k cells per scene), with two sides each. An entry is addressed by the primitive it belongs
  to, so deforming skin, a draping garment or an animated mesh carries its lighting along. There is no
  world-space grid to rebuild and no light leaking through thin parts.
- **`Renderer(cache=True)` + `update_cache()`** once per frame: each entry and side sends next-event
  estimation plus one cosine ray that reads the cache where it lands (bounces build up over frames), into
  a moving average. Camera paths shade their first hit fully, then end in the cache at the next diffuse
  hit, and also right where a subsurface walk comes out of the skin. Glossy, glass, metal and hair keep
  tracing. RGB only (it is the viewport's).
- **Measured on CPU (cornell, 32-64 px):** the cached image is within 1.5% of full path tracing (a cell's
  light is taken at one point). Per-frame FLIP drops a little (cornell 0.39 to 0.35). At 1 sample per
  pixel, most of the per-frame noise is direct light and the skin walk, which the cache doesn't touch
  yet. A random point per cell was tried and dropped: cells straddle places no camera sees (the hidden
  side of a lamp under a ceiling) and that leaked light (+12%).
- **Real-time harness:** every scene now runs with and without the cache at 1080p on the 4090 (`--realtime`,
  frame time includes the cache update). Next (N3b): cache what the camera sees on skin surfels, with
  the walk run per surfel instead of per pixel, plus a denoiser for direct light.

## What N3b adds: skin reads its light from the cache

- Every subsurface entry (skin surfel, skin mesh cell) also caches the light **leaving** it. Each frame
  a random walk starts at the entry, wanders inside, and where it comes out the irradiance cache says
  what light falls there; the entry keeps a moving average. A camera ray that hits skin reads this
  instead of walking, so skin's cost moves from per pixel to per entry, and its noise is averaged over
  frames in place on the skin.
- **CPU, skin scene 64 px:** one frame's FLIP falls from 0.25 to 0.12 (gate 0.10); after 96 cache frames the
  converged colour is within about 2% per channel of full path tracing (entries walk from a head-on
  view, so view-dependent entry is approximated). The noise left in a frame is direct light on the
  non-skin surfaces.

## What N3c adds: the camera's hit reads light and shadow from the cache

- **Glued ratio estimator.** Every entry also keeps, as moving averages, how much direct light reaches
  it unshadowed and shadowed. At the camera's first hit on a diffuse surface, direct light is that
  shadowed/unshadowed ratio times 4 unshadowed light samples, with no shadow ray, so the shading
  stays per pixel and only the visibility comes from the cache. Indirect light is read straight from
  the entry, and the path ends there.
- **CPU, 96x64, 16 warm-up frames:** moving-frame FLIP for skin falls from 0.32 to 0.13, cornell from
  0.39 to 0.22, hybrid from 0.31 to 0.27 (gate 0.10). The cost is a bias of a few percent. Cells
  straddling a hidden bright spot (around a lamp under a ceiling) show as speckles, and a still camera
  doesn't converge past the cache. Next: a still camera fades from the cache to unbiased accumulation.

## What the still camera adds (after N3c)

When the view stops, the cache's few-percent bias should not stay on screen. `Renderer.render_unbiased`
adds full paths that never read the cache, kept apart from the cached frames, and `image()` blends:
the cached image counts as `STILL_CACHE_WEIGHT` (2) full paths per pixel, so its bias fades as
2 / (2 + n). The real-time harness shows 2 cached frames (no cache updates while nothing moves),
then full paths.

- **CPU, 64x40, FLIP per still frame (plain / with the hand-over):** skin 0.33 / 0.12 at frame 1,
  0.11 / 0.105 at frame 8, then within 0.002 of plain (0.035 / 0.036 at 128). Cornell 0.38 / 0.19 at
  frame 1, 0.18 / 0.15 at 8, 0.094 / 0.094 at 128. Brightness at 128 frames within 0.3% of the
  reference.
- **Blend on the GPU (4090 bench of PR 243):** with the cache the still view was still 3.5x slower to
  FLIP 0.05 than plain (skin 21 s vs 6 s). The frames were not slower: each one read back two 1080p
  buffers (once more inside render_unbiased) and blended them in numpy. Now one kernel blends on the
  device and the frame reads back one image, like plain rendering.
- **Weight 2, not 8 (4090 bench):** with 8 the still skin view took 9.9 s to reach FLIP 0.05 (plain
  4.8 s), partly because the full-path kernel compiled inside the timing (now warmed up first). On
  CPU, weight 2 is at or below plain path tracing at every frame (skin frame 8: 0.091 vs 0.114).
- **Tried and dropped (measured):** the cache as a control variate on each full path (record what the
  cached kernel would return along the same prefix, add mean(full - cached)) is unbiased but gave
  no less noise: the variance of (full - cached) equalled the full path's own on skin and was larger
  on cornell, because the path's tail is independent of the cache's mean. Weights estimated from the
  image itself (per pixel, 9x9 windows, per image, relative or trimmed) either biased the blend dark
  by 3% (they pick the cache where the paths are noisy, which is also where it is wrong) or never
  let go of the cache.

## What N3d adds: splat peeling at the camera

A camera ray used to pick one splat at random by its opacity, so translucent sheets and the soft edges
of every splat came out as coverage noise. With the cache, the camera ray now composites the splats in
front of it, nearest first: each adds its coverage x its cached light, and the ray goes on with the
light that gets through (up to `PEEL_LAYERS` = 8). It stops at the first splat the cache can't shade
(hair, subsurface, Principled) and path-traces on from there.

- **CPU, hybrid 96x64:** cached 1-spp FLIP 0.294 -> 0.218 (plain path tracing 0.336). The converged
  cached image doesn't move (bias -8.0% before and after: that is N3c's own bias on this scene, and
  a still camera hands over to full paths anyway).
- **One pass (follow-up):** the 4090 bench showed peeling costing time (hybrid +cache 53 ms vs
  75 ms plain, it had been 24 ms) because each layer was a fresh BVH query. `peel_splats` now
  collects the 8 nearest splats in one traversal (insertion into a fixed vector): CPU hybrid
  192x128 frame 123 -> 79 ms, same FLIP (0.123).
- **Surfel cache fix (same phase):** the cache updated a two-sided surfel from its centre, which on
  any convex splat surface sits just under its overlapping neighbours, so they shadowed it (the lit
  top of the hybrid splat sphere read 80% dark: the scene's -8%). Updates now start a tenth of the
  surfel's size above it: hybrid cached bias -8.0% -> +0.06%, 1-spp FLIP 0.218 -> 0.123, cached
  128 spp FLIP 0.179 -> 0.086.
- **Cornell speckles (measured, not fixed):** they are rare cache-update rays into the 5 mm gap
  between the two-sided mesh light and the ceiling, whose light is ~6% of the image. Clamping those
  rays biased the image by 4-6%, so nothing was changed; real lamps (one-sided, hidden) have no gap.

## What N6 adds: a denoiser for the moving viewport

`orrunrender.denoise.Denoiser` runs on the GPU after each 1-spp cached frame (`Renderer(cache=True)`, which now also
writes a G-buffer: first-hit position, normal facing the camera, albedo; translucent splats mix their albedo by
coverage and give the median-depth layer's position). Per frame: radiance and albedo are kept in a history,
reprojected by each pixel's surface point (Catmull-Rom over the 4x4 texels, texels whose surface disagrees dropped,
pixel centre moved by the point's motion so a still view never blurs); the light (radiance / albedo) is cut where
it is more than 2x a wide luminance-blind blur (hot cache cells several pixels wide); then an edge-aware a-trous
wavelet (normal, plane distance, relative luminance; the luminance stop widens where history is short) smooths it,
its first pass feeding back into the history. Passes grow with image height (2 at 135 lines, 6 at 1080).

No outside denoiser: OIDN (Apache-2.0) is still single-frame in its 2.x releases (temporal denoising was announced
for OIDN 3 in January 2026), and a Warp-side filter needs no copy out of the renderer's buffers.

Measured on CPU (moving orbit, 1-spp cached frames, worst of 3 scored frames vs a 1024/512-spp reference):

| Scene, size | Raw cached | Denoised |
| --- | --- | --- |
| cornell 480x270 | 0.173 | 0.122 |
| hybrid 480x270 | 0.128 | 0.127 |
| cornell 240x135 | 0.166 | 0.131 |
| lamps 240x135 | 0.184 | 0.098 |
| skin 240x135 | 0.121 | 0.114 |

What limits it (CPU, cornell 240x135): two independent 512-spp references differ by FLIP 0.062, and 256 cached
frames of a still view (no noise left) are FLIP 0.131 from the reference, with the error even after blurring both
(0.121 at sigma 3 px): the cache's own bias, mostly hot cells next to the lamp gap. A denoiser can't take that out;
the bench now reports it per scene ("Cache floor") beside the reference's own noise. Cutting hot spots costs
cornell about 6% of its light (the gap light is real). Tried with no gain: a 3x3 lone-pixel clamp, more than 4
passes at 270 lines, no history feedback. The first frame after a cut has no history (reported, not gated); the
moving gate starts the orbit 8 frames early at the same speed. Moving objects need motion vectors: until then the
viewport calls `Denoiser.reset()` when anything but the camera moves.

## What N7 adds: a more accurate cache where the camera reads it

The N6 bench showed the cache's own bias ("cache floor": 64 cached frames of a still view vs the reference) sitting
above the 0.10 gate (skin 0.107, hybrid 0.105, cornell 0.134 at 1080p). Measured on CPU (240x135, 2048/512-spp
references), the floor came from what the camera reads straight off the cache:

- **Skin's cached light ignored the view angle.** Each skin entry learned the light leaving it from a head-on walk;
  a thin, backlit ear lets more through head-on than at a grazing view, so ear rims glowed and the head's
  terminator was too dark. Entries now walk in from the camera's direction (head-on where the camera can't see
  them). The viewport only shows each entry from the camera, so this is exact for what is seen; the
  cache follows a moving camera over its ~30-frame memory. Skin floor 0.097 -> 0.061 (1-spp frame 0.112 -> 0.078).
  Walking per pixel instead gives 0.066, with 1-spp noise of 0.29.
- **Flat cells.** The camera's hit now reads a triangle's cache linearly through lattice nodes at the cell corners
  (`cache.node_weights`). A node on a mesh vertex averages the corner cells of every triangle around it within
  37 degrees, and a node inside an edge also averages the cells across that edge, so smooth surfaces have no
  cell steps and no seams, and creases stay sharp. Skin and hybrid improve a little (0.0972 -> 0.0956,
  0.0953 -> 0.0926).
- **Cornell: rare hot samples kept in the cache.** Its speckles move from run to run and are the same ones whatever the
  read: single update rays that find the bright gap above the two-sided lamp. More update rays per entry fix it
  (1 / 4 / 8 rays: 0.131 / 0.099 / 0.097, image mean +3.5% / -0.9% / -0.2%); the smooth read only helps once
  they are gone (4 rays: 0.099 smooth vs 0.103 per cell). Pooling each frame's samples over neighbouring cells
  made it worse (0.158, +6.6%: it spreads the gap's light out of the gap) and was dropped. The bench's
  denoised sweep now runs 2 and 4 rays per entry (each with its cache floor), so the 4090 shows what they cost
  per frame; it replaces N6's passes / hot-cut / feedback rows (N6 settled them: 6 passes at 1080p, the others
  changed little), keeping only a 5-pass row.

Tried, no gain or worse (measured): pooling update samples over neighbouring cells; a view-angle slope per skin
entry (linear in cos, learned from random views: too noisy, 0.0975). Tracing one more bounce from the camera's
hit instead of reading the cache there cuts the cornell floor too (0.126 -> 0.097) but raises 1-spp noise
0.17 -> 0.28.

## Compositing in Blender: multilayer EXR with Blender's passes

`orrunrender <scene> --passes --out shot` (or `orrunrender.aov.render_layers` + `write_blender_exr`) writes
one multilayer OpenEXR the way Cycles does, so Blender's compositor (and Nuke) can use it as a Render Layer:
scene-linear Rec.709 or ACEScg (`--space acescg`, chromaticities tagged), ZIP, float32, channels
`ViewLayer.<Pass>.<channel>`.

- Light: `Combined`, `DiffDir`, `DiffInd`, `DiffCol`, `GlossDir`, `GlossInd`, `GlossCol`, `TransDir`,
  `TransInd`, `TransCol`, `Emit`, `Env`, filed inside the path tracer (both RGB and spectral), so
  `sum(Col * (Dir + Ind)) + Emit + Env = Combined` holds exactly. The split follows Cycles
  (`light_passes.h`): direct light on the first surface by each closure's share of the BSDF, later bounces
  by the shares of the direction the path took. Diffuse = Lambert, sheen, subsurface (Blender 4 and
  later); glossy = coat, metal, specular, glass reflection and Principled Hair; transmission = glass
  refraction. Colour passes are Cycles' closure weight x albedo estimate (its own tables). Gate (CPU,
  `test_passes_agree_with_cycles`, Blender 5.3, 512 spp): on the five Principled balls every colour pass
  is within 0.4% of Cycles and every Col x (Dir + Ind) within 1.4%, except the glass ball's glossy light
  (+5%; its GlossInd moves 5-10% between our own seeds at 512 spp: caustic noise). Hair GlossCol is within
  1-5% of Cycles (the hair gate itself is still open).
  `orrunrender.bench.cycles.render_passes` gets Cycles' passes (through compositor File Output nodes:
  Blender 5's headless render writes only Combined into its own EXR).
- Light groups: `Combined_<group>` from `Material.lightgroup` and `Scene.environment_lightgroup`.
- The bookkeeping is off in plain renders (`Renderer(passes=False)`, the default), so the real-time
  path pays nothing for it.
- Data: `Depth` (view-axis Z, sky 1e10), `Normal` and `Position` (world), `AO`, `Vector` (Cycles' layout;
  set `Scene.camera_prev` / `camera_next`), `SplatCoverage` (share of samples whose first hit is a splat).
- Cryptomatte 1.2: `CryptoObject`, `CryptoMaterial`, `CryptoAsset` (three rank layers each, MurmurHash3
  ids and manifests in the header). Splats are named per Gaussian by `Gaussians.object_names` /
  `object_index`; an asset is a name's part before the first "/".
- Tested in Blender 5.3's own compositor (bpy, CPU): every pass shows up as an Image node socket, and the
  Cryptomatte node's matte for an object equals our coverage exactly. Blender cannot read deep EXR, so
  there is no deep output.

## What S1 adds: splat sets far bigger than memory, streamed from disk

The compiled core keeps a huge point or splat result on disk as an `orrunfx.stream/1` folder (main repo,
docs/NATIVE_CORE.md "Streamed results"): Z-order chunks, and per chunk a chain of coarser levels whose nodes
carry a known error. `orrunrender.streamed` reads it with numpy alone (memory maps; only the per-chunk tables
are read up front, about 50 MB at ten billion splats), picks a level per chunk for the camera and a splat
budget, and hands the chosen nodes to the renderer as ordinary Gaussians:

    from orrunrender.streamed import streamed_gaussians
    g, sel = streamed_gaussians(folder, scene.camera, max_error_px=1.0, budget=16_000_000)
    scene.add_gaussians(g)

- **Nodes.** Level 0 is the splats themselves. A splat stream (`meta.kind == "splats"`, written by the compiled
  core's coming `stream.build_splats`; names agreed: `center`, `scale`, `rot`, `opacity`, `Cd`, `material`,
  `shell`) gives each coarse node SplatLOD's moment-matched Gaussian with coverage-keeping opacity; a flat one
  (thinnest axis under 5% of the widest) becomes a surfel. A plain point stream gives isotropic nodes of sigma
  = radius / 3, coloured by `Cd` when present. `material_map` maps the stream's look/ material numbers to scene
  materials.
- **Coarse nodes are widened to keep their area.** A Gaussian of peak opacity 1 covers 2 pi s1 s2 (its
  integral); the solid patch it stands for, a uniform disc with the same second moments, covers 4 pi s1 s2
  (a ball, from any side, 5 pi s^2). Unwidened, tiled coarse nodes let light through at their seams: the
  image came out +2.2% to +7.9% bright at 2-4 px error on the test scenes. Widened by sqrt 2 in plane (flat)
  or sqrt 2.5 (round): +0.2% at 2 px, -0.7% to +2.1% at 4 px. Tried first: plain moment matching (above),
  and a fixed 1.4-1.6x (fits one error level, not the other).
- **Picking levels.** The coarsest level whose error, projected from the chunk's nearest point, is under
  `max_error_px`. A path tracer also needs what the camera can't see (shadows, bounce light), so chunks
  outside the view pyramid stay in, at `offscreen` (8) times the error. Over `budget`, the bound rises for
  every chunk (binary search). `ChunkCache` keeps decoded (chunk, level) blocks between frames under a byte
  budget, so a moving camera reads only chunks whose level changed.
- **Measured (4-CPU cloud container, plain point streams of a 2 km terrain, 1080p camera, budget 8M):**
  30M points: select 1 ms, gather 0.9-1.3 s, peak RAM 2.86 GB; 120M points (5.7 GB on disk): select 2 ms,
  gather 0.8-1.1 s, peak RAM 2.93 GB. Four times the source, same memory: what is held is the budget, not
  the scene. Select grows with the chunk count (about 150 ms at ten billion splats).
- **Gates** (`tests/test_streamed.py`, fixture written by Orrun FX's own `stream.build` + `lod.SplatLOD`,
  `tests/data/make_stream_v1.py`): level 0 decodes to the source splats bit for bit (float16 colour to
  1e-3); budget and error bound respected; off-screen chunks kept coarse; a render at 2 px error with 36%
  fewer splats is within 1% brightness of the full render and within 2.5x its noise.
- **Since S2** a moving camera no longer rebuilds the whole set: see below.

## What S2 adds: splats as chunks, one BVH each under a top-level BVH

`Gaussians.chunks` (row counts per chunk; streamed sets fill it with their Z-order chunks) gives each chunk its
own `wp.Bvh` (leaf size 4), and a top-level `wp.Bvh` over the chunk boxes sits above them (`render.SplatTree`:
top-level id, per-chunk BVH ids, first rows and boxes). `trace`, `peel_splats`, `transmittance` and the
subsurface walk go top level -> chunk BVH -> splat; with one chunk the top level is skipped. Splat `gi` is still
one row of every per-splat array, so shading is unchanged, and no BVH nears Warp's 2^31 item cap.

    view = StreamedView(folder, Renderer(scene, splat_capacity=renderer_capacity(budget)), budget=budget)
    view.update(camera)   # each frame: only (chunk, level) blocks that changed are swapped
    view.renderer.render(1)

- `Renderer(splat_capacity=)` reserves rows; `Renderer.swap_chunks(remove=handles, add=[Gaussians])` writes
  new chunks into free row runs, builds only their BVHs and the top level, and recompiles the kernel only when
  a chunk brings hair or subsurface the scene had none of. `StreamedView` diffs each selection against what is
  resident. Not with the glued cache yet (its update sites and splat neighbours are built once).
- **Exact:** the same rows split into any chunks give the same image to 1e-4 (tests/test_chunks.py: hybrid,
  surfel skin with subsurface, hair, the cached frame with peeling), because each splat keeps its row and its
  random number. Hair segments share their end caps, so a ray can tie exactly on two capsules; a tie now goes
  to the lower row, so the hit no longer depends on the order the BVHs hand out candidates.
- **Measured on CPU (4 cores, 1M-surfel terrain, 256x160):** leaf size 4 builds 2-3x faster than 1 with no
  slower rays (the 32k-capsule groom renders 1.7x faster), and the BVH needs about a quarter of the nodes. One
  chunk renders as fast as before S2. Cut into 16-1000 chunks, a frame costs 1.3-1.6x (rays start a second
  traversal per chunk box they cross; visiting chunks nearest-first did not help on CPU). Swapping 1% of the
  chunks takes 55-90 ms against 1.1-3.4 s to upload and build the 1M set from scratch. The 4090 numbers (frame ms per chunk count, full
  rebuild against swap) come from the `renderer-bench` run (`bench/chunks.py`).
- **Not yet:** kernels reading the 20-byte compact records directly (today ~184 B of float arrays per splat
  plus the BVH); the glued cache on swapped chunks; the compiled core's `hair/` sub-stream.

## Reading the unified field (U4): what FR0 adds

The owner approved the unified material field (`docs/UNIFIED_FIELD.md`) on Dec 14: one object = a sparse tree of
8x8x8-cell bricks holding shape, colour and material, which every tool reads. Orrun Render will read bricks
directly in both of its modes (the real-time viewport and film-quality finals). Splats are import and export
only (owner, Dec 14): there is no splat viewport fallback and no new splat-only render work. The plan (phases FR0 to FR7, gates, the brick contract agreed with the U1 brick store
thread) is the owner's doc [Orrun Render reads the unified field](https://claude.ai/artifact/Rm9hSWeeWVJgY1HgYY4Tk7);
the handoff note is `docs/handoff/notes/renderer-field.md`.

FR0 (`orrunrender.field`) is the CPU reference the GPU phases are tested against:

- `BrickSet` holds exactly the arrays of the U1 store contract (per level int32 brick coords in Morton order,
  8-bit distances at the 8^3 cell corners, x fastest, d = (q / 255 x 2 - 1) x 4 cells, negative inside), so the
  renderer never imports `orrunfx`. `apron(level)` gives each brick its +1 corners (9^3), taken from the neighbour
  brick or, where that is absent, from the next coarser level; `sample` and `gradient` read the field anywhere.
- `from_sdf` builds the stand-in from any distance function (the U1 writer's rules without tiles, layers or
  instances); FR3 swaps in stores written by U1 itself.
- `intersect` finds the exact first zero of the trilinear distance along each ray: bricks in entry order, a 3D DDA
  over cells, cells with one sign skipped, the cubic along the ray split at its extrema and its first bracketed
  root bisected. `compare` scores hits against true ones (mask, distance and surface error in cells, normal error).
- Test data: `tests/data/bricks_u0.npz` holds the U0 `hard` and `smooth` objects at 64 cells along their longest
  side plus 1024 probe rays each with their true hits on the exact field (`tests/data/make_bricks_u0.py`).

Measured (any machine; these are geometry, not times):

| Object | Bricks L0 (bytes, all levels) | Hit mask mismatch | Surface error p99 / max (cells) | Normal p99: trilinear / central difference |
|---|---:|---:|---:|---:|
| sphere, 19 cells radius | 137 (91 KB) | 0 | 0.019 / 0.020 | 2.5 deg / - |
| U0 smooth (two blended balls) | 187 (129 KB) | 0 | 0.023 / 0.031 | 5.3 deg / 1.2 deg |
| U0 hard (chamfered box with a bore) | 291 (191 KB) | 1.2% | 0.19 / 0.33 | 38.6 deg / 36.9 deg |

- Flat and curved surfaces sit within the 8-bit quantisation (half a step is 0.016 cell).
- **Sharp edges round off by a fraction of a cell.** Every mismatch on the hard object is a ray grazing an edge by
  under a quarter cell (the field's edge is rounded, so it misses); hits near edges sit up to a third of a cell off
  and their normals are the blend of the two faces. Edges never grow. FR1 measures how this looks against the mesh
  view at the same cell; finer bricks near edges, or sharp-feature data in the brick, are the options if it shows.
- The trilinear gradient is faceted at cell scale; the central-difference normal (step half a cell) is 4x more
  accurate on smooth surfaces. FR1 picks the default by FLIP against the mesh render.

## What FR1 adds: the field as a primitive of the path tracer

`Scene.add_field(name, bricks, material, matrix)` puts a brick store (`field.BrickSet`) in the scene under a 3x4
local-to-world matrix; several instances can share one store, which is uploaded once. `orrunrender.field_gpu`
traces it next to triangles and splats, in every kernel that traces (path tracing RGB and spectral, the real-time
cache updates, shadow rays, splat peeling, AOVs and Cryptomatte):

- **Two levels, like S2's splat chunks:** a top-level BVH over instance boxes, then each store's BVH over its
  level-0 bricks in local space (the ray goes in by the inverse matrix, unnormalised, so `t` is unchanged).
- **Bricks upload with their apron:** 9^3 corner distances per brick in cells, float16 (1458 B), plus the six
  face neighbours' rows (24 B). Inside a brick: a 3D DDA over cells, sign-change cells only, the cubic along the
  ray split at its extrema and bisected, exactly as the CPU reference; hits agree with `field.intersect` to 0.0005
  cell on the U0 objects.
- **Normals:** `Renderer(field_normals="smooth")` (the default) takes the central difference half a cell each side,
  reading across brick faces through the face neighbours, and keeps the hit cell's own normal where the two part
  by more than 6-12 degrees (a sharp edge the stencil straddles), blended so no seam shows. `"cell"` is the
  faceted trilinear gradient.
- Field surfaces can't be lights yet, and subsurface on the field is FR6 (`add_field` refuses both). The real-time
  cache has no field entries until FR4: field hits are path traced on there (same light, more noise).
- `python -m orrunrender.bench.field out --mesh-res 512` (from the main repo) renders the U0 objects as bricks and
  as meshes and scores them.

Measured (CPU, 256 px, 256 spp; FLIP against the exact surface as a 512-cell sharp dual-contouring mesh; the
"mesh view" is the same mesher at the bricks' own 64 cells):

| Object, material | Mesh view | Bricks, smooth normals | Bricks, cell normals | Two seeds of the reference |
|---|---:|---:|---:|---:|
| U0 smooth, diffuse | 0.0036 | 0.0042 | 0.0047 | 0.0006 |
| U0 smooth, glossy metal | 0.0121 | **0.0078** | 0.0132 | 0.0017 |
| U0 hard, diffuse | **0.0008** | 0.0291 | 0.0286 | 0.0007 |
| U0 hard, glossy metal | **0.0061** | 0.0283 | 0.0282 | 0.0047 |

- **Smooth normals hold up and are the default:** on curved surfaces they beat both the faceted normals (1.7x on
  the glossy highlight) and the mesh view; normal p99 on the smooth object 1.18 vs 5.3 degrees (4.5x).
- **Sharp edges show.** On the hard object 71% of the bricks' error sits in the 12% of pixels at its edges: the
  bricks round each edge by up to a third of a cell, and the rounded edge catches light as a thin bright line; the
  bore's rim is jagged. 2.4% of the object's pixels miss at its silhouette (rays grazing the rounded edge); the
  bricks never cover a pixel the exact surface doesn't. The rest is faint stripes on flat faces at an angle to the
  grid, from the 8-bit distances. The mesh view keeps edges sharp because its mesher reads the exact field; the
  bricks hold only 8-bit samples, so this needs edge data in the store (a U1 question), not a renderer fix.
- Field ball in the Cornell box vs a 128x256 mesh ball, same seed: FLIP 0.009 (path traced and spectral), mean
  within 0.1%; furnace error 0.001%.
- Not yet measured: speed on the 4090 (rays per second, and `wp.Volume` NanoVDB leaves against plain arrays).

## What FR2 adds: materials from the field's surface tiles

A field object has no UVs: its base colour and PBR inputs live in r x r tiles per brick and facing (the main axis
of the normal and its sign), as the U1 brick store writes them. `orrunrender.field_tiles` holds the CPU side and
`field_gpu.field_shade` the GPU read; the contract is in `docs/handoff/notes/renderer-field.md`.

- **Channels by name:** `colour` (BC7, sRGB) replaces the material's base colour; `roughmetal` (BC5: roughness,
  metallic) replaces the Principled values (`add_field` refuses roughmetal tiles on a material without
  `bsdf=Principled()`); `normal` (BC5, in the facing frame) bends the shading normal; `occlusion` (BC4) is read but
  applied only with `Renderer(field_ao=True)` (indirect light only, glTF's meaning; a path tracer finds the shape's
  own occlusion). A store without tiles shades with its material as in FR1.
- **Decoding:** BC7 (mode 6, the only mode the U1 encoder writes; others are refused), BC5 and BC4 decoders bit-exact
  to the writer's, run once at load into atlases: colour RGBA8 (as a GPU's BC7 sampler returns it), the rest
  float16. Reading BC blocks inside the shading kernel (VRAM at the compressed size) is still to be measured on
  the 4090 for the hero scene.
- **The read:** bilinear, clamped half a texel inside the tile, in sRGB as the tiles were fitted (3.7 dB better than
  filtering in linear light on the FR2 bench); facing = the main axis of the smooth field normal. A missing tile
  falls back to the nearest of the 26 neighbour bricks' tiles of that facing, then the second facing's, then the
  material (the U1 reader uses the same order, then the coarser level).
- **Normal tiles** shade with x T + y B + z n, T = the facing's first in-tile axis made normal to n, B = n x T; the
  result is bent toward the geometric normal just enough that its mirror reflection stays above the surface (no black
  rims at grazing views), new rays leave from the geometric side, and a diffuse bounce under the surface ends.
- **Spectral:** each colour texel gets its own Jakob-Hanika spectrum at load (each distinct colour uplifted once);
  a hit blends the texels' spectra and adds the difference between the sRGB and the linear-light read as three
  uplifted primaries, so a spectral render's colour equals the RGB render's.
- **Real-time:** the cache path reads the tiles where it shades (`surface_diffuse`); field cache entries are FR4.
- `python -m orrunrender.bench.field_materials seams out` measures seams and filtering against an analytic material
  baked into the U0 objects by the stand-in bake (`field_tiles.bake`, the U1 least-squares method).

Measured (U0 hard and smooth objects, r = 8 at texel = cell, 40k probe rays, analytic colour and engraved normals):

| Facing pick | Bake | Colour PSNR (hard / smooth) | Normal p99 deg (hard / smooth) |
|---|---|---:|---:|
| **hard pick (default)** | one facing a sample | **33.99 / 34.35** | **7.27 / 5.87** |
| blend from q = 0.8 | one facing a sample | 33.99 / 33.40 | 7.27 / 6.78 |
| blend from q = 0.7 | both facings past q = 0.85 | 33.99 / 34.18 | 7.27 / 5.86 |

- A blend near 45 degrees only pays if the bake also writes both facings there, and then it ties the hard pick
  (within 0.1 dB), so the hard pick stays and the U1 bake stays one facing a sample.
- The renderer's reads equal the U1 store's own (`BrickStore.sample`) to float precision on the U1 golden store
  wherever the main facing has a tile near (97% of surface points); the rest follow the fallback order above, which
  U1 adopted after measuring it 7 to 9 dB better than the coarser level on SciFi Helmet.
- GPU reads equal the CPU reference (`field_tiles.read`) to 0.002 in colour and 0.2 degrees in normals; a ball whose
  tiles hold one colour, roughness and metal renders like the ball whose material holds them (path traced, spectral
  and cached).

## What FR8 adds: hair as strands, curves the tracer hits directly

`Scene.add_strands(strands.Strands(points, counts, widths, hair))` adds round fibres along cubic Catmull-Rom curves
(the hair tool's own export: `strands.read_hair_usda` reads its `BasisCurves`, widths per point, melanin and
redness per curve) or straight polylines (`basis="linear"`). There is no hair-splat path any more: `Gaussians`
has no `hair` rows, `load_splats` leaves a store's hair block out, and a scene saved with hair splats loads with
each capsule as a straight two-point strand.

- **Geometry.** Each curve span is cut into round cones (the swept sphere between two end spheres, OptiX's linear
  swept spheres) whose ends lie on the curve with its radius there, so fibres taper and joints share their end
  spheres. The cut count per span comes from the exact bound on a cubic's distance from its chord, so the pieces
  stay within 5% of the fibre's own radius from the true curve (`strands.TOL`; `curve_error` checks it by dense
  sampling). Shading uses the curve's own tangent at the hit, interpolated across the piece.
- **Hits.** Closed-form (Quilez's round-cone intersection, side then end spheres), from a point first moved next to
  the piece: a 10 micron fibre seen from 5 cm keeps its hit within 1% of its radius in float32. Pieces sit in their
  own `wp.Bvh` (`StrandTree`, carried by the splat tree like the field), hit kind 4. Only entering hits count; a ray
  that leaves a fibre starts exactly on it (no offset) and skips hits inside the piece it left, because the Huang
  BSDF already carries light through the fibre. Shadow rays treat fibres as opaque, as Cycles does.
- **Same hair, same picture.** On straight fibres the strands render bit-identically to the old capsules (same
  geometry, same random numbers); the 800-strand groom matches the capsule render's mean within 0.01% and its pixels
  within the noise (1.3% RMS at 256 spp).
- **Ray offsets at finger scale.** `RAY_EPS` (0.1 mm) was larger than a vellus hair's height over the skin. Field hits
  now leave their surface at 0.05 of the instance's world cell (at most `RAY_EPS`; 12.5 microns on a 0.25 mm hero
  store) and ignore their own surface within half that, so skin sees the hairs lying on it and their shadows.
- **Vellus.** `strands.vellus(bricks, count, ...)` grows fine hairs on a field surface: roots spread over its surface
  cells and projected onto the zero of the field, 6 to 18 microns thick tapering to the tip, 0.6 to 1.8 mm long,
  leaving the skin at about 22 degrees and lying down along a flow direction with a slight curl, never under the skin.
  Bench scene `finger_macro`: the back of a finger at 0.25 mm cells in a 2 cm frame with 3,000 vellus hairs
  (138k pieces; a scene builder for the FR7 finger gate, not a Cycles bench scene: Cycles can't read bricks); skin
  is diffuse until FR6 brings subsurface on the field.
- **Tests** (`tests/test_strands.py`): round-cone hits, misses, starts inside and normals against marching the
  swept-sphere union; thin-fibre precision; the tessellation bound and joins; the hair tool's USD (fixture written
  by `orrunfx.hair.usd`, `tests/data/make_hair_usda.py`); a straight Catmull-Rom fibre against the same polyline;
  save/load and Cryptomatte names; vellus placement; and the finger macro shot changing where hairs lie.
- **Fibres thinner than a pixel.** Camera rays point-sample the true fibres, and the hair BSDF covers the rest:
  Huang's near-field model takes the pixel's footprint across the fibre (`hair_frame`'s coverage, footprint /
  radius) and integrates over the part of the fibre's width the pixel sees, which becomes the far-field (fur) lobe
  once the fibre is far below a pixel; later bounces always use the far field. That is the far-below-pixel
  stand-in: there is no separate LOD primitive.
- **Tried and dropped: geometric sub-pixel coverage.** Camera rays met pieces widened to half a pixel and took the
  fibre's light by its coverage, passing on otherwise (patch kept in project files,
  `orrun-fx/renderer/fr8/coverage-trial.patch`). On sparse fibres it matched point sampling in the mean and cut
  noise 45% against a dark sky, but it was 7-18% noisier against a bright wall, and review found it biased exactly
  where FR8 matters: a widened band sinks under the skin a vellus hair lies on (coverage lost at the root), and in
  dense hair overlapping bands pick the wrong fibre in front. Point sampling stays: it is exact. A dense far pelt
  as a fibre volume (one aggregate lobe per voxel) is the next step if a scene needs it.
- **Still open for FR8:** a true cubic intersector if the piece count gets heavy (a curly 16-segment head is about
  10 pieces a span at 5%).

## What FR6 adds: film mode (skin, fine relief, smoke and fire)

- **Skin and subsurface on field surfaces**: the random walk runs inside the field; skin tiles (`skin_epi`,
  `skin_derm`, f16 or BC6H) give each texel its own melanin, blood, epidermis and scatter.
- **Fine relief at hit time**: detail-recipe tiles (friction ridges, pores, Langer-line microrelief) displace the
  surface where a ray meets it (`recipe.py` is the CPU reference), so a 0.25 mm cell carries 0.01 mm detail.
  Relief finer than a pixel fades.
- **Volumes**: `Scene.add_volume(volume.pyro_volume(read_vdb(path), ambient))` renders a gas cache with Cycles'
  Principled Volume look (soot scatters, flame glows as a blackbody), unbiased (delta tracking, no step size),
  in RGB and spectral renders. EXR gets `VolumeDir` / `VolumeInd`.

## Film mode on Slang (`orrunrender.slang.FilmRenderer`)

The FR6 film path on hardware ray tracing (Vulkan ships, D3D12 compile-checked, lavapipe is the software
fallback): meshes, emissive triangles with the light tree, point/spot/area/sun lamps, Principled, the SSS walk on
meshes and fields, skin tiles, recipe relief, hero instances, volumes, light groups and spectral (hero wavelength)
mode. `orrunrender.slang.aov.render_layers` gives Blender's passes and Cryptomatte from it. It draws the same
sample streams as `render.py`, so with one seed the two give the same picture (tests/test_slang.py checks it on
lavapipe; `tools/slang/bench.py --only film` checks converged FLIP on the 4090).

- **One trace call site.** Shader compilers inline every call, so each `RayQuery` call site copies the whole
  brick walk. `scene.scene_query` runs the scene and each hero instance's bands and core as tasks of one loop
  with one query, and the film kernel is a state machine (path, light sample, SSS entry, SSS walk, Lambert
  probe) around it: 15 MB of SPIR-V became 1.9 MB, and lavapipe compiles it in about a minute instead of
  running out of memory. Keep it so: add a state, not a second call.
- **Features are compile-time variants** (`FEAT_SSS`, `FEAT_PASSES`, `FEAT_MAT`, `FEAT_LAMPS`, `FEAT_VOL`,
  `FEAT_SPEC`), built from the scene, so a plain scene does not pay for skin or volumes.
- **Lavapipe workarounds** (both also safe on the 4090): light-tree walks use a uniform trip count (data-dependent
  loop exits crashed llvmpipe when lanes diverged), and triangle BLAS builds get compact vertex buffers.

## Neural texture tier (`textures="neural"`, `orrunrender.slang.ntc`)

A low-memory tier for the surface tiles. Full texel tiles stay the default (14 bytes a texel in VRAM). The neural
tier keeps colour, roughness + metal, occlusion and the normal of a store as neural texture compression, config E
of the 2026-12-15 tuning pass (project files `judges/2026-12-15/neural-bricks/NTC-TUNING.md`): three 4-bit latent
grids at 1/2, 1/4 and 1/8 of the tile resolution (4, 8 and 16 channels; 0.875 bytes a texel at r = 8) and one MLP
per store (28 features + 8 positional terms -> 96 -> 96 -> 8). It is for very large scenes, distant assets and film
scenes over the VRAM budget; it does not reach full-tile quality (on the helmet maps about 10 dB under full BC, and
well above half-resolution tiles).

- **Latents are tiles.** Each (brick, facing) tile has its own latent grids, read across brick borders from the
  neighbour's tile of the same facing exactly as the bilinear texel filter does (`field.slang` `ntc_prime`,
  `field_tiles.filter_taps`), so the decoded surface has no seams and there is no atlas.
- **The bake runs in Slang on the GPU** (`ntc_train.slang`: forward + backward per sample, a split-K GEMM for the
  weight gradients, Adam; 60k steps, cosine decay, quantisation noise, then MLP-only fine-tuning on the 4-bit
  latents). No PyTorch. Models are cached by content (`ORRUN_NTC_CACHE`, default the user cache folder).
- **One switch.** `SlangRenderer`/`FilmRenderer`/`SlangViewport(renderer_kw=...)`/`render_picture` take
  `textures="full" | "neural" | "auto"`. `auto` stays full under `texture_budget` (`ORRUN_TEXTURE_BUDGET_MB`,
  default 2048) and over it moves the largest stores with a cached model to neural; stores without one are listed
  in `ntc_wanted` for a background bake (`ntc.model_for`). Spectral film mode stays on texel tiles (its per-texel
  spectra are uplifted from them).
- **No cost when off.** The decoder sits behind the link-time constant `NTC_MODE` in `field.slang` (0 off, 1 plain
  loops, 2 cooperative vectors on tensor cores); a renderer with neural stores links a module exporting it
  (`SlangRenderer.load_program` / `link`), every other program folds it away.
- **Checks.** `tests/test_ntc.py` (lavapipe): the GPU decoder and the trainer against the numpy reference
  (`ntc.decode_reference`), `nb_tile` against the neighbour table, memory freed, renders and the viewport close to
  full tiles. `tools/slang/bench.py --only ntc` (4090): a full bake of a ~5,000-brick store carrying the SciFi
  Helmet's maps, quality against half-resolution tiles, FLIP against full tiles (FR1 core and film), 1080p speed.

## OpenPBR materials (materials phase A, `orrunrender.openpbr`)

The material model is OpenPBR Surface 1.1.2 (Academy Software Foundation, Apache-2.0). `openpbr.OpenPBR` holds every
input of the spec with its default; `to_material` / `from_material` map it onto the renderer's `Principled` (whose
names stay Blender's), and `read_mtlx` / `write_mtlx` read and write `open_pbr_surface` MaterialX documents (the
spec's 85 example materials, `tests/data/openpbr/`, read, map and round-trip). The lobes the Cycles-style node did
not have are now in `slang/principled.slang`, each checked against a reference:

- **Specular anisotropy** (`specular_roughness_anisotropy`, `coat_roughness_anisotropy`): anisotropic GGX with
  OpenPBR's alpha mapping (at = r^2 sqrt(2 / (1 + (1 - a)^2)), ab = (1 - a) at); the tangent is the material's
  `anisotropy_axis` projected on the surface (fields have no UVs). Energy tables at the rms alpha; furnace within
  0.5% (anisotropic glass 0.8%).
- **Diffuse roughness** (`base_diffuse_roughness`): energy-preserving Oren-Nayar (EON, Portsmouth et al. 2025) with
  its multiple-scattering term; white furnace within 0.5%.
- **Thin film** (`thin_film_weight/thickness/ior`): spectral film mode uses the exact Airy reflectance per
  wavelength (s and p, complex amplitudes, metals through their F82 edge tint); RGB mode Belcour-Barla 2017's
  spectral integration. Both against a numpy reference: spectral to 1e-4, RGB mean 0.002.
- **Dispersion** (`transmission_dispersion_scale/abbe_number`): Cauchy from the Abbe number at the hero
  wavelength; a dispersive refraction keeps the hero lane only (x4), so energy stays (spectral furnace within 2%).
- **Coat darkening** (`coat_darkening`) and **coat roughening** of the base, as the spec's formulas.

Store tiles can drive the inputs the 8-bit base tiles don't carry: `emission` and `openpbr_mask` (opacity, coat
weight, height) are float channels (`field_tiles.PHYSICAL`, docs/UNIFIED_FIELD.md "OpenPBR extras") that film mode
reads in RGB and spectral (`tests/test_openpbr_tiles.py`). Export to other tools is `orrunfx.unified.texture_export`
(glTF with KHR_materials_*, USD, MaterialX OpenPBR).

## FR7: the hero gate and the finger macro gate (`orrunrender.bench.fr7`)

The last gates before rc.1 (docs/handoff/PRE_RELEASE.md 2.7). Each part is checked against an independent renderer
running the same physics, so a gap is a renderer bug rather than a model choice (owner's pick, Dec 17):

- **Hero:** Khronos glTF sample props (SciFi Helmet, Antique Camera, Corset, Avocado; test inputs fetched into a
  cache, never shipped) imported as U1 stores and rendered in film mode, against Cycles rendering their meshes and
  textures in the FR2 studio (`bench.field_reference`): FLIP over the frame and the edge mask within 0.03 of
  Cycles' own noise floor, and the edge-speck check. All props in one scene must leave 8 GB of a 24 GB card free.
- **Finger skin:** the finger capsule with biophysical skin (index-matched boundary) in spectral film mode, against
  Mitsuba 3's volumetric path tracer on the same coefficients with the epidermis as a real 60 um layer (an offset
  mesh) instead of our thin-layer transmittance: per region (lit, terminator, shadow, silhouette) FLIP <= 0.03 and
  the CIEDE2000 of the region's mean colour <= 1.
- **Finger hair:** the vellus hairs against Cycles' Principled Hair with the Huang model (ours; Mitsuba's is
  Chiang's), same curves and pigment, within 0.03 of Cycles' noise floor over the hairs. Film mode only counts.
- **Photos:** texture statistics of the renders beside three free macro photos of skin, for the judges (no scale
  or grey card, so never a pass/fail).

`python -m orrunrender.bench.fr7 OUT` runs it (`--quick` for a lavapipe smoke run); on the 4090 it is
`slang-render` with `only=fr7`, weekly on Obelisk (a regression check, not an rc.1 blocker), which posts the stills to the "Look check: fr7" issue and the
owner's blind A/B page (`orrunrender.bench.fr7_ab`: each shot's two pictures in a seeded random order, the reveal
and tally after the last answer) as a release asset beside them.

## Use

    pip install -e "experimental/orrun-render[dev,bench]"     # bench extra: bpy 5.3 needs Python 3.13
    orrunrender cornell --spp 1024 --res 256 --out cornell    # cornell.png + cornell.npy
    orrunrender hybrid --spp 256 --passes --out shot           # shot.exr: Blender passes + Cryptomatte
    orrunrender-bench --res 256 --ref-spp 4096 --seconds 10 --device cuda:0 --out bench-out
    cd experimental/orrun-render && python -m pytest -q       # ORRUNRENDER_GPU=1 runs them on CUDA

On a GPU, run the benchmark from the Actions tab (`renderer-bench`) or label a pull request
`renderer-bench`: it uses the local 4090 when idle, else a RunPod 4090.

## Findings so far

- **Splat skin scatters like the mesh it stands for.** At 8000 surfels a subsurface surfel sphere matches
  the mesh sphere within 0.3%, 0.2% and 2.4% (R, G, B) in a white sky (CPU, 1024 spp). Cycles, given the
  same surfels as disc meshes with its Random Walk subsurface, is off by mean CIEDE2000 8.3 on the B4 skin
  (ours 3.5, the same as our own mesh at that low sample count; CPU, 48 px, 256 spp).

- **Tungsten light shows what spectral rendering buys.** On the colour chart under a 2856 K blackbody,
  Orrun Render's spectral mode is within mean CIEDE2000 0.24 of Mitsuba 3, while RGB rendering, in both
  Cycles and our own RGB mode, is off by 2.9 on average and 8.75 on the worst patch (CPU, 96x64). Under
  daylight all three stay below 0.4.

- On the CPU at 64x64 and 2048 spp, Orrun Render and Cycles 5.3 agree to 0.16% brightness on the Cornell
  box and 0.15% (FLIP 0.017) on the splat-and-mesh room.
- **Cycles counts exactly coplanar, overlapping transparent faces only once.** A 5x5 sheet of overlapping
  60%-opacity discs in one plane let through 0.43 of the light in Cycles instead of the correct 0.08
  (Orrun Render: 0.080). With every disc at its own depth, Cycles agrees (0.078). Benchmark scenes keep
  surfels off a shared plane for this reason.
