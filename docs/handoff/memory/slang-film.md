---
name: slang-film
description: Read before touching film mode (FilmRenderer) code or Warp removal history
---
Status: merged (PRs 432, 469, 487; 2026-12-16)
- FilmRenderer = FR6 on Slang: skin tiles, SSS walk, recipe relief, hero instances, volumes, AOV/EXR, lamps, spectral. Entry film.slang with feature variants via #define; helpers in spectral/sss/lights.slang; scene data only in SceneRes (res.slang).
- Key rule: drivers inline every call site, so keep ONE RayQuery/brick-walk call site (scene.scene_query); film kernel, SSS walk and band_march are state machines (15 MB -> 1.9 MB SPIR-V).
- Heavy film-only features in shared modules must be behind a link-time constant (`extern static const bool`, e.g. FIELD_RELIEF); without it FR1 pipeline build was 13x slower.
- Owner 2026-12-15: Warp removed except sims (PR 432/469). Warp goldens frozen in tests/data/warp_ref as oracles. Mesh queries: GPU simkit BVH > Rust MeshBvh > numpy.
- Gotchas: SlangPy keeps every Device alive until close() (~600 MB leak per renderer; renderer closes its device); triangle RayDesc.TMin is 0, move the origin (t_skip) to look past a hit; lavapipe crashes on diverged data-dependent loop exits and big shared-vertex BLAS; Windows TDR killed long single-submit renders (sliced, later superseded by film v2).
- Thin-walled glass (Principled.thin_walled) added for nail plate.
