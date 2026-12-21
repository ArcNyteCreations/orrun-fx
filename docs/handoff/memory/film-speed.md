---
name: film-speed
description: Read for the film denoiser (OIDN), preview worker and relief-cost findings
---
Status: merged (PRs 491-497, 2026-12-17); speed work later STOPPED by owner (see film-profile)
- Owner: denoiser is important. Chosen OIDN (Apache-2.0, bundled; components.toml `oidn` 2.5.1, ORRUNFX_OIDN_DIR, orrunrender/oidn.py ctypes). Linux libs need the core .so preloaded. ORRUNFX_REQUIRE_OIDN makes the test fail on missing oidn in renderer-tests only.
- Profile of grown hand: relief walk was ~95% of cost; default now walks ridges+creases only, 0.73 -> 0.53 -> 0.495 s/spp, furrow contrast 1.000.
- DROPPED (do not re-propose): baked relief height map (no gain), walk exit/2-step cuts: remaining 0.2 s/spp is real extra light paths from displaced skin.
- Progressive film preview = separate WORKER PROCESS (SlangPy GIL stalls threads); pipe framing MAGIC+len+CRC32 (Windows native code writes stdout). Warm-up at start with shader cache: cold 42 s -> ~21 s; denoise guides (albedo/normal) folded into film kernel: restart 4.7 s.
- Windows slicing default 500 ms budget, 2 queued.
- Gotcha: a helper fn writing g_guide crashed lavapipe compile; inline writes.
- Open idea (not approved): hair/posed bodies in film preview (later done, see film-hair-shells).
