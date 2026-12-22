---
name: neural-textures
description: Read for NTC low-memory texture tier design and Windows gotchas
---
Status: merged (PRs 470, 475, 479, 480; 2026-12-16)
- Design: latents = extra per-(brick,facing) tiles at r/2, r/4, r/8 (config E, 4-bit, H96, 2 hidden); one MLP per store decodes 8 channels; baked on GPU in Slang (no torch), cached by content hash; renderer textures=full|neural|auto; spectral film stays full. Behind link-time constant so off path is free. Code: slang/ntc.py, ntc*.slang, field.slang ntc_decode.
- Gates (4090): colour 43.8/47.2 dB (texel centres/between), normal 42.1/45.2, FLIP 0.040 close-up, 1.26x full ms/spp (coop), ~1 B/texel, bake ~141 s.
- Lessons: ONE decode call site only (inlined MLP at every tile_read gave DEVICE_LOST); train at random in-tile points (texel-centre-only training left a visible grid that PSNR hid): always look at close-up shots; show owner labelled side-by-sides with zoom.
- Windows: 16-spp dispatch > 2 s = TDR (render() times 1 spp and caps chunk to 0.25 s); D3D12 lacks coopVecMatMulAdd (spirv-only switch). Linux: flip_evaluator libgomp vs NVIDIA Vulkan TLS fight: GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384. Gate GPU work on Windows too.
- Follow-up: neural skin materials test.
