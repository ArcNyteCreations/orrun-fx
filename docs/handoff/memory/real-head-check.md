---
name: real-head-check
description: Read for the real scanned-head skin feasibility check and its verdict
---
Status: closed (2026-12-18); handed to the skin-detail thread
- Question: is the photoreal risk in the renderer or in growing bodies? Verdict (judges, 2026-12-18): renderer is NOT the blocker; faults are assets/import. Scan rows scored 6-7.5/10, bio-fit rows 3-4.5.
- Script: experimental/orrun-render/tools/slang/head_check.py (glTF/OBJ -> part_store + bake_tiles, skin_epi/skin_derm fitted per sample to scan colour, film). Plan docs/plans/real-head-check.md, skin-match-scan.md.
- Findings: AgX greys skin (Lab a* 10.7 -> ~4), so also write a standard-view image. ROOT CAUSE of "waxy bio": material skin=+bsdf=Principled with subsurface=0 made film skip the skin walk and tiles (workaround subsurface=1.0; renderer fix needed: sssw=1 when skb.z>0; pod_grown_hand_film.py had the same bug). Slow import = no orrunfx_core wheel (numpy twins 265 s vs 3 s Rust).
- GOTCHA: UVs flipped for some scans (glb needs 1-v; OBJ check per scan). Verify UV orientation with a UV raster BEFORE any GPU run. Subsurface radius is in scene units (m), not mm.
- Next fixes: bio rows keep scan detail (hair/lips/stubble, roughness variance), smooth low-poly scans, eyes/lashes.
- Scan assets were free/third-party and owner-supplied; they are not in the repo.
