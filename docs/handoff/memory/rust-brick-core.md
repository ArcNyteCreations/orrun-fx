---
name: rust-brick-core
description: Read for Rust brick core phases, twin tiers and BrickGen undo design
---
Status: merged (phases 1-4: PRs 409, 417, 422, 499; 2026-12-15..17)
- Phase 1: sdf.rs, bricks.rs, mesh.rs (BVH exact mesh distance, pseudonormal sign), layout spec docs/BRICK_LAYOUT.md. Phase 2: edges.rs, tiles.rs (tile_lsq CLOSE). Phase 3: BrickGen (gen.rs + unified/gen.py twin, same bits), chunks key>>9, sha256 hash, copy-on-write undo, Scene.bricks (format 9), docs/BRICK_EDITS.md, genstore.py. Phase 4: tile raster/fit/dilate/BC encode in Rust; helmet import 815 s -> 86 s.
- Twin tiers: sdf_eval and BC7/BC4/BC5 encoders are CLOSE (not bit-identical); everything else same bits (numpy twins use fixed-order sums _dot3/_seq_sum).
- Design: scenes reference stores by content hash + format migration; undo charges each generation once at oldest holder. Rust core also owns brick data for GPU rebuild after driver crash. API = bytes + dirty list + generation.
- Left (phase 5): materials.facing_normals (~11 s numpy), _tiles_from_finer scatter. Sculpt UI still uses analytic fields (M3 replay), moving to BrickGen is separate work.
- Gotcha: without orrunfx_core the numpy twins are 80x slower (silent fallback); build via maturin. Env: uv sync --all-extras, uv pip install -e packages/splatchar --no-deps, maturin develop.
