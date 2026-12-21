---
name: sims-boxless
description: Boxless sparse domains research and P0/B2a phases; outcome in sims-cache-boxless
---
Status: partly merged (P0 and B2a; rest moved into sims-cache-boxless, 2026-12-19)
- Pick: one shared simkit sparse block hash (int64 keys, sorted-slot deterministic alloc, preflight/grow, neighbour cache) for MPM (4^3), gas (8^3, p=0 halo >=2 tiles, hash multigrid) and liquid. Walls = colliders, kill height + budgets.
- Review finding: real gas cost is host `sealed_pockets` + map upload, not the kernel map. Order: P0 host fixes (PR 561, merged) -> B2a hash index (PR 565, merged 2026-12-19, bit-identical gate `python -m orrunfx.gas.index_gate`, GPU twin run on one GPU) -> B2b no box -> B1 MPM.
- B2b and B1 went into the "cache + boxless" PR (see sims-cache-boxless).
- Gotcha: `HostTiles._leaf_get` reads `_leaf[-1]` for blocks with `_top=-1`: use `slots_of`.
