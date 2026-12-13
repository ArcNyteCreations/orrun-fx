# Orrun Render: handoff after N9 (young cache + splat colour), 2026-12-13

PR 284 (ready, auto-merge squash, label renderer-bench). Branch claude/project-thread-d6yu5a. Gate measure unchanged (32 warm-up updates).

## Found
- Young cache dark: bounces arrive one update at a time; the running mean keeps early dark reads. CPU cornell cache-only image: -4% at 40 updates.
- Cornell settled cache +4% bright: all from the 5 mm lamp/ceiling gap (lamp 50 cm lower: +0.1%). Gap-straddling ceiling cells were lit at a point inside the gap.
- Hybrid sphere colour: the reference's overlapping opaque discs shade each other (splat sphere 41% darker than a mesh sphere). The cache lit discs from a point lifted over neighbours (PR 232): +22% grey, +7/+24/+28% orange.
- Reference bounce limit (8 vs 64) is only +0.6% on cornell.

## Changed (cache_update_kernel)
- Young paths: Renderer(young_cnt=8, YOUNG_DEPTH 4): trace on past entries with < 8 updates.
- View-weighted entries: Renderer(view_weighted=1): a point spread over the cell / opaque disc (op >= 0.99), weighted by transmittance toward the camera within a few cell/disc sizes (floor 1e-3); one point per update (2 = per ray). New CacheData.wt: moving average of the weight, entries = ratio of moving averages.
- Paths from opaque discs trace through the gap under an overlapping neighbour (layer).

## CPU 240x135 worst denoised moving FLIP N8 -> N9
cornell .135 -> .104 (.104/.103/.093; 4 view points per update gave .097/.098/.090), hybrid .128 -> .119 (.119/.097/.090), skin .077 -> .074, lamps .076.

## Failed / measured
- View weighting on the translucent sheet: sheet 10% dark (hence opaque only). Without layer paths it read +3-12% bright.
- Plain spread (one weight per update, mean of ratios): -15% on the sphere (hidden updates counted fully).

## Open
1. Hybrid sphere red still -12% (G/B ok): light trapped inside the orange shell / inter-layer, likely.
2. fps cost of the visibility ray + layer paths: see the PR 284 bench rows (N8 cache, view point per ray, rays 1).
3. Hybrid frame 0 still worst; translucent sheet unchanged from N8.
