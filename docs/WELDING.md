# Welding: weld beads, spot welds and heat tint on fields

Built in the modeling build (docs/plans/modeling-build.md, part E; owner wish 2026-12-16: welds are everywhere in
real mechanisms but rare in 3D tools). Code: `splatchar/model/weld.py` (the bead's distance field),
`src/orrunfx/fields/weld.py` (seam finding, presets, spatter, tint), `core/weld_nodes.py`,
`fields/weld_commands.py`. Tests: `tests/unified/test_welds.py`.

## Nodes

- **Field Weld Bead** (inputs a, b): finds the seam where the two parts meet (near the `near` point, concave edges
  only), and lays a fillet bead along it: `process` mig, tig or stick (presets below), `leg` size, `convexity`
  (-1 = the preset's share of the face width, clamped to the AWS D1.1 limit), ripple `pitch` and height
  (`ripple`, 0 = preset; crescent ripples), an end `crater`, `spatter` drops (-1 = preset, `seed`), and `join`
  (the bead unioned with both parts, or the bead alone).
- **Field Spot Weld**: resistance spot welds at `points` on two sheets of `thickness`: nugget `diameter` (0 = 5 x t)
  and the electrode dent `depth` (share of t).
- **`weld_heat_tint(node, seam, width, opacity)`**: five paint fill layers beside a weld, each masked by the seam's
  named edge, reaching out a shrinking share of `width`, in the stainless steel order (hottest nearest).

The bead stays a distance bound: the face is `(a + b - leg - lift) / (|grad a + grad b| (1 + slope))`, clamped to a
tube round the seam, so the Lipschitz bound holds (measured <= 1.05).

## Data and sources (research 2026-12-21)

| Quantity | Value | Source |
| --- | --- | --- |
| Fillet throat | 0.707 x leg | TWI Job Knowledge 068 |
| Fillet convexity max (AWS D1.1), face width W | W <= 8 mm: 2 mm; 8-25 mm: 3 mm; >= 25 mm: 5 mm | TWI 068 |
| Spot weld nugget | at least 5 x t (single sheet) | I-CAR |
| Globular spatter drop | 1.5-3 x wire diameter | CWB Group |
| Stainless heat tint order | light yellow 290 C, brown 390, magenta 450, blue 540, dark blue 600 | British Stainless Steel Association (via Wikipedia, "Heat coloring of metals") |

Numbers only; no images or text reused.

## Estimates (no published measurement found)

These are parameters, marked as estimates in the code; change them when better data turns up:

- Ripple pitch and height per process (MIG 1.0 / 0.15 mm, TIG 2.0 / 0.25 mm, stick 1.5 / 0.3 mm).
- The heat tint colours' sRGB values (only the names and order are sourced).
- Spot weld electrode dent depth (default 10 % of t); the sqrt(t) nugget rule from AWS D8.1M was not verified
  (paywalled) and disagrees with I-CAR's 5 x t above 1 mm.
- Spatter landing distances; thin-sheet (1-3 mm) bead sizes, toe angle and penetration per process.

Research notes with links: project files `orrun-fx/modeling/build/weld-data.md`.

## For agents

Group `welding` (docs/AGENTS.md): `weld_heat_tint`; the nodes are made with `create_node` like any other.
