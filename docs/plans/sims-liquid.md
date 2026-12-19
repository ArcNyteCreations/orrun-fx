# Sims: liquid (FLIP) on simkit

Thread "Sims: liquid simulation (FLIP)", started 2026-12-19. Status: brief, waits on the owner's go.

## Goal

Film-quality liquid (water first) on the Slang simkit, beside sand, snow and mud on the MPM grid, that looks
like water when rendered (refraction, absorption colour, spray, foam, bubbles, meniscus) and passes measured
gates. Target bar: Houdini FLIP + whitewater. Replaces the phase-1 SPH placeholder (`solvers/sph_fluid.py`,
Warp) through a new node version; old scenes keep the SPH node.

## Research (2026-12-19) and pick

What the docs already planned (ROADMAP phase 4, FEATURE_PARITY section 6, judge item "FLIP on the MPM grid"):
FLIP/APIC, then Adaptive Phase-Field-FLIP for spray and air, MSBG tiles for shots past 24 GB. A fresh check of
2024-2026 work says this still holds, with additions:

| Part | Pick | Why / source |
| --- | --- | --- |
| Core | Sparse FLIP/APIC on MAC faces in 4^3 blocks (MPM's claim/mark/args, fixed-point P2G), blocks found through a GPU hash table, not a dense table over a box | Judge item; reuses tested infra; APIC keeps angular momentum, FLIP blend keeps splashes lively |
| No domain box (owner 2026-12-19) | No Liquid Domain node and no box to size. Blocks exist only where liquid (plus a 1-block band) is; the grid follows the water anywhere. Ground, tanks and walls are ordinary colliders (the existing ground plane, box/mesh/field colliders). Air side of the surface is p = 0, so open space needs no walls. Cost scales with active blocks, not with the box around them (fixes the weak spot SPARSE_SOLVERS.md lists for gas: two far puddles cost the same as two near ones). Blocks of still water sleep and wake on contact, like the activity regions in PR 238/252. Optional kill height (default 100 m below the lowest collider) and a particle budget stop runaway spray | Owner: "get rid of the domain boxes" |
| Interface | Phase field from P2G weights (Braun, Bender, Thuerey, SIGGRAPH 2025, PF-FLIP): face coefficients straight from mass accumulators, no surface rebuild per step; escaped particles become spray | Best published large-scale FLIP; CPU-only, so the GPU port is ours. https://ge.in.tum.de/?p=3691 |
| Big steps (later) | Spatiotemporal FLIP (Braun et al., SIGGRAPH 2026): particles jittered in time, 2-8x faster at CFL up to 20 | Newest; one particle attribute, drops into the same P2G. CPU-only, no code. https://ge.in.tum.de/publications/spatiotemporal-flip/ |
| Pressure | Matrix-free multigrid-preconditioned CG on GPU (Cirrus AMGPCG, Wang/Sun/Zhu 2026, >70 M cells/s on a 4090) | https://arxiv.org/pdf/2604.18886 |
| Whitewater | Weta "Guided bubbles and wet foam" (Wretborn, Flynn, Stomakhin 2022) over Ihmsen 2012 diffuse particles | Nothing newer replaces it |
| Surface for render | Existing Yu-Turk anisotropic particle->SDF bricks (mpm_surface.slang), plus a volume check | Already in the renderer path |
| Water look | Dielectric IOR 1.333, Beer-Lambert absorption from measured pure-water coefficients (Pope & Fry 1997), foam/spray/bubbles as their own render classes | Sims look rule: render what it is |

Checked and not picked: HOME-FREE LBM (TOG 2025, GPU, great foam, but a separate grid pipeline; kept as foam
reference), flow-map / covector methods (no free-surface liquid version yet), PowerPIC (no film-scale code),
learned solvers (research scale).

## Scope, phase L1 (this PR)

- `simkit/shaders/flip.slang` + `orrunfx/flip/` core: free-surface water, APIC/FLIP blend, gravity, box/mesh/
  field colliders through the coupler (same interfaces as MPM), phase-field pressure (air p = 0 first),
  multigrid-PCG pressure (BUILT AS Jacobi-PCG fully on GPU; the multigrid preconditioner follows only if the 4090
  speed gate needs it), particle-count-preserving, checkpoint resume bit-identical.
- Liquid Body node v1 + Add > Water (no domain node, no box gizmo); liquid surface as SDF bricks; water shading (refraction, absorption).
- Spray: escaped particles as ballistic droplets with drag, re-absorbed on contact (PF-FLIP rule).
- Gates below, on lavapipe in CI; one 4090 shot run (pinned target=obelisk gpu=4090) for look + speed.

## Out of scope (later phases, one PR each)

- L2: foam and bubbles (Weta wet foam), two-phase air (PF-FLIP air particles), turbid water.
- L3: viscosity (honey, lava) and surface tension + contact angle (meniscus, drips).
- L4: coupling: sand/mud in water (MPM sediment), floating rigids two-way, cloth wetting, ST-FLIP big steps,
  adaptive resolution.
- L5: ocean spectrum, FLIP tank blending into ocean, shallow-water ripples, cache compression, MSBG-style tiles
  past 24 GB.
- Removing the SPH placeholder (after L4, with the Warp removal phase).

## Acceptance (automated, no hand tests)

1. Hydrostatic tank at rest: RMS speed < 1 % of sqrt(g h) after 2 s (was max speed: FLIP's surface jitter never
   gets there; see docs/LIQUID.md); pressure hydrostatic within 2 %.
2. Volume kept: liquid volume within 1 % over a 3 s dam break (particle count fixed, SDF volume checked).
3. Dam break front vs Martin & Moyce 1952 (square column): front position within 10 % for T < 2.5.
4. Dam-break wall pressure peak and time vs Lobovsky 2014 (arXiv:1308.0115) sensor 1 within 20 %.
5. Dam break with obstacle: gauge H2 height vs Kleefsman 2005 within 15 % (same case ST-FLIP reports). MOVED to L4:
   the gauge data is not reachable from the build machines; it comes with ST-FLIP.
6. Buoyancy: a box of density 500 floats at half depth within 5 % (coupler, through existing box colliders).
7. No box: a column dropped off a ledge onto a far ground collider 10 m away flows there with no domain set;
   active blocks stay within 2x the liquid's own block count (no dense table growth); two puddles 1 km apart cost within 10 % of two side by side.
8. Checkpoint resume bit-identical; repeat runs identical (fixed-point P2G).
9. Speed on the 4090: 1 M particles under 40 ms per substep (`check_speed`).
10. Look: render shot of a dam break and a glass pour shows refraction, absorption tint and spray; 2 judges,
   capped at 2 rounds (owner rule: no hand gate stalls).

Verify at the end with a fresh subagent against this file; report in the PR.
