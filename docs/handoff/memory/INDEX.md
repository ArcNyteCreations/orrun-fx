# Memory notes index (condensed 2026-12-21)

One file per subject, each at most ~1.5 KB, condensed from the owner's project memory so a fresh agent needs no chat.
Where a note and START_HERE/STATE disagree, START_HERE/STATE win. Notes marked superseded keep only lessons.
Notes on merged work that were folded into [../ARCHIVE.md](../ARCHIVE.md) or dropped as obsolete history are not
listed (e.g. sims-off-warp, pr-flow-metrics, green-main, shipped-kernels, slang-measure, solid-view-cuts, gamma-view-modes).

| Note | Status | When to read |
|---|---|---|
| [ai-code-mode](ai-code-mode.md) | merged (PRs 525, 535); bench on HOLD (20 | Read for AI code mode (run_script MCP) state and the bench hold |
| [body-pivot-research](body-pivot-research.md) | open research (2026-12-20) | Read for body-data licensing rules and how top tools get real bodies |
| [breast-tissue](breast-tissue.md) | open spec, not built (2026-12-21) | Read before building flesh/breast tissue or cloth-to-flesh coupling |
| [characters-bricks](characters-bricks.md) | merged C0-C2 (PRs 307, 403, 430); C3 fol | Read for the character-on-bricks plan C0-C3 and its hard-won lessons |
| [ci-main-green](ci-main-green.md) | PR 569 merged (2026-12-20); cuts on a fo | CI ownership, 4090 test-death root cause, test-volume cuts |
| [ci-supply-chain](ci-supply-chain.md) | standing rules (since PR 316, 2026-12-14 | Rules for workflows, deps, pinned actions, ty ratchet, Rust toolchain |
| [ci-tiers](ci-tiers.md) | merged (PR 372, 2026-12-14); later cuts  | CI test tiers, generated changes log, shards, merge-queue config |
| [cloth-as-field](cloth-as-field.md) | parked (owner HOLD 2026-12-21 15:35 UTC; | Should cloth be a field/brick model: verdict, HOLD item |
| [cloth-lineup](cloth-lineup.md) | decided (2026-12-21); implemented by uni | Cloth solver lineup decision (ZOZO / VBD / NeDO) and cloth-flesh interface |
| [cloth-nedo-vs-vbd](cloth-nedo-vs-vbd.md) | merged (PRs 457, 458, 2026-12-15); lineu | NeDO learned cloth as preview backend over VBD: results and rules |
| [crash-safety](crash-safety.md) | merged (PR 363, 2026-12-14) | Sim-in-own-process default, geo/autosave threads, kill test status |
| [data-fitted-humans](data-fitted-humans.md) | partly merged/superseded by import-base  | Read for data-fitted skin methods (NIST spectra, relief stats) and licences |
| [design-round-2026-12-13](design-round-2026-12-13.md) | decided and adopted (design bible approv | UI design decisions from the Gamma design round (owner-fixed choices) |
| [edge-cells](edge-cells.md) | merged (PR 449, 2026-12-15) | Read before touching find_edges or crease readers |
| [field-modeling-f6](field-modeling-f6.md) | merged (PR 408, 2026-12-15) | Read for the F6 quad remesher gate and F6b follow-up |
| [film-hair-shells](film-hair-shells.md) | merged (PR 500, 2026-12-18) | Read for hair strands and posed-body shells in film mode |
| [film-hdri-dof](film-hdri-dof.md) | merged (PR 509, 2026-12-17) | Read for film HDRI world lighting, thin-lens DoF, skin sheen lobe |
| [film-profile](film-profile.md) | merged (PR 589, 2026-12-21); speed work  | Read for Nsight GPU Trace findings and the stop-speed-work ruling |
| [film-speed](film-speed.md) | merged (PRs 491-497, 2026-12-17); speed  | Read for the film denoiser (OIDN), preview worker and relief-cost findings |
| [film-tdr](film-tdr.md) | merged (PR 570, 2026-12-20); superseded  | Read for Windows GPU-loss on second film render and lavapipe crash lead |
| [film-v2](film-v2.md) | merged (PRs 576, 578; 2026-12-20/21) | Read for film v2/v3 renderer speed work, what failed, and owner rules |
| [finals-in-app](finals-in-app.md) | merged (PR 503, 2026-12-17) | Read for how final renders (Orrun Render) are wired into the app |
| [fr7-gates](fr7-gates.md) | merged (PRs 498, 508, 531, 532, 574); we | Read for FR7 hero/finger gates, nightly cron status, and rc.1 scope ruling |
| [fr7-grown-finger](fr7-grown-finger.md) | parked (owner stopped finger work 2026-1 | Read for FR7 finger gate state and GPU dispatch rules |
| [free-body-data](free-body-data.md) | open rules (2026-12-19) | Read before adding any human body or anatomy data source |
| [gamma-build](gamma-build.md) | merged (PRs 333, 340, 356, 358, 359, 424 | Read for Gamma UI phases 1-7 decisions and testing gotchas |
| [grown-bodies-bent-poses](grown-bodies-bent-poses.md) | superseded (2026-12-16); results merged  | Read for how bones were fitted in bent-hand MRI scans and why it failed to give  |
| [grown-bodies-mri](grown-bodies-mri.md) | superseded (2026-12-15); hand field merg | Read before reusing the USC hand MRI pipeline or SAM 2 bone tracing |
| [grown-bodies-skin-field](grown-bodies-skin-field.md) | superseded by import-base (2026-12-16);  | Read for hand skin-field lessons (film look, nail faults, TDR) |
| [grown-bodies](grown-bodies.md) | superseded by import-base (2026-12-20) | Read for why the grown-from-anatomy body path was dropped and what data it used |
| [grown-hand-film-look](grown-hand-film-look.md) | superseded; parked by owner 2026-12-19 ( | Read for hand film-look findings (skin colour, nails, render pitfalls) |
| [grown-skeleton-p2](grown-skeleton-p2.md) | superseded by import-base; built, PR owe | Read for grown-skeleton data sources and heritability references |
| [grown-tissue-p3](grown-tissue-p3.md) | superseded; owner hard pivot 2026-12-20 | Read for why grown-body detail work stopped and the licence limits |
| [hair-cloth](hair-cloth.md) | merged (PR 369, 2026-12-14) | Hood-over-hair fix (hair volume shell) and ZOZO vs VBD cost notes |
| [hand-relief-mottle](hand-relief-mottle.md) | parked (2026-12-18) | Read for hand relief/mottling fit findings and photo-ROI gotchas |
| [hands-on-modeling](hands-on-modeling.md) | merged M0 (350), M1 (364), R1 (367), R2a | Read for modeling/rig track decisions M0-R2a and open owner wishes |
| [import-base](import-base.md) | open (2026-12-21); PR 585 merged, phase  | Read before touching character import, skin look tests or rig attach |
| [lighting](lighting.md) | merged (PR 587, 2026-12-21) | Read for lighting presets, lamps, sky, fog and god rays |
| [modeling-build](modeling-build.md) | merged (PR 592, 2026-12-21) | Read for modeling build PR 592 follow-ups and known gaps |
| [modeling-m2](modeling-m2.md) | merged (PR 434, 2026-12-15) | Read for why poly cages are optional (M2) and edit-mode gotchas |
| [modeling-m3](modeling-m3.md) | merged (PR 455, 2026-12-15) | Read for character sculpt (M3) design decisions |
| [moonhome-runner](moonhome-runner.md) | merged (PRs 516, 518, 519; 2026-12-17) | MoonHome (RTX 4080) GPU runner: labels, setup, pinning rules |
| [motion-blur-ocio](motion-blur-ocio.md) | merged (PR 526, 2026-12-19) | Read for motion blur and OCIO colour design and gotchas |
| [neural-bricks](neural-bricks.md) | parked (decision 2026-12-15; branch x8jv | Read for why neural SDF shape codes are parked |
| [neural-textures](neural-textures.md) | merged (PRs 470, 475, 479, 480; 2026-12- | Read for NTC low-memory texture tier design and Windows gotchas |
| [node-networks](node-networks.md) | merged N1-N5 (PRs 349, 353, 352, 371, 41 | Read for node graph track N1-N5, node look, and editor scale decisions |
| [org-move-merge-queue](org-move-merge-queue.md) | done (2026-12-14) | Repo org move and merge-queue rules; owner declined repo-setting asks |
| [owner-working-style](owner-working-style.md) | standing (2026-12-20/21) | How the owner wants work sized, reported and asked; read before planning |
| [paint-on-bricks](paint-on-bricks.md) | P1 merged (PR 504 OpenPBR phase A, PR 52 | Read for the paint-on-bricks plan, PRs 504/520 and next phase |
| [pipeline-readiness-review](pipeline-readiness-review.md) | review only, no owner decisions (2026-12 | Studio-pipeline readiness review: scores, top missing items |
| [pr-shepherd](pr-shepherd.md) | standing playbook (shepherd thread stopp | Playbook for opening/queueing/unsticking PRs on the org repo; CI gotchas |
| [prerelease-roadmap](prerelease-roadmap.md) | open (rc.1 not tagged; decisions of 2026 | Read for rc.1 scope decisions and owner priorities |
| [real-head-check](real-head-check.md) | closed (2026-12-18); handed to the skin- | Read for the real scanned-head skin feasibility check and its verdict |
| [release](release.md) | merged (PRs 360, 416; 2026-12-15) | Read for version source, tag release flow, licensing decisions |
| [rendered-no-freeze](rendered-no-freeze.md) | merged (PR 543, 2026-12-19) | Read if the window freezes when opening the Rendered view |
| [renderer-field](renderer-field.md) | merged (FR0-FR4, FR6, FR8, FR9 merged; F | Read for renderer field phases FR0-FR9, brick contract and decisions |
| [repo-cleanup-2026-12-21](repo-cleanup-2026-12-21.md) | merged (PR 583, 2026-12-21; owner "Appro | What the stale-tech cleanup removed and what remains |
| [review-2026-12-13](review-2026-12-13.md) | merged/closed (2026-12-13..14); backlog  | First deep review, Rust scope, later-item groups, repo-setting decisions |
| [rigging-foundation](rigging-foundation.md) | merged/auto-merge (PR 594, 2026-12-21) | Read before rigging/animation work; PR 594 state, gaps and a known bug |
| [rigging-r2b](rigging-r2b.md) | merged (PR 425, 2026-12-15) | Read for soft-weights rig design (R2b) and open gaps |
| [rigging-research](rigging-research.md) | parked; foundation partly built (2026-12 | Read for the rigging/animation gap list and licence flags |
| [roadmap-round-2026-12-18](roadmap-round-2026-12-18.md) | merged (blockers 1 and 2 done; finger ga | Read for the three rc.1 blockers added before format freeze |
| [rt-meshes-lamps](rt-meshes-lamps.md) | merged (PR 510, 2026-12-17) | Read for real-time core meshes, lamps, ReSTIR DI and skin SSS |
| [rust-brick-core](rust-brick-core.md) | merged (phases 1-4: PRs 409, 417, 422, 4 | Read for Rust brick core phases, twin tiers and BrickGen undo design |
| [scan-skin-import](scan-skin-import.md) | open, PR owed (branch 12haur, 2026-12-18 | Read for the scan-to-skin importer code map and open PR |
| [scene-composition](scene-composition.md) | merged (PR 524, 2026-12-18); rc.1 blocke | Read for scene format 13 composition (layers/refs/time) design |
| [scene-map](scene-map.md) | merged (PR 562, 2026-12-19) | Read for the Scene map and minimap UI design |
| [sculpt-bricks](sculpt-bricks.md) | merged (PR 456, 2026-12-15) | Read for Sculpt-on-Rust-bricks decisions and the welding brush wish |
| [simkit-phase0](simkit-phase0.md) | merged (2026-12-16; PRs 462, 468) | Why sims moved off Warp to Slang simkit; replay finding, gates, gotchas |
| [sims-boxless](sims-boxless.md) | partly merged (P0 and B2a; rest moved in | Boxless sparse domains research and P0/B2a phases; outcome in sims-cache-boxless |
| [sims-cache-boxless](sims-cache-boxless.md) | open (PR 595, auto-merge on, 2026-12-21) | Shared sim cache + boxless gas/MPM in one PR (595): flaws, gates, next |
| [sims-gas-flow-maps](sims-gas-flow-maps.md) | merged (PR 512, 2026-12-20) | Leapfrog Flow Maps for smoke on simkit: shipped opt-in, open stability work |
| [sims-gas-volume](sims-gas-volume.md) | merged (PR 507, 2026-12-17) | Smoke/fire as a volume on simkit: LES, plume gate, look, status |
| [sims-leads-2026-12-16](sims-leads-2026-12-16.md) | research done (2026-12-16); nothing adop | Verdicts on sim/tech leads researched 2026-12-16 (what not to adopt) |
| [sims-liquid](sims-liquid.md) | merged (PR 566, 2026-12-20; L1 only) | Liquid FLIP phase L1: pick, plan, gates, lessons, remaining L2-L5 |
| [sims-look-rules](sims-look-rules.md) | standing owner rules (2026-12-16/17) | Owner rules for sim look and sim process (research first); read before any sim w |
| [sims-mpm](sims-mpm.md) | merged (PR 467, 2026-12-16) | MPM Lite (sand/mud/jelly) on Slang: design, gates, lessons, look rule |
| [sims-seamless](sims-seamless.md) | plan approved (2026-12-21); PR 1 open, P | Plan to make all sims seamless: 3 PRs, picks, order, facts |
| [sims-snow](sims-snow.md) | merged (PR 490, 2026-12-19) | Snow on Cam-Clay MPM: model, gates, reality gate, open items |
| [skin-detail-grown](skin-detail-grown.md) | parked (2026-12-19); no PR | Read for face skin detail built on grown bodies (parked) |
| [skin-detail-scan](skin-detail-scan.md) | closed by owner 2026-12-19; ONE PR owed  | Read for scan-fit skin colour causes and the owed PR |
| [slang-film](slang-film.md) | merged (PRs 432, 469, 487; 2026-12-16) | Read before touching film mode (FilmRenderer) code or Warp removal history |
| [slang-fr1-port](slang-fr1-port.md) | merged (2026-12-19; PRs 423, 431, 446, 4 | Read for why the renderer is SlangPy on Vulkan and its gotchas |
| [slang-hair-bodies](slang-hair-bodies.md) | merged (PR 454, 2026-12-15) | Read for the Slang port of strands (FR8) and shell-posed bodies (FR9) |
| [slang-viewport](slang-viewport.md) | merged (PRs 443, 466, 484, 540; 2026-12- | Read before changing the Vulkan Qt viewport, GPU glass or overlays |
| [speed-vs-testing-round](speed-vs-testing-round.md) | merged (PRs 465, 472; 2026-12-16) | Judge verdict on skipping tests; ranked CI speed changes; queue gotchas |
| [stack-round-2026-12-15](stack-round-2026-12-15.md) | merged/decided (2026-12-15) | Read for language/tech-stack decisions (Python, Rust, Slang, Qt) |
| [surface-textures-app](surface-textures-app.md) | merged (PRs 477, 482, 488; 2026-12-16) | Read for textured imports (Field Import node), tiles/NTC in Rendered |
| [terrain-build](terrain-build.md) | merged (PR 590, 2026-12-21) | Read before extending the terrain generator (T0-T3b shipped) |
| [terrain-research](terrain-research.md) | merged as research; build done (see terr | Read for terrain design pick, licence cautions and owner calls |
| [texturing-research](texturing-research.md) | open (research done 2026-12-21; owner de | Read for texturing/paint gap list and AI texturing licence picks |
| [trellis2-test](trellis2-test.md) | merged (PR 577, 2026-12-20); parked as r | Read before reviving image-to-3D body generation (TRELLIS.2 test) |
| [ui-monkey-main](ui-monkey-main.md) | merged (PRs 428, 435, 452; 2026-12-15) | How to diagnose UI monkey hangs/failures; PR 428 cause |
| [ui-stage-review](ui-stage-review.md) | merged (PR 579, 2026-12-21) | Read for the Stage-with-benches UI bible and its follow-ups |
| [unified-field](unified-field.md) | merged U0-U2 (PRs 330, 354, 397) (2026-1 | Read for brick/field store decisions, budgets and naming |
| [unified-solid-solver](unified-solid-solver.md) | merged (PR 586, 2026-12-21 18:41 UTC) | Unified Slang cloth/solid solver (PR 586): method findings, gates, follow-ups |
| [unified-vision-review](unified-vision-review.md) | open (2026-12-19) | Read for app-vs-vision scores and the unbuilt scene Map spec |
| [viewport-bricks](viewport-bricks.md) | merged (PR 405, 2026-12-15); viewport la | Read for viewport-from-bricks decisions and software-GL rules |
