# STATE as of 2026-12-18 03:45 UTC (main 8c6fd9e)

> **STALE (written 2026-12-18).** Motion blur, scene composition and film v2/v3 have since merged; the grown-body path in section 1 stopped on 2026-12-20 (base-mesh import instead); the feature freeze lifted 2026-12-20. Live truth: open PRs and `git log`, and the project memory notes. Do not plan from this file without checking them.

Companion to [START_HERE.md](START_HERE.md). Live truth: `gh api "repos/ArcNyteCreations/orrun-fx/pulls?state=open"`
and `git log`. Merged detail lives in `git log`/CHANGES.md and is not repeated here. "Note: x" = a project-memory
note named x (design, branch, gotchas); see section 5 for export.

## 1. Critical path to rc.1 (all must be green on ONE commit, incl. 4090 gates)

Remaining `PRE_RELEASE.md` blockers beyond what has merged, in the order the owner set:
1. **Motion blur + OCIO** (Renderer thread, branch `claude/project-thread-tyfsto`, scene FORMAT 14). Pick: per-sample shutter time (pbrt-v4/Cycles model) on hardware RT; OCIO 2.6 wheel, ACES 2.0 CG config plus our AgX as an OCIO view (baked LUT); render primaries linear Rec.709; live viewport has no blur. Note: motion-blur-ocio.
2. **Scene composition + out-of-core hooks** (branch `claude/project-thread-p1fxt0`, FORMAT 13, merges before 14). Owner chose "USD core subset": sublayers, references, payloads, sparse overrides, time samples; USD mapping doc + .usda export; brick manifest v2 (per-chunk bounds/bytes/min-distance, index reader without chunk loads, resident/NONE rule). OUT: variants/inherits/specializes, USD import, actual paging. Note: scene-composition.
3. **Real finger gate** (not started; start a Characters thread, top model, when a slot frees): grown finger, photo-matched, vellus on the posed hand. Brief from `orrun-fx/judges/2026-12-18/roadmap/VERDICT.md`, Notes: grown-hand-film-look, grown-bodies-skin-field.
4. **FR7 gates** (hero props vs Cycles, finger skin vs Mitsuba, vellus vs Cycles Huang hair; FLIP thresholds in Note: fr7-gates). NOT an rc.1 blocker since Dec 18 (owner): weekly regression check (cron OFF since Dec 20: owner's no-GPU rule until film v2 lands; re-enable the Sunday 02:00 UTC line in slang-render.yml then); the look bar is the finger gate + head-skin judges. Gate code merged (PR 498, 508). Do NOT dispatch while the Obelisk queue is busy; use the cron. Owner's blind A/B page is the only hand check. Known: film mode must take strands (PR 500 merged hair+shells in film).
5. Slang/Vulkan renderer + viewport as the shipped path (Warp render retired, PRs 432/469; app integration 446/483 done). Windows lavapipe/no-GPU fallback: PR 496 open.
6. Then: licence audit/notices, clean-machine test (`CLEAN_MACHINE_TEST.md`), version/release job (Note: release), tag.

Other judge-recommended items (decided = rc.1 only where listed above): viewport all-features budget test + upscaler; one cloth solver (VBD+OGC); FLIP on the MPM grid; sim->render shared GPU memory; sim bricks registered in the Rust core; town bench; plugin API; Windows film split passes. Sims items undecided.

## 2. Open PRs/branches (2026-12-18)

| PR | Branch | What | State |
|---|---|---|---|
| 520 | wia5k3 | Paint on bricks P1 (brick texels, Slang paint stack, masks, commands) | open; paint P2-P4 are scope creep, stop after P1 |
| 512 | 1r2x6v | Smoke phase C flow maps (opt-in) | open |
| 496 | u2isbw | Pictures + Vulkan viewport on bundled lavapipe | open |
| 490 | x0ibpl | Snow on Cam-Clay + look | open; no more snow look rounds |
| 453 | vtbbml | Characters P1: hands grown from anatomy + C3 posing | open; owner reviews shots |
| 375 | hands-on-judges | judge harness drives real app on GPU | open |
| 324 | dependabot | actions bumps | open |
Unmerged working branches (no PR yet): tyfsto (motion blur/OCIO), p1fxt0 (scene composition), x8jvba (neural texture tier, starts after Slang FR1/FR2 in product; brief `judges/2026-12-15/neural-bricks/NTC-TUNING.md`).
Max 3 working threads at once. When one finishes, start the next from the list in section 1.

## 3. Tracks (one line each; detail in the note)

- **Renderer (Slang, Orrun Render)**: FR1 core, film mode, viewport, hair/posed bodies, meshes+lamps in real-time core (PR 510), HDRI+DoF, finals in the app (PR 503), surface textures. Notes: slang-fr1-port, slang-film, slang-viewport, film-hair-shells, rt-meshes-lamps, film-hdri-dof, finals-in-app, surface-textures-app, film-speed (OIDN denoiser, Windows slicing), renderer-field (brick read contract).
- **Unified field / bricks**: U1+U2 merged; Rust brick core phases 1-3 merged (Notes: unified-field, rust-brick-core, edge-cells, viewport-bricks). U3 needs the owner's go.
- **Modelling**: Edit/Sculpt/Rig (Notes: hands-on-modeling, modeling-m2, modeling-m3, sculpt-bricks, rigging-r2b, field-modeling-f6). Owner reviews real-app shots before PRs merge.
- **Node networks**: N1-N6 plan, N1-N3 merged; Qt node editor stays; "GPU node canvas" UI decision card was pending (Notes: node-networks, node-editor-scale, node-look-panel).
- **Characters (grown bodies)**: bones->tissue->skin store, four-person MRI hand skin, film look rounds (Notes: grown-bodies, grown-bodies-mri, grown-bodies-skin-field, grown-bodies-bent-poses, grown-hand-film-look, characters-bricks).
- **Sims on Slang simkit** (moving off Warp/Newton): MPM (sand/snow/mud), smoke/fire as volume with flow maps, cloth (NeDO vs VBD test). Notes: sims-off-warp, simkit-phase0, sims-mpm, sims-snow, sims-gas-volume, sims-gas-flow-maps, sims-look-rules, cloth-nedo-vs-vbd, hair-cloth.
- **Paint on bricks**: P1 only for now (Note: paint-on-bricks). AI-via-MCP drive is post-rc.1 ("AI can drive the app": MCP over the command layer, render-and-look loop, safe undo; first assess how well an AI drives it now).
- **UI**: Gamma/Stage UI merged (Notes: gamma-build, gamma-qt-reskin, gamma-view-modes). Open owner question: "no manual save, history ribbon" as app-wide work.
- **CI/Release**: Notes: ci-tiers, ci-supply-chain, green-main, speed-vs-testing-round (don't skip tests), release, org-move-merge-queue (ruleset "main merge queue"), pr-shepherd (how to open/queue/unstick PRs), moonhome-runner, ui-monkey-main, crash-safety.

## 4. Pending owner calls

- Slang UI card (Qt shell + GPU node canvas): ask the owner whether it was decided.
- Sims items from the roadmap round; U3; whether judges weigh in on modelling/rigging mockups and first field renders with materials.
- RunPod credit (out); more only with owner OK.
- Rust audit (2026-12-21, research only): [../audit/RUST_AUDIT.md](../audit/RUST_AUDIT.md). Owner call pending: drop the numpy twins and make Rust the only path for speed kernels (D1); then build the mesh-topology kernel first.
- Hosted-job bottleneck: re-measure only if CI waits grow; propose paid runners only then.

## 5. Memory export and prune list (NOT executed; needs owner OK)

Handoff gap: the ~65 design notes named above live only in project memory. Follow-up (one PR): export each to `docs/handoff/memory/<name>.md` verbatim, then prune.
Proposed prune from MEMORY.md PENDING (merged/stale, history is in git): PR 320/349 relay items, Rust phase 3 thread started line, hosted-jobs ticket line, "owner added $15 to RunPod" line, Windows TDR PR 487 line, "approved clearing stale Obelisk runs" line, the 08:07 Slang plan sequencing (done).
Candidates to archive (merged, no longer steering): gamma-build, gamma-view-modes, solid-view-cuts, review-2026-12-13, design-round-2026-12-13, pr-flow-metrics, slang-measure, shipped-kernels, green-main, org-move-merge-queue (keep one line in START_HERE), modeling-m2/m3, field-modeling-f6.
Shared folder `orrun-fx/`: film2-film17 render rounds under `orrun-fx/characters/grown/anny/` are archivable except the newest (film17) + JUDGES.md files; keep `orrun-fx/characters/reference-photos.md`, `judges/2026-12-18/roadmap/`.
