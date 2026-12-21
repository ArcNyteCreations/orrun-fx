# STATE as of 2026-12-21 19:00 UTC (main 09bf638 plus PR 586 merged 18:41)

Companion to [START_HERE.md](START_HERE.md). Live truth: `gh api "repos/ArcNyteCreations/orrun-fx/pulls?state=open"` and
`git log`. Condensed design notes are in [memory/](memory/INDEX.md) (one file per subject; "Note: x" = `memory/x.md`).
Merged-work lessons are in [ARCHIVE.md](ARCHIVE.md). The previous STATE (2026-12-18) is in git history.
Plan for this refresh: [../plans/handoff-move.md](../plans/handoff-move.md). Stale-file proposal:
[CLEANUP_PROPOSAL.md](CLEANUP_PROPOSAL.md) (nothing deleted yet).

Rule (owner 2026-12-21): any work done in this project also updates this file and the bundle. Add or edit your
thread's row in section 2, put long detail in `memory/<name>.md`, and ask the handoff thread to regenerate the bundle
(`python scripts/handoff_bundle.py`; it writes the small index ORRUN_FX_HANDOFF.md and the full archive ORRUN_FX_HANDOFF_FULL.md).

## 1. Receiving project (the move)

The owner moves this work back to a friend's Claude project. Owner answers (2026-12-21): same repo
(`ArcNyteCreations/orrun-fx`), and the friend gets access to BOTH GPU runners (Obelisk RTX 4090, MoonHome RTX 4080)
and "all the other stuff"; they live next to each other. RunPod credit and repo Actions secrets carry over too
(coordinator, from the owner's "all the other stuff"); RunPod stays deliberate-only. Private items stay out of this handoff: licensed character
asset files (never repo/CI/project files; CC4 renders MAY use RunPod if pod and storage are wiped after, owner
2026-12-21), the friend's scan, tokens.

**MOVE NOT SCHEDULED (owner 2026-12-21 20:24 UTC): full speed ahead; the hold on new work is lifted.** Next steps
here: body import phase 2, the Rust-audit speed-ups (thread started), then "sims work together" and weather once PR 595
merges; then stop. PR 596 stays open until the owner decides. Checklist kept for later: [MOVING_DAY.md](MOVING_DAY.md). Shared files and published pages are copied to `Cgen\orrun-fx-handoff` on Obelisk (2026-12-21 20:00 UTC).

## 2. Work register: merged, open, unfinished (the heart of this file)

### Merged since 2026-12-18 (detail: git log, ARCHIVE.md)
Characters: 560 scan import as field maps, 577 TRELLIS.2 test, 581 remove splat-era film renderer + import-base plan,
585 import bodies with our skin detail (skin model moved to `orrunfx.character.skin_optics`). Renderer: 570 film TDR
cap, 576 film v2, 578 film v3, 589 film v4 (film ~1.0-1.2x Cycles; owner stopped speed work 2026-12-21), 587 lighting
(Blender lights, 32 presets, sky, fog, god rays). Sims: 566 FLIP liquid, 512 smoke flow maps, 584 cloth solver per
contact group, **586 unified Slang cloth solver (merged 2026-12-21 18:41 UTC)**, 593 Heat Map (sim temperature on
models). Modeling/UI/world: 579 Stage with benches UI, 590 terrain T0-T3b, 592 modeling build (brushes, masks, trims,
seams, deforms, filters, curves, welds, UV/retopo), 588 roadmap docs, 583 repo cleanup. CI: 569, 571, 573, 574.
Dropped: 375 judge harness (closed), 549 (closed unmerged). Issue 591: node-editor-scale, owner's PC 50k nodes opens over its 5000 ms bar (open).

### Open PRs
(Plans `docs/plans/rig-foundation.md` and `docs/plans/sims-cache-boxless.md` exist only on those PR branches until they merge.)

| PR | Branch | What | State / next |
|---|---|---|---|
| 594 | claude/project-thread-76vwyn | Rigging foundation: one skeleton schema (`orrunfx.skeleton`), one animation core (`orrunfx.anim`), scene format 21, `anim_*`/`skel_*` commands | conflict with main fixed (52c3fb5; 586 had taken format 20), auto-merge on, CI running. Plan `docs/plans/rig-foundation.md` |
| 595 | claude/project-thread-8l3ssx | Sims: shared sim cache (re-sim from edited frame) + boxless smoke/sand/mud/snow | conflicts with main (`core/nodegraph.py`) since 586; thread told. Gates passed before the conflict; MoonHome speed 1.02-1.03x. Plan `docs/plans/sims-cache-boxless.md` |
| 572 | claude/ci-quarantine-nightly-1797751659 | CI: quarantined flaky tests nightly again; coverage floor 77% | open, conflicts with main, no thread on it |
| 597 | claude/project-thread-78r9gn | No silent numpy fallback outside tests: a missing compiled core raises `NativeCoreMissing` (tests set `ORRUNFX_ALLOW_TWINS=1`; Windows dev venvs install the wheel from release `core-wheel-<tree hash of native/orrunfx-core>`) | merge queue. Follow-up idea for the receiving project: publish a manylinux wheel too, so CI, cloud containers and pods stop compiling Rust |
| 598 | claude/project-thread-f7wxjt | Rust audit (`docs/audit/RUST_AUDIT.md`), docs only | open, finishing; speed-ups thread started 2026-12-21 |

### Unfinished threads: status, branch/PR, next step
1. **Rigging foundation (PR 594).** Merging. Next phase gaps: sims cache must call `scene_dirty_range` (goes to
   "sims work together"); cloth and motion blur must use `character_pose` velocity; Curves editor must show character
   joint channels; add `skel_rename_joint`/attach/mirror commands; add a weight type to the schema (D7); joint placement
   from an imported body = import-base phase 2; the 3 mm subtle-layer cap (M7) is only a helper. Note: rigging-foundation, rigging-research.
2. **Texturing build ("Materials: build the Substance-style painter for fields").** Started 2026-12-21 18:36 UTC, no
   branch/PR yet. Research pick: Substance-style painting made for fields (Blender parity is only the floor); gap items:
   Paint window, per-texel layers + symmetry, generators/smart masks, tile refinement, fills, export presets (EXR/UDIM),
   code-mode completion, ~16 agent days as ONE PR (+3 d for P4). Four owner decisions at the end of the research doc
   (project files `orrun-fx/materials/TEXTURING-RESEARCH.md`) were unanswered. AI texturing: own projection pipeline
   (SDXL depth ControlNet) preferred; TRELLIS.2 texturing has a non-commercial dep; Hunyuan3D excluded. Note: texturing-research, paint-on-bricks.
3. **Sims cache + boxless (PR 595).** Merging. When it merges, start two threads in parallel (owner approved):
   "Sims: make sims work together" (one PR, ~50-60 agent days: shared grid, Sim Scene, MPM/FLIP/gas coupling, rigid +
   hair off Warp, flesh after 586, liquid L2-L5, flow-map stability, wire `scene_dirty_range`) and "Sims: weather" (one
   PR, ~15 d). Plan `orrun-fx/sims/seamless/PLAN.md` (project files). Note: sims-seamless, sims-cache-boxless.
4. **Cloth solver (PR 586, merged).** Follow-ups, each its own PR: free-hanging buckles bounce on the cloth gate under
   the unified solver, so `cloth_unified.auto_refusal` keeps free hardware on VBD under "auto" (explicit backend
   "unified" still runs it); nightly side-by-side vs ZOZO with a multi-nudge floor; keep the GPU busy (clock stuck in P8
   under short Vulkan submits; owner asked for NVIDIA "Prefer maximum performance"); keyed hardware; NeDO-style
   warm-start training (own PR, data on MoonHome, RunPod only after asking and terminate after). Note: unified-solid-solver, cloth-lineup.
5. **Import-base (characters).** Thread in review. PR 585 merged: multi-part skin import (`parts=`), unit fix,
   `normal_map` switch, `recipe=True` bakes our procedural pores/relief; plan `docs/plans/import-base.md` (Results
   section). Decisions: keep the imported mesh (no MHR wrap); geometry grafting between different meshes is PAUSED
   until a new method exists (owner 2026-12-21: stop blending grafts; do not re-propose). Imported licensed bodies are
   user imports tested only on the owner's PCs. Findings: "plastic, bleached" skin came from a one-sun studio, AgX and
   gloss coat 0.25; use the portrait lighting preset (PR 587), Standard view, coat 0.05 / rough 0.5, skin rough 0.55;
   a low-gloss default skin awaits the owner's look. Next: (1) owner judges pore A/B and graft re-renders under portrait
   light (private); (2) phase 2: place joints from the imported body, transfer weights properly incl. hands so
   `attach_to_body` (PR 594) works on imports; gates elbow 90 / knee 60 / shoulder 90 / fist, no tears, volume change
   < 2%, rest pose byte-identical; the earlier rig test was NOT fair (MHR weights copied 4-NN, no limits/muscles);
   (3) breast tissue build on 586's contact + 594's skeleton (spec in project files; Note: breast-tissue, not built).
   Status 2026-12-21 20:09: the owner's fair re-render (skin A/B and breast graft; portrait light, Standard view, low gloss, 0.25 mm close-ups) is finishing privately; verdict open. Import phase 2 is a next step here; the breast tissue build is not started.
   No more interim look renders of imports: render once, full quality (owner 2026-12-21). Note: import-base, trellis2-test.

### Holds and later items (no thread working them)
| Item | Status | Detail / next step |
|---|---|---|
| Cloth as field models (option B: sheet sim + rest-fabric brick store via shell map) | HOLD, owner 2026-12-21 15:35 | not needed for launch; 3-4 d; 0.5 d swatch spike first if revived. Note: cloth-as-field |
| Modeling follow-ups (after PR 592) | LATER | distance-health gate on sculpt brushes/trims; side-by-side vs an outside SDF modeler; NURBS, radial symmetry, cross-object Project brush; Rust port of deforms/curves/welds; viewport draws fields as dots (cause unfound). Note: modeling-build |
| BVH Y-axis bug | OPEN, unfixed | `rig/bvh.py` `_axis_rotation` (in splatchar) Y matrix transposed, so mocap Y turns are mirrored; needs its own small fix plus a known-BVH check. Note: rigging-foundation |
| Snow temperature | LATER (sims) | PR 593 (Heat Map) found the MPM snow/sand solver has no temperature field, so snow and ice cannot melt yet; add one in a later sims phase (probably "sims work together"). Note: sims-snow |
| Voice conversion | LATER (owner 2026-12-21 05:55) | one voice from any actor via local RVC / Seed-VC / OpenVoice; re-research the best model when that stage comes; in ROADMAP_FULL 2.22 |
| Unified neural field | ROADMAP (not now) | owner 2026-12-21 04:20; ROADMAP_FULL 2.22 |
| Asset browser | planned | ROADMAP_FULL 2.21, plan `docs/plans/asset-browser.md` |
| Terrain polish | PR 590 merged | owner shot look pending; Note: terrain-build |
| Film renders | speed work CLOSED | parked levers: idle GPU lanes, slangpy frame copy (~30 ms, hurts Rendered view); FR7 weekly run stays OFF; `tests/test_motion_blur.py` segfaults on CI lavapipe (issue 527), a fix commit 62ec128 was never pushed |
| Real-time core gaps | open | no HDRI world yet; thin skin (ears) renders ~40% dark; skin material with `subsurface=0` skips the skin walk (also in `pod_grown_hand_film.py`). Note: rt-meshes-lamps, real-head-check |
| Rust audit (2026-12-21, measured, research only) | PR 598 (docs only, open) | `docs/audit/RUST_AUDIT.md`. No ports done yet; speed-ups thread started 2026-12-21. Port plan: four Python fixes first (~1.5 agent days), then the fracture inside test and sound mesh filling in Rust, then retopology. Owner call open: drop the numpy twins of the Rust kernels (less code, no speed gain) |
| splatchar retirement | needs its own phase | see CLEANUP_PROPOSAL B; no thread works on going-away tech |
| rc.1 (0.1.0-rc.1) | tag only when every `PRE_RELEASE.md` blocker is green on ONE commit incl. 4090 gates; finger gate dropped as blocker (superseded by import-base) | owner priorities below decide order |
| Qt shell + GPU node canvas card; "no manual save / history ribbon"; U3 | undecided | ask the owner |
| Skin colour vs measured Asian/Indian/African data | LATER (owner 2026-12-18) | grow + judge sample faces; one capture was out of gamut |
| scan-skin-import / skin-detail-scan threads (each owed one PR on the old PR 453 line) | superseded by import-base (PR 585) | do not revive; Notes keep lessons only |
| Agent bench (code mode) | do not dispatch | until the owner says the local model server is up. Note: ai-code-mode |

## 3. Owner priority order (2026-12-19 06:23 UTC, still current)
1 complete body (now: imported base body + our rig/skin); 2 app UI works and is clean; 3 modeling soft + hard surface
crisp; 4 "Map has to work" (map of the objects around you; Note: scene-map, not fully built); 5 simulations complete,
seamless, Houdini standard; 6 everything else. Feature freeze was lifted 2026-12-20 21:50 UTC. Max 3 working threads.
Readiness review (2026-12-21): studio ~3/10, small studio ~5/10 after the roadmap; owner wants it "polished" (bar not
picked). Note: pipeline-readiness-review.

## 4. Infrastructure state
- Runners: Obelisk (RTX 4090, label `local-gpu`; Obelisk-2 is a second process on the same GPU) and MoonHome (RTX 4080,
  label `moonhome`; pin with `target=moonhome`). Pinning gotcha: slang-render `cmd=` runs need `target=obelisk` AND
  `gpu=4090` or they ask label `gpu-render` and can land on MoonHome. Always pin; never `gpu=any`. 2026-12-21: Obelisk
  4090 is free again (renderer speed work stopped); cloth/lighting GPU work used MoonHome. A reboot leaves Obelisk at the
  login screen; a power cut may need runner restarts; changing NVIDIA desktop settings resets the driver and kills jobs.
- RunPod: small credit, deliberate use only (no spend for no gain), always terminate pods. GPU jobs on RunPod only after asking.
- CI: merge queue ruleset on `main` (squash); required checks listed in Note: org-move-merge-queue; CI heals itself
  (CI doctor, `flaky`/`ci-broken` issues). Note: pr-shepherd for PR mechanics and gotchas.
- Failed-run rule: after every GPU/CI dispatch check ~5 min later that it started on the intended runner and did not fail early.

## 5. Where things live
- Repo docs: `docs/plans/` (one plan per phase), `docs/handoff/`, area docs `docs/*.md`, `docs/COMPONENTS.md`.
- The owner's shared project folder `orrun-fx/` (not in the repo): judge rounds `judges/<date>/`, reference photos
  `characters/reference-photos.md`, research docs (materials, rigging, sims seamless, cloth-field, terrain, modeling).
  The receiving project should ask the owner to copy it over; paths cited as `orrun-fx/...` live there.
- Bundle: `ORRUN_FX_HANDOFF.md` in the project files is a ~6 KB index (read first); `ORRUN_FX_HANDOFF_FULL.md` = START_HERE + STATE + ARCHIVE + memory/* in one file (archive). Both built by `scripts/handoff_bundle.py` from `docs/handoff/BUNDLE_INDEX.md` and the files above.
