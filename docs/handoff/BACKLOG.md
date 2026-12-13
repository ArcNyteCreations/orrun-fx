# Ranked backlog from the first deep review round (2026-12-13)

One deep round on main at `34910d8`: four temporary code judges (architecture, principles, security, researcher;
68 findings) and seven app judges on the running Stage build (Mira, Theo, Yuna, Sam, Ingrid, Rafe, Sola; CPU only,
text-first). Full reports with `file:line`, evidence and fixes are in the project files
(`review/2026-12-13/code-*.md`, `judges/2026-12-13/<name>.md`); IDs below point into them. This list is the
baseline to compare against on Thursday.

**Verified** = re-checked by the lead session (code read and, where marked, a local repro). Other items are the
judge's reading only and get checked again before work starts. Severity: P1 = security or data loss, P2 = real
cost or risk, P3 = polish.

## Phases (one PR each, in this order)

| # | Phase | Items |
|---|---|---|
| 1 | CI: PR-controlled abuse paths | B1-B5, B14 |
| 2 | Safe loading and agent reach | B6-B10 |
| 3 | Pinned, hashed downloads | B11-B14 |
| 4 | Crash safety and UI-thread stalls | B15-B19 |
| 5 | Stage bugs from the app judges | B20-B31 |
| 6 | Guards for the repo's own rules | B32-B36 |
| 7 | Supply chain and typing (current practice) | B37-B42 |
| later | Architecture cleanups, opportunities | B43+ |

## Ranked items

| ID | Sev | Item | Source | Where | Verified |
|---|---|---|---|---|---|
| B1 | P1 | The CI doctor files a `flaky` issue (so it skips the test on every PR) from any PR run's annotations, fork PRs included, so a PR can switch off any test, security tests among them. Fix: only use annotations from main or same-repo runs, and only when pytest's own rerun marker is present. | SEC-1 | cloud/ci_doctor.py:438 | yes (code) |
| B2 | P1 | Pod runners have no job guard, and their label `runpod-<run_id>-<attempt>` can be guessed from the public run id. Fix: add a job-started hook in the pod bootstrap (same decision table as the PC guard) and put a random nonce in the label. | SEC-2 | cloud/runpod.py:70, gpu-tests.yml:149 | yes (code) |
| B3 | closed | `GH_RUNNER_PAT` (admin), `RUNPOD_API_KEY` and `ANTHROPIC_API_KEY` reach steps that run the PR's own Python, on same-repo PRs only. Fix: run the secret-holding steps from main's code; long term, move them to a GitHub Environment. The Environment part needs the owner (settings). | SEC-3 | gpu-tests.yml:79, tests.yml:98 | yes (code) |
| B4 | P2 | Workflow hygiene: char-ci.yml has no `permissions:` block, write tokens are persisted in checkouts, and dispatch inputs are expanded inside `run:`. | SEC-15/16/19 | workflows | partly |
| B5 | P2 | The CI doctor's "usual time" counts PR runs, so fast PRs can make it cancel healthy runs. | SEC-25 | ci_doctor.py:388 | no |
| B6 | P1 | `np.load(allow_pickle=True)` on the modal-audio cache runs code from a crafted file. | SEC-6 | audio/modal/model.py:72 | yes (code) |
| B7 | P1 | `torch.load(weights_only=False)` on a neural-cloth resume checkpoint. | SEC-12 | cloth/neural/train.py:206 | yes (code) |
| B8 | P2 | A short expression such as `'ab'*300000000` or nested `**` freezes or OOMs the app. It can come from a scene file or an agent call. | SEC-10 | core/animation.py:289 | yes (repro: >30 s hang) |
| B9 | P2 | Agent-reachable save, export, bake and record commands write to any path. Fix: allowed roots for writes. | SEC-11 | core/commands.py:2371 | no |
| B10 | P2 | The Rust frame cache and node cache readers allocate whatever size the header says. | SEC-14/22 | native cache.rs | no |
| B11 | P1 | ZOZO install takes "latest" with no sha256, falls back to upstream, and writes its marker non-atomically. | SEC-5, PRI-4 | solvers/cloth_zozo.py:1400 | no |
| B12 | P1 | Component setup runs unpinned `requirements.txt` from Hub repos at `main` and installs torch unpinned. | SEC-4/21, PRI-11 | components/python_tool.py:103 | no |
| B13 | P2 | The components drift test misses downloads: realimpact, the runner tarball in runpod.py, and the MHR assets. The pin test skips instead of failing. | PRI-3/16 | tests/components/test_drift.py:29 | no |
| B14 | P2 | The pod bootstrap fetches the actions runner "latest" with no hash check. | SEC-17 | runpod.py:79 | yes (code) |
| B15 | P1 | Sims run in the UI process by default (`ORRUNFX_SIM_PROCESS` off), so a solver or CUDA crash loses the session. Finish the Stage side, then flip the default. | PRI-1, ARCH-8 | app/worker.py:56 | yes (code) |
| B16 | P2 | The UI thread runs node_status and engine geometry queries on scrub, flag toggles and handle drags, and blocks on `_geo_lock`. | ARCH-1 | app/main_window.py:4634 | no |
| B17 | P2 | Autosave serialises the whole scene and fsyncs after every edit, on the engine thread, with no throttle. The live play also deep-compares the scene dict each step. | PRI-6, ARCH-9 | core/commands.py:2279, worker.py:112 | yes (code) |
| B18 | P2 | Non-atomic writes of settings and user data (components store, splatstore, hair, playblast). The HF token is kept in plaintext JSON with default permissions. | PRI-8/9 | components/store.py:81 | no |
| B19 | P2 | Every frame copies all fluid particles to the host, with no cap or decimation. | PRI-7, ARCH-4 | app/snapshot.py:44 | no |
| B20 | P2 | Start card: the "Quick start" link does nothing (failed twice; the Help menu version works). | Sam | app/start_screen.py:347 | wired in code; needs app repro |
| B21 | P2 | Graph: frame-all (Home/A/F) does nothing after a zoom, and there is no visible Frame control. | Theo | graph | no |
| B22 | P2 | Graph: a wire to an incompatible port is refused with no feedback. Each Tab-add recentres the view and moves nodes. | Theo | graph | no |
| B23 | P2 | At 1366x768 the Dress hint and the Graph drawer are clipped, with no scroll cue. | Ingrid | stage | no |
| B24 | P2 | Undo gives no feedback while a cloth build runs, and the undo label is missing ("Undo Seam"). | Yuna, Sam | | no |
| B25 | P2 | The Pattern window can't be resized (about 340 px wide), so panels drawn near the edge are clipped. | Yuna | | no |
| B26 | P2 | Start card focus: Tab moves focus while "Empty scene" keeps its highlight, so two items look active. | Ingrid | start_screen | no |
| B27 | P2 | Start card warnings ("No CUDA GPU", "2 required tools") don't say whether you can carry on. | Sam | | no |
| B28 | P3 | Number field: double-click then typing "2" gives 0.2 (the text isn't selected). | Sola | Lens | no |
| B29 | P3 | Search result rows have no accessible text (`row ''` in dump_ui). | Sola | Ctrl+K | no |
| B30 | P3 | The Pattern window's first dropdown is blank and unlabelled. The Layer field is truncated. | Ingrid, Rafe, Yuna | | no |
| B31 | P3 | Polish: the Undo button is enabled on a fresh empty scene; the Render hint overlaps the handle bar; ☰ shows examples with no heading; a second Rigid Box spawns inside the first; close controls look different from panel to panel. | several | | no |
| B32 | P2 | The old-scene corpus covers 18 of 76 node types and only checks that files open. Fix: golden output per node version, and a test that new params land in ADDED_PARAMS. | PRI-2 | tests/core/test_versions.py | no |
| B33 | P2 | No conservation or drift gates in the solvers (SPH mass only on a still pool, gas one advect, no cloth energy test). | PRI-5 | tests/physics | no |
| B34 | P2 | Nothing checks the layering; there are import cycles, and core and the sim subprocess import `orrunfx.app`. | ARCH-2/6 | core/livesim.py:313 | no |
| B35 | P3 | Nothing mechanically checks that the UI monkey test covers new actions. Raw time loops in UI tests. | PRI-12/13 | tests/stress | no |
| B36 | P3 | int32 overflow checks at 2^31 for flattened indices; float64 attributes double the RAM. | PRI-10 | core/geometry.py:55 | no |
| B37 | P2 | No lockfile (uv.lock / pylock.toml); dependencies have floors only. | PRAC-1, SEC-20 | pyproject.toml | yes |
| B38 | P2 | Actions are pinned by tag, not SHA. No Dependabot, no CODEOWNERS. | PRAC-2, SEC-8/13 | workflows | yes |
| B39 | P2 | No cargo test, clippy or fuzz targets for the Rust readers. | PRAC-5 | native/ | no |
| B40 | P3 | No SBOM or attestations for the installer and the ZOZO release. | PRAC-3, SEC-7 | | no |
| B41 | P3 | No type checker or ruff on the main package. | PRAC-4 | | no |
| B42 | P3 | No CPU-vs-CUDA tolerance helper. | PRAC-7 | tests | no |
| B43 | P3 | main_window.py is 5,943 lines with dead Classic branches. commands.py is 2,471 lines. | ARCH-3/13 | | no |
| B44 | P3 | USDA export is built point by point in Python, with the whole file in RAM. O(n²) hull pairs in rigid_newton. | ARCH-5/17 | core/cache.py:244 | no |
| B45 | P3 | Judge harness: drive.sh didn't export its env (`\` before `AG=`), so the Warp cache wasn't shared. Fixed here and in the project-files copy. | lead | judges-harness/drive.sh:15 | yes |

## Status (updated by the review thread)
- Phase 1 (B1, B2, B4, B5): PR 314.
- Phase 2 (B6-B10): next PR after 314; B9 covers every path-like argument of every agent call.
- Phase 3: B11 and B13 done. **B12 deferred:** pinning the Hugging Face `requirements.txt` revisions needs
  huggingface.co, which this environment's network blocks, and those components belong to the paused Sound
  track. **B14 deferred:** pinning the Actions runner tarball would break pods whenever GitHub retires the
  pinned runner version; the pod job guard (B2) covers the abuse path.
- Phase 4: B18 done (atomic settings, markers, splat/hair npz, playblast info; settings.json is user-only).
  **B17 kept by design:** every finished edit is durable in the autosave (tests/crash/crash_worker.py "edit"
  mode checks exactly that), and a 40-object scene writes in about 1 ms; making it lazy would trade that
  guarantee away, so revisit only with a measured big scene. **B15, B16, B19 left for their own threads:** B15 is
  the sim-process track (Stage side first), B16 touches main_window.py (the Stage bug thread is editing it),
  B19 is a viewport LOD design.
- Phase 6: B32 done as a contract test over all 79 shipped node type versions (params, defaults, sockets) plus
  the ADDED_PARAMS rule; golden cook outputs per node stay open. B34 done as a layering test (engine code never
  imports `orrunfx.app`; nothing imports `orrunrender`) with the 3 existing imports listed to shrink. B33, B35,
  B36 open.

## Owner decisions
**Declined by the owner (2026-12-13), and not to be raised again:** the owner trusts their collaborators and
won't make these repo-setting changes:
- B3: putting the runner, RunPod and Anthropic secrets in a GitHub Environment limited to main.
- Settings > Actions: requiring approval for workflows from outside collaborators. The pod job guard from
  phase 1 covers the code side.
- SEC-9: the PC runners keep running as the owner's own Windows account.

## Opportunities (Sola's gasp picks, not scheduled)
1. A timeline heat-strip showing per-frame sim cost, collisions and tears, with click-to-jump.
2. A pre-flight check and cost estimate before Play ("box floats, no ground, about 4 min on CPU").
3. Linked highlighting between the Lens fields and the graph nodes that drive them.
