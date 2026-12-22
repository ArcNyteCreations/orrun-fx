> **STALE BANNER (2026-12-21).** Dec 13 judge round. Its 'stays a Python + Qt + Warp app' reasoning predates simkit (sims moving to Slang). Current state: STATE.md.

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

## Round 2 (2026-12-13): more Rust? and Vael

Asked by the owner: would Orrun FX gain long term from moving more into Rust? The four code judges were rerun on
that question (`review/2026-12-13/rust-*.md`, brief `RUST_ROUND_BRIEF.md`) and Vael, the alien visitor judge, ran
once on the app and, for the first time, on the code and language choices (`judges/2026-12-13/vael.md`).

**Verdict (all five agree): only these parts.** Orrun FX stays a Python + Qt + Warp app. Rust stays a small CPU
core for measured hot loops and binary file readers/writers, grown one kernel at a time under NATIVE_CORE.md's
1.5x gate. No move for the UI, node graph, commands, scene format, MCP/live link or the Warp solvers: measured graph
overhead is 0.13 ms per node, a Warp launch 7.5 us, scene save/load 8/16 ms, and a call into the core 0.26 us
("move the loop, keep the caller"). Python is already memory safe; the real risks found are logic and trust bugs
that Rust would not fix. The first job is hardening the Rust that exists: today it is the one place a file can
kill the process.

Existing items this round adds evidence to (owned by their phase; details in the reports):
- **B10 is now P1, verified.** A 4 KB `.orc` with a valid checksum and `raw` = 2^40, 2^50 or 2^62 aborts the
  whole app (SIGABRT, exit 134) in `cache.rs` (`vec![0u8; total]`, :406/:466-470); the Python twin raises
  `OSError` on the same file. Two parts of 2^63 wrap to 0 and raise `PanicException`, which `except Exception`
  misses. Repro files: three judges and the lead reproduced it. Fix: `checked_add`, cap `raw` by payload length
  and file length, `try_reserve`, return `OSError`; regression test runs both readers in a subprocess.
- **B39** (landed in PR 316, which covers most of this) was asked to also cover: `cargo fmt --check`, `clippy -D warnings`, `cargo test` in a path-filtered job with
  `timeout-minutes`; fuzzing with *valid-checksum* hostile headers (today's byte-flip fuzz is stopped by the CRC
  before any header logic runs); `cargo deny` on the 50-crate Cargo.lock (note `zstd-sys` is C); pin
  `rust-toolchain` instead of `@stable`.
- **B44**: write USD through the bundled `pxr` (measured 263 ms to 4 ms for 200k points, half the size) and stream
  per frame; fluid points are written with only 5 significant digits (`.5g`). Not a Rust job.

| ID | Sev | Item | Source | Where | Verified |
|---|---|---|---|---|---|
| B46 | P2 | Panics cross the PyO3 boundary despite lib.rs:8's promise: `segment_first(n_out=2**62)` raises `PanicException: capacity overflow`. Fix: check every caller-given size before allocating, map panics to `ValueError` in every `#[pyfunction]`. | rust-security | native/orrunfx-core/src/lib.rs | no |
| B47 | P2 | Commands are O(scene) in Python: `describe()` deep-copies every node to return one, and each edit round-trips the whole scene through to_dict/JSON for undo. `set_node_param` takes 12-17 ms at 400-500 nodes; building a 500-node chain takes 7.4 s (quadratic). Fix in Python, not Rust. | rust-researcher | core/commands.py:385,1456; nodegraph.py:1283 | no |
| B48 | P2 | Native dispatch: one helper on `native.has()` for every wrapper (framecache.py:280,287 test `available()`, so an older wheel gives AttributeError, not the twin); move `meshstream._levels_np` and `lod.splat_levels` twins into native.py (`native.mesh_levels` has none); `orrunfx_core.pyi` stub; a test with a fake core missing each kernel; a grep test that every `_core.<name>` has a twin. Extends ARCH-17. | rust-principles, rust-architecture | core/native.py, framecache.py | no |
| B49 | P2 | `splatchar` `_read_ply` loops forever on a header with a second `element` line and no `end_header`, and sizes `np.empty(n)` straight from the header. Fix in Python with caps. | rust-security | packages/splatchar/src/splatchar/paint/scene.py:318 | no |
| B50 | P3 | Source and pip users silently run the numpy twins (16-200x slower for LOD kernels) and, on Python 3.13, write raw caches (no stdlib zstd): ship abi3 wheels for manylinux and macOS arm64, document `maturin develop`. Until then nothing may require the core. Add a twin-tier rule to NATIVE_CORE.md: bit-exact fallback vs test-only oracle (`splat_levels` is already not bit-exact). | rust-architecture, rust-researcher | packaging, docs/NATIVE_CORE.md | no |
| B51 | P3 | Commit a benchmark script that prints the NATIVE_CORE.md table (Rust, twin, single-thread Rust, machine/load); today's numbers are hand-copied and `pack_splats` did not reproduce (89 vs 33 ms). Gate new kernels on it. | rust-researcher | docs/NATIVE_CORE.md | no |
| B52 | P3 | Rust candidates once golden-byte tests exist: VDB write/read (`gas/vdb.py`, ~1 s write and 0.4 s read per 16.8M-voxel gas frame, reads other people's files) and OBJ import (`cloth/hardware.py:28`, 1.2 s for 26 MB; std Rust 81 ms). New mesh topology ops (weld, connectivity) start in Rust. | rust-researcher, rust-security | gas/vdb.py, cloth/hardware.py | no |
| B53 | P3 | Rust rules in the agent docs: Rust only through native.py, twin first, check sizes before allocating (OOM is an abort), `py.detach` borrows of live numpy buffers need a copy, no `unsafe` without a SAFETY note. None of the agent docs mention Rust today. | rust-principles, rust-security | docs/AGENT_WORKFLOW.md | no |
| B54 | P3 | docs/ARCHITECTURE.md says the viewport is Slang (:80) and "C++ only where a library requires it" (:91); the code has a GL viewport and a Rust core. Mark target vs current. | Vael | docs/ARCHITECTURE.md | no |
| B55 | P2 | Stage search (Ctrl+K) finds nothing for "garment" or "sew a shirt". | Vael | Stage search | fixed in PR 319 |
| B56 | P3 | Render verb silently hides Lens, opens the Timeline and switches to Lit; Undo is enabled right after "Empty scene"; the title-pill menu lists the 5 preset scenes with no heading. | Vael | Stage | fixed in PR 319 |

Not moving, by decision of this round: the Qt UI (no Rust UI toolkit), node graph and Engine, MCP and live link
(an auth point gains nothing from a native boundary), the scene format, and the Warp solvers (crash isolation
comes from the sim process, not the language). The phase-3 wgpu viewport is a one-way door: spike GPU-driven
drawing from Python first.

## Status (updated by the review thread)
- Phase 1 (B1, B2, B4, B5): PR 314.
- Phase 2 (B6-B10): PR 321; B9 covers every path-like argument of every agent call.
- Phase 3: B11 and B13 done. **B12 deferred:** pinning the Hugging Face `requirements.txt` revisions needs
  huggingface.co, which this environment's network blocks, and those components belong to the paused Sound
  track. **B14 deferred:** pinning the Actions runner tarball would break pods whenever GitHub retires the
  pinned runner version; the pod job guard (B2) covers the abuse path.
- Phase 4: B18 done (atomic settings, markers, splat/hair npz and usda, playblast info; settings.json is
  user-only, every other atomic write gets the usual file mode, so exports stay readable by other tools).
  **B17 kept by design:** every finished edit is durable in the autosave (tests/crash/crash_worker.py "edit"
  mode checks exactly that), and a 40-object scene writes in about 1 ms; making it lazy would trade that
  guarantee away, so revisit only with a measured big scene. **B15, B16, B19 left for their own threads:** B15 is
  the sim-process track (Stage side first), B16 touches main_window.py (the Stage bug thread is editing it),
  B19 is a viewport LOD design.
- Crash safety (PRE_RELEASE 2.2), one PR: **B15** sims play in their own process by default, crash toast with
  frame and log, drag/pinch through `Engine.sim_elsewhere`, recovery moves the bake cache to the new session
  (kill test automated on CPU and CUDA; KILL_TEST.md). **B16** node status and overlay meshes cook on a geometry
  thread (app/geo_jobs.py). **B17** revisited with a measured big scene (20k objects: 280 ms per autosave): copies
  over 512 KB go to an autosave thread, small scenes stay durable per edit; play keys on `Engine.changes`
  instead of a deep compare. **B19** viewport fluid capped at 2M particles, gathered on the device.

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
