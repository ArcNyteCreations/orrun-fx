# START HERE: resuming Orrun FX from zero context

Written 2026-12-18 for any agent system with no access to the old project chat or memory. Read this file, then
[STATE.md](STATE.md) (live state per track). `CLAUDE.md` in the repo root also applies. Older files in this folder
(README, TRACKS, ROADMAP_FULL, PRE_RELEASE, BACKLOG, RULES) are history/detail: where they disagree with START_HERE
or STATE, these two win. Plan this file was built against: [../plans/handoff-trim.md](../plans/handoff-trim.md).

## 1. What this is, and the bars

Orrun FX: a free, open (GPL-3.0-or-later) Houdini-class sim/VFX app, Windows-first, built by one owner (Arc Nyte,
GitHub `ToraEch`) driving AI agents. Repo `ArcNyteCreations/orrun-fx` (public org). Python + Qt app ("Stage" UI),
Rust brick core, Slang/Vulkan renderer "Orrun Render" (`experimental/orrun-render`), Slang compute sims ("simkit").
Blender is used only for compositing.

Bars the owner judges by:
- A photoreal human finger close-up with vellus hair (no owner finger photos; use `orrun-fx/characters/reference-photos.md` in the shared folder).
- A next-gen modeller; the best renderer, beyond parity.
- Future-proof for a huge "living town" scene (~10B elements) with crash safety (autosave, crash isolation, out-of-core).
- Bold over familiar; cutting-edge tech (neural shading, Slang/Vulkan) when evidence supports it. Mojo: keep in mind, not now.

## 2. Locked decisions (do not reopen without the owner)

- **One unified material field per object**: sparse 8^3 bricks, rendered directly. Splats are import/export only. Poly only for export (hard surface = field feature edits + field knife; cage opt-in). **No temporary tech.**
- **Renderer = Slang on Vulkan** (one core, real-time + film). Warp renderer is to be retired; Rust brick core; sims move off Warp/Newton to Slang compute (simkit).
- Stage is the only UI; node editor stays Qt (GPU node canvas decision pending, see STATE).
- Hair = real strands. Materials = OpenPBR. Neural textures: low-memory tier AFTER Slang FR1/FR2 (config E). Shape codes parked.
- Until the release candidate nothing is held for old saves (Arc 2026-12-26): change nodes and the scene format in place, no migrations or node versions, and remove replaced code at once.
- Only free tools; every outside tool/model goes in `src/orrunfx/components/components.toml` + `docs/COMPONENTS.md`.
- AI features are optional; the app never starts an agent by itself.
- Declined (do not re-raise): secrets environment, outside-collaborator workflow approval, PC runner account.
- Code signing held for rc.1 (ship unsigned, release notes say so).
- **rc.1 (0.1.0-rc.1, Windows installer, GitHub pre-release on preview channel)**: tag only when every `PRE_RELEASE.md` blocker is green on ONE commit including 4090 gates. HOLD for the Slang/Vulkan renderer + viewport (don't tag on the Warp renderer). Scope = U1+U2, FR3-FR9, C1-C6 (FR7 = weekly regression check since Dec 18, not a blocker), plus three blockers added 2026-12-18: (1) motion blur + OCIO, (2) scene composition + out-of-core hooks in the brick format, (3) real finger gate (grown finger, photo-matched, vellus on posed hand) [2026-12-20: grown-body path stopped, so this gate is under review; confirm with the owner before treating it as a blocker]. U3 (solvers write back into the field) needs the owner's go.
- Scope creep named by judges (don't start): strata, paint P2-P4, more snow/smoke look rounds, SPH port, NTC early.

## 3. Owner rules

Process
- **The owner runs no tests by hand, ever.** All gates are automated (4090 CI/nightly, or judge rounds for look checks). Only exception: owner's blind A/B for the finger gate (FR7).
- **Fast iteration; plan in agent hours/days, never human weeks.** Judge options on merit, not effort.
- **Don't reinvent the wheel**: before any physics/look feature, research the best published models/data/code up front, brief the owner on the pick, then build. Take the math and validation data, reimplement on our stack.
- **Every phase starts with a short PLAN file in `docs/plans/`** (goal, scope, out-of-scope, acceptance checks) before code, and ends with a separate verify step (fresh subagent review against the plan), reported in the PR.
- Owner reviews real-app screenshots before modelling/sculpt PRs merge. Screenshots after UI-changing merges (1366 and 1920 wide).
- While the owner is away: a call goes to a 2-3 judge round and its advice is taken; log it as one file in `docs/handoff/decisions/`; keep judge responses for owner review. Exception: the release tag.
- Fresh thread/agent per phase with a brief of decisions + file pointers. Thread titles start with the system area ("Renderer: ...").
- Sims look: render each sim as what it is (sand = visible grains, smoke = volume, sand in water washes apart). Details in the shared-folder/memory note sims-look-rules.

Cost and tokens (owner 2026-12-17/18)
- Cut token use 3x: max 3 working threads at once; no polling of queued GPU runs (wait for the run to finish); judge rounds only when the owner asks or for a real stall, 2-3 judges not 5; routine work (PR shepherding, CI babysitting, shots, lookups, runner setup) on a small model (Sonnet), core code/renderer/sims/physics on the top model.
- Keep briefs, notes and threads lean; drop stale notes; flag scope creep to the owner; pause work that is blocked on the owner.
- Only one GPU (owner's RTX 4090 "Obelisk"; MoonHome RTX 4080 is a second render runner, label `gpu-render`). Anything that does not truly need a GPU runs on CPU/lavapipe/hosted. RunPod costs money: ask first (it is out of credit; renders run on Obelisk).

Repo/CI (full detail in `CLAUDE.md`, `docs/TESTING.md`, `docs/AGENT_WORKFLOW.md`, `docs/handoff/RULES.md`, SETUP.md)
- One PR per full phase (no small stacked PRs); open ready (not draft), auto-merge on; main has a merge queue. Don't wait for CI: stack the next phase on the PR's branch; never open the stacked PR before its base merged. Don't merge main just to catch up. Push once per finished step.
- CI heals itself (CI doctor, `flaky`/`ci-broken` issues): one owner per shared failure; never skip/disable tests to get green. Every job needs `timeout-minutes`; speed asserts use `check_speed`/`assert_fast`.
- Work lean: grep first, read line ranges, no re-reading unchanged files; wait on CI with `gh run watch`; subagents only for read-only search.
- Obelisk notes: if the PC reboots it sits at the login screen (a locked desktop breaks real-click tests); a power cut may need a runner restart. Runners Obelisk and Obelisk-2 are two processes on one 4090 (only Obelisk has `local-gpu`).
- Hosted-job limit is 60 concurrent; PR 421 makes 4/6 shard defaults in tests.yml (re-measure only if CI waits grow).

## 4. How to build and test (pointers)

- Setup/env: `docs/handoff/SETUP.md` (cloud env setup script). Tests: `pytest -q` (`docs/TESTING.md`), components `pytest tests/components`. Live PRs: `gh api "repos/ArcNyteCreations/orrun-fx/pulls?state=open"`. Watch CI: `gh run watch`. Obelisk queue: `gh api "repos/ArcNyteCreations/orrun-fx/actions/runs?status=queued"` and `status=in_progress`.
- Shared folder `orrun-fx/` is the owner project folder, not in the repo; if you lack it, work from the repo and ask the owner for judges/ and reference-photos.
- PR attribution: first lines of each PR body credit who asked for the work (the owner by default); follow whatever your project instructions specify.
- UI work: read `dump_ui` first, screenshots only when the look matters; new UI actions go into the UI monkey test.
- PRs: start the body with the attribution lines the project requires; mirror any PR template.

## 5. Where the history lives

`docs/handoff/` (CHANGES, decisions/, notes/, judges-harness/), `docs/plans/`, `docs/*.md` area docs, and the owner's shared folder `orrun-fx/` (judge rounds under `judges/<date>/`, film look rounds under `characters/grown/anny/film*/`, reference photos). Per-feature design notes were kept as project-memory files named in STATE.md; the prune/export list for those is in STATE.md section 5.
