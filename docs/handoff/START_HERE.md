# START HERE: resuming Orrun FX from zero context

Written 2026-12-18, refreshed 2026-12-21 (handoff move, see ../plans/handoff-move.md), for any agent system with no access to the old project chat or memory. Read this file, then
[STATE.md](STATE.md) (live state per track). `CLAUDE.md` in the repo root also applies. Older files in this folder
(README, TRACKS, ROADMAP_FULL, PRE_RELEASE, BACKLOG, RULES) are history/detail: where they disagree with START_HERE
or STATE, these two win. Plan this file was built against: [../plans/handoff-trim.md](../plans/handoff-trim.md).

## 1. What this is, and the bars

Orrun FX: a free, open (GPL-3.0-or-later) Houdini-class sim/VFX app, Windows-first, built by one owner (Arc Nyte,
GitHub `ToraEch`) driving AI agents. Repo `ArcNyteCreations/orrun-fx` (public org). Python + Qt app ("Stage" UI),
Rust brick core, Slang/Vulkan renderer "Orrun Render" (`experimental/orrun-render`), Slang compute sims ("simkit").
Blender is used only for compositing.

Bars the owner judges by:
- Photoreal humans that look real even in the BASE render (no textures): since 2026-12-20 bodies come from an imported base mesh with our rig and skin detail (the grown-from-bones path is superseded). Finger close-up bar: no vellus on fingers, only where it really grows (back of hand, arms); no owner finger photos, use `orrun-fx/characters/reference-photos.md`. The finger gate is no longer an rc.1 blocker.
- A next-gen modeller; the best renderer, beyond parity.
- Future-proof for a huge "living town" scene (~10B elements) with crash safety (autosave, crash isolation, out-of-core).
- Bold over familiar; cutting-edge tech (neural shading, Slang/Vulkan) when evidence supports it. Mojo: keep in mind, not now.

## 2. Locked decisions (do not reopen without the owner)

- **One unified material field per object**: sparse 8^3 bricks, rendered directly. Splats are import/export only. Poly only for export (hard surface = field feature edits + field knife; cage opt-in). **No temporary tech.**
- **Renderer = Slang on Vulkan** (one core, real-time + film). The Warp renderer is retired (PRs 432/469); the splat-era film renderer is removed (PR 581); film v2-v4 merged (about Cycles speed, owner stopped speed work 2026-12-21). Rust brick core. Sims still run on Warp/Newton and move to Slang compute (simkit) one by one: cloth (PR 586), FLIP, MPM, smoke already did; rigid and hair next.
- Stage is the only UI; node editor stays Qt (GPU node canvas decision pending, see STATE).
- Hair = real strands. Materials = OpenPBR. Neural textures: low-memory tier AFTER Slang FR1/FR2 (config E). Shape codes parked.
- Never change a shipped node's behaviour or the scene format in place: add a node version or migration + old file in `tests/data/scenes/`.
- Only free tools; every outside tool/model goes in `src/orrunfx/components/components.toml` + `docs/COMPONENTS.md`.
- AI features are optional; the app never starts an agent by itself.
- Declined (do not re-raise): secrets environment, outside-collaborator workflow approval, PC runner account.
- Code signing held for rc.1 (ship unsigned, release notes say so).
- **rc.1 (0.1.0-rc.1, Windows installer, GitHub pre-release on preview channel)**: tag only when every `PRE_RELEASE.md` blocker is green on ONE commit including 4090 gates. HOLD for the Slang/Vulkan renderer + viewport (don't tag on the Warp renderer). Scope = U1+U2, FR3-FR9, C1-C6 (FR7 = weekly regression check since Dec 18, not a blocker), plus three blockers added 2026-12-18: (1) motion blur + OCIO, (2) scene composition + out-of-core hooks in the brick format, (3) real finger gate (grown finger, photo-matched, vellus on posed hand) [2026-12-20: grown-body path stopped, so this gate is under review; confirm with the owner before treating it as a blocker]. U3 (solvers write back into the field) needs the owner's go.
- Scope creep named by judges (don't start): strata, paint P2-P4, more snow/smoke look rounds, SPH port, NTC early.

## 3. Owner rules

Process
- **The owner runs no tests by hand, ever.** All gates are automated (4090 CI/nightly, or judge rounds for look checks). Exception: look shots the owner glances at (he reviews real-app shots before modelling/sculpt PRs merge).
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
- Only one GPU (owner's RTX 4090 "Obelisk"; MoonHome RTX 4080 is a second GPU runner, label `moonhome`, pin with `target=moonhome`; always pin the target, `gpu=any` can land on RunPod). Anything that does not truly need a GPU runs on CPU/lavapipe/hosted. RunPod costs money: deliberate use only, terminate pods when done. See STATE.md section 4.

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

`docs/handoff/` (CHANGES, decisions/, notes/, judges-harness/), `docs/plans/`, `docs/*.md` area docs, and the owner's shared folder `orrun-fx/` (judge rounds under `judges/<date>/`, film look rounds under `characters/grown/anny/film*/`, reference photos). Per-feature design notes were kept as project-memory files named in STATE.md; the condensed copies are in memory/INDEX.md and the stale-file list is in CLEANUP_PROPOSAL.md.

## 6. Additions 2026-12-21 (owner rules since the first version)

- Each new piece of work is ONE PR (don't split into L1/L2 PRs, don't ask the owner about splits). The owner does not read PR code; gates + a fresh-subagent verify do the checking; he still looks at shots.
- Don't make the owner reply or paste lines for routine next steps: proceed when it is time; ask only real decisions.
- Geometry grafting/blending between meshes is paused (owner 2026-12-21: "looks horrible") until a brand-new method exists. No interim look renders of imported bodies: render once, full quality (fine cell, good lighting/HDRI, proper view transform).
- Characters must look real in the base render; if an ask would lower fidelity (coarser mesh, cheaper method), flag it and explain first. Bones are REAL bone shapes (Z-Anatomy/BodyParts3D), not primitives; same spirit for muscles; bone/fat/muscle layers are for SUBTLE detail only. Body parts follow real published shapes, not just sizes.
- Licences: paid models are look reference only unless the seller allows derivative use in writing; licensed character assets never go in the repo, CI or project files; CC4 renders may use RunPod if pod and storage are wiped after (owner 2026-12-21).
- Every phase thread writes `docs/plans/<name>.md` before code and ends with a fresh-subagent verify reported in the PR. Max 3 working threads; routine threads on Sonnet, core code and look work on Opus.
- HOLD (owner 2026-12-21 19:54 UTC): no net new work until the move to the receiving project is done. See [MOVING_DAY.md](MOVING_DAY.md).
- Routine threads on Claude Sonnet 5.6 (owner OK'd 2026-12-21); core code and look work on Opus.
- Any work done also updates `docs/handoff/STATE.md` (its row) and the bundle (STATE.md section header).
- Condensed design notes per subject: [memory/INDEX.md](memory/INDEX.md). Merged-work lessons: [ARCHIVE.md](ARCHIVE.md). Stale-file proposal for the owner: [CLEANUP_PROPOSAL.md](CLEANUP_PROPOSAL.md).
