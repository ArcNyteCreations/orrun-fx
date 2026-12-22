# Orrun FX handoff: read this first (index, 2026-12-21)

This is the small entry file (about 3k tokens). Do NOT read everything. Read this, then open only what the task needs.
Repo: `ArcNyteCreations/orrun-fx` (public org; `CLAUDE.md` in the repo root also applies). Full detail lives in the repo:
- `docs/handoff/START_HERE.md` goals, bars, locked decisions, owner rules (about 3k tokens).
- `docs/handoff/STATE.md` live work register: open PRs, unfinished threads, holds, infrastructure (about 4k tokens).
- `docs/handoff/memory/INDEX.md` then `memory/<topic>.md`: one condensed note per subject (about 400 tokens each). Open one when you touch that area.
- `docs/handoff/ARCHIVE.md` lessons from merged work (read only when asked about history).
- `docs/handoff/CLEANUP_PROPOSAL.md` stale files for the owner to approve (nothing deleted yet).
- Live truth beats all notes: `gh api "repos/ArcNyteCreations/orrun-fx/pulls?state=open"` and `git log`.
- `ORRUN_FX_HANDOFF_FULL.md` is the same content in one file (about 60k tokens): archive for the owner, not for starting.

## What it is
Orrun FX: a free (GPL-3.0-or-later) Houdini-class sim/VFX app, Windows-first, built by one owner (GitHub `ToraEch`) driving
AI agents. Python + Qt "Stage" UI, Rust brick core, Slang/Vulkan renderer (`experimental/orrun-render`), Slang compute sims
(simkit). Blender only for compositing. The owner's bars: photoreal humans (real even in the base render), a next-gen
modeller, the best renderer, a future-proof huge scene with crash safety.

## Locked decisions (don't reopen without the owner)
- One unified material field per object (sparse 8^3 bricks) rendered directly. Splats are import/export only; poly only for export. No temporary tech.
- Renderer = Slang on Vulkan (real-time + film; film v2-v4 merged, about Cycles speed, speed work closed). Warp renderer retired; sims still on Warp/Newton, moving to Slang simkit one by one.
- Bodies: import a base mesh, wrap our rig, our skin detail on top (since 2026-12-20; grown-from-bones path superseded). Geometry grafts between meshes are PAUSED until a brand-new method exists.
- Never change a shipped node's behaviour or the scene format in place: add a node version or a migration plus an old file in `tests/data/scenes/`.
- Only free tools; every outside tool/model goes in `src/orrunfx/components/components.toml` + `docs/COMPONENTS.md`.
- AI features optional; the app never starts an agent itself. Hair = real strands. Materials = OpenPBR.
- Declined (don't re-raise): secrets environment, outside-collaborator workflow approval, PC runner account.

## Owner rules (short list; full text in START_HERE section 3 and 6)
- ONE PR per new piece of work (no L1/L2 splits). The owner does not read PR code: gates + a fresh-subagent verify check it; he still looks at shots.
- Don't make him reply for routine next steps: proceed when it is time; ask only real decisions.
- Every phase writes `docs/plans/<name>.md` (goal, scope, out-of-scope, acceptance) before code and ends with a fresh-subagent verify in the PR.
- He runs no tests by hand; all gates automated. Plan in agent hours/days. Research best published models first, brief the pick, then build.
- Tokens: max 3 working threads; no polling queued GPU runs; routine work on Sonnet, core code and look work on Opus; keep briefs lean; run only the tests your change can affect.
- After every GPU/CI dispatch check once ~5 min later it started on the intended runner and did not fail early; report failures at once.
- Characters must look real in the BASE render; flag any fidelity-lowering ask. Bones are real bone shapes; bone/fat/muscle layers only for subtle detail. Licensed or private character assets never go in the repo, CI or project files. CC4 renders MAY run on RunPod if the pod and storage are wiped after (owner 2026-12-21); otherwise they stay on the owner's PCs. Paid models are look reference unless the seller allows derivative use in writing.
- Process: CI heals itself (don't nurse it); never skip a test to get green; every job needs `timeout-minutes`; don't merge main to catch up; one writer per area; push once per finished step.
- Any work done also updates `docs/handoff/STATE.md` (your row) and the bundle: `python scripts/handoff_bundle.py`.

**Move to the friend's project is NOT scheduled (owner 2026-12-21 20:24 UTC): full speed ahead.** Running: body import phase 2, "sims work together", weather; then stop.

## Priority order (owner 2026-12-19, current)
1 complete body (imported base + our rig/skin); 2 app UI works and is clean; 3 modeling soft + hard surface crisp; 4 "Map has to work"
(map of objects in the scene; not fully built); 5 simulations complete, seamless, Houdini standard; 6 everything else.

## Open work now (details in STATE.md section 2)
| Work | State | Next |
|---|---|---|
| PR 594 rigging foundation (skeleton schema, anim core) | MERGED 2026-12-21; main is scene format 21 | next steps: sim/motion-blur use of velocity, joint channels in Curves, skel commands; BVH Y-axis fix in PR 602 (open) |
| Sims: PR 595 sim cache + boxless | MERGED 2026-12-22 | running, no PRs yet: "make sims work together" (~50-60 d, also wires `scene_dirty_range`), "weather" (~15 d) |
| PR 586 unified cloth solver | MERGED 2026-12-21 | follow-ups: free buckles on the cloth gate, nightly ZOZO compare, GPU clocks, warm-start training |
| Texturing build (Substance-style painter for fields) | PR 599 open | one PR, ~16 agent days; 4 owner decisions unanswered |
| Import-base (characters) | PR 585 merged; phase 2 (joints + weights incl. hands) = PR 603 open | owner's verdict on the private skin/graft re-render is open; then breast tissue build |
| PR 598 Rust audit (`docs/audit/RUST_AUDIT.md`), PR 601 its speed-ups | 598 open, 601 MERGED | later ports: fracture inside test, sound mesh filling, retopology; owner call open on dropping numpy twins. PR 597 (compiled core required outside tests) MERGED |
| Other open PRs | open | 605 Rendered view freeze + lighting presets, 606 software-Vulkan crash in the field reader, 572 CI quarantine (conflicts, no thread) |
| Holds / later | | cloth as field (HOLD), modeling follow-ups, snow temperature (MPM has no temperature field), voice conversion, neural field, asset browser, splatchar retirement (own phase) |

## Infrastructure
- Runners: Obelisk (RTX 4090, label `local-gpu`) and MoonHome (RTX 4080, label `moonhome`, `target=moonhome`). ALWAYS pin the GPU target (slang-render `cmd=` needs `target=obelisk` AND `gpu=4090`); unpinned runs can land on RunPod.
- RunPod: about $8 credit (2026-12-21); deliberate use only; terminate pods when done. The receiving project gets both runners, the RunPod credit and the Actions secrets.
- CI: merge queue on `main` (squash). PR bodies start with the attribution lines the project requires. PR mechanics and gotchas: `memory/pr-shepherd.md`.
- Tests: `pytest -q` (`docs/TESTING.md`); components `pytest tests/components`. The owner's shared folder `orrun-fx/` (judge rounds, reference photos, research docs) is not in the repo; ask him to copy it over.
