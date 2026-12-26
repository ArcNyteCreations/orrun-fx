# Handoff: taking over Orrun FX work (Dec 13 to Thursday Dec 17, 2026)
> **Current state: read [START_HERE.md](START_HERE.md) and [STATE.md](STATE.md) first (2026-12-18). This README is Dec 13 history.**

This folder is for a collaborator who drives Orrun FX with **their own** Claude account while the owner (Tora,
GitHub `ToraEch`) waits for a usage reset on Thursday. Until now the work ran as many parallel Claude Code
threads inside one Claude project. The threads, the chat and the project memory don't carry over to another
account, so everything needed to continue is written down here.

Never share the owner's login. You work under your own GitHub and Claude accounts, as a collaborator on the repo.

## Read in this order

1. **This file**: what the project is, what to do first.
2. [RULES.md](RULES.md): the owner's standing rules and decisions. Follow them like CLAUDE.md.
3. [TRACKS.md](TRACKS.md): every roadmap track, its state, its open PR and its next step.
   [ROADMAP_FULL.md](ROADMAP_FULL.md) (every track, including paused and queued ones) and
   [PRE_RELEASE.md](PRE_RELEASE.md) (what the first pre-release candidate, `0.1.0-rc.1` on the preview channel,
   needs: scope, blockers, order) are the plan. All three were rewritten on Dec 14 to the owner's locked-in
   direction (unified field, bricks rendered directly by Orrun Render, splats import/export only, no temporary
   tech; priority renderer, node networks, hands-on modelling, characters on bricks). The pre-release scope
   (PRE_RELEASE section 1) and Windows-only are confirmed by the owner.
4. [SETUP.md](SETUP.md): access, the cloud environment setup script, secrets, CI and auto-merge mechanics,
   local test gotchas.
5. [PROJECT_INSTRUCTIONS.md](PROJECT_INSTRUCTIONS.md): text to paste into your Claude project's instructions.
6. [notes/](notes/): the last phase handoffs written by the threads (renderer, rig, sparse solvers, Stage UI).
   Each says the state, numbers, lessons and what is next.
7. Repo docs you'll need per area: `CLAUDE.md`, `REVIEW.md`, `docs/AGENT_WORKFLOW.md`, `docs/TESTING.md`,
   `docs/ROADMAP.md`, and the area doc named in TRACKS.md.

## What Orrun FX is

A free, open (GPL-3.0-or-later) Houdini-class simulation and VFX app for a film: Python + NVIDIA Warp solvers
(rigid, SPH liquid, sparse smoke/fire, VBD and ZOZO cloth, destruction, hair, muscle flesh), a node graph, a Qt
desktop app with its own "Stage" UI, an MCP server so AI agents can drive it, a Rust compiled core for hot paths
and huge out-of-core scenes, anatomical characters (`src/orrunfx/character/core`), and its own path tracer, Orrun Render
(`experimental/orrun-render`, isolated until promoted), which is being built to trace the unified material
field's bricks directly, real-time and at film quality. Blender is used only for compositing.

The north star: bold over familiar, and future-proof for a "living town" scene (about 10 billion elements, live
sims, a rigged character interacting) without ever losing hours of work to a crash.

## Repositories

| Repo | State | You need |
|---|---|---|
| `ArcNyteCreations/orrun-fx` | **Active.** All work happens here. Public. | Write access |
| `ToraEch/insideout` | Frozen (old Blender add-on; character generation moved into orrun-fx). | Read only, optional |
| `ToraEch/Anatomical-splat-character` | Archived; fully imported into `orrun-fx/packages/splatchar` with history. | Read only, optional |

## Steps for Tora (the owner), before the handoff

1. **Add the collaborator** on GitHub: orrun-fx > Settings > Collaborators > Add people, role **Write**.
   (Optional: Read on insideout. The archived repo can stay as it is.)
2. **Know what Write access means here**, and decide you're fine with it:
   - Their branches are same-repo branches, so CI runs them with the repo's secrets. GPU jobs rent RunPod pods
     on your RunPod key and prepaid credit, and some jobs run on your PC runners (the job guard lets through
     same-repo PRs of `ArcNyteCreations/orrun-fx`, whoever pushed them).
   - Someone with Write can write a workflow that reads repo secrets. Only add someone you trust with your
     RunPod key. If in doubt, rotate `RUNPOD_API_KEY` and `GH_RUNNER_PAT` after Thursday.
   - Main is protected by required checks only (no reviews), and auto-merge is on, so their green PRs merge
     without you. That is the project rule ("never wait on Tora for PRs").
3. **Don't send any secret values.** The collaborator doesn't need the RunPod key or any token on their machine:
   CI uses the repo secrets. If they ever need one, set it yourself in the repo's Actions secrets, or share it
   through a password manager's share feature, never in chat, email, an issue or a commit.
4. **Share your private Claude docs** they may want (design docs are linked in TRACKS.md as claude.ai artifact
   links, which only you can open). Optional: the code and repo docs are enough to continue.
5. **Tell them about open decisions** (end of TRACKS.md) so they don't start work you haven't approved.
6. On Thursday: check merged PRs, and take back over from TRACKS.md plus their notes (ask them to append a
   short "what changed" section to this folder before handing back).

## Steps for the collaborator

1. Accept the GitHub invite. Connect your GitHub to Claude (claude.ai/connect-github) and install the Claude
   GitHub App on the repo if your org needs it.
2. Create a Claude project with `ArcNyteCreations/orrun-fx` as its repository. Paste
   [PROJECT_INSTRUCTIONS.md](PROJECT_INSTRUCTIONS.md) into the project instructions.
3. Set up your cloud environment as in [SETUP.md](SETUP.md) (setup script with the log-trimming hook; network
   allowlist).
4. **First, one deep review round** (once, not routine; the output is a ranked bug and findings list, not
   scores). It becomes your starting backlog and the baseline Tora compares against on Thursday.
   - **App and design:** the usual deep judges from [judges-harness/](judges-harness/) (RUN.md): function judges
     read `dump_ui` text, look judges get a few screenshots at checkpoints only.
   - **Four temporary code judges, text only, this round only:**
     - *Architecture:* module map and layering (one writer per area, UI-thread style contract), duplicate engines
       or parallel copies of one feature, dead code, hot Python paths the compiled core should own, test gaps.
     - *Principles:* the code against the repo's own rules: no in-place change to a shipped node or the scene
       format (versions and migrations instead), every outside tool in `components.toml`, AI always optional,
       crash safety (autosave, checkpoints, crash isolation), readiness for huge scenes (out-of-core, no RAM-only
       paths), and energy or mass checks in solvers.
     - *Security (deep):* CI workflows and secrets (who can run what on the self-hosted PC runners and RunPod,
       `pull_request_target` and fork PRs, token scopes), the live link (token file, localhost port, what an agent
       call can reach), MCP tools that touch files or run code, loading scene and cache files from strangers
       (unsafe deserialisation, path traversal), downloads in `components.toml` (pinned versions and hashes),
       dependency supply chain, and `unsafe` Rust. Each finding gets a severity and a proof of concept where safe.
     - *Researcher (current practice):* compares the repo with code practices from 2025-2026 sources only (older
       work as background, said so): Rust/Python boundary, typing, property-based tests and fuzzing of file
       loaders, GPU kernel testing, reproducible builds and SBOMs, agent-friendly repo layout. Each suggestion
       cites its source and says what it would change here.
   - Each finding gives `file:line`, what is wrong, why it matters and a suggested fix. Verify a finding before
     acting on it.
5. Pick tracks from [TRACKS.md](TRACKS.md). Start each phase in a fresh thread, give it the track's section and
   its note from `notes/`, and keep at most about 6 threads running at once.
6. The changes log is generated from merged PR titles (`docs/handoff/CHANGES.md`): title PRs `Area: what changed`
   and log each new decision as one file in `docs/handoff/decisions/`. Never append rows by hand.
