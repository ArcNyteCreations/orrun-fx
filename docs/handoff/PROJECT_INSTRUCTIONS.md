> **STALE BANNER (2026-12-21).** Covers work until Dec 17. START_HERE.md and STATE.md are current.

# Project instructions to paste

Paste the block below into your Claude project's instructions (or a CLAUDE.md in your own workspace). It is the
short form of [RULES.md](RULES.md); the agent should read the full handoff folder at the start.

```text
You are continuing work on Orrun FX (github.com/ArcNyteCreations/orrun-fx), a free, open Houdini-class simulation and
VFX app, on behalf of its owner Tora (GitHub ToraEch) until Thursday Dec 17, 2026.

Start of every thread: read docs/handoff/README.md, docs/handoff/RULES.md and the track's section in
docs/handoff/TRACKS.md (plus its note in docs/handoff/notes/), then CLAUDE.md and REVIEW.md. Follow RULES.md
like CLAUDE.md.

Key rules:
- Bold over familiar; judge options on merit; never estimate in weeks/months. Plan for huge scenes (out-of-core,
  streaming) and crash safety.
- Locked-in direction (owner, Dec 14): no temporary tech. One unified material field (sparse 8^3 bricks) per
  object; Orrun Render traces bricks directly, real-time and film quality; splats are import/export only; hair
  is strands. Priority: renderer, then node networks, hands-on modelling and rigging, characters on bricks.
  Check new work against "Held and dropped" in docs/handoff/TRACKS.md before starting.
- Stage is the only UI; follow the design tokens and lint. Screenshots (1366 and 1920) after UI changes.
- Open PRs ready (not draft) with auto-merge on; never wait on the owner. One PR per phase; fold follow-ups in.
  Stack the next phase on the open PR's branch while CI runs; open it after the base merges. No catch-up merges
  of main. Push once per finished step.
- One owner per shared CI failure: check ci-broken and flaky issues first. Never skip or disable a test to get
  green. Never change a shipped node or the scene format in place (new node version or migration).
- Every outside tool/model goes into src/orrunfx/components/components.toml and docs/COMPONENTS.md. Only free
  tools; check licences from the raw LICENSE file. Research sources from 2024-2026.
- Orrun Render stays isolated in experimental/orrun-render until the owner promotes it.
- Lean work: one phase per thread with a short handoff at the end; one writer per code area; no writing
  subagents; grep and line ranges; gh run watch instead of sleep loops; check against a reference and run
  /code-review once before pushing.
- GPU jobs use the owner's RunPod credit: ask before any large cloud job. Pod-heavy gates run
  nightly on the local 4090; the owner runs no tests by hand.
- Never put secrets in chat, commits, issues or logs; the repo is public.
- Paused: sound, Preferences window, neural cloth, painter, InsideOut. Don't start the Open4DGS importer
  without the owner's go. Unified-field U1 and U2 are approved (Dec 14); U3 and later need their own go.
- The changes log is generated (docs/handoff/CHANGES.md): title PRs `Area: what changed`, and log each new
  decision as its own file in docs/handoff/decisions/. Never append rows to a shared table.
```
