# Moving day: hand Orrun FX to the friend's project (NOT SCHEDULED)

> The owner called off the move for now (2026-12-21 20:24 UTC). Keep this checklist for later and refresh the facts
> (open PRs, the folder copy) before using it.

## Order of work
1. Let running work finish and merge: PRs 594, 595, 597, 598 and the texturing build's PR. Hold net new work while moving.
2. The handoff thread adds their final rows to STATE.md and BUNDLE_INDEX.md and rebuilds the bundle. If the Rust or texturing
   threads added shared files after the folder copy, the copy is refreshed once.
3. Owner OKs merging PR 596, last, so a fresh clone of `main` has these docs.
4. Owner passes on the `orrun-fx-handoff` folder (see the table below).
5. Receiver sets up (below) and pastes the first message.
6. Old project stops: start no more threads here and check it has no scheduled tasks left (none on 2026-12-21), so
   two projects never drive the same repo and GPUs.

## Does not travel with the repo
| What | What to do |
|---|---|
| Old project's shared files (`orrun-fx/`) and published pages | On Obelisk, folder `Cgen\orrun-fx-handoff` (README.md indexes it: `artifacts/` = 18 pages offline, `project-files/` = useful shared files). Owner passes it on by hand, after deleting its `_to_delete` subfolder (leftover transfer zips). Licensed and private assets and the friend's scan renders are left out. Files added after 2026-12-21 20:00 UTC need one more copy. `handoff-move/orrun-fx-plans.zip` is the small plans-only version |
| Project memory | Already condensed into `docs/handoff/memory/` |
| Chats, threads, private claude.ai pages, project instructions and settings, connectors, scheduled tasks | Do not travel. Unfinished work is in STATE.md |
| Licensed character assets (CC4 and similar) and the friend's scan | Never in the repo, CI or project files. They stay on the owner's PCs; hand over directly if the licence allows |
| Links from the old Claude account to the owner's PC (folders, remote control) | Do not travel. The receiver uses the CI runners, or connects their own Claude app |

## Receiver sets up
- **GitHub:** write access to `ArcNyteCreations/orrun-fx` (the owner adds the friend), their GitHub connected to
  Claude, the Claude GitHub App installed for the repo (an organization owner may have to approve it).
- **Claude project:** new project, add the repo, paste the instructions below.
- **Runners:** Obelisk and MoonHome stay registered to the repo, nothing to re-register. The PCs must be on; after a
  reboot Obelisk sits at the login screen (breaks real-click tests).
- **Secrets and RunPod:** repo Actions secrets (including the RunPod key) stay with the repo. About $8 RunPod credit
  (2026-12-21) is on the owner's account; the owner shares dashboard access or tops up if the receiver needs to see it.
- **Models:** routine threads on Claude Sonnet 5.6, core code and look work on Opus.

## Project instructions to paste
```text
This project continues Orrun FX (github.com/ArcNyteCreations/orrun-fx). Start every thread by reading
docs/handoff/BUNDLE_INDEX.md and CLAUDE.md; open other handoff files only when the task needs them. Follow the owner
rules in docs/handoff/START_HERE.md. Max 3 working threads. One PR per piece of work. Pin every GPU run to a runner.
Update docs/handoff/STATE.md with what you did. (docs/handoff/PROJECT_INSTRUCTIONS.md is the old December version.)
```

## First message to paste
```text
Read docs/handoff/BUNDLE_INDEX.md in ArcNyteCreations/orrun-fx. Then compare its open work against the live state
(open pull requests, the last 20 merged ones, main's latest CI run, and whether both GPU runners pick up jobs).
Reply with what is out of date, what is unfinished, and what you would do first. Do not start any work yet.
```
