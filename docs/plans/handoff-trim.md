# Plan: trim context into a portable handoff (2026-12-18)

**Goal.** A fresh agent system (no project memory, no chat, no threads) can clone the repo, read two files, and resume
exactly where the project stands: goals and bars, owner rules, locked decisions, state per track, open work, and how to
build, test and run CI/runners.

**Scope.**
- `docs/handoff/START_HERE.md`: goals, bars, owner rules, locked decisions, how to work (CI, PRs, runners, tokens).
- `docs/handoff/STATE.md`: current state per track, open work (branches, threads), pending owner calls, pointers.
- README.md in docs/handoff gets a pointer; stale docs get a "superseded for current state" banner only.
- A prune list (stale memory notes, shared-folder archives) for the owner to approve. Nothing is deleted in this PR.

**Out of scope.** Rewriting ROADMAP_FULL/TRACKS/PRE_RELEASE/BACKLOG bodies; deleting memory notes or files;
verbatim export of all ~65 memory notes (listed as follow-up); any GPU run.

**Acceptance checks.**
1. START_HERE.md + STATE.md read alone (no memory) give every owner rule and every locked decision in project memory.
2. Every PENDING/in-flight item in project memory is either in STATE.md (if still current) or on the prune list (if stale/merged).
3. Every file path/doc named in the two files exists in the repo (scripted check).
4. No secrets, no owner personal details; no deletions in the diff.
5. Fresh-subagent review against this plan, reported in the PR.
