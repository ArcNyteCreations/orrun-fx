---
name: pr-shepherd
description: Playbook for opening/queueing/unsticking PRs on the org repo; CI gotchas
---
Status: standing playbook (shepherd thread stopped 2026-12-17)
- Auto-merge: PUT `pulls/N/ccr/auto_merge -f merge_method=squash` (queue squashes). No REST dequeue; a queued branch cannot be pushed, so fixes go in a small separate PR. Dequeued PRs lose auto-merge: re-PUT. After pushing, check pull_request runs exist; if none, PUT `update-branch`; a conflicted PR gets no runs.
- Stacked branches: merge the base's FINAL head first, then main; never open a stacked PR before its base merges. Modeling/sculpt PRs: auto-merge OFF until the owner approved shots.
- CI failures: builders fix their own code; shared break = check open `ci-broken`/`flaky` issues first, else open one + small PR. Rules enforced by tests: QTimer.singleShot needs a context obj; no wall-clock asserts (`check_speed`/`assert_fast`); command API frozen; new files 0 ty diagnostics; Rust fmt + clippy -D warnings; no `always()` on self-hosted jobs.
- Local tests: `PYTHONPATH=$PWD/src QT_QPA_PLATFORM=offscreen`.
- "Blocked" with all green but no test jobs = invalid workflow YAML (": " in an unquoted step name). Installer `cannot find the path` = path > MAX_PATH. Queue "shutdown signal" mid-pytest = 16 GB runner OOM. Windows "worker crashed" = pytest-timeout. After a PC power cut jobs show BlobNotFound: rerun-failed-jobs once.
- Both PC runners (Obelisk 4090 + obelisk-2) share ONE GPU: GPU jobs call `packaging/runners/gpu-lock.ps1 -Acquire`. RunPod: below $1 balance wait for local GPU; terminate pods when done; owner approval to cancel Obelisk nightly.
- Proxy blocks: repo variables, rulesets, runner status, artifact downloads.
