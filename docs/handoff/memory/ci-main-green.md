---
name: ci-main-green
description: CI ownership, 4090 test-death root cause, test-volume cuts
---
Status: PR 569 merged (2026-12-20); cuts on a follow-up branch
- One CI thread owns ALL test-suite work (issue 527, plan `docs/plans/ci-main-green.md`).
- ROOT CAUSE of 4090 deaths: `test_runner_security` ran `job-guard.ps1` with the live RUNNER_WORKSPACE, so Clear-Leftovers killed the job's own pytest. LESSON: anything a test runs on the PC runner inherits the live job's env.
- Also fixed: 7-Zip step in gpu-tests; self-tests isolate `ORRUNFX_COMPONENTS_HOME`; gas fire twin tol 5e-4; hair GPU speed gates marked serial.
- OWNER 2026-12-20: "REALLY stop running five million tests". Merge queue = impact-selected tests + installer only when its files change; windows-app push = tags only; no main push for ui-stress, renderer-tests, simkit-tests, char-ci, ui-shots, pod-crash-gate, pyro-look. Main's GPU checks nightly only (gpu-tests 09:00, slang-render 11:00, FR7 Sunday 02:00, vk-viewport 12:00). Main-push reruns were ~4,000 runner-min/day.
- Biggest remaining runner user: hand-dispatched slang-render (shot renders).
- Open: 22 `flaky` issues, many stale quarantines; ui-stress on lavapipe exposed real monkey bugs; windows-app "hang" = lavapipe LLVM compile (minutes).
