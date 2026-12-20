# CI: main green again (2026-12-19)

Owner: thread "CI: fix main's 4090 suite and Windows hang" (issue 527, `ci-broken`). One PR.

## Goal

Every workflow that is red on main for a reason inside the repo is either fixed, or, where the cause can only be
seen on the PC, made to name its cause on the next run, and then fixed in this same PR.

## What the logs showed (root causes, not retries)

| Workflow | Seen | Cause |
|---|---|---|
| gpu-tests (Obelisk 4090) | every main run since 14:08 UTC dies at 48-52 %: `[gwN] node down: Not properly terminated`, then the controller exits 1 with no summary (a replacement worker fails `OSError: [Errno 22]` writing to its pipe) | A worker process ends with no Python traceback. The PC's event logs (read 22:10 UTC) have no python.exe Application Error or WER report at any of the 7 times, and no driver reset then, so it is an exit or a kill, not an access violation. pytest-timeout's own stack dump goes to the worker's terminal, which xdist throws away, so the log can't say which test. |
| windows-app (installer) | "hung" an hour on the lavapipe self-test; cancelled at the 60-min job limit | Not a hang: the 48 px picture check took 2611 s. gdb on the same check here (Mesa 25 lavapipe) shows one thread in LLVM's optimiser compiling the path tracer: 383 s cold, 44 s with a warm shader cache, ~4 GB RAM. The last 12 green runs took 192-2035 s for the same check, so the job was already at the edge; PR 526 (motion blur) made the kernel bigger. `GALLIVM_PERF=nopt` crashes lavapipe (stack overflow), so it is no way out. |
| ui-stress | every seed that adds a sim fails: `no Vulkan device for the sims ... lavapipe ICD not set` | The sims build on Vulkan (simkit) now; the stress job installs no Vulkan driver (Linux: no mesa-vulkan-drivers; Windows: no lavapipe). |
| vk-viewport (obelisk-2) | `native_windows` false since PR 562: `start_screen_on_top` false, no stray widgets | Unknown from the log: the gate does not say what window is on top instead. |

Out of the brief but seen: renderer-tests (infra, one run), char-gpu-tests `start` (infra), flaky issues already
open (530 paint worker crash etc.).

## Found (2026-12-20)

The pinned run's trail showed all 8 workers stopped in the same second, two of them in
`tests/cloud/test_runner_security.py::test_guard_decisions[push|workflow_dispatch...]`. That test ran
`packaging/runners/job-guard.ps1` with the live job's `RUNNER_WORKSPACE`; for an allowed event the guard's
`Clear-Leftovers` stops every process under the runner's `_work` folder, which on the PC is the job's own venv
python: the pytest controller and every worker (Stop-Process, so exit 1 and no crash report). The guard now sweeps
only as the real hook or with `-ClearLeftovers`, and the tests never pass the runner's environment.

## Scope

1. `tests/orrunfx_trail.py` + `ORRUNFX_TEST_TRAIL`: each pytest process logs `start`/`end` per test (fsynced) and
   faulthandler stacks (native crash, or a hang 30 s before pytest-timeout ends the worker). gpu-tests prints the
   unfinished tests and stacks when the suite step fails.
2. gpu-tests `target` input (`obelisk`: the PC's 4090 only, never a pod) so a hand-started run can be pinned.
3. One pinned gpu-tests run of this branch; fix the test or code it names, in this PR.
4. ui-stress installs Mesa lavapipe (Linux apt; Windows the installer's `mesa-lavapipe` component).
5. windows-app: the self-test report splits `first_sample_s` (compile + one sample) from the rest; the lavapipe
   step gets its own 60-min limit and the job 100 min (cost stated in the workflow). The slow first CPU picture is
   a product problem for PCs with no GPU and is reported to the owner as its own item, not fixed here.
7. Owner 2026-12-20 00:10 UTC: main's GPU checks run nightly, not after every merge (they take the PC's screen
   and hold Obelisk for hours): gpu-tests loses its push trigger (its 09:00 UTC schedule runs every test),
   slang-render gets a nightly 11:00 UTC run of its default sections (the Sunday FR7 run stays), vk-viewport a
   nightly 12:00 UTC run. PR runs with the gpu label and hand dispatches are unchanged.
6. vk-viewport gate reports what is on top of the start screen (`on_top_instead`); fix the cause in this PR.

## Out of scope

Shrinking the path tracer for lavapipe (renderer work), the open `flaky` issues, RunPod, MoonHome's
VK_ERROR_DEVICE_LOST (no log in reach here), infra-only failures that the CI doctor re-runs.

## Acceptance

- The trail names the test a dead worker was in, checked here with a killed, a segfaulting and a hung test.
- A pinned gpu-tests run of this branch on Obelisk passes the full suite step, or its trail names the culprit
  and the fix for it is in the PR with a pinned re-run passing.
- ui-stress runs no seed into "no Vulkan device" (checked on the PR's own run of the stress job when it runs, else
  by its install steps on this branch).
- windows-app passes with the picture check's time printed.
- vk-viewport gate passes on obelisk-2, or `on_top_instead` names the window and the fix is in the PR.
- A fresh-subagent check of the diff against this plan, reported in the PR.
