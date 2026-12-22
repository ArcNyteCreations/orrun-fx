---
name: speed-vs-testing-round
description: Judge verdict on skipping tests; ranked CI speed changes; queue gotchas
---
Status: merged (PRs 465, 472; 2026-12-16)
- Measured: 58 PRs in ~28 h, median open->merged ~2 h; PR tier 11 min, queue 21 min; slow PRs = threads iterating against 4090 gates. 5/5 judges: skipping tests is NOT worth it.
- Built: doctor queue quarantine (test failing 2+ queue candidates), reroute of jobs stuck on an offline/wedged PC runner, slang-render `target auto`, `gpu / <check>` commit statuses; gpu-tests split into 3 pods (parts 10/14/25 min; ZOZO+NeDO in the last part) with PRs running only affected GPU tests.
- Cards: owner declined cheaper cards for now (speed budgets tuned on a 4090; slower cards overrun the 60-min pod limit). Pods cannot use actions/cache (no zstd): durations map goes as an artifact.
- Gotchas: a push to a PR branch sitting in the merge queue is silently refused (check `git ls-remote`); a dequeued PR keeps its old head. Run `tests/components` too (drift test fails on any new urllib module not under `[network]` in `components.toml`).
- Flaky: ZOZO coat-in-shirt layer test 79.2% vs 80% bar (issue 473).
