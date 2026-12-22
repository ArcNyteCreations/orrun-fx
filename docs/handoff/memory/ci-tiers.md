---
name: ci-tiers
description: CI test tiers, generated changes log, shards, merge-queue config
---
Status: merged (PR 372, 2026-12-14); later cuts in ci-main-green
- PR quick tier = not slow/serial, no coverage, tests >8 s left to main (`orrunfx.cloud.pr_tier`, durations cached by main's Linux 3.13 run). Required check names unchanged (ubuntu/windows 3.13, ZOZO, Blender, installer). Audio + compiled core Linux-only on PRs.
- Release gate `orrunfx.cloud.full_runs` (tests, gpu-tests, ui-stress on the exact commit). CHANGES.md is GENERATED (`orrunfx.cloud.changes_log`, "Changes log" issue); decisions = one file each in `docs/handoff/decisions/`.
- Owner decisions: tests.yml has NO push trigger (queue + nightly cover main; nightly writes durations/impact maps); queue default 4 parts; Dependabot action PRs run 1 part, tests/cloud only; prefer landing fast and fixing forward.
- Nightly GPU look checks post stills to "Look check: <name>" issues (label look-judge); a judge round must read them before rc.1. Markers `gpu_repeat`, `look_still`.
- Repo is in org ArcNyteCreations (Team plan, 60 hosted jobs once sync'd). GH_RUNNER_PAT got 403 on the new org (runner pick falls back to hosted). Pod images `ghcr.io/arcnytecreations/{orrun-fx,splatchar}-gpu-runner`; slang-render installs `libnvidia-gl-<major>` when a RunPod host lacks graphics libs.
