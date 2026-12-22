---
name: org-move-merge-queue
description: Repo org move and merge-queue rules; owner declined repo-setting asks
---
Status: done (2026-12-14)
- Repo is ArcNyteCreations/orrun-fx (public org, GitHub Team on the org). Old-name sessions lose the GitHub API. Merge queue is a branch RULESET (squash); classic protection cannot hold one.
- Required checks: windows-latest / Python 3.13, ubuntu-latest / Python 3.13, ZOZO cloth backend (CPU), Blender render (bpy), windows-app build/install/self-test. `merge_group` support ships in CI (sharded). PC job guard refuses merge_group (PR 390 keeps queue Windows runs hosted).
- Hosted jobs capped ~20 until GitHub's plan sync lifted it to 60 (support ticket filed; fixed by 2026-12-15).
- Declined by owner 2026-12-13 (never raise again): moving GH_RUNNER_PAT/RUNPOD/ANTHROPIC secrets into a GitHub Environment, "require approval for outside collaborators' workflows", moving PC runners off the owner's Windows account.
