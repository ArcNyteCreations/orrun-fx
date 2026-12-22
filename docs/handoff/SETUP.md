> **STALE BANNER (2026-12-21).** Written for the Dec 17 handover: the splatchar install, the llvmpipe GL test and Warp advice are out of date (OpenGL viewport removed in PR 583). Runner facts: STATE.md section 4.

# Setup for a new driver

## 1. Access

- GitHub: Write on `ArcNyteCreations/orrun-fx` (the owner adds you). Read on the others is optional.
- Claude: your own account. Connect GitHub at claude.ai/connect-github and make sure the Claude GitHub App can
  reach the repo (the owner may need to approve it for their repos).
- You need **no secret on your side**. CI already has `RUNPOD_API_KEY` (RunPod pods for GPU jobs) and
  `GH_RUNNER_PAT` (registers pod runners) as repo secrets. Never paste a secret into chat, an issue, a PR, a
  commit or a log. The repo is public.
- If a job ever needs a new secret, ask the owner to add it under Settings > Secrets and variables > Actions.

## 2. Cloud environment for Claude Code on the web

Create an environment (Claude Code > environments) for your project with:

- **Network:** limited, with package managers allowed (pypi, crates, npm, GitHub) plus `omlc.org` (Prahl
  haemoglobin tables for the skin model). Hugging Face and blob storage hosts are not needed for normal work.
- **Setup script** (installs the repo's log trimmer for every session; cloud sessions start one folder above the
  repo, so the repo's own `.claude/settings.json` hooks don't load):

```bash
#!/bin/bash
# orrun-fx: install the repo's log-trimming hook for every session. Remove this block to turn it off.
if [ -f orrun-fx/.claude/hooks/trim_bash.py ]; then
  python3 - "$(pwd)/orrun-fx/.claude/hooks/trim_bash.py" <<'PY'
import json, os, sys
p = os.path.expanduser("~/.claude/settings.json")
os.makedirs(os.path.dirname(p), exist_ok=True)
s = json.load(open(p)) if os.path.exists(p) else {}
hook = {"type": "command", "command": f"python3 {sys.argv[1]}", "timeout": 5}
pre = s.setdefault("hooks", {}).setdefault("PreToolUse", [])
if not any("trim_bash.py" in h.get("command", "") for e in pre for h in e.get("hooks", [])):
    pre.append({"matcher": "Bash", "hooks": [hook]})
json.dump(s, open(p, "w"), indent=2)
PY
fi
```

The trimmer pipes pytest, cargo, maturin, pip/uv, npm, make and `gh run view --log` through
`.claude/hooks/trim_output.py`. Skip it for one command with `#full`, or for a session with
`ORRUNFX_AGENT_FULL_OUTPUT=1`. Details: `docs/AGENT_WORKFLOW.md`.

## 3. Local dev env (in the container)

```bash
python -m venv /home/user/venv-fx && . /home/user/venv-fx/bin/activate
pip install -e 'orrun-fx[dev]' -e orrun-fx/packages/splatchar
pytest -q    # see docs/TESTING.md; run only the tests you touched before pushing
```

Gotchas seen by earlier threads:
- Qt tests: `QT_QPA_PLATFORM=offscreen`. App tests must uncheck `autocook_btn`, or a cook outlives teardown.
- GL tests need `apt-get install libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libxkbcommon0 libxkbcommon-x11-0
  libfontconfig1 libdbus-1-3 libxcb-cursor0 xvfb`, then `QT_QPA_PLATFORM=xcb xvfb-run -a pytest ...`.
  `test_gl_viewport::test_renders_scene` fails on Mesa llvmpipe on main too (not yours).
- `tests/app/test_field_ui.py` can time out in a cloud container on main too.
- Warp on CPU: `arr.numpy()` is a view of the buffer; copy before the next launch. `wp.empty` holds NaN.
- Cloud sessions can't download Actions artifacts (blob host blocked). Read results from job logs or
  `::notice::` lines instead.
- Software GL paints take ~0.4 s, so 16 ms UI gates are GPU-only (checked in `char-gpu-tests` on the 4090).

## 4. CI and merging

- Main is protected by required checks (no reviews); "Allow auto-merge" is on. After opening a PR **ready**,
  turn on auto-merge: `gh api -X PUT repos/ArcNyteCreations/orrun-fx/pulls/<n>/ccr/auto_merge -f merge_method=squash`
  in Claude cloud sessions, or `gh pr merge <n> --auto --squash` locally.
- PR CI: Linux Python 3.13 in full (only tests affected by the change, via the test-impact map), Windows 3.13
  "not slow", installer only when packaging changes. Audio, ZOZO and Blender jobs run only when their code
  changes (`where` job in tests.yml; add new modules there when audio/cloth/render code imports them). Main and
  nightly run everything. Docs-only PRs skip tests.
- Test impact selection (`src/orrunfx/cloud/impact.py`, docs/TESTING.md): main's Linux 3.13 run saves which
  test files ran each function to the Actions cache; PRs run only those. The full suite runs on shared files
  (pyproject, tests.yml, root conftest), native/ changes, or a module used by more than 80% of test files
  (`SHARED_FRACTION`, raised from 50% on 2026-12-13 because three in four PRs still ran everything).
- The CI doctor (`ci_doctor.py`) re-runs outside failures once and cancels jobs stuck past their usual time,
  but never before 60 minutes. Every job has its own `timeout-minutes` (Linux tests: 60). A re-run uses the
  PR's own tests.yml, so a PR opened before a CI fix needs main merged in once to pick it up.
- GPU: labels on the PR start GPU jobs: `renderer-bench` (Orrun Render bench), `char-gpu` (character/rig GPU
  tests). They run on the owner's 4090 PC runner when idle, else a RunPod 4090 pod. Each pod job costs roughly
  $0.10-$1. Don't add GPU labels to every push.
- The CI doctor (`ci-doctor.yml`) re-runs outside-cause failures once and cancels stuck jobs. Flaky tests open a
  `flaky` issue and are quarantined automatically. Red main opens one `ci-broken` issue. See
  `docs/TESTING.md` "Self-healing CI". Don't babysit CI; wait with `gh run watch`.
- Self-hosted runners are the owner's PC. A job guard there only accepts same-repo PRs, pushes, schedules and
  dispatches. Tests that run there see a real home folder: point HOME, HF_HOME etc. at tmp_path.

## 5. Pull request format

- Branch per phase (`claude/<topic>` is fine), PR ready, auto-merge on, one PR per phase.
- There is no PR template: give a short summary, how it was checked (tests, reference, numbers) and what is left. Start the body with who asked for the work.
- Screenshots of UI changes at 1366 and 1920 wide; put them in the PR (the owner's old flow posted them to
  project files).
