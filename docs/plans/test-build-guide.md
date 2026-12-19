# Plan: Windows test build and try-it guide (2026-12-18)

**Why.** The owner wants to start testing the app by hand (modelling, hard surface, sculpting, rigging) and with an
AI, now that skin and the renderer are doing better. They need something to install and a short guide.

**Goal.** One click makes an installable, unsigned Windows build of main that is published as a GitHub pre-release
(not an rc, no `v*` tag), plus `docs/TRY_IT.md` to follow after installing.

**Scope.**
1. `windows-app.yml`: `workflow_dispatch` input `publish_test_build` (main only) -> job `test-build` publishes the
   installer the same run built, self-tested, silently installed and clean-machine tested, as pre-release
   `test-<date>-<sha7>` with SHA256SUMS. No gate run, no notes script, no signing.
2. The built-app self-test now fails if the frozen app has no compiled Rust core (`checks.native_core.compiled`):
   sculpt and brick stores need it. (Main's installer job already builds and installs it; this makes it checked.)
3. `docs/TRY_IT.md`: install, modes (Object/Edit/Sculpt/Rig, Ctrl+Tab pie), three 10-minute exercises (hard-surface
   part with knife and bevels, a sculpt, a hinge/piston rig), where to report problems, and the MCP setup as it
   is today. The "connect an AI" section is replaced when the AI thread's search/execute tools work.
4. Copy of the guide in project files.

**Out of scope.** Tagging rc.1; code signing; any GPU run; changing the MCP server or making it launchable from the
installed exe (found: the exe is a windowed build, so stdio MCP needs a Python install today; reported to the AI
thread); the Slang/Vulkan hold.

**Acceptance.**
- Workflow YAML parses and `pytest tests/cloud -q` passes (runner-security and native-core tests read workflows).
- The run on main that publishes the build shows self-test `native_core.compiled = true`.
- A fresh-subagent check finds every key and node name in the guide in the docs/code.
