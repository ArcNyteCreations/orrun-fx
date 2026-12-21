---
name: release
description: Read for version source, tag release flow, licensing decisions
---
Status: merged (PRs 360, 416; 2026-12-15)
- Version only in src/orrunfx/__init__.py (0.1.0-rc.1, SemVer); CI builds X+ci.N. Release = push tag v<version> on a main commit (owner's go only); windows-app.yml builds, tests and publishes installer, SBOM, sigstore bundles, SHA256SUMS; -rc = pre-release (preview channel). Notes: packaging/release/notes.py. Updates: src/orrunfx/updates.py (prefs updates.channel). Docs: docs/RELEASES.md.
- Known limitations list: packaging/release/known-issues.md (`- #issue fixed-by #PR: text`).
- Licensing decision (owner 2026-12-14): warp-lang wheel statically links NVIDIA CUDA libs (non-free). Added GPLv3 section 7 CUDA exception (LICENSE-CUDA-EXCEPTION.txt, agreed with co-copyright holder) and voice FX (GPL pedalboard/parselmouth) run in own process (`orrunfx.exe --voicefx`) never importing Warp. docs/LICENSING.md, CACHE_FORMATS.md.
- Owner rule: owner runs NO tests by hand; clean-machine test is automatic (windows-app.yml job clean-machine). Release job also runs orrunfx.cloud.full_runs check.
- Code signing held for pre-release: ship unsigned, release notes say so; needed before stable.
- Not done then: B32 node goldens.
