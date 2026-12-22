---
name: ci-supply-chain
description: Rules for workflows, deps, pinned actions, ty ratchet, Rust toolchain
---
Status: standing rules (since PR 316, 2026-12-14)
- All `uses:` are SHA-pinned; after adding one run `python packaging/ci/pin_actions.py` (Linux 3.13 job fails otherwise). Resolve tags with `git ls-remote`.
- CI pip installs are constrained to `uv.lock` via `.github/actions/lock-constraints`; run `uv lock` after dep edits.
- Required check "ubuntu-latest / Python 3.13" also runs ruff (F,E9,B) and a ty per-file ratchet (`packaging/ci/ty-baseline.json`). Local counts shift if `orrunfx_core` is installed: do not re-baseline from such a venv; fix stale baselines from CI log counts.
- Rust pinned to 1.100.1 (`native/orrunfx-core/rust-toolchain.toml`); fuzz uses nightly-2026-12-13. `rust` job runs only when native/ or tests.yml change.
- B10 (reader allocation caps) still owes a `CacheReader::read` fuzz target.
- Gotcha: force-push is blocked in agent sessions; after a squash merge use a fresh branch.
