# SPDX-License-Identifier: GPL-3.0-or-later
"""The compiled core is built with one pinned Rust release (backlog B39): native/orrunfx-core/rust-toolchain.toml.
Jobs that run maturin from the repo root don't see that file, so their `toolchain:` input must name the same
release. A moving `stable` or `nightly` would let a new clippy lint or compiler turn CI red with no change here."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_every_rust_toolchain_in_ci_is_pinned_to_the_core_s_release():
    channel = tomllib.loads((ROOT / "native/orrunfx-core/rust-toolchain.toml").read_text())["toolchain"]["channel"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", channel), f"pin an exact release, not {channel!r}"
    seen = []
    for wf in sorted([*(ROOT / ".github/workflows").glob("*.yml"), *(ROOT / ".github/actions").glob("*/action.yml")]):
        lines = wf.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if "dtolnay/rust-toolchain@" not in line:
                continue
            m = next((re.search(r"toolchain:\s*\"?([\w.-]+)\"?", n) for n in lines[i + 1 : i + 4] if "toolchain:" in n), None)
            assert m, f"{wf.name}:{i + 1}: rust-toolchain step without a `toolchain:` input"
            seen.append((wf.name, m[1]))
    assert seen, "no rust-toolchain steps found"
    for name, tc in seen:
        assert tc == channel or re.fullmatch(r"nightly-\d{4}-\d{2}-\d{2}", tc), (
            f"{name}: toolchain {tc!r}; use {channel!r} (rust-toolchain.toml) or a dated nightly"
        )
