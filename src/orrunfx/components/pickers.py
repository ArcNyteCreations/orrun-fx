# SPDX-License-Identifier: GPL-3.0-or-later
"""Choose the right file from a GitHub release for this machine (``asset = "module:function"`` in components.toml)."""

from __future__ import annotations


__all__ = ["uv_for_platform"]


def uv_for_platform(names: list[str]) -> str:
    """Astral's uv release archive for this machine (Windows zip, Linux gnu tarball)."""
    import platform
    import sys

    arch = "aarch64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"
    if sys.platform.startswith("win"):
        want = f"uv-{arch}-pc-windows-msvc.zip"
    elif sys.platform == "darwin":
        want = f"uv-{arch}-apple-darwin.tar.gz"
    else:
        want = f"uv-{arch}-unknown-linux-gnu.tar.gz"
    if want not in names:
        raise RuntimeError(f"no {want} among {names}")
    return want
