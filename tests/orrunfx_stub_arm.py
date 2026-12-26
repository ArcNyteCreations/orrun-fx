# SPDX-License-Identifier: GPL-3.0-or-later
"""A small test arm as a character package: quick to build, enough for the scene and the solvers."""

from __future__ import annotations

from pathlib import Path


def stub_arm_package(folder: str | Path, name: str = "Arm") -> str:
    """Write the arm into ``folder`` and return its package's path."""
    from orrunfx.character.core.package import publish
    from orrunfx.character.core.stub import stub_arm

    return str(publish(stub_arm(name), str(folder), note="stub arm").path)
