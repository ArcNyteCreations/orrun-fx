# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical characters in Orrun FX: the adapter to the character core (``packages/splatchar``).

- ``commands``: the commands (and MCP tools) for a character in the scene, in the ``char_body`` group.
- ``orrunfx.scene.scene.Character``: a character in the scene (package, pose keys, level of detail).
- ``orrunfx.solvers.character``: the solver that runs its fat and skin sim with the other solvers.

The character core needs only numpy, scipy, Warp and USD.
"""

from __future__ import annotations

import importlib.util


def available() -> bool:
    """Whether the character core is installed (``pip install ./packages/splatchar``)."""
    return importlib.util.find_spec("splatchar") is not None
