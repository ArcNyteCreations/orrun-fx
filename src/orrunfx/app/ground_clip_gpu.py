# SPDX-License-Identifier: GPL-3.0-or-later
"""The far and the moving views of :mod:`ground_shot_gpu`: the canyon, the desert, the moving-camera clip and how long the fine ground takes to catch up in free flight
(slang-render workflow, ``cmd``)."""

from __future__ import annotations

import sys

from orrunfx.app.ground_shot_gpu import main

if __name__ == "__main__":
    sys.exit(main(("wide", "desert_low", "catch_up", "clip")))
