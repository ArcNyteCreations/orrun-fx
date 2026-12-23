# SPDX-License-Identifier: GPL-3.0-or-later
"""Temporary: the fire gate in calmer and livelier air, to choose the presets' turbulence."""

import sys

from orrunfx.gas import fire_gpu

if __name__ == "__main__":
    sys.argv[1:] = ["campfire=1.0,1.5,2.0", "wreckage_fire=1.5,2.0"]
    fire_gpu.main()
