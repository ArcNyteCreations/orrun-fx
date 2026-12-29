# SPDX-License-Identifier: GPL-3.0-or-later
"""Orrastra: node-based simulation and VFX engine built on Slang and Vulkan.

Planning stage: package skeleton only. See docs/ARCHITECTURE.md.
"""

import os

# numpy's matrix maths (OpenBLAS) starts a thread per processor, and on many they mostly wait for each other: a 432 x 432 inverse took 490 ms
# on 24 of them and 11 ms on 4 (2026-12-29). Read once, when numpy loads.
MATHS_THREADS = min(4, os.cpu_count() or 1)
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(MATHS_THREADS))

# The one place the version lives (pyproject reads it from here). SemVer: a pre-release ends in -rc.N and goes
# out on the preview channel; a release tag is "v" + this. docs/RELEASES.md
__version__ = "0.1.0-rc.1"
