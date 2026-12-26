# SPDX-License-Identifier: GPL-3.0-or-later
"""The poured sand and snow of sims_shot_gpu.py alone (slang-render's cmd input takes a script without arguments)."""

import os
import sys

from orrunfx.app import sims_shot_gpu

if __name__ == "__main__":
    os.environ.setdefault("ORRUNFX_SHOT_ONLY", "sand_pour,snow_pour")
    sys.exit(sims_shot_gpu.main())
