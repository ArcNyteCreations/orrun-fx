# SPDX-License-Identifier: GPL-3.0-or-later
"""The look shots of docs/plans/painted-areas.md alone: poured sand and snow, a cut cloth, an aimed blast and a drawn crack
(sims_shot_gpu.py makes them; slang-render's cmd input takes a script without arguments)."""

import os
import sys

from orrunfx.app import sims_shot_gpu

if __name__ == "__main__":
    os.environ.setdefault("ORRUNFX_SHOT_ONLY", "sand_pour,snow_pour,sword_cut,door_blast,drawn_crack")
    sys.exit(sims_shot_gpu.main())
