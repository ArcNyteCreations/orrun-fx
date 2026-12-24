# SPDX-License-Identifier: GPL-3.0-or-later
"""The taps', hoses' and drains' look shots of sims_shot_gpu.py on a hardware GPU (slang-render's cmd input,
target=moonhome app=true; cmd takes no arguments, so this names them). Docs: docs/plans/taps-and-hoses.md, T9."""

import os
import sys

from orrunfx.app.sims_shot_gpu import main

if __name__ == "__main__":
    os.environ.setdefault("ORRUNFX_SHOT_ONLY", "tap,drain,hose,ring")
    sys.exit(main())
