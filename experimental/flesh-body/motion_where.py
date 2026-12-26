# SPDX-License-Identifier: GPL-3.0-or-later
"""motion_check.py on short shots, at 24 and 48 steps a frame, naming the body parts whose skin is crossed.

slang-render cmd=experimental/flesh-body/motion_where.py app=true target=moonhome"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import motion_check

if __name__ == "__main__":
    motion_check.main(short=True)
