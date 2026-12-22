# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a brush stroke's time goes on a PC GPU (not collected by pytest): paint_mode_shots.py's code mode check with
its sampler on (``PAINT_PROFILE`` lines). A script of its own because slang-render.yml's cmd takes a path, no options."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    sys.argv = [str(here / "paint_mode_shots.py"), "--profile"]
    runpy.run_path(sys.argv[0], run_name="__main__")
