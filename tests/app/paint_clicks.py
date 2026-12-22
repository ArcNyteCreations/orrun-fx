# SPDX-License-Identifier: GPL-3.0-or-later
"""The painter's click tests on a PC GPU (not collected by pytest): paint_mode_shots.py with its mouse parts on, for
when nobody is using the PC. The events are sent inside the app; the real mouse stays where it is. A script of its own because slang-render.yml's cmd takes a path, no options."""

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    sys.argv = [str(here / "paint_mode_shots.py"), "--ui"]
    runpy.run_path(sys.argv[0], run_name="__main__")
