"""Real head skin check on the 3D Scan Store free head (owner's download): head_check.py with HEAD_ASSET=scanstore, for
slang-render.yml's cmd input (which passes no environment)."""

import os
import runpy
from pathlib import Path

os.environ.setdefault("HEAD_ASSET", "scanstore")
runpy.run_path(str(Path(__file__).with_name("head_check.py")), run_name="__main__")
