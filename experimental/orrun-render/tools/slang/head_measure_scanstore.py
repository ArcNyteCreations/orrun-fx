"""Face skin measurement on the 3D Scan Store scan: head_measure.py with HEAD_ASSET=scanstore, for slang-render.yml's cmd input."""

import os
import runpy
from pathlib import Path

os.environ.setdefault("HEAD_ASSET", "scanstore")
runpy.run_path(str(Path(__file__).with_name("head_measure.py")), run_name="__main__")
