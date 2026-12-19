"""Real head skin check: only the reference photos (head_check.py with HEAD_ASSET=refs), for slang-render.yml's cmd."""

import os
import runpy
from pathlib import Path

os.environ.setdefault("HEAD_ASSET", "refs")
runpy.run_path(str(Path(__file__).with_name("head_check.py")), run_name="__main__")
