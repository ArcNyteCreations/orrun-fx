"""on_gpu.py on the other half of the costumes (``cases_2.txt``), so two computers can share them."""

import os
import runpy
from pathlib import Path

os.environ["ORRUNFX_COSTUME_CASES"] = "cases_2.txt"
runpy.run_path(str(Path(__file__).resolve().parent / "on_gpu.py"), run_name="__main__")
