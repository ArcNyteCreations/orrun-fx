# SPDX-License-Identifier: GPL-3.0-or-later
"""The test house's pictures on a runner (slang-render workflow, app=true), without the trial props, which are not in this repository."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "app"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-image"], check=True)
code = subprocess.run([sys.executable, str(ROOT / "scripts" / "village_test" / "shots.py"), str(ROOT / "slang-out")]).returncode
raise SystemExit(code)
