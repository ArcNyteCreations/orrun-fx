# SPDX-License-Identifier: GPL-3.0-or-later
"""``old_tests.py elsewhere`` for slang-render's cmd=, which takes a script and no words after it."""

import subprocess
import sys
from pathlib import Path

sys.exit(subprocess.run([sys.executable, str(Path(__file__).with_name("old_tests.py")), "elsewhere"]).returncode)
