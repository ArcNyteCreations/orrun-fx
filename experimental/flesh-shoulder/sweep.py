# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings sweep for the shoulder test, both raises each: slang-render cmd=experimental/flesh-shoulder/sweep.py."""
import json
import os
import subprocess
import sys
from pathlib import Path

BASE = {"FLESH_CONTACT_K": "4000", "FLESH_REST_MIN": "0.012", "FLESH_CASES": "side,front"}
SWEEP = [{}, {"FLESH_BULK": "2e6"}, {"FLESH_BULK": "2e6", "FLESH_SKIN": "400"}, {"FLESH_BULK": "2e6", "FLESH_SKIN": "400", "FLESH_REST_MIN": "0.009"},
         {"FLESH_BULK": "2e6", "FLESH_SKIN": "400", "FLESH_NEWTON": "4"}, {"FLESH_BULK": "2e6", "FLESH_SKIN": "400", "FLESH_CG": "100"},
         {"FLESH_BULK": "2e6", "FLESH_SKIN": "400", "FLESH_SUB": "16"}, {"FLESH_BULK": "5e6", "FLESH_SKIN": "400", "FLESH_CG": "100"}]

for k in SWEEP:
    print("SWEEP " + json.dumps(k), flush=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name("run_shoulder.py"))], env={**os.environ, **BASE, **k}, timeout=600)
