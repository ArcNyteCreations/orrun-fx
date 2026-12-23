# SPDX-License-Identifier: GPL-3.0-or-later
"""The short run of effects_shot_gpu.py on a hardware GPU (slang-render.yml: target=moonhome, app=true,
cmd=src/orrunfx/app/effects_speed_gpu.py): the speed of a million particles and the portal's shot."""

import os
import sys

os.environ.setdefault("ORRUNFX_SHOT_PARTS", "speed,portal")
if __name__ == "__main__":
    import subprocess
    from pathlib import Path

    sys.exit(subprocess.run([sys.executable, str(Path(__file__).with_name("effects_shot_gpu.py"))], check=False).returncode)
