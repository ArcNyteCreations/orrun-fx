# SPDX-License-Identifier: GPL-3.0-or-later
"""textures_shots.py on a Linux RunPod 4090 (slang-render.yml target=runpod, cmd=tests/app/textures_pod.py):
installs the app as vk_gate_pod does, runs the shots off screen, exits with their gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vk_gate_pod  # noqa: E402


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    vk_gate_pod.install(root)
    p = vk_gate_pod.run(root, "tests/app/textures_shots.py")
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("TEX_GATE ")), None)
    if line is None:
        return 1
    return 0 if all(json.loads(line[len("TEX_GATE "):]).get("gates", {"none": False}).values()) else 1


if __name__ == "__main__":
    sys.exit(main())
