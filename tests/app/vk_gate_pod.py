# SPDX-License-Identifier: GPL-3.0-or-later
"""vk_gate.py on a Linux RunPod 4090 (slang-render.yml target=runpod, cmd=tests/app/vk_gate_pod.py): installs the
app, runs the gate off screen (Qt offscreen: frames read back, GPU timestamps still exact) into
$GITHUB_WORKSPACE/slang-out (the uploaded artifact). The swapchain and real-click gates need the Windows desktop
(Obelisk, vk-viewport.yml), so only Rendered 1080p30 and the glass budget decide the exit code here."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def install(root: Path) -> None:
    """The app's system libraries and the app itself (editable) into the job's Python."""
    apt = ["apt-get", "-o", "Acquire::Retries=3"]
    if shutil.which("apt-get"):
        pre = ["sudo"] if shutil.which("sudo") and os.geteuid() != 0 else []
        subprocess.call(pre + apt + ["update", "-q"])
        subprocess.call(pre + apt + ["install", "-y", "-q", "libegl1", "libgl1", "libxkbcommon0", "libfontconfig1",
                                     "libdbus-1-3"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", "./packages/splatchar", "-e", ".",
                           "-e", "experimental/orrun-render"], cwd=root)


def run(root: Path, script: str) -> subprocess.CompletedProcess:
    """``script`` off screen into $GITHUB_WORKSPACE/slang-out; its log printed with every VK_SHOT line whole."""
    out = Path(os.environ.get("GITHUB_WORKSPACE", str(root))) / "slang-out"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    p = subprocess.run([sys.executable, str(root / script), str(out)], cwd=root, env=env,
                       capture_output=True, text=True)
    shots = [ln for ln in p.stdout.splitlines() if ln.startswith("VK_SHOT ")]
    rest = "\n".join(ln for ln in p.stdout.splitlines() if not ln.startswith("VK_SHOT "))
    sys.stdout.write(rest[-20000:] + "\n")
    for ln in shots:  # the review pictures, whole (the tail above would cut them)
        print(ln, flush=True)
    sys.stderr.write(p.stderr[-20000:])
    return p


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    install(root)
    p = run(root, "tests/app/vk_gate.py")
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("VK_GATE ")), None)
    if line is None:
        return 1
    gates = json.loads(line[len("VK_GATE "):]).get("gates", {})
    return 0 if gates.get("rendered_1080p30") and gates.get("glass_budget") else 1


if __name__ == "__main__":
    sys.exit(main())
