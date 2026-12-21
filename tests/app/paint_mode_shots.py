# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode in the real app on a PC GPU, for the owner's review (not collected by pytest): paint_bench.py's steps in
the Rendered view, one picture a step, printed as ``VK_SHOT`` lines. slang-render.yml with
cmd=tests/app/paint_mode_shots.py, app=true, target=obelisk, gpu=4090.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "paint-mode-out").resolve()
os.environ.update(ORRUNFX_PAINT_GPU="1", ORRUNFX_PAINT_SHOTS=str(OUT))
os.environ.setdefault("ORRUNFX_PAINT_SETTLE", "4")

if __name__ == "__main__":
    code = 1
    try:
        import paint_bench  # same folder (run as a script)
        from PySide6.QtGui import QImage
        from textures_shots import _log_shot

        rep = paint_bench.main()
        print("PAINT " + json.dumps(rep), flush=True)
        code = 0 if rep["entered"] and rep["box"] and rep["back"] else 1
    except BaseException:  # noqa: BLE001 - print it here: the app's hooks may swallow it
        traceback.print_exc(file=sys.stdout)
    else:
        for f in sorted(OUT.glob("*.png")):
            jpg = f.with_suffix(".jpg")
            QImage(str(f)).save(str(jpg), quality=88)
            _log_shot(f.stem, jpg)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # as textures_shots.py: skip teardown after a real swapchain
