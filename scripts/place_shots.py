# SPDX-License-Identifier: GPL-3.0-or-later
"""Large pictures of the Library's places and of the lights with beams or haze, for judging them by eye (docs/plans/scene-starters.md).

    python scripts/place_shots.py [start:cave light:god_rays ...]

On a PC runner: slang-render.yml with cmd=scripts/place_shots.py, app=true. Each goes to the log as base64 JPEG lines
("PLACE_SHOT <name> <part>/<parts> <data>"); ORRUNFX_SHOT_DIR also keeps the files. scripts/library_pictures.py makes the
Library's own small ones the same way."""

from __future__ import annotations

import base64
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import library_pictures as LP

WANT = ("start:cottage_interior", "start:cave", "start:old_ruin", "start:night_lake", "start:mountain_morning",
        "light:god_rays", "light:stage_beams", "light:scifi_hangar", "light:stormy")
WIDTH, HEIGHT, LINE = 1200, 800, 60_000


def shot(ref: str, out: Path) -> None:
    from PySide6.QtGui import QImage

    prefix, key = ref.split(":")
    e = LP.Engine()
    LP.MAKE[prefix](e, key)
    spp = int(os.environ.get("ORRUNFX_PICTURE_SPP", 0)) or max(e.scene.render.spp, 256)
    png = e.render_final(output=str(out / f"{prefix}-{key}.png"), spp=spp, width=WIDTH, height=HEIGHT)["image"]
    jpg = out / f"{prefix}-{key}.jpg"
    if not QImage(str(png)).save(str(jpg), "JPG", 90):
        raise RuntimeError(f"no picture at {png}")
    if os.environ.get("GITHUB_ACTIONS"):
        data = base64.b64encode(jpg.read_bytes()).decode()
        parts = [data[i:i + LINE] for i in range(0, len(data), LINE)]
        for k, part in enumerate(parts):
            print(f"PLACE_SHOT {jpg.stem} {k + 1}/{len(parts)} {part}", flush=True)


def main(want: list[str]) -> int:
    LP.skies()
    LP.surfaces()
    out, bad = Path(os.environ.get("ORRUNFX_SHOT_DIR") or LP.TMP), 0
    out.mkdir(parents=True, exist_ok=True)
    for ref in want or WANT:
        t0 = time.monotonic()
        try:
            shot(ref, out)
            print(f"{ref}: {time.monotonic() - t0:.0f} s", flush=True)
        except Exception:  # the others still get theirs
            traceback.print_exc()
            bad += 1
    return bad


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    os._exit(1 if code else 0)  # the GPU's worker threads are not waited for
