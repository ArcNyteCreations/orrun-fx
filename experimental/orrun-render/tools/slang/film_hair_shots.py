"""Film shots of FR8 hair and FR9 posed bodies for the owner's review (PR 500): the FR7 finger macro with vellus
under its area key, and the posed finger with subsurface skin bent through its shell, each raw and through Open
Image Denoise, plus a 2x crop of the hairs. Runs as slang-render's ``cmd`` on whichever PC GPU is free; pictures
and timings go to $GITHUB_WORKSPACE/slang-out (the run's artifact)."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))

from orrunrender import metrics as M  # noqa: E402
from orrunrender.bench import scenes as S  # noqa: E402
from orrunrender.slang import FilmRenderer  # noqa: E402

OUT = Path(os.environ.get("GITHUB_WORKSPACE", ".")) / "slang-out"
SPP = int(os.environ.get("SHOTS_SPP", "256"))


def shot(name: str, scene, spp: int = SPP, crop=None, **kw) -> dict:
    row = {"shot": name, "size": [scene.camera.width, scene.camera.height], "spp": spp}
    try:
        t0 = time.perf_counter()
        with FilmRenderer(scene, "vulkan", guides=not kw.get("spectral"), **kw) as r:
            row["build_s"] = round(time.perf_counter() - t0, 2)
            t1 = time.perf_counter()
            r.render(spp, seed=1)
            row["render_s"] = round(time.perf_counter() - t1, 2)
            row["ms_per_spp"] = round(1e3 * row["render_s"] / spp, 2)
            raw = r.image()
            M.write_png(OUT / f"{name}_raw.png", M.to_srgb8(raw))
            pics = {"raw": raw}
            try:
                pics["den"] = r.denoised()
                M.write_png(OUT / f"{name}_den.png", M.to_srgb8(pics["den"]))
            except Exception as e:  # noqa: BLE001 - no OIDN on this PC: raw only
                row["denoise_error"] = f"{type(e).__name__}: {e}"
            if crop is not None:
                y0, y1, x0, x1 = crop
                for k, img in pics.items():
                    c = np.repeat(np.repeat(img[y0:y1, x0:x1], 2, 0), 2, 1)
                    M.write_png(OUT / f"{name}_{k}_crop2x.png", M.to_srgb8(c))
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    print("SHOT", json.dumps(row), flush=True)
    return row


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    w, h = 1536, 1024
    rows = [
        shot("vellus_macro", S.finger_macro(w, h), crop=(h // 4, h // 2, w // 3, 2 * w // 3)),
        shot("vellus_macro_bare", S.finger_macro(w, h, vellus=0)),
        shot("vellus_macro_spectral", S.finger_macro(w // 2, h // 2), spp=SPP // 2, spectral=True),
        shot("posed_skin_finger", S.posed_finger(1024, 1024)[0]),
    ]
    (OUT / "film_hair_shots.json").write_text(json.dumps(rows, indent=2))
    return 1 if any("error" in r for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
