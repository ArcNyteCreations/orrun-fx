# SPDX-License-Identifier: GPL-3.0-or-later
"""P1 exit test of "grow bodies from anatomy" (gates in ``orrunfx.character.grown_bench``):

    python -m orrunrender.bench.grown_hand [--out docs/characters/grown] [--no-fist] [--views]

``--views`` also bakes the whole rest hand's skin bricks from the measured skin field and renders them from four
sides with the plain shape look (``rest_views.png``): what the field looks like as bricks, with no mesh between.

The fist is posed through the FR9 shell (``orrunrender.shell.ShellMap``), so the command lives here: orrunfx may
not import the isolated renderer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orrunfx.character import grown_bench

from orrunrender.shell import ShellMap


def rendered_views(out: Path, px: int = 512, cell: float = 0.0005, device: str = "cpu") -> dict:
    """The rest hand's skin store (baked from the skin field through ``grown_hand.FieldDistance``) traced by the
    renderer from four sides. Returns the store's size and the pixels hit in each view."""
    import tempfile
    import time

    import numpy as np
    from orrunfx.character import grown_hand as G
    from orrunfx.character import stores as S

    from orrunrender.bench import c2_recipe as C2

    src = grown_bench.founder()
    model = G.grow_member_hand(src)
    gs = G.grown_source(src, model)
    xf, box = S.hero_regions(gs)["hand_l"]
    t0 = time.time()
    st = S.skin_store(gs, "hand_l", cell, S.TILE_R["hero"], xf, box)
    bake_s = time.time() - t0
    with tempfile.TemporaryDirectory() as tmp:
        bs = C2.to_render(st, Path(tmp))
        ax = np.asarray(xf, np.float64)[:, :3].T  # rows: along the hand, across it, through the palm (world)
        centre = np.asarray(xf, np.float64) @ np.r_[0.5 * (box[0] + box[1]), 1.0]
        size = float(np.ptp(box, 0)[:2].max()) * 1.08
        rep, row = {"cell_mm": cell * 1e3, "bake_s": round(bake_s, 1), "hits": {}}, []
        for name, d, up in (
            ("REST BACK", ax[2], ax[0]),
            ("REST PALM", -ax[2], ax[0]),
            ("REST THUMB SIDE", -ax[1], ax[0]),
            ("REST FINGERTIPS", -ax[0], ax[2]),
        ):
            view = (centre - d * 0.3, d, up, np.cross(d, up), size)
            org, dd = C2.rays(view, px)
            t, n = C2.trace(bs, xf, org, dd, device=device)
            rep["hits"][name] = int(np.isfinite(t).sum())
            img = np.clip(C2.shade(t, n, view, px), 0, 1) ** (1 / 2.2)
            row.append(grown_bench.label_image(img, name))
        # the index finger's middle knuckle from close by (5 cm across): what the skin detail looks like
        knuckle = model.xf[:3, :3] @ model.hand.frames["mp_index"].centre + model.xf[:3, 3]
        close = []
        for name, d, up in (("INDEX KNUCKLE BACK", ax[2], ax[0]), ("INDEX KNUCKLE PALM SIDE", -ax[2], ax[0])):
            view = (knuckle - d * 0.3, d, up, np.cross(d, up), 0.05)
            org, dd = C2.rays(view, px)
            t, n = C2.trace(bs, xf, org, dd, device=device)
            close.append(grown_bench.label_image(np.clip(C2.shade(t, n, view, px), 0, 1) ** (1 / 2.2), name))
    from orrunfx.character.core.preview import write_png

    write_png(out / "rest_views.png", np.concatenate(row, 1))
    write_png(out / "rest_closeup.png", np.concatenate(close, 1))
    return rep


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=grown_bench.OUT)
    ap.add_argument("--no-fist", action="store_true")
    ap.add_argument("--views", action="store_true", help="also render the rest skin bricks from four sides")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    rep = grown_bench.run(a.out, not a.no_fist, shell_map=ShellMap)
    if a.views:
        rep["views"] = rendered_views(a.out, device=a.device)
        (a.out / "grown.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
