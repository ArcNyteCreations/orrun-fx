# SPDX-License-Identifier: GPL-3.0-or-later
"""C1 exit numbers: ``python -m orrunfx.character.c1_bench [--parts hands,nails] [--full] [--out DIR]``.

Writes ``c1.json`` (default ``docs/characters/c1/``) with, for a family founder:

* ``build``: bricks, seconds and bytes per brick of every part baked (the U1 budget is 1.5 KB a brick);
* ``rebake``: a fingertip shape change rebaked in place, bricks touched of all, and the largest SDF difference (in
  quantisation steps) against a full re-bake of the changed member;
* ``codec_gate``: the index finger at the hero cell, BC6H against the f16 reference per texel (CIEDE2000 of the
  skin colour the renderer's optics give), for tile sizes 4 and 8;
* ``tile_vs_generator``: how far the f16 tiles read back from the generator at fresh skin points (r 4 and 8).

``--full`` bakes every part at the real cells (body 1 mm, deep 4 mm: tens of minutes on 4 CPUs).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from ..unified import blocks as BC
from . import stores as S
from .skin_maps import NAMES, generate

OUT = Path("docs/characters/c1")
ORDER = ("melanin", "eumelanin", "blood", "oxygenation", "epidermis_mm", "scatter")


def founder(melanin: float = 0.05):
    from splatchar.family import Family, human_species

    from .skin_surface import source_from_family

    fam = Family(human_species())
    fam.add_founder("a", melanin=melanin)
    return source_from_family(fam, "a")


def _lab(params: np.ndarray) -> np.ndarray:
    from orrunfx.character import skin_optics as O

    return np.concatenate([O.lab(params[i:i + 5000]) for i in range(0, len(params), 5000)]) if len(params) else \
        np.zeros((0, 3))


def _params(epi: np.ndarray, derm: np.ndarray) -> np.ndarray:
    e, d = epi.reshape(-1, 3), derm.reshape(-1, 3)
    return np.stack([e[:, 0], e[:, 1], d[:, 0], d[:, 1], e[:, 2], d[:, 2]], 1).astype(np.float64)


def _pct(x: np.ndarray) -> dict:
    return {"p50": round(float(np.percentile(x, 50)), 4), "p90": round(float(np.percentile(x, 90)), 4),
            "p99": round(float(np.percentile(x, 99)), 4), "max": round(float(x.max()), 4)}


def finger_store(src, r: int, cell: float = S.CELLS["hero"]):
    """The left index finger (knuckle to tip, 12 mm around) as a hero skin store with f16 tiles."""
    xf, _box = S.hero_regions(src)["hand_l"]
    tip = S._inverse(xf, src.joint("l_index3")[None])[0]
    base = S._inverse(xf, src.joint("l_index1")[None])[0]
    box = (np.minimum(tip, base) - 0.012, np.maximum(tip, base) + 0.012)
    nl, vl = S.nails(src), S.veins(src, int(src.seed))
    return S.skin_store(src, "finger", cell, r, xf, box, nail_list=nl, vein_list=vl, codec="f16"), xf, box, nl, vl


def bc6h_round_trip(img: np.ndarray, r: int) -> np.ndarray:
    k = r // 4
    blk = img.reshape(-1, k, 4, k, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 16, 3)
    out = BC.bc6h_decode(BC.bc6h_encode(blk))
    return out.reshape(-1, k, k, 4, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(img.shape)


def codec_gate(st, r: int) -> dict:
    """BC6H against f16 on every texel of a store's level-0 skin tiles."""
    _bi, _f, epi = st._texels(0, st.tile_channels["skin_epi"])
    _bi, _f, derm = st._texels(0, st.tile_channels["skin_derm"])
    t = time.perf_counter()
    e6, d6 = bc6h_round_trip(epi, r), bc6h_round_trip(derm, r)
    sec = time.perf_counter() - t
    from orrunfx.character import skin_optics as O

    de = O.delta_e(_lab(_params(epi, derm)), _lab(_params(e6, d6)))
    return {"r": r, "tiles": int(len(epi)), "encode_seconds": round(sec, 2), "dE": _pct(de),
            "over_0.5": round(float((de > 0.5).mean()), 5)}


def tile_vs_generator(src, st, xf, box, nl, vl, n: int = 20000, seed: int = 1) -> dict:
    """The tiles read back at fresh skin points against the generator there (base layers, CIEDE2000)."""
    from orrunfx.character import skin_optics as O

    smp = S.skin_samples(src, st, xf, box, B_CELL_SPACING * st.cell)
    rng = np.random.default_rng(seed)
    i = rng.choice(len(smp.rel), min(n, len(smp.rel)), replace=False)
    v = generate(src, src.probe(smp.world[i], smp.face[i], smp.bary[i]), smp.normal[i], None, nl, vl)
    truth = v.base[:, [NAMES.index(c) for c in ORDER]].astype(np.float64)
    p = smp.rel[i].astype(np.float64) + st.origin
    nrm = S._inverse(xf, smp.world[i] + smp.normal[i]) - S._inverse(xf, smp.world[i])
    base = st.layers
    st.layers = []  # the base tiles only: the marks layer is checked by its own bake
    try:
        e, d = st.sample("skin_epi", p, nrm), st.sample("skin_derm", p, nrm)
    finally:
        st.layers = base
    got = _params(e, d)
    return {"points": int(len(i)), "dE": _pct(O.delta_e(_lab(truth), _lab(got)))}


B_CELL_SPACING = 0.8  # fresh points: an even grid off the tile texel grid


def rebake(src, cells: dict) -> dict:
    """A fingertip pushed out 10 % from the joint, rebaked in place against a full re-bake."""
    cs = S.build(src, parts=("hands",), cells=cells)
    tip = src.joint("l_index3")
    pts = src.mesh_points.copy()
    sel = np.linalg.norm(pts - tip, axis=1) < 0.012
    pts[sel] += (pts[sel] - tip) * 0.1
    fresh = dict(mesh_points=pts, _surface=None, _distance=None, _vn=None)
    t = time.perf_counter()
    rep = cs.update(dataclasses.replace(src, **fresh))
    sec = time.perf_counter() - t
    ref = S.build(dataclasses.replace(src, **fresh), parts=("hands",), cells=cells)
    out = {"moved_vertices": int(sel.sum()), "seconds": round(sec, 2), "parts": rep, "sdf_steps": {},
           "same_bricks": {}}
    for p in cs.parts:
        a, b = p.store, ref.part(p.name).store
        same = all(np.array_equal(x.key, y.key) for x, y in zip(a.levels, b.levels, strict=True))
        out["same_bricks"][p.name] = bool(same)
        if same:
            out["sdf_steps"][p.name] = int(max(np.abs(np.asarray(x.sdf, int) - np.asarray(y.sdf, int)).max()
                                               for x, y in zip(a.levels, b.levels, strict=True)))
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", default="hands,nails,face,eyes")
    ap.add_argument("--full", action="store_true", help="every part at the real cells")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    src = founder()
    res: dict = {"cells": S.CELLS, "tile_r": S.TILE_R, "skin_codec": S.SKIN_CODEC}
    parts = S.ALL_PARTS if a.full else tuple(a.parts.split(","))
    t = time.perf_counter()
    cs = S.build(src, parts=parts, log=print)
    res["build"] = {"parts": parts, "seconds": round(time.perf_counter() - t, 1), "bytes": cs.bytes(),
                    "seconds_by_part": {p.name: round(p.bake_seconds, 2) for p in cs.parts}}
    del cs
    print("rebake")
    res["rebake"] = rebake(src, {"hero": 0.001})
    res["codec_gate"], res["tile_vs_generator"] = [], []
    for r in (4, 8):
        print("finger r", r)
        st, xf, box, nl, vl = finger_store(src, r)
        res["codec_gate"].append(codec_gate(st, r))
        res["tile_vs_generator"].append({"r": r, **tile_vs_generator(src, st, xf, box, nl, vl)})
        res.setdefault("finger_bytes_per_brick", {})[r] = round(sum(st.nbytes().values()) / len(st.levels[0]), 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c1.json").write_text(json.dumps(res, indent=1, default=lambda o: o.tolist()))
    print(json.dumps({k: res[k] for k in ("codec_gate", "tile_vs_generator", "finger_bytes_per_brick")}, indent=1))
    return res


if __name__ == "__main__":
    main()
