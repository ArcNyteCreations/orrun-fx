"""Measure where a scan head's fitted melanin, blood and hair vary and at what spatial scales (CPU, no render).

    HEAD_ASSET=lee|marcus|scanstore python experimental/orrun-render/tools/slang/head_measure.py [out.json]

Imports the scan like head_check.py, fits the biophysical skin to its colour map (``skin_fit``) and writes, per face
zone, the spread of ln melanin, ln blood, scan lightness L* and epidermis thickness, the variogram of each by
distance (0.5-40 mm), hair cover and roughness. Numbers only: the result is data/face_detail.json's input
(docs/plans/skin-detail-grown.md). Zones are cut from the nose tip (Z up, face toward -Y, metres).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import head_check as H  # noqa: E402

BINS_MM = np.geomspace(0.5, 40.0, 11)
ZONES = ("forehead", "cheek", "nose", "chin", "upper_lip", "lips")


def zones(pts, nrm, thin, cov):
    """Boolean masks per zone from the nose tip; lips from the fit's thin-epidermis patch."""
    nose = pts[np.argmin(pts[:, 1])]
    d = pts - nose
    front = nrm[:, 1] < -0.35
    ax = np.abs(d[:, 0])
    z = {
        "lips": thin & front,
        "nose": front & (ax < 0.012) & (d[:, 2] > -0.006) & (d[:, 2] < 0.035) & (d[:, 1] < 0.02),
        "forehead": front & (ax < 0.05) & (d[:, 2] > 0.06) & (d[:, 2] < 0.10),
        "cheek": front & (ax > 0.03) & (ax < 0.065) & (d[:, 2] > -0.025) & (d[:, 2] < 0.03),
        "upper_lip": front & (ax < 0.012) & (d[:, 2] > -0.022) & (d[:, 2] < -0.008) & ~thin,
        "chin": front & (ax < 0.03) & (d[:, 2] < -0.05) & (d[:, 2] > -0.09),
    }
    return z


def variogram(pts, vals, rng, n=12000):
    from scipy.spatial import cKDTree

    if len(pts) > n:
        k = rng.choice(len(pts), n, replace=False)
        pts, vals = pts[k], vals[k]
    t = cKDTree(pts)
    pr = t.query_pairs(BINS_MM[-1] * 1e-3, output_type="ndarray")
    d = np.linalg.norm(pts[pr[:, 0]] - pts[pr[:, 1]], axis=1) * 1e3
    g = 0.5 * (vals[pr[:, 0]] - vals[pr[:, 1]]) ** 2
    out = []
    for a, b in zip(BINS_MM[:-1], BINS_MM[1:]):
        m = (d >= a) & (d < b)
        out.append(float(g[m].mean()) if m.sum() > 50 else None)
    return out


def main() -> None:
    from PIL import Image
    from orrunfx.unified import colour as CO
    from orrunfx.unified import materials as UM
    from orrunfx.unified.colour_quality import raster
    from splatchar.family import skin_optics as SO

    CO.read_image = lambda p: np.asarray(Image.open(p).convert("RGB"))  # no Qt (libEGL)
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(H.OUT) / f"face_measure_{H.ASSET}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="head_measure"))
    gltf = {"lee": lambda: H.fetch(work), "marcus": lambda: H.marcus_gltf(H.fetch_marcus(work), work),
            "scanstore": lambda: H.scanstore_gltf(Path(os.environ.get("HEAD_SCANSTORE_DIR", "C:/Users/torae/Cgen/head-scans/scanstore")), work)}[H.ASSET]()
    maps = UM.load_maps(gltf)
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]) * H.UNIT_M
    col = maps["colour"][0]
    col = replace(col, points=np.asarray(col.points, np.float64) @ R.T,
                  normals=None if col.normals is None else np.asarray(col.normals, np.float64) @ (R / H.UNIT_M).T)
    edge = H.mean_edge(col)
    col = H.smooth_part(col, 1 if edge > 2.5e-3 else 0)
    t = UM.C.texel_size({"colour": [col]}["colour"])
    step = float(os.environ.get("HEAD_SPACING_MM", "0.5")) * 1e-3 * 2 / t  # sample spacing 0.5 mm: pores and mottle are coarser
    P, D, V = raster([col], step * t / 2, np.zeros(3))
    pts = P.astype(np.float64)
    print(f"{H.ASSET}: {len(pts):,} samples", flush=True)
    t0 = time.time()
    fit, cov = H.skin_fit(V, pts=pts)
    print(f"fit {time.time() - t0:.0f} s", flush=True)
    # normals: from the nearest triangle's vertex normals is overkill; use the outward direction from the head axis
    c = np.median(pts, 0)
    nrm = pts - c
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    lab = H.srgb_to_lab(V)
    thin = fit[:, 4] < 0.03
    rng = np.random.default_rng(0)
    res = {"asset": H.ASSET, "samples": int(len(pts)), "bins_mm": [float(b) for b in BINS_MM], "zones": {}}
    for name, m in zones(pts, nrm, thin, cov).items():
        if m.sum() < 500:
            res["zones"][name] = {"n": int(m.sum())}
            continue
        ln_m, ln_b = np.log(fit[m, 0]), np.log(fit[m, 2])
        res["zones"][name] = {
            "n": int(m.sum()), "area_cm2": float(m.sum() * 1e4 * (step * t / 2) ** 2 * 4),
            "ln_melanin": {"mean": float(ln_m.mean()), "std": float(ln_m.std()), "vario": variogram(pts[m], ln_m, rng)},
            "ln_blood": {"mean": float(ln_b.mean()), "std": float(ln_b.std()), "vario": variogram(pts[m], ln_b, rng)},
            "L": {"mean": float(lab[m, 0].mean()), "std": float(lab[m, 0].std()), "vario": variogram(pts[m], lab[m, 0], rng)},
            "epidermis_mm": {"median": float(np.median(fit[m, 4]))},
            "hair_cover_mean": float(cov[m].mean()), "hair_samples": float((cov[m] > 0.05).mean()),
            "oxygenation": float(fit[m, 3].mean()), "eumelanin": float(fit[m, 1].mean()),
        }
    out.write_text(json.dumps(res, indent=1))
    print("MEASURE-BEGIN", json.dumps(res), "MEASURE-END", flush=True)  # runs read the log, not the artifact
    print(json.dumps({k: (v.get("n"), v.get("ln_melanin", {}).get("std"), v.get("ln_blood", {}).get("std"))
                      for k, v in res["zones"].items()}))


if __name__ == "__main__":
    main()
