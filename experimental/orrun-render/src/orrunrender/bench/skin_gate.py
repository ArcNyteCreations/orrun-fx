"""FR6 / C1 gate: biophysical skin tiles in BC6H against f16 (plan: dE < 0.5).

The six skin values (``orrunrender.skin.SkinParams``) live in two three-channel surface tiles, ``skin_epi`` =
(melanin, eumelanin, epidermis_mm) and ``skin_derm`` = (blood, oxygenation, scatter). BC6H stores them at 1 byte a
texel; f16 at 6. The gate asks whether a viewer could see the difference.

How it is measured:

1. **Skin maps on a finger-sized hero store** (a 16 mm wide capsule tip at 0.25 mm cells, the C1 hero cell size):
   procedural maps that are harder than real skin on purpose: melanin in log space with 1-3 mm freckles, eumelanin
   share, epidermis 0.05-0.4 mm (a palm-like side), blood with 1 mm veins (blood x6, oxygenation down to 0.55) and a
   flush, scatter +-10%.
2. **Both codecs from one bake**: the f16 tiles are fitted once (the stand-in bake, a bilinear read), and the BC6H
   tiles are those same texels encoded, so the comparison is the codec alone. Every surface sample is read back
   from both (``field_tiles.read``, the renderer's read).
3. **Colour from the renderer itself**: Lab (D65, white sky, the spectral renderer's random-walk skin) is linear in
   small parameter changes, so dE of each sample = |J dp| with J the Jacobian of Lab over the six values, taken by
   central differences of spectral renders of a flat skin slab with common random numbers, at anchor skins (the five
   presets and a vein). Each sample uses its nearest anchor (in log parameters). The Jacobians are cached in
   ``data/skin_lab_jacobian.json`` (``--jacobian`` remakes them; minutes on a CPU).

Usage::

    python -m orrunrender.bench.skin_gate [--r 8] [--jacobian] [--spp 1024]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .. import field_tiles as FT
from .. import metrics as M
from ..skin import PRESETS, SkinParams

JACOBIAN = Path(__file__).resolve().parents[1] / "data" / "skin_lab_jacobian.json"
NAMES = ("melanin", "eumelanin", "blood", "oxygenation", "epidermis_mm", "scatter")
ANCHORS = {**PRESETS, "vein": SkinParams(melanin=0.04, eumelanin=0.6, blood=0.03, oxygenation=0.55)}
GATE_DE = 0.5
HERO_CELL_MM = 0.25


def _noise(p: np.ndarray, seed: int, scale_mm: float, octaves: int = 3) -> np.ndarray:
    """Smooth noise in [-1, 1] (a few random 3D waves per octave; deterministic in rest space)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(p))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        k = rng.normal(size=(4, 3))
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        ph = rng.uniform(0, 2 * np.pi, 4)
        freq = 2 * np.pi / (scale_mm * 0.5**o)
        out += amp * np.sin(p @ k.T * freq + ph).mean(1)
        tot += amp * 0.5
        amp *= 0.5
    return np.clip(out / tot, -1, 1)


def skin_maps(p_mm: np.ndarray, seed: int = 0) -> np.ndarray:
    """(m, 6) skin values (NAMES order) at rest points ``p_mm`` (millimetres)."""
    p = np.asarray(p_mm, np.float64)
    rng = np.random.default_rng(seed)
    mel = 0.04 * np.exp(0.6 * _noise(p, seed + 1, 6.0))
    centres = rng.uniform(p.min(0), p.max(0), (60, 3))
    rad = rng.uniform(0.5, 1.5, 60)
    for c, r in zip(centres, rad):
        d = np.linalg.norm(p - c, axis=1)
        mel = np.maximum(mel, 0.15 * np.clip(1.2 - d / r, 0, 1) ** 0.5 * (d < 1.2 * r))
    eum = 0.65 + 0.1 * _noise(p, seed + 2, 5.0)
    epi = 0.08 + 0.03 * _noise(p, seed + 3, 4.0) + 0.3 * np.clip((p[:, 1] - 2.0) / 3.0, 0, 1)  # thick "palm" side
    blood = 0.004 * (1 + 0.5 * _noise(p, seed + 4, 3.0)) * (1 + np.clip(_noise(p, seed + 5, 12.0), 0, 1))
    oxy = 0.75 + 0.1 * _noise(p, seed + 6, 4.0)
    for k in range(6):  # veins: 1 mm wide tubes along random lines
        a = rng.normal(size=3)
        a /= np.linalg.norm(a)
        o = rng.uniform(p.min(0), p.max(0))
        d = np.linalg.norm(np.cross(p - o, a), axis=1)
        w = np.exp(-(d / 0.5) ** 2)
        blood = blood * (1 + 5 * w)
        oxy = oxy * (1 - 0.3 * w)
    sc = 1.0 + 0.1 * _noise(p, seed + 7, 2.0)
    return np.stack([mel, eum, blood, oxy, epi, sc], 1)


def finger_store(cell_mm: float = HERO_CELL_MM, radius_mm: float = 8.0):
    """A finger-sized capsule tip as a brick store in millimetres."""
    from ..field import from_sdf

    def sdf(q):
        z = np.clip(q[:, 2], -radius_mm, radius_mm * 0.5)
        return np.linalg.norm(q - np.stack([0 * z, 0 * z, z], 1), axis=1) - radius_mm

    lo = np.array([-radius_mm, -radius_mm, -2 * radius_mm]) - 4 * cell_mm
    hi = np.array([radius_mm, radius_mm, 1.5 * radius_mm]) + 4 * cell_mm
    return from_sdf(sdf, lo, hi, cell_mm)


def bake_pair(bs, r: int = 8, per_cell: int = 2, seed: int = 0):
    """Bake the skin maps once to f16, encode the same texels as BC6H. Returns surface points, normals and the
    two read-backs (m, 6) in NAMES order, plus the true values."""
    p, n = FT.surface_samples(bs, per_cell)
    vals = skin_maps(p, seed)
    epi = lambda q, _n: skin_maps(q, seed)[:, [0, 1, 4]]  # noqa: E731
    derm = lambda q, _n: skin_maps(q, seed)[:, [2, 3, 5]]  # noqa: E731
    FT.bake(bs, FT.TileChannel("skin_epi", "f16", r, "skin", (0.04, 0.65, 0.08)), epi, p, n)
    FT.bake(bs, FT.TileChannel("skin_derm", "f16", r, "skin", (0.004, 0.75, 1.0)), derm, p, n)
    lv = bs.levels[0]

    def read_all():
        e = FT.read(bs, "skin_epi", p, n)
        d = FT.read(bs, "skin_derm", p, n)
        return np.stack([e[:, 0], e[:, 1], d[:, 0], d[:, 1], e[:, 2], d[:, 2]], 1)

    f16 = read_all()
    f16_tiles = {k: (lv.tiles[k], bs.channels[k]) for k in ("skin_epi", "skin_derm")}
    for k, (data, ch) in f16_tiles.items():
        tex = FT.decode(ch, data, lv.ntiles)
        bch = FT.TileChannel(k, "bc6h", ch.r, "skin", ch.default)
        lv.tiles[k] = FT.encode(bch, tex)
        bs.channels[k] = bch
    lv.__dict__.setdefault("_decoded", {}).clear()
    bc6 = read_all()
    for k, (data, ch) in f16_tiles.items():  # leave the store as it was baked
        lv.tiles[k], bs.channels[k] = data, ch
    lv.__dict__["_decoded"].clear()
    return p, n, vals, f16, bc6


def slab_lab(params: np.ndarray, spp: int, seed: int = 7, device: str = "cpu", res: int = 4) -> np.ndarray:
    """Lab (D65, white sky) of a flat, thick skin slab (``scenes.skin_slab``, the slab checked against Mitsuba) for
    each parameter row (n, 6; NAMES order = SkinParams order): spectral render, the frame's mean, the same seed for
    every row (common random numbers)."""
    from ..slang.film import FilmRenderer
    from .scenes import skin_slab

    out = []
    for row in np.atleast_2d(params):
        s = skin_slab(SkinParams(*[float(x) for x in row]), res)
        r = FilmRenderer(s, spectral=True)
        r.render(spp, seed=seed)
        rgb = r.image("srgb").reshape(-1, 3).mean(0)
        out.append(M.srgb_to_lab(rgb))
    return np.array(out)


def _row(p: SkinParams) -> np.ndarray:
    return np.array([getattr(p, k) for k in NAMES])


def jacobians(spp: int = 1024, rel: float = 0.05, device: str = "cpu") -> dict:
    """Lab and d Lab / d value at each anchor (central differences, +-rel of each value)."""
    out = {}
    for name, a in ANCHORS.items():
        base = _row(a)
        rows = [base]
        for i in range(6):
            h = base[i] * rel
            up, dn = base.copy(), base.copy()
            up[i] += h
            dn[i] -= h
            rows += [up, dn]
        lab = slab_lab(np.array(rows), spp, device=device)
        J = np.stack([(lab[1 + 2 * i] - lab[2 + 2 * i]) / (2 * base[i] * rel) for i in range(6)], 1)  # (3, 6)
        out[name] = {"params": base.tolist(), "lab": lab[0].tolist(), "J": J.tolist()}
    return out


def load_jacobians(path: Path = JACOBIAN) -> dict:
    return json.loads(Path(path).read_text())


def delta_e(f16: np.ndarray, bc6: np.ndarray, jac: dict) -> tuple[np.ndarray, np.ndarray]:
    """dE2000 and dE76 between the two reads of each sample, Lab from the nearest anchor's linear model."""
    names = list(jac)
    P = np.array([jac[k]["params"] for k in names])
    lab0 = np.array([jac[k]["lab"] for k in names])
    J = np.array([jac[k]["J"] for k in names])
    lp = np.log(np.maximum(f16, 1e-6))
    near = np.argmin(((lp[:, None, :] - np.log(P)[None]) ** 2).sum(-1), 1)
    la = lab0[near] + np.einsum("nij,nj->ni", J[near], f16 - P[near])
    lb = la + np.einsum("nij,nj->ni", J[near], bc6 - f16)
    return M.delta_e2000(la, lb), np.linalg.norm(lb - la, axis=1)


def run(r: int = 8, seed: int = 0, jac: dict | None = None) -> dict:
    bs = finger_store()
    p, n, vals, f16, bc6 = bake_pair(bs, r=r, seed=seed)
    ok = np.isfinite(f16).all(1) & np.isfinite(bc6).all(1)
    f16, bc6, vals = f16[ok], bc6[ok], vals[ok]
    de, de76 = delta_e(f16, bc6, jac or load_jacobians())
    rel = np.abs(bc6 - f16) / np.maximum(np.abs(f16), 1e-6)
    lv = bs.levels[0]
    k2 = (r // 4) ** 2
    return {
        "r": r, "texel_mm": HERO_CELL_MM * 8 / r, "samples": int(ok.sum()), "tiles": int(lv.ntiles),
        "bytes_bc6h": int(2 * lv.ntiles * k2 * 16), "bytes_f16": int(2 * lv.ntiles * k2 * 96),
        "dE2000_p50": float(np.median(de)), "dE2000_p99": float(np.percentile(de, 99)), "dE2000_max": float(de.max()),
        "dE76_p99": float(np.percentile(de76, 99)), "dE76_max": float(de76.max()),
        "rel_p99": dict(zip(NAMES, np.percentile(rel, 99, axis=0).round(5).tolist())),
        "pass": bool(de.max() < GATE_DE),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--r", type=int, nargs="*", default=[8, 16])
    ap.add_argument("--jacobian", action="store_true", help="remake data/skin_lab_jacobian.json first")
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if a.jacobian:
        JACOBIAN.write_text(json.dumps(jacobians(a.spp, device=a.device), indent=1) + "\n")
    for r in a.r:
        print(json.dumps(run(r)))


if __name__ == "__main__":
    main()
