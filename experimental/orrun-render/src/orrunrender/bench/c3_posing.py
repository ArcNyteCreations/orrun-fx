# SPDX-License-Identifier: GPL-3.0-or-later
"""C3 exit test: a family founder's left hand clenched into a fist, posed through the FR9 shell.

    python -m orrunrender.bench.c3_posing [--px 256] [--out docs/characters/c3]

Writes ``c3.json`` and pictures (the clenched index finger traced through the shell, the GPU path on the CPU
device). Gates (plan "Photoreal humans on bricks", C3):

- **The fist holds together**: no shell tet turns inside out (the renderer refuses those), the renderer accepts
  the posed index-finger store (its rest shell holds the surface with room for the deepest wrinkles), and no
  posed skin of the finger lies inside other skin (contact resolved).
- **Pores stay in rest space**: rays aimed at skin points of the pad in two poses hit the same rest points.
- **Wrinkles on the compressed side**: the palm side of the clenched finger's joints is compressed and its
  creases deepen; the back of the knuckles is stretched and its wrinkles flatten.
- **Ridges continuous across tets**: along lines of hits across the posed pad, the ridge phase steps no more where
  the hit changes tet than inside one.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from orrunfx.character import posing as P
from orrunfx.character import stores as S

from orrunrender.shell import ShellMap

OUT = Path("docs/characters/c3")


def founder():
    from orrunfx.character.core.family import Family, human_species
    from orrunfx.character.core.family.export import member_character

    from orrunfx.character.skin_surface import source_from_family

    fam = Family(human_species())
    fam.add_founder("a", melanin=0.05)
    return source_from_family(fam, "a"), member_character(fam, "a")


def hand_region(src, side: str = "l", pad: float = 0.01):
    """World box around a hand's hero store (its cover box, ``pad`` more): the cropped sheet's region."""
    xf, box = S.hero_regions(src)[f"hand_{side}"]
    c = np.array([[x, y, z] for x in box[:, 0] for y in box[:, 1] for z in box[:, 2]])
    cw = S._apply(xf, c)
    return cw.min(0) - pad, cw.max(0) + pad


def finger_store(src, rs, side: str = "l", finger: str = "index", cell: float = S.CELLS["hero"]):
    """A finger (knuckle to tip, 6 mm round it) as a hero skin store with the C2 recipe, in its hand's frame."""
    xf, _box = S.hero_regions(src)[f"hand_{side}"]
    tip = S._inverse(xf, src.joint(f"{side}_{finger}_null")[None])[0]
    base = S._inverse(xf, src.joint(f"{side}_{finger}1")[None])[0]
    box = (np.minimum(tip, base) - 0.012, np.maximum(tip, base) + 0.012)
    st = S.skin_store(
        src,
        f"hand_{side}",
        cell,
        S.TILE_R["hero"],
        xf,
        box,
        nail_list=S.nails(src),
        vein_list=S.veins(src, int(src.seed)),
        codec="f16",
        rs=rs,
    )
    return st, xf, box


def to_render(st, folder: Path):
    from orrunrender import field_store

    from orrunfx.unified import bricks as B

    B.save(st, folder)
    return field_store.open_store(folder).bricks


def surface_points(bs, n: int = 4000, seed: int = 0):
    """Level-0 surface points of a render store and their unit normals (store-local)."""
    from orrunrender import field_tiles as FT

    p, nn = FT.surface_samples(bs, 1)
    if len(p) > n:
        pick = np.random.default_rng(seed).choice(len(p), n, replace=False)
        p, nn = p[pick], nn[pick]
    return p, nn


def _local_to_world(xf, p):
    return S._apply(xf, p)


# -- gates ----------------------------------------------------------------------------------------------------------
def shell_gate(cp: P.CharacterPose) -> dict:
    """Inverted and crushed tets, squeezed layers, and how far the posed sheet lies inside other skin."""
    sh = cp.shell
    _A, _b, det = sh.maps()
    ratio = np.where(det > 0, 1.0 / np.maximum(det, 1e-300), -1.0)
    dep, _t = P.penetration(sh.posed, sh.tris)
    k_in = sh.keep_in if sh.keep_in is not None else np.ones(len(sh.rest))
    k_out = sh.keep_out if sh.keep_out is not None else np.ones(len(sh.rest))
    return {
        "tets": int(len(det)),
        "inverted": int((ratio < 0).sum()),
        "crushed_below_0.1pct": int(((ratio >= 0) & (ratio < 1e-3)).sum()),
        "min_volume_ratio": float(ratio.min()),
        "squeezed_share": round(float(((k_in < 1) | (k_out < 1)).mean()), 4),
        "sheet_inside_other_skin_mm": round(float(dep.max(initial=0.0)) * 1e3, 4),
        "crumpled": int(P.crumpled(sh.posed, sh.tris).sum()),
    }


def store_crossing(cp: P.CharacterPose, bs, xf, n: int = 4000, tol: float = P.CONTACT_TOL + 0.00002) -> dict:
    """Do posed skins cross? Each surface point of a carried store lies at its own sheet or under it (the sheet is
    the smooth skin, the store's facets and carved nail folds sit at or below it) or, where the store stands
    proud, over it. The outer of the two, ``tol`` further out along the posed normal (skin pressed on skin is left
    within the contact tolerance), must not be inside another part of the closed skin. Points under their sheet test the posed sheet there; the sheet's own contact gate
    is ``shell_gate``'s ``sheet_inside_other_skin_mm``."""
    sh = cp.shell
    p, _nn = surface_points(bs, n)
    pw = _local_to_world(xf, p)
    pp = sh.to_posed(pw)
    ok = np.isfinite(pp).all(1)
    face, bary = sh.closest_on_rest(pw[ok])
    rest_on = np.einsum("nk,nki->ni", bary, sh.rest[sh.tris[face]])
    nr = P.vertex_normals(sh.rest, sh.tris)
    nr_at = np.einsum("nk,nki->ni", bary, nr[sh.tris[face]])
    nr_at /= np.maximum(np.linalg.norm(nr_at, axis=1, keepdims=True), 1e-300)
    above = ((pw[ok] - rest_on) * nr_at).sum(1)  # > 0: the store stands proud of its sheet here
    nv = P.vertex_normals(sh.posed, sh.tris)
    nrm = np.einsum("nk,nki->ni", bary, nv[sh.tris[face]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    sheet_at = np.einsum("nk,nki->ni", bary, sh.posed[sh.tris[face]])
    outer = np.where((above > 0)[:, None], pp[ok], sheet_at)
    closed = cp.last.closed if cp.last is not None and cp.last.closed is not None else sh.posed
    faces = np.asarray(cp.surface.faces, np.int64) if closed is not sh.posed else sh.tris
    ins = P.inside_other_skin(closed, faces, at=outer, normals=nrm, eps=tol)
    return {
        "samples": int(ok.sum()),
        "outside_shell": int((~ok).sum()),
        "inside_other_skin": int(ins.sum()),
        "proud_of_sheet": int((above > 0).sum()),
        "proud_max_mm": round(float(above.max(initial=0.0)) * 1e3, 4),
        "under_sheet_p99_mm": round(float(np.percentile(-above, 99)) * 1e3, 4) if len(above) else 0.0,
    }


def _probe(fields, o, d):
    """Rays at the fields (posed through their shells as they are now) with the Slang renderer's probe; the device
    is closed after (SlangPy keeps every device alive until it is)."""
    from orrunrender.slang.probe import Probe

    pr = Probe(fields, posed=True)  # film mode takes no posed bodies yet: the FR1 core's field walk
    try:
        return pr.trace(o, d)
    finally:
        pr.r.close()


def renderer_accepts(cp: P.CharacterPose, bs, xf, device: str = "cpu"):
    from orrunrender.scene import FieldInstance

    fields = [FieldInstance("finger", bs, np.asarray(xf, np.float64)[:3], 0, shell=cp.shell)]
    try:
        _probe(fields, np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]))  # the renderer's own upload checks the shell
    except ValueError as e:
        return None, str(e)
    return fields, "ok"


def pad_rays(src, side: str, finger: str, cp: P.CharacterPose, bs, xf, n: int = 400, seed: int = 1):
    """Rest skin points on a fingertip pad (store-local) and camera rays at their posed positions from 3 cm out
    along the posed normal there."""
    p, nn = surface_points(bs, 60000, seed)
    pw = _local_to_world(xf, p)
    a, b = src.joint(f"{side}_{finger}3"), src.joint(f"{side}_{finger}_null")
    u = (b - a) / np.linalg.norm(b - a)
    pn = src.palm_normal(side)
    nw = S._apply(xf, p + nn * 1e-4) - pw
    nw /= np.linalg.norm(nw, axis=1, keepdims=True)
    along = (pw - a) @ u
    sel = (along > 0.2 * np.linalg.norm(b - a)) & (along < 0.8 * np.linalg.norm(b - a)) & (nw @ pn > 0.7)
    idx = np.nonzero(sel)[0]
    idx = np.random.default_rng(seed).choice(idx, min(n, len(idx)), replace=False)
    return p[idx], pw[idx]


def rays_at(cp: P.CharacterPose, pw: np.ndarray, back: float = 0.03):
    sh = cp.shell
    pp = sh.to_posed(pw)
    face, bary = sh.closest_on_rest(pw)
    nv = P.vertex_normals(sh.posed, sh.tris)
    nrm = np.einsum("nk,nki->ni", bary, nv[sh.tris[face]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return pp + nrm * back, -nrm


def rest_hits(cp: P.CharacterPose, up, o, d, device: str = "cpu"):
    t, _k, _n = _probe(up, o, d)
    x = o + d * t[:, None]
    return cp.shell.to_rest(x), t


OTHER_PART = 0.002  # a pad ray's rest hit this far (m) from its point landed on other skin


def pores_fixed(src, cp, bs, xf, poses: dict, side="l", finger="index", device="cpu", back: float = 0.001) -> dict:
    """Rays at the same rest pad points in each pose, from ``back`` over the posed skin: how far (tangentially, in
    rest space) each hit lands from its point. The relief (depth changes with the wrinkle gains) moves a hit along
    the normal only."""
    p, pw = pad_rays(src, side, finger, cp, bs, xf)
    gn = None
    out = {}
    for name, verts in poses.items():
        cp.shell.pose(verts)
        up, msg = renderer_accepts(cp, bs, xf, device)
        if up is None:
            out[name] = {"refused": msg}
            continue
        o, d = rays_at(cp, pw, back)
        rest, t = rest_hits(cp, up, o, d, device)
        # a ray from just over the skin; one that first meets other skin (a fist presses the pad on the palm) or
        # misses doesn't see its point
        ok = np.isfinite(rest).all(1) & np.isfinite(t) & (np.abs(t - back) < 0.3 * back)
        # skin pressed flat on skin: the ray starts inside the palm and meets the palm's surface where the pad's
        # is, at the same distance; that hit lands on another part of the rest body (centimetres off, where drift
        # is microns), so it is occluded too
        far = np.full(len(p), np.inf)
        far[ok] = np.linalg.norm(S._inverse(xf, rest[ok]) - p[ok], axis=1)
        ok &= far < OTHER_PART
        if gn is None:
            g = bs.gradient(p)
            gn = g / np.linalg.norm(g, axis=1, keepdims=True)
        # off the ray: the ray aimed through the pad point's posed position, carried back to rest space, passes
        # through the rest point; a hit off that line is drift. (The tangential offset also holds the relief depth
        # times the turn between the carried ray and the rest normal, which a tilted ray sees but isn't drift.)
        pp = cp.shell.to_posed(pw[ok])
        dr = cp.shell.to_rest(pp + d[ok] * 1e-5) - pw[ok]
        dr /= np.linalg.norm(dr, axis=1, keepdims=True)
        rel = rest[ok] - pw[ok]
        off = np.linalg.norm(rel - dr * (rel * dr).sum(1, keepdims=True), axis=1) * 1e6
        loc = S._inverse(xf, rest[ok]) - p[ok]
        tang = loc - gn[ok] * (loc * gn[ok]).sum(1, keepdims=True)
        e = np.linalg.norm(tang, axis=1) * 1e6
        if not len(e):
            out[name] = {"hits": 0, "of": len(p)}
            continue
        out[name] = {
            "hits": int(ok.sum()),
            "of": len(p),
            "occluded": int(len(p) - ok.sum()),
            "off_ray_um_p50": round(float(np.median(off)), 3),
            "off_ray_p99": round(float(np.percentile(off, 99)), 3),
            "tangential_um_p50": round(float(np.median(e)), 3),
            "p99": round(float(np.percentile(e, 99)), 3),
            "max": round(float(e.max()), 3),
        }
    return out


def near_joint(src, side: str, finger: str, k: int, p: np.ndarray, half: float = 0.004) -> np.ndarray:
    """Rest points within ``half`` along the finger of its joint ``k`` (1 MCP, 2 PIP, 3 DIP) and 15 mm round it."""
    a = src.joint(f"{side}_{finger}{k}")
    b = src.joint(f"{side}_{finger}{k + 1}" if k < 3 else f"{side}_{finger}_null")
    u = (b - a) / np.linalg.norm(b - a)
    v = p - a
    ax = v @ u
    return (np.abs(ax) < half) & (np.linalg.norm(v - ax[:, None] * u, axis=1) < 0.015)


def wrinkle_sides(src, cp, bs, xf, side="l", fingers=P.FINGERS) -> dict:
    """At each finger's PIP joint in the pose: the median crease gain of the sheet on the palm side and on the back
    (within 4 mm of the joint along the finger), and the deepest crease relief there in the store against rest."""
    sh = cp.shell
    g = sh.wrinkle_gains()
    st = sh.stretch()
    out = {}
    pn0 = src.palm_normal(side)
    for f in fingers:
        near = near_joint(src, side, f, 2, sh.rest)
        nr = sh.rest_normals
        palm = near & (nr @ pn0 > 0.5)
        back = near & (nr @ pn0 < -0.5)
        out[f] = {
            "palm_gain": round(float(np.median(g[palm, 0])), 3) if palm.any() else None,
            "back_gain": round(float(np.median(g[back, 0])), 3) if back.any() else None,
            "palm_lmin": round(float(np.median(st[palm, 0])), 3) if palm.any() else None,
            "back_lmax": round(float(np.median(st[back, 1])), 3) if back.any() else None,
        }
    if "index" in fingers:  # the store's crease relief by the index PIP, gained, against rest
        from orrunrender import recipe as R

        p, nn = surface_points(bs, 60000, 3)
        pw = _local_to_world(xf, p)
        near = near_joint(src, side, "index", 2, pw)
        nw = S._apply(xf, p + nn * 1e-4) - pw
        nw /= np.linalg.norm(nw, axis=1, keepdims=True)
        cg = sh.corner_gains(bs, xf)
        gain = R.gain_at(bs, cg, p[near])
        _h, parts = R.height(bs, p[near], nn[near], parts=True)
        _h2, parts2 = R.height(bs, p[near], nn[near], parts=True, gain=gain)
        palm = (nw[near] @ pn0) > 0.5
        back = (nw[near] @ pn0) < -0.5
        out["index_crease_mm"] = {
            "palm_rest": round(float(-parts["creases"][palm].min(initial=0)), 4),
            "palm_posed": round(float(-parts2["creases"][palm].min(initial=0)), 4),
            "back_rest": round(float(-parts["creases"][back].min(initial=0)), 4),
            "back_posed": round(float(-parts2["creases"][back].min(initial=0)), 4),
        }
    return out


def ridge_continuity(
    src, cp, bs, xf, up, side="l", finger="index", lines: int = 24, per: int = 200, step: float = 5e-6, device="cpu"
) -> dict:
    """Lines of rays across the posed pad, ``step`` apart: the ridge phase at each hit's rest point, and its largest
    step where consecutive hits change tet against inside one tet."""
    from orrunrender import recipe as R

    sh = cp.shell
    _p, pw = pad_rays(src, side, finger, cp, bs, xf, n=lines, seed=5)
    back = 0.001  # from just over the skin: in a fist the pad faces the palm
    o0, d0 = rays_at(cp, pw, back)
    rng = np.random.default_rng(2)
    jumps_cross, jumps_in = [], []
    sing = getattr(bs, "recipe_singular", None)
    for k in range(len(o0)):
        d = d0[k]
        t1 = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        t1 /= np.linalg.norm(t1)
        ang = rng.uniform(0, np.pi)
        dirn = t1 * np.cos(ang) + np.cross(d, t1) * np.sin(ang)
        s = (np.arange(per) - per / 2) * step
        o = o0[k] + s[:, None] * dirn
        rest, t = rest_hits(cp, up, o, np.tile(d, (per, 1)), device)
        ok = np.isfinite(rest).all(1) & np.isfinite(t) & (np.abs(t - back) < 0.3 * back)
        if ok.sum() < per // 2:
            continue
        x = o + d * t[:, None]
        tid, _b = sh.locate(x[ok], sh.posed_shell)
        loc = S._inverse(xf, rest[ok])
        g = bs.gradient(loc)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        ph = R.ridge_phase(R.read_recipe(bs, loc, g)["ridge_phase"][:, 0], loc, sing)
        dph = np.abs(np.angle(np.exp(1j * np.diff(ph))))  # phase steps, wrapped
        nxt = np.diff(np.nonzero(ok)[0]) == 1  # neighbouring rays only
        dph = dph[nxt]
        cross = (tid[1:] != tid[:-1])[nxt]
        jumps_cross += list(dph[cross])
        jumps_in += list(dph[~cross])
    jc, ji = np.array(jumps_cross), np.array(jumps_in)
    return {
        "steps_across_tets": len(jc),
        "steps_inside": len(ji),
        "max_across_rad": round(float(jc.max(initial=0)), 4),
        "max_inside_rad": round(float(ji.max(initial=0)), 4),
        "p99_across_rad": round(float(np.percentile(jc, 99)) if len(jc) else 0.0, 4),
        "p99_inside_rad": round(float(np.percentile(ji, 99)) if len(ji) else 0.0, 4),
    }


def picture(cp, up, src, out: Path, name: str, px: int, centre, view_dir, size: float, device="cpu"):
    """A plain macro look (orrunrender.bench.c2_recipe.shade) of the posed store from ``view_dir`` at ``centre``; returns its hit
    pixels and pinholes (missed pixels inside the skin: gaps in the shell walk)."""
    from orrunrender.bench.c2_recipe import _save_png, shade

    d = view_dir / np.linalg.norm(view_dir)
    up_v = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    up_v /= np.linalg.norm(up_v)
    right = np.cross(d, up_v)
    view = (centre - d * 0.05, d, up_v, right, size)
    g = (np.arange(px) + 0.5) / px - 0.5
    X, Y = np.meshgrid(g * size, -g * size)
    o = view[0] + X.ravel()[:, None] * right + Y.ravel()[:, None] * up_v
    dd = np.tile(d, (len(o), 1))
    t, _k, n = _probe(up, o, dd)
    img = shade(t, n, view, px)
    _save_png(out / f"{name}.png", img)
    from scipy.ndimage import binary_closing

    hit = np.isfinite(t).reshape(px, px)
    return {"hits": int(hit.sum()), "pinholes": int((binary_closing(hit, iterations=2) & ~hit).sum())}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--px", type=int, default=256)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--solver", default="flesh", choices=("flesh", "lbs"))
    a = ap.parse_args(argv)
    from orrunfx.character import recipe_maps as RM

    res: dict = {}
    t0 = time.perf_counter()
    src, ch = founder()
    W, info = P.clench(src, ch, "l")
    res["clench"] = info
    t1 = time.perf_counter()
    cp = P.CharacterPose.build(src, ch, region=hand_region(src), shell_map=ShellMap)
    res["sheet"] = {
        "vertices": int(len(cp.shell.rest)),
        "triangles": int(len(cp.shell.tris)),
        "build_s": round(time.perf_counter() - t1, 1),
    }
    t1 = time.perf_counter()
    ps = cp.pose(W, a.solver, device=a.device)
    res["pose"] = {
        "seconds": round(time.perf_counter() - t1, 1),
        "contact_left_mm": round(ps.residual * 1e3, 4),
        "contact_rounds": ps.iterations,
        "contact_push_max_mm": round(float(ps.contact.max()) * 1e3, 3),
        **{k: v for k, v in ps.solver.items()},
    }
    res["shell"] = shell_gate(cp)
    fist = cp.shell.posed.copy()
    t1 = time.perf_counter()
    rs = RM.recipe_source(src)
    st, xf, _box = finger_store(src, rs)
    res["store_bake_s"] = round(time.perf_counter() - t1, 1)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        bs = to_render(st, Path(tmp) / "finger")
        res["bricks"] = int(len(bs.levels[0]))
        up, msg = renderer_accepts(cp, bs, xf, a.device)
        res["renderer"] = msg
        res["crossing"] = store_crossing(cp, bs, xf)
        res["wrinkles"] = wrinkle_sides(src, cp, bs, xf)
        if up is not None:
            res["ridges"] = ridge_continuity(src, cp, bs, xf, up, device=a.device)
            a.out.mkdir(parents=True, exist_ok=True)
            j2, j3 = src.joint("l_index2"), src.joint("l_index3")
            pn = src.palm_normal("l")
            side_dir = np.cross(pn, j3 - j2)
            side_dir /= np.linalg.norm(side_dir)
            if (j2 - src.joint("l_middle2")) @ side_dir < 0:  # the open (thumb) side, not the middle finger's
                side_dir = -side_dir
            sh = cp.shell
            pnorm = P.vertex_normals(sh.posed, sh.tris)
            for name, out_dir in (("fist_index_back", -pn), ("fist_index_side", side_dir)):
                # the skin point over the PIP joint on that side, posed; looked at along its posed normal
                k = int(np.argmin(np.linalg.norm(sh.rest - (j2 + out_dir * 0.012), axis=1)))
                res.setdefault("pictures", {})[name] = picture(
                    cp, up, src, a.out, name, a.px, sh.posed[k], -pnorm[k], 0.03, a.device
                )
        half, _ = P.clench(src, ch, "l", curl=0.5)
        cp2 = P.CharacterPose(src, ch, cp.surface, cp.keep, cp.tris, cp.shell)
        cp2.pose(half, a.solver, device=a.device)
        res["pores"] = pores_fixed(src, cp, bs, xf, {"fist": fist, "half": cp.shell.posed.copy()}, device=a.device)
    res["total_s"] = round(time.perf_counter() - t0, 1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "c3.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
