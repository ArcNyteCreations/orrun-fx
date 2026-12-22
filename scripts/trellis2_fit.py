# SPDX-License-Identifier: GPL-3.0-or-later
"""One-off (docs/plans/trellis2-test.md): fit our MHR base body + skeleton to a TRELLIS.2 body mesh, then pose it.

CPU only. Needs numpy, scipy, trimesh, matplotlib (the trellis2-test venv has the first three).

    python trellis2_fit.py BODY.glb GROWN_BODY_MHR.npz MHR_NEUTRAL.json OUT_DIR [--height 1.70] [--yaw auto]

GROWN_BODY_MHR.npz / MHR_NEUTRAL.json: packages/splatchar/src/splatchar/data/ on branch claude/project-thread-va02jj
(MHR, Meta, Apache-2.0). Steps:
  1. load the generated mesh, glTF Y-up -> package frame (Z up, -Y front, metres), scale to --height, feet on Z = 0
  2. fit MHR identity (45 coefficients) + pose of 18 big joints + yaw/shift to it (ICP + least squares, both ways),
     with hands, feet and head down-weighted (generators are worst there; we keep MHR's own)
  3. refine: move the fitted skin toward the generated surface (smoothed, capped at 3 cm) except hands/feet/head
  4. checks: fit distance by region, joints inside the generated body (depth), lumpiness vs plain MHR
  5. pose test: bend left elbow 90 deg and right knee 60 deg by skinning; volume change
  6. grey views (CPU, matplotlib): generated, fitted, refined, posed; report.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

POSE_JOINTS = ["c_spine0", "c_spine2", "c_neck", "l_clavicle", "r_clavicle", "l_uparm", "r_uparm", "l_lowarm",
               "r_lowarm", "l_wrist", "r_wrist", "l_upleg", "r_upleg", "l_lowleg", "r_lowleg", "l_foot", "r_foot",
               "c_head"]
CHECK_JOINTS = ["root", "c_spine1", "c_spine3", "c_neck", "c_head", "l_uparm", "r_uparm", "l_lowarm", "r_lowarm",
                "l_wrist", "r_wrist", "l_upleg", "r_upleg", "l_lowleg", "r_lowleg", "l_foot", "r_foot"]
LOW_TRUST = ("wrist", "pinky", "ring", "middle", "index", "thumb", "foot", "talocrural", "subtalar", "tarsal", "ball",
             "head")


# ---------------------------------------------------------------------------------------------------------------
class Body:
    """MHR LOD 1 with linear blend skinning about its own joints (rotations in world axes about rest pivots)."""

    def __init__(self, npz: Path, neutral: Path):
        g = np.load(npz)
        d = json.loads(Path(neutral).read_text(encoding="utf-8"))
        self.names = d["joints"]
        self.parents = np.array(d["parents"], int)
        self.j0 = np.array(d["bind"], float)[:, :, 3]  # rest joint positions, identity 0
        self.base = g["lod1_base"].astype(float)
        self.shapes = g["lod1_shapes"].astype(float)  # (45, V, 3)
        self.faces = g["lod1_faces"].astype(np.int64)
        ji = g["lod1_joint_indices"].astype(np.int64)
        jw = g["lod1_joint_weights"].astype(float)
        nv, nj = len(self.base), len(self.names)
        self.W = coo_matrix((jw.ravel(), (np.repeat(np.arange(nv), ji.shape[1]), ji.ravel())), shape=(nv, nj)).tocsr()
        self.W.sum_duplicates()
        colsum = np.asarray(self.W.sum(0)).ravel()
        self.Wj = (self.W @ diags(1.0 / np.maximum(colsum, 1e-9))).T.tocsr()  # joint <- weighted mean of its verts
        self.pose_idx = [self.names.index(n) for n in POSE_JOINTS]
        dom = np.asarray(self.W.argmax(1)).ravel()
        self.dominant = dom
        self.low_trust = np.array([any(t in self.names[j] for t in LOW_TRUST) for j in dom])
        self.region = np.array([_region(self.names[j]) for j in dom])
        self.order = _topo(self.parents)

    def rest(self, beta, sub=None):
        if not hasattr(self, "_jshape"):
            self._jshape = np.stack([self.Wj @ s for s in self.shapes])  # joint moves per identity coefficient
        j = self.j0 + np.tensordot(beta, self._jshape, 1)
        if sub is None:
            return self.base + np.tensordot(beta, self.shapes, 1), j
        return self.base[sub] + np.tensordot(beta, self.shapes[:, sub], 1), j

    def transforms(self, j, rotvecs, idx):
        """World 3x4 transforms per joint: own rotation about own rest pivot, composed down the chain."""
        nj = len(self.names)
        R = np.tile(np.eye(3), (nj, 1, 1))
        if len(idx):
            R[idx] = Rotation.from_rotvec(rotvecs.reshape(-1, 3)).as_matrix()
        G = np.zeros((nj, 3, 4))
        for k in self.order:
            L = np.concatenate([R[k], (j[k] - R[k] @ j[k])[:, None]], 1)
            p = self.parents[k]
            if p < 0:
                G[k] = L
            else:
                G[k] = np.concatenate([G[p][:, :3] @ L[:, :3], (G[p][:, :3] @ L[:, 3] + G[p][:, 3])[:, None]], 1)
        return G

    def skin_fast(self, v, G, sub=None):
        """Blend the joint transforms per vertex first (V x 3 x 4), then apply: cheap for any vertex subset."""
        W = self.W if sub is None else self.W[sub]
        M = (W @ G.reshape(len(G), 12)).reshape(-1, 3, 4)
        return np.einsum("vab,vb->va", M[:, :, :3], v) + M[:, :, 3]

    def joints_posed(self, j, G):
        return np.einsum("jab,jb->ja", G[:, :, :3], j) + G[:, :, 3]


def _region(name: str) -> str:
    for key, r in (("pinky", "hands"), ("ring", "hands"), ("middle", "hands"), ("index", "hands"), ("thumb", "hands"),
                   ("wrist", "hands"), ("head", "head"), ("neck", "neck"), ("foot", "feet"), ("talocrural", "feet"),
                   ("subtalar", "feet"), ("tarsal", "feet"), ("ball", "feet"), ("lowarm", "arms"), ("uparm", "arms"),
                   ("clavicle", "torso"), ("spine", "torso"), ("root", "torso"), ("upleg", "legs"), ("lowleg", "legs")):
        if key in name:
            return r
    return "torso"


def _topo(parents):
    order, seen = [], set()

    def visit(k):
        if k in seen:
            return
        if parents[k] >= 0:
            visit(parents[k])
        seen.add(k)
        order.append(k)

    for k in range(len(parents)):
        visit(k)
    return order


# ---------------------------------------------------------------------------------------------------------------
def load_target(path: Path, height: float):
    import trimesh

    m = trimesh.load(str(path), force="mesh", process=False)
    # GLBs split vertices along texture (UV) seams: merge by position only, or the body falls into thousands of
    # "pieces" (first Obelisk run kept 28 of 18,994 and lost the head and hands)
    m = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    f = np.asarray(m.faces)
    # keep pieces with >1% of the faces (connected components on the face graph; trimesh's split copies every
    # piece and ran out of memory on an 849k-triangle mesh)
    from scipy.sparse.csgraph import connected_components

    nv = len(m.vertices)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    n_parts, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)),
                                        directed=False)
    flab = lab[f[:, 0]]
    counts = np.bincount(flab, minlength=n_parts)
    big = counts > 0.01 * len(f)
    f = f[big[flab]]
    m = trimesh.Trimesh(np.asarray(m.vertices), f, process=False)
    parts, keep = range(n_parts), range(int(big.sum()))
    v = np.asarray(m.vertices, float)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)  # glTF (Y up, +Z front) -> package (Z up, -Y front)
    v = v - [0.5 * (v[:, 0].min() + v[:, 0].max()), 0.5 * (v[:, 1].min() + v[:, 1].max()), v[:, 2].min()]
    s = height / (v[:, 2].max() - v[:, 2].min())
    v *= s
    tm = trimesh.Trimesh(v, np.asarray(m.faces), process=False)
    pts, fi = trimesh.sample.sample_surface(tm, 60000, seed=1)
    nrm = tm.face_normals[fi]
    info = {"pieces_total": len(parts), "pieces_kept": len(keep), "faces": int(len(tm.faces)),
            "units_to_m": float(s)}
    return tm, np.asarray(pts), np.asarray(nrm), info


class Solid:
    """The generated body as a voxel solid (5 mm): surface voxels, flood fill from outside, inside = the rest.
    Ignores inner walls (TRELLIS.2 meshes can be double-walled), so depth and outer-surface tests stay right."""

    def __init__(self, tm, h=0.005):
        import trimesh
        from scipy import ndimage

        pts, _ = trimesh.sample.sample_surface(tm, 4_000_000, seed=2)
        self.h = h
        self.lo = pts.min(0) - 3 * h
        shape = np.ceil((pts.max(0) + 3 * h - self.lo) / h).astype(int) + 1
        surf = np.zeros(shape, bool)
        surf[tuple(self._ijk(pts).T)] = True
        surf = ndimage.binary_dilation(surf, iterations=1)  # close small holes so the fill can't leak in
        outside = ndimage.label(~surf)[0]
        self.outside = outside == outside[0, 0, 0]
        solid = ~self.outside
        self.depth_in = ndimage.distance_transform_edt(solid) * h
        self.depth_out = ndimage.distance_transform_edt(self.outside) * h

    def _ijk(self, p):
        return np.clip(np.floor((p - self.lo) / self.h).astype(int), 0, None)

    def _get(self, grid, p):
        ijk = np.minimum(self._ijk(p), np.array(grid.shape) - 1)
        return grid[tuple(ijk.T)]

    def depth(self, p):
        """metres, + inside the body, - outside"""
        return np.where(self._get(self.outside, p), -self._get(self.depth_out, p), self._get(self.depth_in, p))

    def on_outer_wall(self, p):
        # the outer wall's samples sit in the dilated rim, within ~2.5 voxels of outside; an inner wall lies deeper
        return self._get(self.depth_in, p) <= 2.5 * self.h


def yawed(p, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


# ---------------------------------------------------------------------------------------------------------------
def fit(body: Body, tgt_pts, tgt_nrm, yaw0, iters=10, log=print):
    rng = np.random.default_rng(0)
    nb, npose = 45, 3 * len(body.pose_idx)
    x = np.zeros(nb + npose + 4)  # beta, pose rotvecs, yaw, shift xyz
    x[nb + npose] = yaw0
    ttree = cKDTree(tgt_pts)
    lo, hi = np.full_like(x, -np.inf), np.full_like(x, np.inf)
    lo[:nb], hi[:nb] = -4.0, 4.0  # identity coefficients: stay inside the scanned range (first run reached 12)
    w_model = np.where(body.low_trust, 0.2, 1.0)

    def model(x, sub=None):
        beta, pose = x[:nb], x[nb:nb + npose]
        yaw, shift = x[nb + npose], x[nb + npose + 1:]
        v, j = body.rest(beta, sub)
        G = body.transforms(j, pose, body.pose_idx)
        vp = body.skin_fast(v, G, sub)
        return yawed(vp, yaw) + shift, yawed(body.joints_posed(j, G), yaw) + shift

    for it in range(iters):
        vm, _ = model(x)
        mi = rng.choice(len(vm), 2500, replace=False)
        _, tj = ttree.query(vm[mi])
        ti = rng.choice(len(tgt_pts), 2500, replace=False)
        mtree = cKDTree(vm)
        _, mj = mtree.query(tgt_pts[ti])
        lam_b = 0.02 if it < iters // 2 else 0.01

        sub = np.concatenate([mi, mj])

        def resid(x):
            v, _ = model(x, sub)
            a = (v[:len(mi)] - tgt_pts[tj]) * w_model[mi, None]
            b = (v[len(mi):] - tgt_pts[ti]) * w_model[mj, None]
            return np.concatenate([a.ravel(), b.ravel(), lam_b * x[:nb], 0.02 * x[nb:nb + npose]])

        r = least_squares(resid, x, method="trf", bounds=(lo, hi), max_nfev=8 if it < iters - 1 else 15, x_scale="jac")
        x = r.x
        vm, _ = model(x)
        d, _ = ttree.query(vm)
        log(f"  iter {it}: median {100 * np.median(d):.2f} cm, p95 {100 * np.percentile(d, 95):.2f} cm", flush=True)
    vm, jm = model(x)
    return x, vm, jm


def neighbours(faces, n):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    return diags(1.0 / np.maximum(deg, 1)) @ A


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def refine(body: Body, v, tgt_pts, tgt_nrm, cap=0.03, smooth=15):
    tree = cKDTree(tgt_pts)
    M = neighbours(body.faces, len(v))
    vn = vertex_normals(v, body.faces)
    d, i = tree.query(v)
    off = tgt_pts[i] - v
    ok = (d < cap) & (np.einsum("ij,ij->i", vn, tgt_nrm[i]) > 0.3) & ~body.low_trust
    # keep only the move along the normal (no sliding), zero where we keep MHR
    off = np.where(ok[:, None], vn * np.einsum("ij,ij->i", off, vn)[:, None], 0.0)
    for _ in range(smooth):
        off = M @ off
    blend = ok.astype(float)
    for _ in range(4):  # soften the seam to the kept MHR regions
        blend = M @ blend
    return v + off * blend[:, None]


def subdivide(v, faces, W, region):
    """Midpoint subdivision (each triangle -> 4): our 18k-point body holds ~1.5 cm detail, 74k points ~7 mm.
    Skin weights and regions of a new point come from its edge's two ends."""
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = len(v)
    mid = n + np.arange(len(uniq))
    v2 = np.concatenate([v, 0.5 * (v[uniq[:, 0]] + v[uniq[:, 1]])])
    m01, m12, m20 = (mid[inv[k * len(faces):(k + 1) * len(faces)]] for k in range(3))
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    f2 = np.concatenate([np.stack([a, m01, m20], 1), np.stack([m01, b, m12], 1), np.stack([m20, m12, c], 1),
                         np.stack([m01, m12, m20], 1)])
    from scipy.sparse import vstack

    W2 = vstack([W, 0.5 * (W[uniq[:, 0]] + W[uniq[:, 1]])]).tocsr()
    region2 = np.concatenate([region, np.where(region[uniq[:, 0]] == "hands", "hands", region[uniq[:, 1]])])
    return v2, f2, W2, region2


def skin_with(W, v, G):
    M = (W @ G.reshape(len(G), 12)).reshape(-1, 3, 4)
    return np.einsum("vab,vb->va", M[:, :, :3], v) + M[:, :, 3]


def wrap(v, faces, tp, tn, keep, log=print):
    """Non-rigid wrap (NICP-style, Amberg et al. 2007, with a Laplacian stiffness): pull our mesh onto the
    generated outer surface point-to-plane, with stiffness falling from stiff to loose so the overall shape settles
    first and the definition last. ``keep`` points (hands) only follow their neighbours."""
    from scipy.sparse import identity
    from scipy.sparse.linalg import spsolve

    tree = cKDTree(tp)
    n = len(v)
    L = identity(n, format="csr") - neighbours(faces, n)
    LtL = (L.T @ L).tocsc()
    x = v.copy()
    for alpha in (30.0, 10.0, 3.0, 1.0, 0.3):
        for _ in range(3):
            vn = vertex_normals(x, faces)
            d, i = tree.query(x)
            p, nn = tp[i], tn[i]
            t = x - np.einsum("ij,ij->i", x - p, nn)[:, None] * nn
            ok = (d < 0.04) & (np.einsum("ij,ij->i", vn, nn) > 0.5) & ~keep
            w = np.where(ok, 1.0, 0.0) + np.where(keep, 0.05, 0.0)
            t = np.where(keep[:, None], x, t)
            A = (alpha * LtL + diags(w)).tocsc()
            rhs = alpha * (LtL @ x) + w[:, None] * t
            x = np.stack([spsolve(A, rhs[:, k]) for k in range(3)], 1)
        d, _ = tree.query(x[~keep])
        log(f"  wrap stiffness {alpha}: median {100 * np.median(d):.2f} cm, p95 {100 * np.percentile(d, 95):.2f} cm",
            flush=True)
    return x


def umbrella(v, faces):
    M = neighbours(faces, len(v))
    return np.linalg.norm(v - M @ v, axis=1)


def volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


# ---------------------------------------------------------------------------------------------------------------
def draw(ax, v, f, yaw_view, title):
    from matplotlib.collections import PolyCollection

    p = yawed(v, yaw_view)
    tri = p[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    front = n[:, 1] < 0  # camera on -Y looking +Y
    tri, n = tri[front], n[front]
    # draw every front face: a random subset (as before) left speckled gaps that read as torn skin
    order = np.argsort(-tri[:, :, 1].mean(1))  # far to near
    tri, n = tri[order], n[order]
    light = np.array([-0.4, -0.8, 0.5])
    light /= np.linalg.norm(light)
    shade = 0.25 + 0.7 * np.clip(n @ light, 0, 1)
    col = np.repeat(shade[:, None], 3, 1) * [0.86, 0.84, 0.82]
    ax.add_collection(PolyCollection(tri[:, :, [0, 2]], facecolors=col, edgecolors="none", antialiased=False))
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(-0.05, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def sheet(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    views = [(0.0, "front"), (np.pi / 2, "left side"), (np.pi, "back")]
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 4.4 * len(rows)), dpi=110)
    for r, (label, v, f, joints) in enumerate(rows):
        for c, (yv, name) in enumerate(views):
            ax = axes[r, c]
            draw(ax, v, f, yv, f"{label}: {name}")
            if joints is not None:
                pj = yawed(joints, yv)
                ax.scatter(pj[:, 0], pj[:, 2], s=4, c="crimson", zorder=5, alpha=0.7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("glb", type=Path)
    ap.add_argument("npz", type=Path)
    ap.add_argument("neutral", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--height", type=float, default=1.70, help="assumed real height in metres")
    ap.add_argument("--yaw", default="0", help="degrees (TRELLIS.2 GLBs face +Z = our front, so 0), or auto")
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep: dict = {"mesh": a.glb.name, "assumed_height_m": a.height}

    body = Body(a.npz, a.neutral)
    tm, tp, tn, info = load_target(a.glb, a.height)
    solid = Solid(tm)
    outer = solid.on_outer_wall(tp)
    info["outer_wall_share"] = round(float(outer.mean()), 3)
    tp, tn = tp[outer], tn[outer]  # fit and refine against the outer wall only
    rep["target"] = info
    print("target", info)

    yaws = [0.0, np.pi] if a.yaw == "auto" else [np.radians(float(a.yaw))]
    best = None
    for y in yaws:
        print(f"fit, start yaw {np.degrees(y):.0f}")
        x, vm, jm = fit(body, tp, tn, y, iters=5 if len(yaws) > 1 else a.iters)
        d, _ = cKDTree(tp).query(vm)
        if best is None or np.median(d) < best[0]:
            best = (np.median(d), y)
    if len(yaws) > 1:
        print(f"full fit from yaw {np.degrees(best[1]):.0f}")
        x, vm, jm = fit(body, tp, tn, best[1], iters=a.iters)
    rep["yaw_deg"] = float(np.degrees(x[45 + 3 * len(body.pose_idx)]))
    rep["identity_abs_max"] = float(np.abs(x[:45]).max())

    vr = refine(body, vm, tp, tn)
    ttree = cKDTree(tp)
    for label, v in (("fit", vm), ("refined", vr)):
        d, _ = ttree.query(v)
        rep[f"{label}_distance_cm"] = {r: {"median": round(100 * float(np.median(d[body.region == r])), 2),
                                           "p95": round(100 * float(np.percentile(d[body.region == r], 95)), 2)}
                                       for r in sorted(set(body.region))}

    # joints inside the generated body
    dep = solid.depth(jm)
    rep["joint_depth_cm"] = {n: round(100 * float(dep[body.names.index(n)]), 1) for n in CHECK_JOINTS}
    rep["joints_outside"] = [n for n in CHECK_JOINTS if dep[body.names.index(n)] <= 0]

    # lumpiness: umbrella (vertex minus neighbour mean) on torso/arms/legs, refined vs fitted plain MHR
    core = np.isin(body.region, ["torso", "arms", "legs"])
    # the generated surface's own lumpiness: MHR points snapped to it with no smoothing (refined is smoothed by design)
    # point-to-plane onto the nearest sample's tangent plane (snapping to the samples themselves adds ~5 mm noise)
    dsn, isn = ttree.query(vm)
    cp = vm - np.einsum("ij,ij->i", vm - tp[isn], tn[isn])[:, None] * tn[isn]
    vsnap = np.where((dsn < 0.03)[:, None], cp, vm)
    u_snap = umbrella(vsnap, body.faces)[core]
    u_fit, u_ref = umbrella(vm, body.faces)[core], umbrella(vr, body.faces)[core]
    rep["lumpiness_p90_mm"] = {"plain_mhr_fit": round(1000 * float(np.percentile(u_fit, 90)), 3),
                               "refined_to_generated": round(1000 * float(np.percentile(u_ref, 90)), 3),
                               "raw_generated_surface": round(1000 * float(np.percentile(u_snap, 90)), 3)}
    rep["lumpiness_ratio_raw_generated"] = round(float(np.percentile(u_snap, 90) / np.percentile(u_fit, 90)), 3)
    rep["lumpiness_ratio"] = round(float(np.percentile(u_ref, 90) / np.percentile(u_fit, 90)), 3)

    # pose test on the refined body: extra rotations about the fitted (posed) joints
    nb, npose = 45, 3 * len(body.pose_idx)
    yaw, shift = x[nb + npose], x[nb + npose + 1:]
    jw = jm.copy()
    # elbow flexion swings the forearm to the front, knee flexion swings the shin to the back; the axis comes from
    # the limb direction and the body's own front (-Y turned by the fitted yaw), not from the near-straight kink
    front = yawed(np.array([0.0, -1.0, 0.0]), yaw)
    extra = {"l_lowarm": (np.radians(90.0), front, "l_wrist"), "r_lowleg": (np.radians(60.0), -front, "r_foot")}
    idx, rv = [], []
    for name, (ang, toward, end) in extra.items():
        k = body.names.index(name)
        down = jw[body.names.index(end)] - jw[k]  # the limb's own end (first child can be a twist helper)
        axis = np.cross(down, toward)
        axis /= np.linalg.norm(axis)
        idx.append(k)
        rv.append(axis * ang)
    rep["pose_end_moves_cm"] = {}
    G = body.transforms(jw, np.array(rv), idx)
    vposed = body.skin_fast(vr, G)
    jposed = body.joints_posed(jw, G)
    for name, end in (("l_lowarm", "l_wrist"), ("r_lowleg", "r_foot")):
        e = body.names.index(end)
        mv = jposed[e] - jw[e]
        rep["pose_end_moves_cm"][end] = {"front": round(100 * float(mv @ front), 1),
                                         "up": round(100 * float(mv[2]), 1)}
    rep["pose_volume_change_pct"] = round(100 * (volume(vposed, body.faces) / volume(vr, body.faces) - 1), 2)
    e = np.concatenate([body.faces[:, [0, 1]], body.faces[:, [1, 2]], body.faces[:, [2, 0]]])
    l0 = np.linalg.norm(vr[e[:, 0]] - vr[e[:, 1]], axis=1)
    l1 = np.linalg.norm(vposed[e[:, 0]] - vposed[e[:, 1]], axis=1)
    rep["pose_edge_stretch_p99"] = round(float(np.percentile(l1 / np.maximum(l0, 1e-9), 99)), 3)

    keep_idx = [body.names.index(n) for n in CHECK_JOINTS]
    tv_full, tf_full = np.asarray(tm.vertices), np.asarray(tm.faces)
    # wrap: our (subdivided) mesh onto the generated outer surface, keeping its definition; hands stay ours
    vs, fs, Ws, rs = subdivide(vm, body.faces, body.W, body.region)
    import trimesh

    big = trimesh.Trimesh(np.asarray(tm.vertices), np.asarray(tm.faces), process=False)
    wp, wfi = trimesh.sample.sample_surface(big, 400000, seed=3)
    wn = big.face_normals[wfi]
    wo = solid.on_outer_wall(wp)
    keep_hands = rs == "hands"
    vw = wrap(vs, fs, wp[wo], wn[wo], keep_hands)
    dw, _ = cKDTree(wp[wo]).query(vw)
    rep["wrap_distance_cm"] = {r: {"median": round(100 * float(np.median(dw[rs == r])), 2),
                                   "p95": round(100 * float(np.percentile(dw[rs == r], 95)), 2)}
                               for r in sorted(set(rs))}
    core_s = np.isin(rs, ["torso", "arms", "legs"])
    u_ws, u_fs = umbrella(vw, fs)[core_s], umbrella(vs, fs)[core_s]
    rep["wrap_lumpiness_p90_mm"] = {"fit_subdivided": round(1000 * float(np.percentile(u_fs, 90)), 3),
                                    "wrapped": round(1000 * float(np.percentile(u_ws, 90)), 3)}
    rep["wrap_lumpiness_ratio"] = round(float(np.percentile(u_ws, 90) / np.percentile(u_fs, 90)), 3)
    vwp = skin_with(Ws, vw, G)
    rep["wrap_pose_volume_change_pct"] = round(100 * (volume(vwp, fs) / volume(vw, fs) - 1), 2)
    rep["wrap_joint_depth_cm"] = {nm: round(100 * float(solid.depth(jm[body.names.index(nm)][None])[0]), 1)
                                  for nm in CHECK_JOINTS}
    np.savez_compressed(a.out / "wrapped.npz", wrapped=vw.astype(np.float32), posed=vwp.astype(np.float32),
                        faces=fs.astype(np.int32))
    gl = np.stack([vw[:, 0], vw[:, 2], -vw[:, 1]], 1)  # back to glTF axes, metres
    trimesh.Trimesh(gl, fs, process=False).export(str(a.out / "wrapped.glb"))
    sheet(a.out / "wrap_sheet.png", [("generated", tv_full, tf_full, None),
                                     ("our mesh wrapped onto it", vw, fs, jm[keep_idx]),
                                     ("wrapped, posed (L elbow 90, R knee 60)", vwp, fs, jposed[keep_idx])])

    np.savez_compressed(a.out / "fitted.npz", fitted=vm.astype(np.float32), refined=vr.astype(np.float32),
                        posed=vposed.astype(np.float32), faces=body.faces.astype(np.int32), x=x)
    keep = [body.names.index(n) for n in CHECK_JOINTS]
    tv, tf = np.asarray(tm.vertices), np.asarray(tm.faces)
    sheet(a.out / "sheet.png", [("generated", tv, tf, None), ("MHR fitted + joints", vm, body.faces, jm[keep]),
                                ("refined to generated", vr, body.faces, None),
                                ("posed (L elbow 90, R knee 60)", vposed, body.faces, jposed[keep])])
    rep["seconds"] = round(time.time() - t0, 1)
    (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
