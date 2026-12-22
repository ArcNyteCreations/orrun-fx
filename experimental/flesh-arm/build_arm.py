# SPDX-License-Identifier: GPL-3.0-or-later
"""Build arm-<mm>.npz for the upper-arm test (docs/plans/flesh-arm-test.md) from BodyParts3D 4.0.

    python -I build_arm.py isa_BP3D_4.0_obj_99.zip arm-5.npz 5

The zip is https://dbarchive.biosciencedbc.jp/data/bodyparts3d/LATEST/isa_BP3D_4.0_obj_99.zip (CC BY 4.0).
Needs warp (inside tests on the CPU), scipy and trimesh. Units out: metres, Z up."""
import sys
import zipfile

import numpy as np
import scipy.ndimage as nd
import trimesh
import warp as wp

SKIN = "Skin"
BONES = ["Left humerus", "Left radius", "Left ulna"]
MUSCLES = ["Long head of left biceps brachii", "Short head of left biceps brachii", "Left brachialis",
           "Long head of left triceps brachii", "Lateral head of left triceps brachii", "Medial head of left triceps brachii",
           "Left brachioradialis", "Left coracobrachialis", "Acromial part of left deltoid", "Clavicular part of left deltoid",
           "Spinal part of left deltoid", "Humeral head of left pronator teres", "Left extensor carpi radialis longus",
           "Left extensor carpi radialis brevis", "Left extensor digitorum", "Left extensor carpi ulnaris",
           "Left flexor carpi radialis", "Left palmaris longus", "Left flexor digitorum superficialis",
           "Left flexor digitorum profundus", "Humeral head of left flexor carpi ulnaris", "Ulnar head of left flexor carpi ulnaris",
           "Left supinator", "Left anconeus", "Left flexor pollicis longus", "Left abductor pollicis longus"]
LO, HI = np.array([95.0, -215.0, 825.0]), np.array([335.0, 45.0, 1290.0])  # mm: from the shoulder to above the wrist
SIDE = ([825.0, 950.0, 1040.0, 1130.0, 1235.0, 1290.0], [165.0, 165.0, 156.0, 157.0, 157.0, 140.0])  # z -> x between trunk and arm [mm]


def load(path, names=None):
    """name -> (vertices, faces); pieces that share a name are joined."""
    want, out = set(names or (SKIN, *BONES, *MUSCLES)), {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if not n.endswith(".obj"):
                continue
            with z.open(n) as f:
                head = f.read(2000).decode("utf8", "replace")
            name = next((ln.split(":", 1)[1].strip() for ln in head.splitlines() if "English name" in ln), "")
            if name not in want:
                continue
            lines = z.read(n).decode("utf8", "replace").splitlines()
            v = np.array([ln.split()[1:4] for ln in lines if ln.startswith("v ")], float)
            f = np.array([[p.split("/")[0] for p in ln.split()[1:4]] for ln in lines if ln.startswith("f ")], int) - 1
            out.setdefault(name, []).append((v, f))
    missing = want - set(out)
    if missing:
        raise SystemExit(f"not in the zip: {sorted(missing)}")
    return {k: (np.concatenate([v for v, _ in p]), np.concatenate([f + o for (_, f), o in zip(p, np.cumsum([0] + [len(v) for v, _ in p]))]))
            for k, p in out.items()}


@wp.kernel
def winding(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), inside: wp.array(dtype=wp.int32)):
    q = wp.mesh_query_point_sign_winding_number(mesh, p[wp.tid()], 1.0e4)
    inside[wp.tid()] = wp.where(q.result and q.sign < 0.0, 1, 0)


def inside(mesh, pts):
    v, f = mesh
    out = np.zeros(len(pts), bool)
    near = np.nonzero(((pts > v.min(0)) & (pts < v.max(0))).all(1))[0]
    if len(near):
        m = wp.Mesh(wp.array(v, dtype=wp.vec3, device="cpu"), wp.array(f.ravel(), dtype=wp.int32, device="cpu"), support_winding_number=True)
        r = wp.zeros(len(near), dtype=wp.int32, device="cpu")
        wp.launch(winding, len(near), [m.id, wp.array(pts[near], dtype=wp.vec3, device="cpu"), r], device="cpu")
        out[near] = r.numpy() > 0
    return out


def fibres(mesh, pts):
    """Direction along the muscle (the tangent of its centre line: slice centres along its long axis) and how far
    along it each point is, 0..1. Right for the arm's long muscles, not for fans (chest, shoulder)."""
    v = trimesh.Trimesh(*mesh, process=False).sample(20000, seed=0)
    c = v.mean(0)
    axis = np.linalg.svd(v - c, full_matrices=False)[2][0]
    t = (v - c) @ axis
    edges = np.linspace(*np.quantile(t, [0.01, 0.99]), 17)
    mid = np.array([v[(t >= a) & (t <= b)].mean(0) for a, b in zip(edges[:-1], edges[1:])])
    mid = nd.gaussian_filter1d(mid, 1.2, axis=0, mode="nearest")
    tan = np.gradient(mid, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    s = (pts - c) @ axis
    d = np.stack([np.interp(s, (mid - c) @ axis, tan[:, k]) for k in range(3)], 1)
    return d / np.linalg.norm(d, axis=1)[:, None], np.clip((s - edges[0]) / (edges[-1] - edges[0]), 0, 1)


def surface(mesh, faces):
    v, f = mesh
    t = trimesh.Trimesh(v, f, process=True)
    keep = ((t.vertices > LO) & (t.vertices < HI)).all(1)
    t.update_faces(keep[t.faces].all(1))
    t.remove_unreferenced_vertices()
    if len(t.faces) > faces:
        t = t.simplify_quadric_decimation(face_count=faces)
    return np.asarray(t.vertices), np.asarray(t.faces)


def main(path, out, mm):
    wp.config.quiet = True
    parts = load(path)
    dims = np.floor((HI - LO) / mm).astype(int)
    # the atlas skin is a thin double wall: fill it by flooding the outside on a fine grid. A cell is in when any
    # part of it is inside
    sub = max(int(round(mm / 1.25)), 2)
    fine = dims * sub
    wall = np.zeros(fine, bool)
    v, f = parts[SKIN]
    near = ((v > LO - 20) & (v < HI + 20)).all(1)
    tm = trimesh.Trimesh(v, f[near[f].any(1)], process=False)
    q = np.floor((tm.sample(int(tm.area / 0.09), seed=0) - LO) / (mm / sub)).astype(int)
    wall[tuple(q[((q >= 0) & (q < fine)).all(1)].T)] = True
    open_, _ = nd.label(~wall)
    solid = (open_ != open_[-1, 0, 0]).reshape(dims[0], sub, dims[1], sub, dims[2], sub).any((1, 3, 5))
    mid = [LO[k] + mm * (np.arange(dims[k]) + 0.5) for k in (0, 2)]
    solid &= (mid[0][:, None] > np.interp(mid[1], *SIDE)[None])[:, None, :]
    lab, k = nd.label(solid)
    hum = parts[BONES[0]][0]
    seed = np.floor((hum[(hum[:, 2] > 1060) & (hum[:, 2] < 1150)] - LO) / mm).astype(int)
    ids = np.bincount(lab[tuple(seed.T)], minlength=k + 1)
    ids[0] = 0
    arm = lab == ids.argmax()
    print("cells in the arm", arm.sum(), "litres", round(arm.sum() * mm**3 * 1e-6, 2), "of", solid.sum(), "in", k, "pieces")
    cells = np.argwhere(arm)
    # Kuhn split: six tets a cell, the same diagonal everywhere, so faces match
    node = lambda c: (c[..., 0] * (dims[1] + 1) + c[..., 1]) * (dims[2] + 1) + c[..., 2]  # noqa: E731
    e = np.eye(3, dtype=int)
    tets = []
    for p in ([0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]):
        a = cells
        b, c, d = a + e[p[0]], a + e[p[0]] + e[p[1]], a + 1
        t = np.stack([node(a), node(b), node(c), node(d)], 1)
        tets.append(t if np.linalg.det(np.stack([e[p[0]], e[p[0]] + e[p[1]], np.ones(3)], 1)) > 0 else t[:, [0, 2, 1, 3]])
    tets = np.concatenate(tets)
    used, tets = np.unique(tets, return_inverse=True)
    tets = tets.reshape(-1, 4)
    grid = np.stack([used // ((dims[1] + 1) * (dims[2] + 1)), used // (dims[2] + 1) % (dims[1] + 1), used % (dims[2] + 1)], 1)
    x = LO + mm * grid
    # materials: five samples a tet; fraction of muscle, and the muscle most of them are in
    bary = np.concatenate([np.full((1, 4), 0.25), 0.15 * np.ones((4, 4)) + 0.4 * np.eye(4)])
    pts = np.einsum("sk,tkd->tsd", bary, x[tets]).reshape(-1, 3)
    votes = np.stack([inside(parts[m], pts).reshape(len(tets), -1).sum(1) for m in MUSCLES], 1)
    muscle = np.where(votes.max(1) > 0, votes.argmax(1), -1)
    fill = np.minimum(votes.sum(1) / 5.0, 1.0)
    cen = x[tets].mean(1)
    fib, along = np.zeros((len(tets), 3)), np.zeros(len(tets))
    for i, m in enumerate(MUSCLES):
        w = muscle == i
        if w.any():
            fib[w], along[w] = fibres(parts[m], cen[w])
    # nodes held by the bones: 0 free, 1 humerus, 2 forearm; the cut ends follow their bone
    hold = np.zeros(len(x), np.int32)
    hold[inside(parts[BONES[1]], x) | inside(parts[BONES[2]], x)] = 2
    hold[inside(parts[BONES[0]], x)] = 1
    hold[x[:, 2] >= HI[2] - 1.01 * mm - (HI[2] - LO[2]) % mm] = 1
    hold[x[:, 2] <= LO[2] + 1.01 * mm] = 2
    hold[(x[:, 2] > 1165) & (x[:, 0] < np.interp(x[:, 2], *SIDE) + 1.01 * mm)] = 1  # cut from the trunk here
    # elbow: axis through the widest direction of the humerus' lower end, across the arm
    end = hum[hum[:, 2] < hum[:, 2].min() + 25]
    ax = np.linalg.svd(end - end.mean(0), full_matrices=False)[2][0]
    ax *= np.sign(ax[0])
    centre = end[end[:, 2] < hum[:, 2].min() + 16].mean(0)
    data = dict(x=x * 1e-3, tet=tets.astype(np.int32), muscle=muscle.astype(np.int16), fill=fill, fibre=fib, along=along, hold=hold,
                axis=ax, centre=centre * 1e-3, names=np.array(MUSCLES), cell=mm * 1e-3)
    for name, key, faces in [(SKIN, "skin", 30000), *[(m, f"m{i}", 2500) for i, m in enumerate(MUSCLES)], *[(b, f"b{i}", 4000) for i, b in enumerate(BONES)]]:
        v, f = surface(parts[name], faces)
        if name == SKIN:  # only the arm's piece
            c = np.clip(np.floor((v - LO) / mm).astype(int), 0, dims - 1)
            ok = nd.binary_dilation(arm)[tuple(c.T)]
            f = f[ok[f].all(1)]
            u, f = np.unique(f, return_inverse=True)
            v, f = v[u], f.reshape(-1, 3)
        data[key + "_v"], data[key + "_f"] = (v * 1e-3).astype(np.float32), f.astype(np.int32)
    np.savez_compressed(out, **{k: (v.astype(np.float32) if getattr(v, "dtype", None) == np.float64 else v) for k, v in data.items()})
    print(len(x), "nodes", len(tets), "tets, held", np.bincount(hold), "muscle tets", (muscle >= 0).sum(), "axis", ax, "centre", centre)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
