# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H7c-2: the hair's volume as a closed, fixed-topology mesh per frame (for ZOZO's two-pass coupling)."""

import numpy as np

from orrunfx.hair.hull import hair_hull


def _closed(F) -> bool:
    edges = {}
    for a, b, c in F:
        for e in ((a, b), (b, c), (c, a)):
            k = tuple(sorted(e))
            edges[k] = edges.get(k, 0) + 1
    return set(edges.values()) == {2}


def test_the_hull_wraps_every_fibre_point_every_frame_with_one_topology():
    rng = np.random.default_rng(0)
    c = np.array([0.0, 0.0, 1.0])
    frames = []
    for f in range(3):
        d = rng.normal(size=(400, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        P = c + d * rng.uniform(0.1, 0.2 + 0.05 * f, (400, 1))  # the groom grows outward frame by frame
        frames.append((f / 24, P))
    F, out = hair_hull(frames, c, 0.1)
    assert _closed(F) and len(out) == 3
    for (t, P), (_, H) in zip(frames, out, strict=True):
        assert H.shape == out[0][1].shape
        a, b, cc = H[F[:, 0]], H[F[:, 1]], H[F[:, 2]]
        assert np.linalg.norm(np.cross(b - a, cc - a), axis=1).min() > 1e-10  # no zero-area triangles
        # every fibre point is inside the star-shaped shell along its own direction
        d = (P - c) / np.linalg.norm(P - c, axis=1, keepdims=True)
        V = (H - c) / np.linalg.norm(H - c, axis=1, keepdims=True)
        near = np.argmax(d @ V.T, axis=1)
        assert (np.linalg.norm(P - c, axis=1) < np.linalg.norm(H[near] - c, axis=1) + 0.02).all()
    assert np.linalg.norm(out[2][1] - c, axis=1).mean() > np.linalg.norm(out[0][1] - c, axis=1).mean()


def test_bald_directions_hug_the_body():
    c = np.zeros(3)
    P = np.array([[0.0, 0.0, 0.25]])  # one point straight up
    _F, [(_, H)] = hair_hull([(0.0, P)], c, 0.1, pad=0.0, smooth=0)
    r = np.linalg.norm(H, axis=1)
    assert np.isclose(r.max(), 0.25, rtol=1e-3) and np.isclose(r.min(), 0.1)


def test_bake_hair_hull_command(tmp_path):
    from orrunfx.core.commands import Engine
    from orrunfx.core.nodegraph import Graph

    e = Engine()
    e.create_node("sphere_mesh", "body", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": 60, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.15})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    e.create_node("hair_object", "mane", {})
    e.connect("groom", "fibres", "mane", "fibres")
    e.connect("body", "geometry", "mane", "body")
    e._edit("hair solver", lambda g: e._ensure_solver(g, "hair"))
    e.connect("mane", "objects", Graph(e.scene.graph).solver_node("hair"), "objects")
    out = e.bake_hair_hull("mane", str(tmp_path / "hull.npz"), frames=3)
    assert out["frames"] == 4 and np.allclose(out["centre"], [0, 0, 1.0], atol=0.02)
    d = np.load(tmp_path / "hull.npz")
    assert d["points"].shape == (4, out["vertices"], 3) and _closed(d["triangles"])
    assert np.linalg.norm(d["points"][-1] - [0, 0, 1.0], axis=1).min() >= 0.097  # never inside the head
