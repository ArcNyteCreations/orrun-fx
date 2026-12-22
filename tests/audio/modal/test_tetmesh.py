# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from orrunfx.audio.modal import tetmesh
from orrunfx.core import native


def _closed(surface):
    e = np.sort(np.concatenate([surface[:, [0, 1]], surface[:, [1, 2]], surface[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return np.all(counts == 2)


@pytest.mark.parametrize("he,cells", [((0.1, 0.05, 0.02), (6, 3, 2)), ((0.5, 0.5, 0.5), 2), ((0.3, 0.01, 0.01), (30, 2, 2))])
def test_box_volume_surface_and_orientation(he, cells):
    m = tetmesh.box(he, cells=cells)
    assert np.all(m.volumes > 0)
    assert m.volume == pytest.approx(8 * np.prod(he), rel=1e-12)
    assert _closed(m.surface)
    area = np.linalg.norm(m.vertex_normals(), axis=1)
    a, b, c = 2 * np.asarray(he)
    # outward normals of a closed surface sum to zero; areas add up to the box's
    assert np.abs(m.vertex_normals().sum(0)).max() < 1e-12
    v = m.vertices[m.surface]
    tri_area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum() / 2
    assert tri_area == pytest.approx(2 * (a * b + b * c + a * c), rel=1e-12)
    assert area.sum() > 0
    # outward: the normal at each surface vertex points away from the centre
    sv = m.surface_vertices()
    assert np.all((m.vertex_normals()[sv] * m.vertices[sv]).sum(1) > 0)


def test_box_by_resolution_has_at_least_two_cells_per_axis():
    m = tetmesh.box((0.1, 0.1, 0.001), resolution=0.05)
    zs = np.unique(np.round(m.vertices[:, 2], 9))
    assert len(zs) == 3


@pytest.mark.parametrize("bad", [(0, 1, 1), (-1, 1, 1)])
def test_box_rejects_bad_sizes(bad):
    with pytest.raises(ValueError):
        tetmesh.box(bad, cells=2)


def _cube_surface(h=0.1):
    m = tetmesh.box((h, h, h), cells=1)
    return m.vertices, m.surface


def test_voxelize_box_surface_recovers_volume():
    V, F = _cube_surface(0.1)
    m = tetmesh.voxelize(V, F, 0.02)
    assert m.volume == pytest.approx(0.2**3, rel=1e-9)
    assert np.all(m.volumes > 0) and _closed(m.surface)


def _icosphere(r=1.0, n=3):
    t = (1 + 5**0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)  # fmt: skip
    F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]  # fmt: skip
    V = list(V / np.linalg.norm(V, axis=1, keepdims=True))
    for _ in range(n):
        cache, nf = {}, []
        for a, b, c in F:
            ids = []
            for i, j in ((a, b), (b, c), (c, a)):
                k = (min(i, j), max(i, j))
                if k not in cache:
                    p = V[i] + V[j]
                    V.append(p / np.linalg.norm(p))
                    cache[k] = len(V) - 1
                ids.append(cache[k])
            ab, bc, ca = ids
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        F = nf
    return np.array(V) * r, np.array(F)


def test_voxelize_sphere_volume_close_to_exact():
    V, F = _icosphere(0.1)
    m = tetmesh.voxelize(V, F, 0.01)
    assert m.volume == pytest.approx(4 / 3 * np.pi * 0.1**3, rel=0.05)
    assert _closed(m.surface)


def test_voxelize_rejects_bad_meshes():
    with pytest.raises(ValueError):
        tetmesh.voxelize(np.zeros((3, 2)), [[0, 1, 2]], 0.1)
    with pytest.raises(ValueError):
        tetmesh.voxelize([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], 0.1)  # flat
    with pytest.raises(ValueError):
        tetmesh.voxelize([[np.nan, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], 0.1)
    with pytest.raises(ValueError):
        tetmesh.voxelize(np.zeros((3, 3)), np.zeros((0, 3), int), 0.1)  # no faces


def _ball(n=14):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n + 1)[1:-1], np.arange(2 * n) * np.pi / n, indexing="ij")
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    m, k = 2 * n, len(v)
    f = [[i * m + j, (i + 1) * m + j, i * m + (j + 1) % m] for i in range(n - 2) for j in range(m)]
    f += [[i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m] for i in range(n - 2) for j in range(m)]
    f += [[k, j, (j + 1) % m] for j in range(m)] + [[k + 1, k - m + (j + 1) % m, k - m + j] for j in range(m)]
    return np.concatenate([v, [[0, 0, 1], [0, 0, -1]]]), np.array(f)


@pytest.mark.skipif(not native.has("voxel_fill"), reason="orrunfx_core (compiled core) not installed")
def test_compiled_fill_gives_the_same_cells():
    v, f = _ball()
    box = tetmesh.box((0.5, 0.3, 0.2), cells=(5, 4, 3))  # walls along the grid
    turned = v @ np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    two = np.concatenate([v, v * 0.5]), np.concatenate([f, f[:, ::-1] + len(v)])  # a hollow ball
    for V, F in ((v, f), (turned * [1.0, 0.2, 3.0], f), two, (box.vertices, box.surface.astype(np.int64))):
        lo, hi = V.min(0), V.max(0)
        for n in ([1, 1, 1], [9, 12, 7], [40, 31, 38]):
            h = (hi - lo) / n
            a = tetmesh.inside_cells(V, F, lo, h, np.array(n), use_native=False)
            b = tetmesh.inside_cells(V, F, lo, h, np.array(n), use_native=True)
            assert a.dtype == b.dtype and np.array_equal(a, b)
    m = tetmesh.voxelize(v, f, 0.08)
    assert m.volume == pytest.approx(4 / 3 * np.pi, rel=0.03)
    assert _closed(m.surface)


def test_unique_rows_is_numpys():
    a = np.random.default_rng(0).integers(-4, 5, (500, 3))
    for rows in (a, a * (1 << 40)):  # the second does not fit in one integer
        for got, want in zip(tetmesh._unique_rows(rows), np.unique(rows, axis=0, return_inverse=True), strict=True):
            assert np.array_equal(got, want.reshape(got.shape))
