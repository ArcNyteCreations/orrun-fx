# SPDX-License-Identifier: GPL-3.0-or-later
"""Streamed splat LOD (core/stream.py build_splats): SplatLOD's levels, out of core, in the renderer's format."""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

from orrunfx.core import stream
from orrunfx.core.lod import HAIR_KIND, SplatLOD

FOV = math.radians(50)
VIEWS = [{"eye": (50, 50, 400), "fov_y": FOV, "height_px": 1080},
         {"eye": (5, 5, 5), "fov_y": FOV, "height_px": 720, "budget": 30_000}]


def splats(n, seed=0, hair_every=0):
    g = np.random.default_rng(seed)
    p = (g.random((n, 3)) * 100).astype(np.float32)
    s = (g.random((n, 3)) * 0.05 + 0.005).astype(np.float32)
    q = g.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    c = g.random((n, 3)).astype(np.float32)
    a = g.random(n).astype(np.float32)
    mat = g.integers(0, 4, n)
    shell = g.integers(0, 3, n)
    kind = np.zeros(n, np.int64)
    if hair_every:
        kind[::hair_every] = HAIR_KIND
    return p, s, q, c, a, mat, shell, kind


def same(ref, got, v):
    a, b = ref.lod.select(**v), got.select(**v)
    assert a.error_px == b.error_px and a.count == b.count
    r, g = ref.gather(a), stream.SplatStream.gather(b)
    for k in ("center", "scale", "rot", "opacity"):
        np.testing.assert_array_equal(r[k], g[k], err_msg=k)
    np.testing.assert_array_equal(r["material"], g["material"])
    np.testing.assert_array_equal(r["shell"], g["shell"])
    np.testing.assert_allclose(r["color"], g["color"], atol=1e-3)  # stored float16


def test_one_bucket_is_the_same_as_splatlod(tmp_path):
    """Reference: splats that fit one bucket give SplatLOD's nodes and attributes, surface and hair alike."""
    data = splats(120_000, hair_every=7)
    ref = SplatLOD(*data, chunk=8192)
    got = stream.build_splats(*data, chunk=8192, folder=tmp_path / "s")
    assert got.surface is not None and got.hair is not None
    for v in VIEWS:
        same(ref.surface, got.surface, v)
        same(ref.hair, got.hair, v)
    # order maps back to source rows: hair rows are the hair splats
    assert np.all(np.asarray(got.hair.order) % 7 == 0)
    assert not np.any(np.asarray(got.surface.order) % 7 == 0)


def test_folder_format_is_what_the_renderer_reads(tmp_path):
    data = splats(30_000, hair_every=5)
    stream.build_splats(*data, chunk=4096, folder=tmp_path / "s", per_bucket=7000)
    meta = json.loads((tmp_path / "s" / "meta.json").read_text())
    assert meta["format"] == stream.FORMAT and meta["kind"] == "splats" and meta["hair"] == "hair"
    want = {"scale": (3, "<f4"), "rot": (4, "<f4"), "opacity": (1, "<f4"), "Cd": (3, "<f2"),
            "material": (1, "<i4"), "shell": (1, "|u1"), "center": (3, "<f4")}
    assert {k: (v["width"], v["dtype"]) for k, v in meta["attrs"].items()} == want
    hmeta = json.loads((tmp_path / "s" / "hair" / "meta.json").read_text())
    assert hmeta["kind"] == "splats" and hmeta["hair"] is None and hmeta["n"] == 6000
    # numpy alone reads a level: rot is unit wxyz, opacity in [0, 1]
    m = meta["level_nodes"][5]
    rot = np.fromfile(tmp_path / "s" / "L5.rot.f32", "<f4").reshape(m, 4)
    op = np.fromfile(tmp_path / "s" / "L5.opacity.f32", "<f4")
    assert np.allclose(np.linalg.norm(rot, axis=1), 1, atol=1e-4) and op.min() >= 0 and op.max() <= 1


def test_many_buckets_from_a_spilled_source(tmp_path, monkeypatch):
    """Spilled maps in, several buckets: every splat appears once at level 0, nodes hold their leaves."""
    monkeypatch.setenv("ORRUNFX_SPILL_DIR", str(tmp_path / "spill"))
    data = splats(60_000, seed=3, hair_every=11)
    maps = []
    for i, x in enumerate(data):
        mm = np.lib.format.open_memmap(tmp_path / f"a{i}.npy", mode="w+", dtype=x.dtype, shape=x.shape)
        mm[:] = x
        maps.append(mm)
    got = stream.build_splats(*maps, chunk=2048, per_bucket=9000)
    for part, n in ((got.surface, 60_000 - len(data[0][::11])), (got.hair, len(data[0][::11]))):
        assert len(np.unique(np.asarray(part.order))) == n == len(part.levels[0])
        top = part.levels[-1]
        assert len(top) == part.k  # one node per chunk at the top
    folder = got.folder
    assert folder.is_dir()
    del got, part, top
    import gc

    gc.collect()
    if os.name == "posix":  # Windows can't remove a folder with maps still open: the sweep takes it later
        assert not folder.exists()  # the scratch folder goes with the result


def test_no_hair_and_only_hair(tmp_path):
    p, s, q, c, a, mat, shell, _ = splats(5000)
    only_surface = stream.build_splats(p, s, q, c, a, folder=tmp_path / "a")
    assert only_surface.hair is None and only_surface.surface.order.shape == (5000,)
    all_hair = stream.build_splats(p, s, q, c, a, mat, shell, np.full(5000, HAIR_KIND), folder=tmp_path / "b")
    assert all_hair.surface is None and all_hair.hair is not None


def test_cache_reopens_the_same_build(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_LOD_CACHE_DIR", str(tmp_path / "cache"))
    data = splats(20_000, hair_every=3)
    first, hit = stream.make_splats(*data)
    assert not hit and first.hair is not None
    again, hit = stream.make_splats(*data)
    assert hit and again.folder == first.folder
    assert stream.cache_info()["bytes"] > 0


def test_bad_rows_are_refused():
    p, s, q, c, a, *_ = splats(100)
    with pytest.raises(ValueError):
        stream.build_splats(p, s[:50], q, c, a)
    with pytest.raises(ValueError):
        stream.build_splats(p[:0], s[:0], q[:0], c[:0], a[:0])


def test_hair_split_between_one_and_two_spans_and_save(tmp_path):
    """300k splats run as one job but are two row spans: the hair split must use the job's own spans."""
    data = splats(300_000, seed=5, hair_every=4)
    seen = []
    got = stream.build_splats(*data, chunk=65536, folder=tmp_path / "s", progress=lambda d, t: seen.append((d, t)))
    assert len(got.hair.order) == 75_000 and len(got.surface.order) == 225_000
    assert seen and all(isinstance(t, int) for _, t in seen) and seen[-1][0] == seen[-1][1]
    stream.save(got.surface, tmp_path / "copy")
    again = stream.open_splats(tmp_path / "copy")
    assert again.hair is not None and len(again.hair.order) == 75_000


def test_ids_out_of_storage_range_are_refused(tmp_path):
    p, s, q, c, a, mat, _, kind = splats(2000)
    with pytest.raises(ValueError, match="shell"):
        stream.build_splats(p, s, q, c, a, mat, np.full(2000, 300), kind, folder=tmp_path / "a")
