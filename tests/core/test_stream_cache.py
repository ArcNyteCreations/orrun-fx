# SPDX-License-Identifier: GPL-3.0-or-later
"""Streamed LOD attributes (colour per node) and the LOD cache that keeps built LOD across restarts."""

from __future__ import annotations

import math
import os

import numpy as np

from orrunfx.core import nodecache, stream
from orrunfx.core.geometry import Geometry
from orrunfx.core.lod import PointLOD

FOV = math.radians(50)


def cloud(n=150_000, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((n, 3)) * 100).astype(np.float32), rng.random((n, 3)).astype(np.float32)


def test_colour_is_each_nodes_mean_like_pointlod(tmp_path):
    """Reference: PointLOD.build with attrs; streamed (several buckets) gives the same means, to float16."""
    p, cd = cloud()
    ref = PointLOD.build(p, 0.0, 8192, attrs={"Cd": cd})
    got = stream.build(p, 0.0, 8192, folder=tmp_path / "s", attrs={"Cd": cd}, per_bucket=40_000)
    one = stream.build(p, 0.0, 8192, folder=tmp_path / "one", attrs={"Cd": cd})
    for eye in ((50, 50, 300), (50, 50, 3000)):
        a, b = ref.select(eye, FOV, 1080), one.select(eye, FOV, 1080)
        np.testing.assert_allclose(b.gather_attrs(["Cd"])["Cd"], a.gather_attrs(["Cd"])["Cd"], atol=1e-3)
        assert (a.gather_attrs(["count"])["count"] == b.gather_attrs(["count"])["count"]).all()
    # many buckets: every node's colour is the mean of its own points' colours
    sel = got.select((50, 50, 3000), FOV, 1080)
    lv_cd = sel.gather_attrs(["Cd"])["Cd"]
    order = np.asarray(got.order)
    rows = []
    for c in np.flatnonzero(sel.level >= 0):
        lv = got.levels[sel.level[c]]
        a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
        f = np.asarray(lv.first[a:b]) if lv.first is not None else np.arange(a, b)
        n = np.asarray(lv.count[a:b])
        rows += [cd[order[x:x + k]].mean(0) for x, k in zip(f, n, strict=True)]
    np.testing.assert_allclose(lv_cd, np.array(rows), atol=1e-3)
    assert sel.gather_attrs([]) == {}


def test_content_key_follows_content_not_buffer():
    p, cd = cloud(20_000)
    k = stream.content_key("points", p, 0.0)
    assert stream.content_key("points", p.copy(), 0.0) == k
    q = p.copy()
    q[-1, 2] += 1.0
    assert stream.content_key("points", q, 0.0) != k
    assert stream.content_key("points", p, 0.5) != k
    assert stream.content_key("points", p, 0.0, "Cd", cd) != k


def test_a_restart_reads_the_lod_cache_instead_of_building(monkeypatch):
    stream.forget()
    p, cd = cloud(60_000, seed=3)
    v = stream.view(p, 0.0, {"Cd": cd})
    assert v.wait(60) and v.error is None and not v.from_cache
    folder = v.lod.folder
    assert folder.parent == stream.cache_dir() and (folder / "L0.Cd.f16").is_file()
    stream.forget()
    built = []
    monkeypatch.setattr(stream, "build", lambda *a, **k: built.append(1))
    v2 = stream.view(p.copy(), 0.0, {"Cd": cd.copy()})  # new arrays, same content: a new session
    assert v2.wait(60) and v2.error is None and v2.from_cache and not built
    assert v2.lod.folder == folder and v2.box is not None
    assert "Cd" in v2.lod.levels[3].attrs
    stream.forget()


def test_a_damaged_cache_entry_is_built_again():
    stream.forget()
    p, _ = cloud(30_000, seed=4)
    v = stream.view(p)
    assert v.wait(60) and not v.from_cache
    folder = v.lod.folder
    stream.forget()
    del v
    (folder / "nodes.npy").write_bytes(b"junk")
    v = stream.view(p.copy())
    assert v.wait(60) and v.error is None and not v.from_cache
    stream.forget()


def test_trim_keeps_the_budget_least_recently_used_first(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_LOD_CACHE_DIR", str(tmp_path / "c"))
    stream.forget()
    folders = []
    for seed in range(3):
        v = stream.view(cloud(20_000, seed=10 + seed)[0])
        assert v.wait(60) and v.error is None
        folders.append(v.lod.folder)
        os.utime(folders[-1] / "meta.json", (1000 + seed, 1000 + seed))
    stream.forget()
    del v  # nothing open any more: every folder may go
    import gc

    gc.collect()
    size = stream._folder_bytes(folders[0])
    assert stream.trim_cache(budget=int(size * 2.5)) == 1
    assert not folders[0].exists() and folders[1].exists() and folders[2].exists()
    info = stream.cache_info()
    assert info["entries"] == 2 and info["bytes"] <= size * 2.5
    assert stream.clear_cache() == 2 and stream.cache_info()["entries"] == 0
    # an unfinished build left by a dead process goes on the next start (on Windows, where a pid can't be
    # checked, by its age)
    stale = tmp_path / "c" / "tmp-999999999-x"
    stale.mkdir()
    os.utime(stale, (1000, 1000))
    monkeypatch.setattr(stream, "_cache_swept", False)
    stream.cache_tmp()
    assert not (tmp_path / "c" / "tmp-999999999-x").exists()


def test_off_switch_builds_in_scratch(monkeypatch):
    monkeypatch.setenv("ORRUNFX_LOD_CACHE", "0")
    stream.forget()
    v = stream.view(cloud(20_000, seed=7)[0])
    assert v.wait(60) and v.error is None and not v.from_cache
    assert v.lod.folder.parent == stream._root()
    stream.forget()


def test_arrays_from_node_cache_files_are_keyed_by_the_file(tmp_path):
    """A cooked result mapped from the disk node cache is keyed by its file (no hashing of gigabytes)."""
    g = Geometry.from_points(np.random.default_rng(1).random((2_000_000, 3)))
    path = tmp_path / "x.onc"
    nodecache.write_file(path, {"geometry": g})
    back = nodecache.read_file(path)["geometry"]
    k = nodecache.array_key(back.P)
    assert k is not None and k.startswith("x.onc@")
    assert nodecache.array_key(back.P[10:]) != k
    assert nodecache.array_key(np.asarray(g.P)) is None
    assert stream.content_key(back.P) != stream.content_key(np.asarray(g.P))


def test_a_new_colour_on_the_same_points_is_a_new_view():
    """Views are keyed by every array's buffer (and its root must be the one keyed), not by the points alone."""
    stream.forget()
    p, cd = cloud(20_000, seed=9)
    v1 = stream.view(p, 0.0, {"Cd": cd})
    assert stream.view(p, 0.0, {"Cd": cd}) is v1
    cd2 = cd[:, ::-1].copy()
    v2 = stream.view(p, 0.0, {"Cd": cd2})
    assert v2 is not v1 and v1.wait(60) and v2.wait(60)
    a = v1.lod.levels[5].attrs["Cd"]
    b = v2.lod.levels[5].attrs["Cd"]
    assert not np.allclose(a, b)
    stream.forget()


def test_an_unusable_cache_folder_builds_in_scratch(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    monkeypatch.setenv("ORRUNFX_LOD_CACHE_DIR", str(blocker / "lod"))
    stream.forget()
    v = stream.view(cloud(20_000, seed=11)[0])
    assert v.wait(60) and v.error is None and not v.from_cache
    assert v.lod.folder.parent == stream._root()
    monkeypatch.setenv("ORRUNFX_LOD_CACHE_DIR", str(tmp_path / "small"))
    monkeypatch.setenv("ORRUNFX_LOD_CACHE_GB", "0.000001")  # a build bigger than the whole cache: scratch
    v = stream.view(cloud(20_000, seed=12)[0])
    assert v.wait(60) and v.error is None and v.lod.folder.parent == stream._root()
    stream.forget()


def test_object_scale_keeps_float32_and_radius_is_its_length(tmp_path):
    p, _ = cloud(30_000, seed=13)
    scale = np.full((len(p), 3), [70_000.0, 1000.3, 1e-9], np.float32)
    stream.forget()
    v = stream.view(p, stream.SCALE_RADIUS, {"scale": scale})
    assert v.wait(60) and v.error is None
    lv = v.lod.levels[0]
    assert lv.attrs["scale"].dtype == np.float32
    np.testing.assert_array_equal(np.asarray(lv.attrs["scale"][:5]), scale[:5])
    np.testing.assert_allclose(np.asarray(lv.R[:5]), np.linalg.norm(scale[0].astype(np.float64)), rtol=1e-6)
    stream.forget()
