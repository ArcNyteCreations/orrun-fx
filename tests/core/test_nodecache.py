# SPDX-License-Identifier: GPL-3.0-or-later
"""The disk node cache (core/nodecache.py): node results that survive a restart, crash safe and bounded."""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from orrunfx.core import nodecache as NC
from orrunfx.core import nodegraph as G
from orrunfx.core.evaluator import Evaluator
from orrunfx.core.geometry import Geometry


def _geo(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    g = Geometry.from_polys(rng.random((n, 3)), [[i, (i + 1) % n, (i + 2) % n] for i in range(0, n - 2, 3)])
    g.set_attrib("point", "v", rng.random((n, 3)))
    g.set_attrib("point", "id", np.arange(n, dtype=np.int64), type="int")
    g.set_attrib("prim", "shape", np.array(["a", "bé", ""] * (g.count("prim") // 3) + ["a"] * (g.count("prim") % 3),
                                           dtype=object), type="string")
    g.set_detail("wind", 2.5)
    g.set_group("point", "half", np.arange(n) % 2 == 0)
    return g


def _same(a, b):
    for cls in ("point", "vertex", "prim", "detail"):
        assert sorted(a.attribs[cls]) == sorted(b.attribs[cls])
        for k in a.attribs[cls]:
            x, y = a.read(cls, k), b.read(cls, k)
            assert x.dtype == y.dtype and x.shape == y.shape
            assert np.array_equal(x, y) if x.dtype != object else list(x) == list(y)
    for t in ("vertex_point", "prim_start", "prim_closed"):
        assert np.array_equal(getattr(a, t), getattr(b, t)) and getattr(a, t).dtype == getattr(b, t).dtype
    for cls in a.groups:
        assert sorted(a.groups[cls]) == sorted(b.groups[cls])
        for k in a.groups[cls]:
            assert np.array_equal(a._read_group(cls, k), b._read_group(cls, k))


def _cache(tmp_path, **kw):
    kw.setdefault("background", False)
    kw.setdefault("min_seconds", 0.0)
    kw.setdefault("min_free_bytes", 0)
    return NC.NodeCache(tmp_path / "nc", **kw)


@pytest.mark.parametrize("mmap_bytes", [1 << 40, 1])  # read into memory / memory-mapped
def test_round_trip_is_exact(tmp_path, mmap_bytes):
    g, e = _geo(), Geometry()
    NC.write_file(tmp_path / "x.onc", {"geometry": g, "empty": e})
    out = NC.read_file(tmp_path / "x.onc", mmap_bytes=mmap_bytes)
    _same(out["geometry"], g)
    _same(out["empty"], e)
    back = out["geometry"]
    with pytest.raises(ValueError):  # what a node reads is read-only: the file is never written through
        back.P[0, 0] = 1.0
    took = back.attribs["point"]["P"]  # taking one copies it, as for any copied geometry
    took[0, 0] = 99.0
    assert NC.read_file(tmp_path / "x.onc")["geometry"].P[0, 0] == g.P[0, 0]


def test_damaged_or_cut_files_are_misses_and_removed(tmp_path):
    c = _cache(tmp_path)
    c.put("k", {"geometry": _geo()})
    path = c._path(c.stem("k"))
    raw = bytearray(path.read_bytes())
    raw[-10] ^= 0xFF  # one flipped byte in the data
    path.write_bytes(bytes(raw))
    assert c.get("k") is None and not path.exists() and c.stats["bad"] == 1
    c.put("k2", {"geometry": _geo()})
    p2 = c._path(c.stem("k2"))
    p2.write_bytes(p2.read_bytes()[: p2.stat().st_size // 2])  # cut by a crash mid-copy
    assert c.get("k2") is None and not p2.exists()
    assert c.get("never") is None


def test_temp_files_left_by_a_crash_are_cleaned(tmp_path):
    c = _cache(tmp_path)
    c.put("k", {"geometry": _geo()})
    stale = c._path(c.stem("k")).with_name("dead.123.4.tmp")
    stale.write_bytes(b"half")
    os.utime(stale, (0, 0))
    fresh = stale.with_name("live.1.2.tmp")  # another process writing right now: kept
    fresh.write_bytes(b"half")
    c2 = _cache(tmp_path)
    assert not stale.exists() and fresh.exists()
    assert c2.info()["files"] == 1 and c2.get("k") is not None


def test_budget_drops_least_recently_used(tmp_path):
    one = NC.write_file(tmp_path / "probe.onc", {"geometry": _geo()})
    c = _cache(tmp_path, budget_bytes=int(one * 2.5))
    for k in ("a", "b"):
        c.put(k, {"geometry": _geo()})
    os.utime(c._path(c.stem("a")), (1, 1))
    c._index[c.stem("a")][1] = 1  # a is the oldest ...
    assert c.get("b") is not None  # ... and b was just used
    c.put("c", {"geometry": _geo()})
    assert c.has("b") and c.has("c") and not c.has("a")
    assert c.info()["bytes"] <= c.budget and c.stats["evicted"] == 1
    assert not c.put("huge", {"geometry": _geo(20000)})  # bigger than the whole budget: not kept


def test_quick_nodes_and_non_geometry_are_not_written(tmp_path):
    c = _cache(tmp_path, min_seconds=0.5)
    assert not c.put("fast", {"geometry": _geo()}, seconds=0.01)
    assert not c.put("field", {"field": object()}, seconds=9.0)
    assert c.put("slow", {"geometry": _geo()}, seconds=0.6)


def test_full_disk_never_fails_a_cook(tmp_path, monkeypatch):
    c = _cache(tmp_path)

    def boom(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(NC, "write_file", boom)
    assert c.put("k", {"geometry": _geo()})
    assert not c.has("k") and c.stats["errors"] == 1 and "No space" in c.info()["last_error"]
    assert c.info()["queued"] == 0


def test_code_change_means_new_files(tmp_path, monkeypatch):
    c = _cache(tmp_path)
    c.put("k", {"geometry": _geo()})
    monkeypatch.setattr(NC, "_salt", "another build")
    assert not _cache(tmp_path).has("k")


def _chain(n=40):
    g = G.Graph(G.empty())
    a = g.add_node("grid", "grid", {"rows": n, "columns": n})
    b = g.add_node("transform_geometry", "xf", {"rotate": (10.0, 20.0, 30.0)})
    g.connect(a, "geometry", b, "geometry")
    r = g.add_node("attribute_randomize", "rnd", {"seed": 3, "type": "vector", "name": "Cd"})
    g.connect(b, "geometry", r, "geometry")
    gr = g.add_node("group_create", "grp", {"name": "half", "mode": "random", "fraction": 0.5, "seed": 1})
    g.connect(r, "geometry", gr, "geometry")
    return g, gr


@pytest.mark.parametrize("workers", [1, 4])
def test_a_restart_reuses_disk_and_gives_the_same_geometry(tmp_path, workers):
    g, end = _chain()
    ref = Evaluator(g, {}, workers=workers).run([end])[end]["geometry"]
    c = _cache(tmp_path)
    ev = Evaluator(g, {}, workers=workers, disk=c)
    ev.run([end])
    assert set(ev.to_disk) == {"grid", "xf", "rnd", "grp"} and not ev.from_disk
    c2 = _cache(tmp_path)  # a fresh process: empty memory cache
    ev2 = Evaluator(g, {}, workers=workers, disk=c2)
    out = ev2.run([end])[end]["geometry"]
    _same(out, ref)
    assert ev2.from_disk == ["grp"] and ev2.res.cooked == [] and ev2.res.reused == ["grp"]
    g.set_param("rnd", "seed", 4)  # an edit: only the nodes after it cook; what feeds it comes from disk
    ev3 = Evaluator(g, {}, workers=workers, disk=_cache(tmp_path))
    ev3.run([end])
    assert ev3.from_disk == ["xf"] and ev3.res.cooked == ["rnd", "grp"]


def test_nodes_that_are_not_pure_geometry_stay_off_disk(tmp_path):
    t = G.NODE_TYPES
    assert NC.goes_to_disk(t["grid"]) and NC.goes_to_disk(t["field_to_mesh"])
    assert not NC.goes_to_disk(t["copy_to_points"])  # objects, not geometry
    assert not any(NC.goes_to_disk(x) for x in t.values() if x.category in ("solver", "output"))


def test_graph_cook_and_evaluate_take_disk(tmp_path):
    g, end = _chain()
    c = _cache(tmp_path)
    a = g.evaluate(end, {}, disk=c)["geometry"]
    b = g.evaluate(end, {}, disk=_cache(tmp_path))["geometry"]
    _same(a, b)


def test_cli_second_run_cooks_nothing(tmp_path):
    from orrunfx.core import graphcli

    g, end = _chain()
    c = _cache(tmp_path, background=True)
    r1 = graphcli.cook(g, [end], [0.0, 1.0], disk=c)
    r2 = graphcli.cook(g, [end], [0.0], disk=_cache(tmp_path))
    assert r1[0]["cooked"] == 4 and r2[0]["cooked"] == 0 and r2[0]["from_disk"] == 1


def test_another_process_reads_what_this_one_wrote(tmp_path):
    """The cache key and the code fingerprint are the same in a fresh interpreter: a real restart hits."""
    g, end = _chain()
    c = _cache(tmp_path)
    ref = g.evaluate(end, {}, disk=c)["geometry"]
    src = textwrap.dedent(f"""
        import json, numpy as np
        from orrunfx.core import nodecache as NC, nodegraph as G
        g = G.Graph(json.loads({json.dumps(json.dumps(g.data))}))
        c = NC.NodeCache({str(tmp_path / 'nc')!r}, background=False, min_seconds=0.0, min_free_bytes=0)
        from orrunfx.core.evaluator import Evaluator
        ev = Evaluator(g, {{}}, disk=c)
        out = ev.run([{end!r}])[{end!r}]["geometry"]
        print(json.dumps({{"from_disk": ev.from_disk, "cooked": ev.res.cooked, "sum": float(out.P.sum())}}))
    """)
    got = json.loads(subprocess.run([sys.executable, "-c", src], capture_output=True, text=True, check=True,
                                    env={**os.environ, "ORRUNFX_NODE_CACHE": "1"}).stdout)
    assert got["from_disk"] == [end] and got["cooked"] == [] and got["sum"] == float(ref.P.sum())


def test_engine_commands(tmp_path, monkeypatch):
    from orrunfx.core.commands import Engine

    monkeypatch.setenv("ORRUNFX_NODE_CACHE", "0")
    e = Engine()
    info = e.node_cache_info()
    assert info["enabled"] is False and info["lod"]["dir"] and "entries" in info["lod"]
    monkeypatch.setenv("ORRUNFX_NODE_CACHE", "1")
    monkeypatch.setenv("ORRUNFX_NODE_CACHE_DIR", str(tmp_path / "engine-nc"))
    info = e.node_cache_info()
    assert info["enabled"] and info["folder"] == str(tmp_path / "engine-nc")
    cleared = e.clear_node_cache()
    assert cleared["enabled"] and cleared["lod"]["entries"] == 0


def test_a_drag_writes_only_where_it_stops(tmp_path):
    c = _cache(tmp_path, background=True, settle_seconds=30.0)
    for i in range(5):  # five values of one node at one frame, faster than they settle
        assert c.put(f"k{i}", {"geometry": _geo(seed=i)}, slot="xf@0")
    assert c.put("other", {"geometry": _geo()}, slot="grid@0")
    assert c.info()["queued"] == 2 and c.stats["replaced"] == 4
    assert c.flush(timeout=30)
    assert [c.has(f"k{i}") for i in range(5)] == [False] * 4 + [True] and c.has("other")
    assert c.stats["writes"] == 2 and c.info()["queued"] == 0


def test_a_node_fed_by_an_asset_or_plugin_stays_in_memory(tmp_path, monkeypatch):
    """An asset's definition or a plugin's code is not in the content key, so nothing downstream of one may
    come back from disk after a restart (it could have changed under the same key)."""
    g, end = _chain()
    monkeypatch.setattr(NC, "_KEYED_MODULES", {"orrunfx.core.field_nodes"})  # grid counts as a plugin here
    ev = Evaluator(g, {}, disk=_cache(tmp_path))
    ev.run([end])
    assert ev.to_disk == []


def test_an_unreadable_folder_is_skipped(tmp_path, monkeypatch):
    c = _cache(tmp_path)
    c.put("k", {"geometry": _geo()})
    real = os.scandir

    def scandir(p):
        if os.path.basename(p) == c.stem("k")[:2]:
            raise PermissionError("no access")
        return real(p)

    monkeypatch.setattr(NC.os, "scandir", scandir)
    c2 = _cache(tmp_path)  # starts, without that folder's files
    assert c2.info()["files"] == 0 and c2.put("k2", {"geometry": _geo()})


def test_files_from_another_process_are_found_and_cleared(tmp_path):
    a, b = _cache(tmp_path), _cache(tmp_path)
    a.rescan_seconds = float("inf")  # no rescan yet, however slow the runner: 10 s passed on a busy one (issue 275)
    b.put("k", {"geometry": _geo()})
    assert not a.has("k")  # a scanned before b wrote: found at the next rescan
    a.rescan_seconds = 0.0
    assert a.has("k")
    c = _cache(tmp_path)
    b.put("k2", {"geometry": _geo()})
    assert c.clear() == 2 and not any((tmp_path / "nc").rglob("*.onc"))


@pytest.mark.parametrize("change", [{"nbytes": 1 << 50}, {"role": "__class__"}, {"dtype": "O"},
                                    {"cls": "nowhere"}, {"offset": -64}])
def test_a_header_that_lies_is_refused_before_anything_is_allocated(tmp_path, change):
    """SEC-22 (review 2026-12-13): the header CRC proves the header is whole, not that it tells the truth."""
    import zlib

    path = tmp_path / "x.onc"
    NC.write_file(path, {"geometry": _geo(50)})
    raw = path.read_bytes()
    magic, hlen, _ = NC._PREFIX.unpack_from(raw)
    head = json.loads(raw[NC._PREFIX.size:NC._PREFIX.size + hlen])
    items = head["outputs"]["geometry"]
    item = next(i for i in items if i["role"] == "attrib") if "cls" in change else items[0]
    item.update(change)
    new = json.dumps(head, separators=(",", ":")).encode()
    def start(n):
        return -(-(NC._PREFIX.size + n) // NC.ALIGN) * NC.ALIGN

    new = new.ljust(hlen)  # JSON allows trailing spaces
    assert start(len(new)) == start(hlen), "the data must stay where it was"
    hlen = len(new)
    path.write_bytes(NC._PREFIX.pack(magic, hlen, zlib.crc32(new)) + new + raw[NC._PREFIX.size + hlen:])
    with pytest.raises(NC.BadFile):
        NC.read_file(path)
