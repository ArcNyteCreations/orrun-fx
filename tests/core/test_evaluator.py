# SPDX-License-Identifier: GPL-3.0-or-later
"""The parallel graph evaluator (core/evaluator.py) against the serial walk it replaced (nodegraph._Run)."""

import json
import threading
import time

import numpy as np
import pytest
from orrunfx_testing import check_speed

from orrunfx.core import evaluator as E
from orrunfx.core import nodegraph as G


def _wide(branches=4, n=60):
    """Branches grid -> transform -> randomize -> group -> blast/transform, merged; one branch feeds two."""
    g = G.Graph(G.empty())
    ends = []
    for b in range(branches):
        a = g.add_node("grid", f"grid{b}", {"rows": n, "columns": n})
        t = g.add_node("transform_geometry", f"xf{b}", {"rotate": (10.0 * b, 20.0, 30.0), "scale": (1.0, 2.0, 1.0)})
        g.connect(a, "geometry", t, "geometry")
        r = g.add_node("attribute_randomize", f"rnd{b}", {"seed": b, "type": "vector", "name": "Cd"})
        g.connect(t, "geometry", r, "geometry")
        gr = g.add_node("group_create", f"grp{b}", {"name": "half", "mode": "random", "fraction": 0.5, "seed": b})
        g.connect(r, "geometry", gr, "geometry")
        bl = g.add_node("blast", f"blast{b}", {"group": "half"})
        g.connect(gr, "geometry", bl, "geometry")
        t2 = g.add_node("transform_geometry", f"xg{b}", {"translate": (float(b), 0.0, 0.0), "group": "half"})
        g.connect(gr, "geometry", t2, "geometry")  # grp feeds two nodes that may cook at the same time
        ends += [bl, t2]
    m = g.add_node("merge_geometry", "merge")
    for e in ends:
        g.connect(e, "geometry", m, "geometry")
    return g, m


def _serial(g, node, cache=None):
    res = G.Cooked()
    cache = cache if cache is not None else {}
    run = G._Run(g, cache, res, 0.0, 24.0)
    out = run.value(node)
    for k, v in run.values.items():  # as Graph.evaluate stored them before the evaluator
        cache[run.keys[k]] = v
    return out, res


def _same_geo(a, b):
    for cls in ("point", "vertex", "prim", "detail"):
        assert sorted(a.attribs[cls]) == sorted(b.attribs[cls])
        for k in a.attribs[cls]:
            x, y = a.read(cls, k), b.read(cls, k)
            assert np.array_equal(x, y) if x.dtype != object else list(x) == list(y)
    assert np.array_equal(a.vertex_point, b.vertex_point) and np.array_equal(a.prim_start, b.prim_start)
    for cls in a.groups:
        assert sorted(a.groups[cls]) == sorted(b.groups[cls])


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_parallel_matches_serial_walk(workers):
    g, m = _wide()
    ref, rres = _serial(g, m)
    res = G.Cooked()
    ev = E.Evaluator(g, {}, workers=workers, res=res)
    out = ev.run([m])[m]
    _same_geo(out["geometry"], ref["geometry"])
    assert res.cooked == rres.cooked  # same nodes, same (serial) order, whatever the thread count
    assert set(ev.timings) == set(rres.cooked)


def test_inputs_are_not_changed_by_parallel_readers():
    g, m = _wide()
    cache = {}
    g.evaluate(m, cache, workers=4)
    before = {k: {c: {n: a.copy() for n, a in v["geometry"].attribs[c].items()} for c in ("point", "prim")}
              for k, v in cache.items() if "geometry" in v}
    for _ in range(3):  # recook from the cache: nothing upstream may have been written to
        g.evaluate(m, cache, workers=4)
    for k, cl in before.items():
        for c, arrs in cl.items():
            for n, a in arrs.items():
                assert np.array_equal(cache[k]["geometry"].read(c, n), a)


def test_cache_reuse_and_prune_match_serial():
    g, m = _wide(2)
    c1, c2 = {}, {}
    g.evaluate(m, c1, workers=4)
    _serial(g, m, c2)
    assert set(c1) == set(c2)
    g.nodes["xf1"]["params"]["scale"] = [3.0, 1.0, 1.0]
    res = G.Cooked()
    E.Evaluator(g, c1, workers=4, res=res).run([m])
    _, rres = _serial(g, m, dict(c1))
    assert res.reused == rres.reused and res.cooked == rres.cooked
    assert "grid1" not in res.cooked and "xf1" in res.cooked and "grid0" not in res.cooked


def test_first_error_in_serial_order_wins():
    g, m = _wide(3)
    for b in (1, 2):  # two branches fail: the serial walk reaches branch 1 first
        g.nodes[f"blast{b}"]["params"]["group"] = f"nosuch{b}"
    with pytest.raises(G.GraphError) as ref:
        _serial(g, m)
    for w in (1, 4):
        with pytest.raises(G.GraphError) as got:
            g.evaluate(m, workers=w)
        assert str(got.value) == str(ref.value)


def test_deep_chain_does_not_recurse():
    g = G.Graph(G.empty())
    prev = g.add_node("grid", "g0", {"rows": 2, "columns": 2})
    for i in range(5000):  # the serial walk hit Python's recursion limit near 1000
        n = f"t{i}"
        g.nodes[n] = {"type": "transform_geometry", "params": dict(G.NODE_TYPES["transform_geometry"].defaults),
                      "pos": [0.0, 0.0]}
        g.nodes[n]["params"]["translate"] = [0.001, 0.0, 0.0]
        g.links.append({"from": prev, "out": "geometry", "to": n, "in": "geometry"})
        prev = n
    out = g.evaluate(prev)["geometry"]
    assert np.allclose(out.P[:, 0].min(), -1.0 + 5.0)


def test_cancel_stops_between_nodes_and_keeps_cache():
    g, m = _wide()
    cancel = threading.Event()
    cache = {"keep": 1}
    seen = []

    def on_node(k, s, reused):
        seen.append(k)
        if len(seen) == 3:
            cancel.set()

    with pytest.raises(E.CookCancelled):
        E.Evaluator(g, cache, workers=2, cancel=cancel, on_node=on_node).run([m])
    assert cache == {"keep": 1}
    assert len(seen) < len(g.nodes)


def test_retain_targets_frees_intermediate_values():
    g, m = _wide(2)
    ev = E.Evaluator(g, {}, workers=2, retain="targets")
    out = ev.run([m])[m]
    assert set(ev.values) == {m}
    _same_geo(out["geometry"], _serial(g, m)[0]["geometry"])


def test_cook_and_profile():
    g, m = _wide(2)
    o = g.add_node("output", "out")
    assert g.cook({}).cooked == ["out"]  # nothing wired to the Output: no geometry cooks
    assert o in g.nodes
    ev = E.Evaluator(g, {}, workers=2)
    ev.run([m])
    p = ev.profile()
    assert p["cooked"] == len(ev.plan) and p["critical_path_s"] <= p["busy_s"] + 1e-9
    assert {d["node"] for d in p["nodes"]} == set(ev.plan)


def test_nested_cook_in_worker_runs_inline():
    seen = []

    def probe():
        seen.append(E.Evaluator(G.Graph(G.empty())).workers)

    E._get_pool(2).submit(probe).result()
    assert seen == [1]


@pytest.mark.serial
def test_branches_cook_in_parallel():
    g, m = _wide(4, 700)
    times = {}
    for w in (1, 4):
        best = 1e9
        for _ in range(2):
            t = time.perf_counter()
            g.evaluate(m, workers=w)
            best = min(best, time.perf_counter() - t)
        times[w] = best
    check_speed(times[1] / times[4] >= 1.3, f"4 branches: 1 worker {times[1]:.2f} s, 4 workers {times[4]:.2f} s "
                                            "(gate 1.3x)")


# -- headless: orrunfx-graph and the profile_graph command ---------------------------------------------------
def _scene_file(tmp_path):
    from orrunfx.core.commands import Engine

    e = Engine()
    g, m = _wide(2, 20)
    e.scene.graph = g.data
    p = tmp_path / "wide.orrun"
    e.save_scene(str(p))
    return p, m


def test_cli_cook_writes_frames_and_resumes(tmp_path, capsys):
    from orrunfx.core import graphcli

    p, m = _scene_file(tmp_path)
    out = tmp_path / "out"
    assert graphcli.main(["cook", str(p), "--node", m, "--frames", "1-3", "--out", str(out), "--workers", "2"]) == 0
    files = sorted((out / m).glob("*.npz"))
    assert [f.name for f in files] == [f"{m}.000{i}.npz" for i in (1, 2, 3)]
    ref = _serial(G.Graph(json.loads(p.read_text())["graph"]), m)[0]["geometry"]
    with np.load(files[0]) as z:
        assert np.array_equal(z["attrib/point/P"], ref.read("point", "P"))
        assert np.array_equal(z["vertex_point"], ref.vertex_point)
    lines = (out / "cook.jsonl").read_text().splitlines()
    assert len(lines) == 3
    (out / "cook.jsonl").write_text("\n".join(lines[:1]) + '\n{"frame": 2')  # a crash cut the journal
    capsys.readouterr()
    assert graphcli.main(["cook", str(p), "--node", m, "--frames", "1-3", "--out", str(out), "--resume", "--low-memory"]) == 0
    cooked = [json.loads(x) for x in capsys.readouterr().out.splitlines()[:-1]]
    assert [r["frame"] for r in cooked] == [2.0, 3.0]
    assert not list(out.rglob("*.tmp"))


def test_cli_profile_and_errors(tmp_path, capsys):
    from orrunfx.core import graphcli

    p, m = _scene_file(tmp_path)
    assert graphcli.main(["profile", str(p), "--node", m, "--top", "3"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert len(rep["nodes"]) == 3 and rep["cooked"] > 3
    assert graphcli.main(["cook", str(p), "--node", "nosuch"]) == 1
    assert "nosuch" in capsys.readouterr().err
    assert graphcli.frames_of("1-5:2") == [1.0, 3.0, 5.0] and graphcli.frames_of("-3") == [-3.0]


def test_cli_does_not_import_qt():
    import subprocess
    import sys

    code = ("import sys; from orrunfx.core import graphcli; graphcli.profile; "
            "print([m for m in sys.modules if m.startswith('PySide6')])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_profile_graph_command():
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    g, m = _wide(2, 10)
    e.scene.graph = g.data
    rep = e.profile_graph(m, workers=2, top=5)
    assert rep["workers"] == 2 and len(rep["nodes"]) == 5 and rep["wall_s"] > 0
    with pytest.raises(CommandError):
        e.profile_graph("nosuch")
    with pytest.raises(CommandError):
        e.profile_graph(m, workers=0)


@pytest.mark.parametrize("workers", [1, 4])
def test_a_node_after_cached_ones_cooks_once(workers):
    """A cached input frees its reader: that reader must be queued once, and a node after it must wait for all its inputs."""
    g, m = _wide()
    cache = {}
    for b in range(4):
        g.evaluate(f"grid{b}", cache=cache)
    seen = []
    ev = E.Evaluator(g, cache, workers=workers, on_node=lambda k, s, reused: seen.append(k))
    out = ev.run([m])[m]["geometry"]
    assert sorted(seen) == sorted(set(ev.plan))
    _same_geo(out, _serial(g, m)[0]["geometry"])
