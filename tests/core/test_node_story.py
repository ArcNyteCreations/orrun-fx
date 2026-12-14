# SPDX-License-Identifier: GPL-3.0-or-later
"""What a node says about itself (node networks N1): the sentence from its settings, counts and cook times."""

import re

import pytest

from orrunfx.core import node_story as N
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import Engine


def test_every_node_type_has_a_sentence_that_reads():
    for name, t in G.NODE_TYPES.items():
        if t.category == "asset":
            continue
        assert t.summary, f"{name} has no summary template"
        text = N.summary(t.summary, t.defaults, t.params)
        assert text and (text[0].isupper() or text[0].isdigit()), (name, text)
        assert not re.search(r"[{}\[\]]", text), f"{name}: template left over in {text!r}"
        assert "  " not in text and not text.endswith(" "), (name, text)
        for k in re.findall(r"\{\??([A-Za-z_]\w*)", t.summary):
            assert k in t.params, f"{name}'s summary names {k!r}, which is not a parameter"


def test_values_are_marked_and_read_like_numbers():
    t = G.NODE_TYPES["fracture"]
    parts = N.summary_parts(t.summary, {**t.defaults, "pieces": 11}, t.params)
    assert ["11", True] in parts and parts[0] == ["Breaks each block into ~", False]
    assert [N.number(x) for x in (2200, 0.15, 253.15, 1.25, 0.0005, 92000, -3.5)] == [
        "2 200", "0.15", "253", "1.25", "0.0005", "92 000", "-3.5"]
    box = G.NODE_TYPES["rigid_box"]
    assert N.summary(box.summary, box.defaults, box.params) == "One 0.12 × 0.12 × 0.12 m rigid box, 800 kg/m³"
    groove = G.NODE_TYPES["field_groove"]  # small lengths in mm
    assert "5 mm deep" in N.summary(groove.summary, groove.defaults, groove.params)


def test_optional_parts_drop_when_their_value_is_empty():
    t = G.NODE_TYPES["scatter"]
    assert N.summary(t.summary, {**t.defaults, "group": ""}, t.params) == "100 points scattered over the surface"
    assert N.summary(t.summary, {**t.defaults, "group": "top"}, t.params).endswith(", only on group top")
    f = G.NODE_TYPES["fracture"]
    assert "impact" not in N.summary(f.summary, {**f.defaults, "impact_focus": 0.0}, f.params)
    t = G.NODE_TYPES["transform"]  # a scale left at 1 says nothing ({?scale!=1})
    assert "scales" not in N.summary(t.summary, t.defaults, t.params)
    assert "scales them 2×" in N.summary(t.summary, {**t.defaults, "scale": 2.0}, t.params)


def test_a_new_version_keeps_the_sentence_unless_it_gives_one():
    assert G.NODE_VERSIONS["scatter"][2].summary == G.NODE_VERSIONS["scatter"][1].summary
    assert G.NODE_VERSIONS["gas_domain"][2].summary == G.NODE_VERSIONS["gas_domain"][1].summary


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    return e


def test_describe_graph_and_node_status_carry_the_story(engine):
    d = {n["id"]: n for n in engine.describe_graph()["nodes"]}
    assert d["heavy"]["summary"].startswith("One ") and d["heavy"]["type_label"] == "Rigid Box"
    assert "".join(t for t, _ in d["heavy"]["summary_parts"]) == d["heavy"]["summary"]
    st = engine.get_node_status()["nodes"]
    assert st["heavy"]["counts"] == {"objects": {"objects": 1}}
    assert st["rigid_solver"]["counts"]["state"]["objects"] == 4  # three boxes and the tank wired in
    assert st["output"]["counts"] == {"solvers": {"solvers": 2}}
    assert all("cook_ms" in s and s["cook_ms"] >= 0 for s in st.values())
    assert {s["kept"] for s in st.values()} == {"memory"}


def test_bypass_and_errors_say_so(engine):
    engine.create_node("grid", "g", {})
    engine.create_node("transform_geometry", "t", {})
    engine.connect("g", "geometry", "t", "geometry")
    engine.set_node_flag("t", "bypass", True)
    d = {n["id"]: n for n in engine.describe_graph()["nodes"]}
    assert d["t"]["summary"] == "Bypassed: geometry passes through unchanged"
    st = engine.get_node_status()["nodes"]
    assert st["t"]["summary"].startswith("Bypassed") and st["g"]["counts"]["geometry"] == {"points": 100, "faces": 81}
    engine.create_node("copy_to_points", "c", {})
    st = engine.get_node_status()["nodes"]
    assert st["c"]["error"] and "counts" not in st["c"]


def test_cook_time_is_the_nodes_own(engine):
    """A node's time does not include the upstream cooks it pulled in."""
    calls = []

    def slow(ctx, inputs, p):
        import time

        time.sleep(0.03)
        calls.append(ctx.node_id)
        return {"geometry": inputs["geometry"]}

    G.node("_slow_test", "Slow", "attribute", "attribute", inputs=[G.Socket("geometry", "geometry")],
           outputs=[G.Socket("geometry", "geometry")], summary="Waits")(slow)
    try:
        g = G.Graph({"nodes": {"g": {"type": "grid", "params": dict(G.NODE_TYPES["grid"].defaults), "pos": [0, 0]},
                               "s": {"type": "_slow_test", "params": {}, "pos": [0, 0]},
                               "t": {"type": "transform_geometry",
                                     "params": dict(G.NODE_TYPES["transform_geometry"].defaults), "pos": [0, 0]}},
                     "links": [{"from": "g", "out": "geometry", "to": "s", "in": "geometry"},
                               {"from": "s", "out": "geometry", "to": "t", "in": "geometry"}]})
        times: dict = {}
        st = g.status({}, story=True, times=times)
        assert st["s"]["cook_ms"] >= 25 and st["t"]["cook_ms"] < 25 and st["g"]["cook_ms"] < 25
        assert st["s"]["summary"] == "Waits"
    finally:
        G.NODE_TYPES.pop("_slow_test", None)
        G.NODE_VERSIONS.pop("_slow_test", None)


def test_info_card_lists_attributes_with_ranges(engine):
    engine.create_node("grid", "g", {})
    info = engine.node_info("g")
    assert info["counts"]["geometry"]["points"] == 100 and info["size"] == [2.0, 2.0, 0.0]
    p = next(a for a in info["attributes"] if a["name"] == "P")
    assert p["range"] == [-1.0, 1.0]
    assert info["kept"] == "memory" and info["why"] and info["cook_ms"] is not None


def test_a_preview_cook_does_not_hold_the_status_lock(engine, monkeypatch):
    """engine.geometry (node previews, on their own thread) cooks outside _geo_lock, so the UI's node_status
    never waits behind a heavy node."""
    engine.create_node("grid", "g", {}, pos=[0.0, 0.0])
    held = []
    real = G.Graph.evaluate

    def spy(self, *a, **k):
        held.append(engine._geo_lock.locked())
        return real(self, *a, **k)

    monkeypatch.setattr(G.Graph, "evaluate", spy)
    assert engine.geometry("g").summary()
    assert held == [False]
    monkeypatch.setattr(G.Graph, "evaluate", real)
    assert engine.geometry("g") is not None  # merged back: the second look is a cache hit


def test_cook_times_trim_from_two_threads(engine):
    """The command worker (_note) and the UI (node_status) both trim the cook times; neither may trip."""
    import threading

    errors = []

    def fill(base):
        try:
            for r in range(30):
                with engine._times_lock:
                    engine._cook_times.update({f"{base}{r}-{i}": 0.001 for i in range(300)})
                engine._trim_times()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=fill, args=(n,)) for n in "ab"] + [
        threading.Thread(target=lambda: [engine.node_status() for _ in range(20)])]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors and len(engine._cook_times) <= 4096
