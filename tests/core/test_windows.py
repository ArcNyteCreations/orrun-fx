# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows in the scene (docs/WINDOWS.md, docs/plans/scene-windows.md "Acceptance")."""

import time

import numpy as np
import pytest
from orrunfx_nodebench import cook

from orrunfx.core import effects as E
from orrunfx.core import values as V
from orrunfx.core import windows as X
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.geometry import Geometry, GeometryError
from orrunfx.core.nodegraph import GraphError
from orrunfx.core.window_nodes import timing
from orrunfx.core.window_presets import PARTS, WINDOWS

LAYERS = ("panel", "glow", "frame", "bars", "text")


def part(kind, /, **p):
    return cook(f"window_{kind}", **p)["geometry"]


def items():
    return [part("text", text="A [b]short[/] note with [gold]gold[/] that has to wrap round. :heart: -> 12"),
            part("bar", label="Health", value=72.0, before=90.0, trail=True), part("bar", label="Mana", value=40.0, place="beside", kind="parts"),
            part("list", rows="# Stats\\nStrength | 12 -> 15\\nAgility | 1,200\\n> quick on your feet\\n---\\nWisdom | +3", stripes=True),
            cook("window_columns", {"items": [part("icon", icon="sword", ring=True), part("text", text="Iron")]}, widths="1 2")["geometry"],
            part("line", kind="diamond"), part("buttons", picked=1)]


def light(g: Geometry) -> float:
    """How much light a layer gives: area times level."""
    if not g.count("prim"):
        return 0.0
    t, _ = g.triangles()
    P, e = np.asarray(g.P), np.asarray(g.read("point", "energy"))
    return float((0.5 * np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1) * e[t].mean(1)).sum())


# -- ready windows -------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", WINDOWS)
def test_every_ready_window_in_every_look_is_one_undo_step(kind):
    e = Engine()
    e.new_scene()
    for look in X.LOOKS:
        r = e.create_window(kind, look=look)
        for target in r["params"].values():
            node, p = target.split(".")
            assert p in e.scene.graph["nodes"][node]["params"] or p in e.get_node(node)["params"]
        out = e.effect_outputs()
        got = E.parts(e.geometry(out[0], frame=1))
        assert len(got.sheets) >= 4 and not got.notes and all(s.tint is not None and s.tint.max() > 0 for s in got.sheets)
        e.undo()
        assert not e.scene.graph["nodes"] and not (e.scene.graph.get("nets") or {})


def test_a_window_reaches_the_render_scene():
    pytest.importorskip("orrunrender")  # not in the main CI environment
    from orrunfx.render import orrun as O

    e = Engine()
    e.new_scene()
    e.create_window("status")
    scene, notes = O.build_scene(O.shot_from_engine(e, camera=O.ShotCamera((0, -3, 1.4), (0, 0, 1.4)), frame=1), 64, 36)
    assert not notes and len(scene.energy) == 5 and all(s.tint is not None for s in scene.energy)


def test_parts_are_added_moved_and_refused():
    e = Engine()
    e.new_scene()
    r = e.create_window("choice")
    held = e.add_to_window(r["net"], "bar", {"label": "Time"})["items"]
    first = e.add_to_window(r["window"], "text", at=0)
    assert first["items"] == [first["node"], *held]
    assert e.move_in_window(first["node"], 2)["items"] == [held[0], held[1], first["node"], held[2]]
    e.undo()
    assert e.add_to_window(r["net"], "line")["items"][:-1] == [first["node"], *held]
    names = {p["target"] for p in e.scene.graph["nets"][r["net"]]["params"]}
    assert f"{first['node']}.text" in names  # its settings stand on the subnet too
    before = repr(e.scene.graph)
    for bad in (lambda: e.create_window("tent"), lambda: e.create_window("status", look="neon"), lambda: e.create_window("status", size=0.0), lambda: e.create_window("status", faces=[0, 0, 0]),
                lambda: e.create_window("status", follow_camera=True), lambda: e.add_to_window("nothing", "bar"), lambda: e.add_to_window(r["net"], "door"), lambda: e.add_to_window(r["net"], "bar", at=99),
                lambda: e.add_to_window(r["net"], "bar", {"colour": "mauve"}), lambda: e.move_in_window(r["window"], 0), lambda: e.move_in_window(first["node"], 50)):  # fmt: skip
        with pytest.raises(CommandError):
            bad()
    assert repr(e.scene.graph) == before


@pytest.mark.parametrize(("kind", "change"), [
    ("text", {"text": "x"}), ("text", {"size": 2.0}), ("text", {"across": "right"}), ("text", {"colour": "gold"}), ("text", {"font": "Cinzel"}), ("text", {"spacing": 1.4}), ("text", {"shown": 0.5}),
    ("list", {"rows": "a | 1"}), ("list", {"size": 0.7}), ("list", {"lines": 1.5}), ("list", {"values": "gold"}), ("list", {"bold": False}), ("list", {"stripes": True}), ("list", {"shown": 0.5}),
    ("bar", {"label": "x"}), ("bar", {"value": 10.0}), ("bar", {"most": 200.0}), ("bar", {"least": 20.0}), ("bar", {"trail": True, "before": 90.0}), ("bar", {"kind": "parts"}), ("bar", {"kind": "slanted"}), ("bar", {"thick": 1.0}),
    ("bar", {"place": "inside", "thick": 1.4}), ("bar", {"place": "beside"}), ("bar", {"show": "percent"}), ("bar", {"decimals": 2}), ("bar", {"colour": "own", "own_colour": (0.0, 1.0, 0.0)}), ("bar", {"size": 0.7}), ("bar", {"shown": 0.5}),
    ("icon", {"icon": "skull"}), ("icon", {"size": 5.0}), ("icon", {"across": "left"}), ("icon", {"ring": True}), ("icon", {"colour": "bad"}), ("icon", {"shown": 0.4}),
    ("line", {"kind": "dots"}), ("line", {"kind": "diamond"}), ("line", {"kind": "plain"}), ("line", {"kind": "none"}), ("line", {"room": 2.0}), ("line", {"colour": "gold"}),
    ("buttons", {"labels": "One | Two | Three"}), ("buttons", {"picked": 2}), ("buttons", {"size": 0.7}), ("buttons", {"share": False}), ("buttons", {"colour": "good"}),
])  # fmt: skip
def test_each_setting_of_a_part_changes_the_window(kind, change):
    def digest(**p):
        got = cook("window", {"items": [part(kind, **p)]})
        return [(np.round(g.P, 7).tobytes(), np.asarray(g.read("point", "Cd")).tobytes(), np.asarray(g.read("point", "energy")).tobytes()) for g in got.values() if g.count("point")]

    base = {"text": "some words"} if kind == "text" else {}
    assert digest(**base) != digest(**{**base, **change})


# -- nothing leaves the frame ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("look", X.LOOKS)
def test_everything_stays_inside_the_panel(look):
    held = items()
    for width in (0.3, 0.9, 3.0):
        for title in ("Status", "A very long title that has to shrink to fit"):
            got = cook("window", {"items": held}, look=look, width=width, text_size=0.05 * width, title=title, turn=0.0)
            lo, hi = got["panel"].P.min(0), got["panel"].P.max(0)
            assert hi[0] - lo[0] == pytest.approx(width)
            for k in ("bars", "text"):
                own = np.asarray(got[k].read("prim", "part")) != "ornament"  # (jewels sit on the border)
                P = got[k].P[np.unique(got[k].vertex_point.reshape(-1, 3)[own])]
                assert (P[:, [0, 2]] >= lo[[0, 2]] - 1e-6).all() and (P[:, [0, 2]] <= hi[[0, 2]] + 1e-6).all(), (k, width)


def test_parts_do_not_lie_over_one_another():
    st = X.Style(X.LOOKS["modern"], 0.045, halo=0.0)
    got = [d for d in map(X.item, items()) if d]
    for d in got:
        for wide in (0.25, 0.8, 2.5):
            p, out = X.make(st, d, wide), X.Sheets()
            p.draw(out, 0.0, 0.0, 1.0)
            P = np.concatenate([m.P for m in out.joined().values()])
            pad = 0.26 * st.size  # (stripes reach out a little, and so do letters that hang)
            assert P[:, 1].max() <= pad and P[:, 1].min() >= -p.high - pad and P[:, 0].min() >= -pad and P[:, 0].max() <= wide + pad, (d["kind"], wide)


# -- opening and writing ---------------------------------------------------------------------------------------------------------------------
def same(a, b) -> bool:
    return all(a[k].count("point") == b[k].count("point") and np.array_equal(a[k].P, b[k].P) and np.array_equal(a[k].read("point", "energy"), b[k].read("point", "energy")) for k in LAYERS if a[k].count("point"))


@pytest.mark.parametrize("opening", X.OPENINGS)
def test_opening_starts_at_nothing_and_ends_at_the_window(opening):
    held = {"items": items()}
    whole = cook("window", held)
    assert same(whole, cook("window", held, opening=opening, open=1.0))
    assert not any(g.count("point") for g in cook("window", held, opening=opening, open=0.0).values())
    full = sum(light(whole[k]) for k in ("panel", "frame", "bars", "text"))
    lo, hi = (f(np.concatenate([whole[k].P for k in LAYERS])[:, [0, 2]], axis=0) for f in (np.min, np.max))
    early, late = (cook("window", held, opening=opening, open=o) for o in (0.15, 0.97))
    a, b = (sum(light(g[k]) for k in ("panel", "frame", "bars", "text")) for g in (early, late))
    assert a < 0.7 * full and b > 0.75 * full
    if opening != "glitch":  # (its strips jump aside)
        P = np.concatenate([early[k].P for k in LAYERS if early[k].count("point")])[:, [0, 2]]
        assert (P >= lo - 0.02).all() and (P <= hi + 0.02).all()


@pytest.mark.parametrize("how", ["letters", "words", "lines", "fade"])
@pytest.mark.parametrize("together", [False, True])
def test_writing_only_adds_light(how, together):
    held = {"items": [part("text", text="Some words to\\nwrite in turn"), part("bar", show="nothing"), part("list", rows="One | 1\\nTwo | 2", count=False)]}
    steps = [cook("window", held, writing=how, together=together, written=u) for u in np.linspace(0.0, 1.0, 21)]
    for layer in ("text", "bars"):
        sums = [light(g[layer]) for g in steps]
        assert (np.diff(sums) >= -1e-9).all() and sums[0] < 0.05 * sums[-1] + 1e-9, layer
    assert same(steps[-1], cook("window", held))


def test_its_own_clock():
    p = {"start": 10, "opens": 0.5, "writes": 1.0, "close": 100, "closes": 0.25}
    at = lambda f: timing(p, f, 24.0)  # noqa: E731
    assert at(9) == (0.0, 0.0) and 0 < at(10)[0] < 0.2 and at(22)[0] == 1.0 and at(99) == (1.0, 1.0)
    assert 0 < at(102)[0] < 1 and at(106)[0] == 0.0
    opened = [at(f)[0] for f in range(8, 30)]
    assert opened == sorted(opened)
    assert timing({"start": 0, "close": 0}, 5, 24.0) == (1.0, 1.0)
    held = {"items": items()}
    assert cook("window", held, frame=9, start=10)["panel"].count("point") == 0 < cook("window", held, frame=14, start=10)["panel"].count("point")


# -- values ------------------------------------------------------------------------------------------------------------------------------------
def test_a_keyed_bar_and_its_number_agree():
    e = Engine()
    e.new_scene()
    r = e.create_window("empty", title="")
    bar = e.add_to_window(r["net"], "bar", {"label": "", "colour": "own", "own_colour": [0.0, 1.0, 0.0], "place": "above"})["node"]
    for f, v in ((1, 0.0), (11, 100.0)):
        e.set_keyframe(bar, "value", frame=f, value=v)
    whole = []
    for f in (11, 9, 6, 3):
        value = X.item(e.geometry(bar, frame=f))["d"]["value"]
        st = X.Style(X.LOOKS["modern"])
        p = X.make(st, X.item(e.geometry(bar, frame=f)), 0.5)
        out = X.Sheets()
        p.draw(out, 0.0, 0.0, 1.0)
        bars = out.joined()["bars"].P[:, 0]
        whole.append(((bars.max() - bars.min()) / value, value))
        assert whole[-1][0] == pytest.approx(whole[0][0], rel=1e-3)
        assert p.number(value) == f"{value:.0f} / 100"


def test_numbers_count_to_exactly_what_is_typed():
    for text in ("12 -> 15", "1,200", "+3", "-5", "0.75", "007", "2 / 5", "a12b", "50%"):
        assert X.counted(text, 1.0) == text
    assert X.counted("12 -> 15", 0.0) == "12 -> 12" and X.counted("12 → 15", 0.5).startswith("12 → 1")
    assert X.counted("1,200", 0.9) == "1,080" and X.counted("0.75", 0.5) in ("0.38", "0.37") and X.counted("007", 0.5) == "004"
    got = [int(X.counted("300", u)) for u in np.linspace(0, 1, 50)]
    assert got == sorted(got)


def test_a_text_takes_values_and_says_what_is_wrong():
    d = X.item(cook("window_text", {"a": V.const(41.6)}, text="Level {a:.0f}, {b:.1f}", b=2.0)["geometry"])["d"]
    assert d["text"] == "Level 42, 2.0"
    with pytest.raises(GraphError):
        part("text", text="{q}")


# -- what else is wired in -------------------------------------------------------------------------------------------------------------------
def test_other_shapes_and_changed_parts_are_placed_as_they_are():
    ball = cook("sphere_mesh", radius=0.05)["geometry"]
    got = cook("window", {"items": [ball]}, position=(1.0, 2.0, 3.0), title="")["shapes"]
    assert got.count("prim") == ball.count("prim") and np.allclose(np.ptp(got.P, axis=0), 0.1, atol=1e-3)
    wide = cook("sphere_mesh", radius=5.0)["geometry"]
    assert np.ptp(cook("window", {"items": [wide]}, width=1.0)["shapes"].P[:, 0]) <= 1.0
    text = part("text", text="moved")
    assert X.item(text)["kind"] == "text"
    text.attribs["point"]["P"] = np.asarray(text.P) * 1.5
    assert X.item(text)["kind"] == "shape"  # its note no longer says what it is
    with pytest.raises(GeometryError, match="columns take window parts"):
        cook("window_columns", {"items": [ball]})


def test_place_direction_curve_and_look_at():
    held = {"items": items()}
    g = cook("window", held, position=(1.0, 2.0, 3.0), direction=(1.0, 0.0, 0.0))["panel"]
    assert np.allclose(g.P[:, 0], 1.0) and np.allclose((g.P.min(0) + g.P.max(0))[1:] / 2, (2.0, 3.0), atol=1e-6)
    t, _ = g.triangles()
    n = np.cross(g.P[t[:, 1]] - g.P[t[:, 0]], g.P[t[:, 2]] - g.P[t[:, 0]]).sum(0)
    assert n[0] > 0  # its front is the side it faces with
    look = cook("window", {**held, "look_at": V.const((5.0, 2.0, 9.0), "vector")}, position=(1.0, 2.0, 3.0))["panel"]
    assert np.allclose(look.P, g.P, atol=1e-9)  # upright: only turned round
    top = cook("window", held, anchor="top", position=(0.0, 0.0, 2.0))["panel"]
    assert top.P[:, 2].max() == pytest.approx(2.0)
    flat, bent = cook("window", held)["panel"], cook("window", held, curve=90.0)["panel"]
    assert light_area(bent) == pytest.approx(light_area(flat), rel=2e-3)  # it bends, it doesn't stretch
    assert bent.P[:, 1].min() < -0.1 and bent.P[:, 1].max() == pytest.approx(0.0, abs=1e-6)  # the ends come forward


def light_area(g):
    t, _ = g.triangles()
    P = np.asarray(g.P)
    return 0.5 * np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1).sum()


@pytest.mark.parametrize("change", [{"corner": c} for c in X.CORNERS if c != "round"] + [{"border": b} for b in X.BORDERS if b != "line"] + [{"heading": h} for h in X.TITLES if h != "line under"] + [
    {"own_colours": True, "main": (1.0, 0.0, 0.0)}, {"title": "Other"}, {"height": 2.0}, {"font": "Rajdhani"}, {"title_font": "Cinzel"}, {"corner_size": 2.0}, {"line": 0.2}, {"padding": 2.0}, {"gap": 1.0}, {"glow": 2.0},
    {"text_glow": 0.5}, {"scan_lines": 1.0}, {"depth": 1.0}, {"curve": 20.0}, {"turn": 10.0}, {"hover": 0.1}, {"flicker": 0.8}, {"title_size": 2.0}, {"text_size": 0.06}, {"look": "fantasy"}])  # fmt: skip
def test_each_setting_of_the_window_shows(change):
    held = {"items": [part("text", text="words")]}
    a, b = cook("window", held, frame=7), cook("window", held, frame=7, **change)
    key = lambda w: [(np.round(g.P, 8).tobytes(), np.asarray(g.read("point", "Cd")).tobytes(), np.asarray(g.read("point", "energy")).tobytes()) for g in w.values() if g.count("point")]  # noqa: E731
    assert key(a) != key(b)


def test_only_a_moving_window_cooks_again():
    from orrunfx.core.nodegraph import node_type

    timed = node_type("window").timed
    still = dict(node_type("window").defaults)
    assert not timed(still)
    assert all(timed({**still, **p}) for p in ({"start": 5}, {"close": 9}, {"flicker": 0.1}, {"hover": 0.1}, {"scan_lines": 1.0}))
    assert not timed({**still, "scan_lines": 1.0, "scan_speed": 0.0})


# -- drawing helpers -------------------------------------------------------------------------------------------------------------------------
def test_cutting_faces_along_a_line_keeps_them():
    rng = np.random.default_rng(3)
    P = rng.random((300, 3))
    m = X.Mesh(P, np.arange(300).reshape(-1, 3), rng.random((300, 3)), rng.random(300), np.arange(100))
    for axis, at in ((0, 0.5), (1, 0.3), (1, float(P[7, 1]))):
        c = X.split(m, axis, at)
        d = c.P[c.tri][:, :, axis] - at
        assert not ((d < -1e-9).any(1) & (d > 1e-9).any(1)).any()
        area = lambda q: np.bincount(q.part, 0.5 * np.linalg.norm(np.cross(q.P[q.tri[:, 1]] - q.P[q.tri[:, 0]], q.P[q.tri[:, 2]] - q.P[q.tri[:, 0]]), axis=1), 100)  # noqa: E731
        assert np.allclose(area(c), area(m))


def test_every_icon_draws_and_can_stand_in_a_text():
    from orrunfx.core import window_icons as W

    for k in W.ICONS:
        P, t = X.faces(W.area(k))
        assert len(t) and P.min() > -0.05 and P.max() < 1.05
    st = X.Style(X.LOOKS["modern"])
    assert X.words(st, ":heart: a").count == 3 and X.words(st, ":nothing:").count == 9


def test_odd_input_is_no_crash():
    for text in ("", " ", "\\n\\n", "[b]", "[/]", ":", "|", "漢字", "a" * 500, "{{}}", "🙂"):
        cook("window", {"items": [part("text", text=text)]}, title=text[:50])
    for rows in ("", "|", "||||", "#", ">", "---", "a|b|c\\nd", "# a | b"):
        cook("window", {"items": [part("list", rows=rows)]}, written=0.4)
    for p in ({"most": 0.0}, {"value": -5.0}, {"value": 1e9}, {"label": "", "show": "nothing"}, {"thick": 0.02}, {"least": 50.0, "most": 10.0}, {"place": "beside", "label": "x" * 80}):
        cook("window", {"items": [part("bar", **p)]})
    cook("window", {"items": [part("buttons", labels="")]})
    cook("window", {"items": []}, title="")
    with pytest.raises(GeometryError, match="padding"):
        cook("window", {"items": []}, padding=50.0)


def test_typing_is_quick():
    from orrunfx_testing import assert_fast

    held = {"items": items()}
    cook("window", held)  # (its letters are cut once)
    cook("window", held, look="sci-fi")

    times = []
    for u in (0.2, 0.5, 0.8, 0.9, 0.95):
        t = time.perf_counter()
        cook("window", held, look="sci-fi", written=u)
        times.append(time.perf_counter() - t)
    assert_fast(sorted(times)[2], 0.04, "a frame of a large window being written")


@pytest.mark.parametrize("look", X.LOOKS)
def test_a_moving_bar_is_quick(look):
    from orrunfx_testing import assert_fast

    e = Engine()
    e.new_scene()
    r = e.create_window("status", look=look)
    out = e.effect_outputs()[0]
    times = []
    for v in range(50, 59):
        e.set_node_param(name=r["nodes"]["health"], param="value", value=float(v))
        t = time.perf_counter()
        e.geometry(out, frame=1)
        times.append(time.perf_counter() - t)
    assert_fast(sorted(times)[4], 0.04, "a frame of the largest ready window with a moving bar")


def test_parts_are_taken_out():
    e = Engine()
    e.new_scene()
    r = e.create_window("status")
    e.create_node(type="box_mesh", name="mine")
    e.connect(source="mine", output="geometry", target=r["window"], input="items")
    e.take_from_window("mine")
    assert "mine" in e.scene.graph["nodes"]  # it isn't the window's own: only unwired
    stats = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "window_columns")
    inside = [x["from"] for x in e.scene.graph["links"] if x["to"] == stats]
    assert sorted(e.take_from_window(stats)["deleted"]) == sorted([stats, *inside])
    shown = {p["target"].split(".")[0] for p in e.scene.graph["nets"][r["net"]]["params"]}
    assert shown <= set(e.scene.graph["nodes"])  # their settings went with them
    e.undo()
    assert {stats, *inside} <= set(e.scene.graph["nodes"])
    for out in (e.take_from_window, e.delete_node):  # the same part can come back
        k = e.add_to_window(r["net"], "line")["node"]
        out(k)
        assert e.add_to_window(r["net"], "line")["node"] == k
    with pytest.raises(CommandError):
        e.take_from_window(r["window"])


def test_the_smallest_window_can_be_made():
    e = Engine()
    e.new_scene()
    e.create_window("status", size=0.01)
    with pytest.raises(CommandError, match="size"):
        e.create_window("status", size=0.009)


@pytest.mark.parametrize("wide", [0.05, 0.3, 2.0])
def test_many_buttons_stay_upright_and_apart(wide):
    st = X.Style(X.LOOKS["modern"])
    for n in (3, 9, 20):
        out = X.Sheets()
        b = X.ButtonsPart(st, {"labels": "|".join(["Label"] * n), "picked": 1, "size": 1.0, "colour": "main", "own": (1, 1, 1), "share": True, "wide": 6.0}, wide)
        assert b.each > 0 and n * b.each + (n - 1) * b.gap <= wide + 1e-9
        b.draw(out, 0.0, 0.0, 1.0)
        text = out.joined()["text"]
        tri = text.P[text.tri, :2]
        turn = np.cross(np.c_[tri[:, 1] - tri[:, 0], np.zeros(len(tri))], np.c_[tri[:, 2] - tri[:, 0], np.zeros(len(tri))])[:, 2]
        assert (turn > 0).mean() > 0.99  # mirrored letters would turn the other way
        assert text.P[:, 0].min() >= -1e-6 and text.P[:, 0].max() <= wide + 1e-6


def test_capitals_leave_marks_and_icons():
    assert X.capitals("a[k=0.1]b [gold]x[/gold] :heart: Act 1:rest:2 [skill]") == "A[k=0.1]B [gold]X[/gold] :heart: ACT 1:REST:2 [SKILL]"


def test_unfolding_ends_without_a_jump():
    st = X.Style(X.LOOKS["modern"])
    fr = X.Frame(1.0, 0.0, 0.05, 0.02, "round", 0.03, "line", 0.003, "line under", "Title", 1.4, 0.0, 0.01, 0.05, False)
    ends = [X.build(st, fr, [], 1.0, o, "unfold")[0]["halo"].P for o in (0.999, 1.0)]
    np.testing.assert_allclose(ends[0].max(0)[:2], ends[1].max(0)[:2], atol=1e-3)


def test_normals_turn_with_a_shape():
    box = cook("box_mesh")["geometry"]
    t = np.asarray(box.P) - np.asarray(box.P).mean(0)
    box.set_attrib("point", "N", t / np.linalg.norm(t, axis=1, keepdims=True))
    turned = cook("window", {"items": [box]}, direction=(0.0, -1.0, 0.0), width=8.0, title="", curve=60.0)["shapes"]
    P, N = np.asarray(turned.P), np.asarray(turned.read("point", "N"))
    out = P - P.mean(0)
    assert np.allclose(np.linalg.norm(N, axis=1), 1.0) and (np.einsum("ni,ni->n", out / np.linalg.norm(out, axis=1, keepdims=True), N) > 0.95).all()


def test_the_working_view_reads_colours_as_the_renders_do():
    from orrunfx.app.geo_overlay import OverlayMesh, _sheet

    g = Geometry.from_points(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float))
    g.add_prims([[0, 1, 2]])
    g.set_attrib("point", "Cd", np.array([0.2, 0.5, 1.0]))  # one number for all three
    m = OverlayMesh()
    _sheet(m, g, np.array([True]), {"opacity": 0.5}, 3)
    rgb = m.sheets[0][2]
    assert len(rgb) == 3 and (rgb[:, 0] == rgb[:, 2]).all() and rgb[2, 0] > rgb[0, 0]


@pytest.mark.parametrize("place", ["above", "beside", "inside"])
@pytest.mark.parametrize("wide", [0.3, 0.9])
def test_long_bar_texts_fit_beside_each_other(place, wide):
    for label in ("Experience", "Reputation with the Harbour Guild", "Extraordinarily long label for a bar that goes on"):
        for room in (0.2, 0.9):
            bar = part("bar", label=label, value=1340.0, most=2000.0, place=place, thick=1.4 if place == "inside" else 0.4, label_room=room)
            out = cook("window", {"items": [bar]}, width=wide, title="")
            x = np.asarray(out["text"].P)[:, 0]
            half = 0.5 * wide - 1.2 * 0.045
            assert x.min() >= -half - 1e-3 and x.max() <= half + 1e-3
            st = X.Style(X.LOOKS["modern"])
            b = X.BarPart(st, X.item(bar)["d"], 2 * half)
            assert X.words(st, label, 0.0, b.fit).wide + b.full + 0.5 * b.gap <= 2 * half
            if place == "beside":
                assert b.label + b.full + 2 * b.gap <= 0.8 * 2 * half


def test_columns_are_added_and_filled():
    e = Engine()
    e.new_scene()
    r = e.create_window("empty")
    c = e.add_to_window(r["net"], "columns")["node"]
    e.geometry(e.effect_outputs()[0], frame=1)  # empty ones are no error
    a, b = (e.add_to_window(c, "text")["node"] for _ in range(2))
    assert e.move_in_window(b, 0)["items"] == [b, a]
    assert {f"{a}.text", f"{b}.text"} <= {p["target"] for p in e.scene.graph["nets"][r["net"]]["params"]}


def test_new_windows_stand_beside_the_others():
    e = Engine()
    e.new_scene()
    at = [e.get_node(e.create_window("empty")["window"])["params"] for _ in range(3)]
    for p, q in zip(at, at[1:], strict=False):
        assert q["position"][0] - 0.5 * q["width"] > p["position"][0] + 0.5 * p["width"]


def test_a_pasted_window_is_its_own():
    from orrunfx.core import nets as N

    e = Engine()
    e.new_scene()
    r = e.create_window("choice")
    got = e.paste_nodes(e.copy_nodes(sorted(N.inside(e.scene.graph, r["net"]))))
    names = got["pasted"]
    new = names[r["nodes"]["panel_light"]]
    text = " ".join(map(str, e.scene.graph["nodes"][new]["expr"].values()))
    assert names[r["nodes"]["frame_light"]] in text


def test_marks_dates_and_times_do_not_count():
    assert X.counted("[c1]12 on 2026-12-23 at 10:45, 2 / 4", 0.5) == "[c1]6 on 2026-12-23 at 10:45, 1 / 2"


def test_a_name_with_a_dot_is_refused_in_words():
    e = Engine()
    e.new_scene()
    with pytest.raises(CommandError, match="dot"):
        e.create_window("status", name="a.b")


def test_a_list_takes_values():
    assert X.item(part("list", rows="Gold | {a:.0f}", a=5.0))["d"]["rows"] == "Gold | 5"
    with pytest.raises(GraphError, match="name"):
        part("text", text="{name}")


def test_the_parts_list_is_whole():
    from orrunfx.core.nodegraph import NODE_TYPES

    known = {k for k, t in NODE_TYPES.items() if t.category == "windows"}
    assert known == {t for t, _ in PARTS.values()} | {"window", "window_columns"}


# -- parts that show something going on ------------------------------------------------------------------------------------------------------
def running(kind, /, frame=1, **p):
    return X.item(cook(f"window_{kind}", frame=float(frame), **p)["geometry"])


def drawn(d, wide=0.8, look="amber"):
    """A part's faces, by layer, and its height."""
    p, out = X.make(X.Style(X.LOOKS[look], 0.045, halo=0.0), d, wide), X.Sheets()
    p.draw(out, 0.0, 0.0, 1.0)
    return out.joined(), p.high


SCREENS = {
    "graph": {"label": "Heart", "show": True, "grid": 3, "marks": True, "fill": True, "unit": "C"},
    "log": {"rows": "Pump | on\\n!Door 4 | a long story about a door that will not shut\\n+Air | good"},
    "drawing": {"drawing": "size 100 40\\nloop main 5 5 45 5 45 35 5 35\\nflow good -20 20 130 20\\narea gold 50 10 60 10 55 20\\ncircle bad! 70 20 25\\ndot dim@0.5 95 38 4\\nat 50 20 45\\nline main 0 0 90 0\\nat\\ntext text 80 39 3 Words that need far more room\\ntext text 5 8 1 Ab"},
    "lamps": {"rows": "##.o x!\\n+*##"},
}


@pytest.mark.parametrize("kind", SCREENS)
def test_a_running_part_stays_in_its_room(kind):
    for wide in (0.2, 0.8, 2.5):
        for frame in (0, 7, 300):
            layers, high = drawn(running(kind, frame, **SCREENS[kind]), wide)
            P = np.concatenate([m.P for m in layers.values()])
            pad = 0.26 * 0.045
            assert P[:, 0].min() >= -pad and P[:, 0].max() <= wide + pad and P[:, 1].max() <= pad and P[:, 1].min() >= -high - pad, (wide, frame)
            up = np.concatenate([np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])[:, 2] for q in (m.P[m.tri] for m in layers.values())])
            assert -up[up < 0].sum() < 0.01 * up[up > 0].sum()  # they look at the reader (a line folds a little in a tip narrower than it)


@pytest.mark.parametrize("kind", SCREENS)
def test_a_running_part_moves_and_can_be_held(kind):
    look = lambda f, **p: repr({k: (m.P.round(7).tobytes(), m.level.round(5).tobytes(), m.colour.tobytes()) for k, m in drawn(running(kind, f, **SCREENS[kind], **p))[0].items()})  # noqa: E731
    assert len({look(f) for f in (1, 9, 17, 25)}) > 1
    assert look(17) == look(17)  # any frame, always the same
    assert look(1, speed=0.0) == look(17, speed=0.0)
    from orrunfx.core.nodegraph import NODE_TYPES

    timed = NODE_TYPES[f"window_{kind}"].timed
    assert timed({"speed": 1.0}) and not timed({"speed": 0.0})


@pytest.mark.parametrize(("kind", "change"), [
    ("graph", {"value": 0.3}), ("graph", {"amount": 0.4}), ("graph", {"rate": 90.0}), *[("graph", {"signal": s}) for s in ("steady", "wave", "breath", "noise")], ("graph", {"signal": "typed", "numbers": "0 1 0.5"}), ("graph", {"drift": 9.0}),
    ("graph", {"rough": 1.0}), ("graph", {"span": 3.0}), ("graph", {"least": -2.0}), ("graph", {"most": 3.0}), ("graph", {"low": 0.4}), ("graph", {"top": 0.4}), ("graph", {"marks": False}), ("graph", {"show": False}), ("graph", {"unit": "K"}),
    ("graph", {"decimals": 2}), ("graph", {"high": 4.0}), ("graph", {"size": 0.7}), ("graph", {"thick": 2.0}), ("graph", {"grid": 0}), ("graph", {"fill": False}), ("graph", {"fade": False}), ("graph", {"colour": "gold"}), ("graph", {"shown": 0.5}), ("graph", {"label": "x"}),
    ("log", {"every": 0.3}), ("log", {"seen": 3}), ("log", {"before": 2}), ("log", {"clock": False}), ("log", {"start": 60.0}), ("log", {"size": 0.7}), ("log", {"lines": 1.4}), ("log", {"colour": "gold"}), ("log", {"shown": 0.5}), ("log", {"again": False}), ("log", {"types": False}),
    ("drawing", {"size": 0.5}), ("drawing", {"thick": 2.0}), ("drawing", {"letters": 0.5}), ("drawing", {"flow": 3.0}), ("drawing", {"blinks": 5.0}), ("drawing", {"shown": 0.5}),
    ("lamps", {"out": 0.7}), ("lamps", {"shape": 0.5}), ("lamps", {"gap": 0.5}), ("lamps", {"blinks": 5.0}), ("lamps", {"colour": "gold"}), ("lamps", {"shown": 0.5}),
])  # fmt: skip
def test_each_setting_of_a_running_part_shows(kind, change):
    def look(**p):  # (at two moments: what blinks may be alike at one)
        got = [drawn(running(kind, f, **{**SCREENS[kind], **p}))[0] for f in (20, 35)]
        return repr([(k, m.P.round(7).tobytes(), m.level.round(5).tobytes(), m.colour.tobytes()) for layers in got for k, m in layers.items()])

    assert look() != look(**change)


def test_a_graph_slides_and_every_heartbeat_is_whole():
    """What was at a moment stays as high while it moves left, and tips don't come and go with where the samples fall."""
    from orrunfx.core.window_screens import signal

    d = running("graph", 0, rate=14.0, rough=0.4, span=20.0, seed=3)["d"]
    t = np.linspace(100.0, 101.0, 50)
    assert np.array_equal(signal(d, t), signal(d, t.copy()))
    for frame in (600, 601, 602, 603):
        m = drawn(running("graph", frame, label="", rate=14.0, span=20.0, thick=0.1))[0]["text"]
        tips = m.P[:, 1] > -0.045 * 2.5 * (1.3 - 0.93) / 1.9
        x = np.sort(m.P[tips, 0])
        assert 4 <= 1 + (np.diff(x) > 0.02).sum() <= 5  # 14 a minute over 20 s


def test_a_value_out_of_its_limits_turns_bad():
    bad = X.LOOKS["amber"].bad
    for value, wrong in ((0.5, False), (2.0, True)):
        m = drawn(running("graph", signal="steady", value=value, least=0.0, most=3.0, marks=True, low=0.0, top=1.0, show=True, label=""))[0]["text"]
        assert np.allclose(m.colour, bad) == wrong


def test_a_log_is_in_order_and_ends():
    """Marks count from the clock; without Begin again nothing comes after the last line."""
    from orrunfx.core.window_screens import clock

    assert clock(3661.5) == "01:01:01"
    p = {"rows": "a\\nb\\nc", "every": 1.0, "before": 0, "again": False, "clock": False, "seen": 5, "types": False}
    n = [sum(len(m.P) for m in drawn(running("log", f, **p))[0].values()) for f in (0, 30, 60, 90, 300)]
    assert n[0] == 0 and n[1] < n[2] < n[3] == n[4]


def test_lamps_go_out_one_by_one():
    rows = {"rows": "\\n".join(["#" * 20] * 5)}
    lit = [len(drawn(running("lamps", **rows, out=v))[0].get("bars", X.Mesh(*[np.zeros((0, 3))] * 5)).P) for v in (0.0, 0.3, 0.6, 1.0)]
    assert lit[0] > lit[1] > lit[2] > lit[3] == 0
    assert 55 < 100 * lit[1] / lit[0] < 85


@pytest.mark.parametrize(("text", "says"), [("ring main 0 0 1", "line 1"), ("size 100 50\\nline blue 0 0 1 1", "line 2.*blue"), ("line main 0 0 1", "x and y"), ("dot main 0 0", "3 numbers"), ("line main 0 0 x 1", "'x'"),
                                            ("size 0 5", "above 0"), ("line", "colour"), ("line main 0 0 nan 1", "nan"), ("text main@z 1 1 1 a", "'z'")])  # fmt: skip
def test_a_drawing_says_which_line_is_wrong(text, says):
    with pytest.raises((GraphError, GeometryError), match=says):
        running("drawing", drawing=text)


def test_values_move_a_drawing():
    a, b = (drawn(running("drawing", drawing="at 50 30 {a}\\nline main -20 0 20 0", a=v, speed=0.0))[0]["text"].P for v in (0.0, 90.0))
    assert np.ptp(a[:, 0]) > 10 * np.ptp(a[:, 1]) and np.ptp(b[:, 1]) > 10 * np.ptp(b[:, 0])


def test_groups_hold_columns_and_columns_hold_groups():
    e = Engine()
    e.new_scene()
    r = e.create_window("empty", look="amber")
    cols = e.add_to_window(r["window"], "columns")["node"]
    a, b = (e.add_to_window(cols, "group", {"title": t, "frame": f})["node"] for t, f in (("Left", "line"), ("Right", "side")))
    g = e.add_to_window(a, "graph")["node"]
    lamps = e.add_to_window(b, "lamps")["node"]
    e.move_in_window(b, 0)
    out = E.parts(e.geometry(e.effect_outputs()[0], frame=5))
    assert not out.notes and sum(len(s.P) for s in out.sheets) > 1000
    assert sorted(e.take_from_window(cols)["deleted"]) == sorted([cols, a, b, g, lamps])


def test_a_monitor_is_quick():
    from orrunfx_testing import assert_fast

    e = Engine()
    e.new_scene()
    e.create_window("monitor")
    node = e.effect_outputs()[0]
    times = []
    for f in range(1, 9):
        t = time.perf_counter()
        e.geometry(node, frame=f)
        times.append(time.perf_counter() - t)
    assert_fast(sorted(times)[3], 0.3, "a frame of the ready monitor")


def keyed(kind, frame, keys, **p):
    """A running part whose settings have keys, as a scene cooks it."""
    from orrunfx.core.animation import evaluate_keys
    from orrunfx.core.nodegraph import Ctx, node_type

    t = node_type(f"window_{kind}")
    now = {**t.defaults, **p, **{k: evaluate_keys(v, frame) for k, v in keys.items()}}
    return X.item(t.cook(Ctx("n", float(frame), 24.0, keys=keys), {s.name: [] if s.multi else None for s in t.inputs}, now)["geometry"])["d"]


LINEAR = lambda *k: [[f, v, "linear"] for f, v in k]  # noqa: E731


def test_a_part_that_slows_down_stops_where_it_is():
    keys = {"speed": LINEAR((0, 1.0), (240, 1.0), (250, 0.0))}
    for kind in SCREENS:
        t = [keyed(kind, f, keys, **SCREENS[kind]).get("time") for f in (240, 245, 250, 400)]
        if kind != "lamps":  # (which only blink)
            assert t[0] == pytest.approx(10.0) and t[1] > t[0] and t[2] == pytest.approx(10.0 + 5 / 24) == t[3]
    d = [keyed("drawing", f, {"flow": LINEAR((0, 1.0), (24, 3.0))}, **SCREENS["drawing"])["flow"] for f in (24, 48)]
    assert d == pytest.approx([2.0, 5.0])


def test_a_keyed_graph_keeps_its_past():
    """What it drew for a moment stays that, whatever its settings are later."""
    from orrunfx.core import window_screens as SCR

    keys = {"rate": LINEAR((100, 60.0), (140, 150.0)), "value": LINEAR((100, 36.0), (101, 39.0)), "amount": LINEAR((110, 1.0), (140, 2.0))}
    t = np.linspace(0.5, 100 / 24, 400)
    for kind in ("heartbeat", "wave", "breath", "noise"):
        a, b = (SCR.signal(keyed("graph", f, keys, signal=kind), t) for f in (110, 190))
        assert np.abs(a - b).max() < 0.02, kind
    late = keyed("graph", 190, keys)
    assert late["past"]["value"][-1] == 39.0 and SCR.signal(late, np.array([1.0]))[0] < 38.0
    # a rate that only gets keys of its own value changes nothing
    plain, same = running("graph", 190)["d"], keyed("graph", 190, {"rate": LINEAR((0, 60.0), (9, 60.0))})
    assert same == plain
    # a wire over the keys: nobody knows its past, and it is no crash
    assert keyed("graph", 50, {"value": LINEAR((0, 1.0), (100, 2.0))}, value=1.5)["past"]


def test_speed_keys_make_a_part_run():
    e = Engine()
    e.new_scene()
    r = e.create_window("empty", title="")
    n = e.add_to_window(r["net"], "graph", {"speed": 0.0})["node"]
    time = lambda: [X.item(e.geometry(n, frame=f))["d"]["time"] for f in (1, 20, 40)]  # noqa: E731
    assert time() == [0.0] * 3
    e.set_keyframe(n, "speed", frame=1, value=1.0)
    fps = 20 / time()[1]
    assert time() == pytest.approx([1 / fps, 20 / fps, 40 / fps])


def test_a_log_begins_full_and_keeps_to_its_room():
    d = {"rows": "aa\\nbb\\ncc\\ndd", "clock": False, "seen": 3}
    assert "text" in drawn(running("log", 0, **{**d, "before": 1, "speed": 0.0}))[0]
    for f in range(0, 60):
        got, high = drawn(running("log", f, **d, before=3))
        P = got["text"].P
        assert P[:, 1].max() < 1e-6 and P[:, 1].min() > -high - 1e-6


def test_a_line_past_the_edge_keeps_its_way():
    for a in (30, 45, 80):
        P = drawn(running("drawing", 1, drawing=f"size 100 40\\nat 50 0 {a}\\nline main 0 0 90 0"))[0]["text"].P[:, :2]
        way = np.linalg.svd(P - P.mean(0))[2][0]
        assert np.degrees(np.arctan2(*np.abs(way[::-1]))) == pytest.approx(a, abs=1.0)
    from orrunfx.core.window_screens import inside

    got = inside([(-5, 5), (5, 5), (5, 20), (8, 20), (8, 5)], (10, 10), True)
    assert [len(q) for _f, q, _c in got] == [3, 3] and [round(f, 6) for f, _q, _c in got] == [5.0, 38.0]
    assert drawn(running("drawing", 1, drawing="size 100 40\\ntext main 100 20 1 Over"))[0].get("text") is None


def test_a_graph_shows_what_was_typed():
    d = running("graph", 30, signal="typed", numbers="36 37 38", show=True, marks=True, low=30.0, top=39.0, least=30.0, most=40.0)
    got = drawn(d)[0]["text"]
    assert not np.any(np.all(np.isclose(got.colour, X.LOOKS["amber"].bad), axis=1))
    many = " ".join("9" if i == 77 else "0" for i in range(200))
    P = drawn(running("graph", 200, signal="typed", numbers=many, label="", least=0.0, most=10.0, rate=60.0))[0]["text"].P
    assert P[:, 1].max() > -0.12 * 2.5 * 0.045
    for bad in ("0 nan 1", "1e400", "inf"):
        with pytest.raises(GraphError, match="too large or is none"):
            running("graph", 1, signal="typed", numbers=bad)


def test_wide_limits_stay_quick_and_whole():
    drawn(running("graph", 50, signal="noise", rate=1e5, span=1e6, rough=1.0))
    from orrunfx.core import window_screens as SCR

    for rough in (0.0, 1.0, 5.0, 10.0):
        t = np.linspace(20.0, 28.0, 8001)
        v = SCR.signal({**running("graph", 700)["d"], "rough": rough}, t) if not rough else SCR.signal({**running("graph", 700)["d"], "rough": rough}, t) - SCR.signal({**running("graph", 700)["d"], "rough": rough, "signal": "steady"}, t)
        up = (v[1:] > 0.6) & (v[:-1] <= 0.6)
        assert up.sum() == 8, rough


def test_nothing_wide_leaves_its_part():
    P = drawn(running("graph", 5, show=True, value=1234567.0, unit="long people"), 0.2)[0]["text"].P
    assert P[:, 0].min() > -1e-6
    for room in (1.0, 20.0, 50.0):
        g = cook("window_group", {"items": [part("lamps", rows="####")]}, padding=room)["geometry"]
        for m in drawn(X.item(g))[0].values():
            assert m.P[:, 0].min() > -1e-6 and m.P[:, 0].max() < 0.8 + 1e-6
