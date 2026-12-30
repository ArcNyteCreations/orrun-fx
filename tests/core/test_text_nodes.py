# SPDX-License-Identifier: GPL-3.0-or-later
"""Text nodes, held against Blender's answers (tests/data/geometry/make_text.py, and FunctionNode* cooked one by one in 5.3.1)."""

import json
from pathlib import Path

import numpy as np
import pytest
from orrunfx_nodebench import close, cook, num

from orrunfx.core import instances as I
from orrunfx.core import letters as L
from orrunfx.core import values as V
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.geometry import Geometry, GeometryError
from orrunfx.core.nodegraph import GraphError

B = np.load(Path(__file__).parents[1] / "data" / "geometry" / "text.npz")
one = lambda v: V.constant(v)[0]  # noqa: E731
BASE, LONG = "Hello wide\nAVA to", "one two three four five six seven"


def change(text, how, **kw):
    return cook("text_change", {k: v for k, v in {"text": text, "find": kw.pop("find", None), "with": kw.pop("put", None)}.items() if v is not None}, change=how, **kw)["text"]


def test_changing_text_as_blender_does():
    assert change("hello wORLD, éa it's x-y", "upper case") == "HELLO WORLD, ÉA IT'S X-Y"
    assert change("hello wORLD, éa it's x-y", "lower case") == "hello world, éa it's x-y"
    assert change("héllo", "backwards") == "olléh"
    parts = [((0, 4), "héll"), ((3, 3), "lo "), ((-3, 2), ""), ((-5, 10), "héllo"), ((20, 3), "")]
    for (a, n), want in parts:
        assert change("héllo world", "part", start=a, length=n) == want
    assert change("aXbXc", "replace", find="X", put="--") == "a--b--c" and change("abc", "replace", find="", put="-") == "abc"
    assert change("  hi x \n", "trim") == "hi x" and change("xxhixx", "trim", find="x") == "hi"
    assert change(" xhix ", "trim", find="x", spaces=False) == " xhix " and change("  a ", "trim", ends="start") == "a "


def test_looking_in_text_as_blender_does():
    at = lambda t, k, **p: {n: one(v) for n, v in cook("text_find", {"text": t, "find": k}, **p).items()}  # noqa: E731
    assert (at("abcabcab", "ab")["first"], at("abcabcab", "ab")["count"]) == (0, 3)
    assert at("abcabcab", "ab", **{"from": "end"})["first"] == 6
    assert at("abc", "z")["first"] == 0 and at("aaaa", "aa")["count"] == 2 and at("abc", "")["count"] == 0
    got = at("héllo", "lo")
    assert (got["length"], got["starts"], got["ends"], got["has"], got["same"]) == (5, 0, 1, 1, 0)


@pytest.mark.parametrize(("text", "value", "length"), [("12.5abc", 12.5, 4), (" 3", 0, 0), ("-1e3x", -1000, 4), ("abc", 0, 0), ("1,5", 1, 1), (".5", 0.5, 2), ("+4", 0, 0), ("inf", np.inf, 3)])
def test_numbers_out_of_text(text, value, length):
    got = cook("text_number", {"text": text})
    assert (one(got["value"]), one(got["length"])) == (value, length)


@pytest.mark.parametrize(("text", "base", "value", "length"), [("ff", 16, 255, 2), ("101x", 2, 5, 3), ("-12", 10, -12, 3), ("0x1f", 16, 0, 1), ("zz", 36, 1295, 2), ("99999999999", 10, 0, 0)])
def test_whole_numbers_out_of_text(text, base, value, length):
    got = cook("text_number", {"text": text}, whole=True, base=base)
    assert (one(got["value"]), one(got["length"])) == (value, length)


def test_numbers_as_text():
    for v, d, want in ((3.14159, 2, "3.14"), (2.5, 0, "2"), (3.5, 0, "4"), (-0.001, 2, "-0.00"), (1e10, 1, "10000000000.0"), (0.1, 8, "0.10000000")):
        assert cook("text_from_number", {"value": V.const(v, "number")}, decimals=d)["text"] == want
    for v, b, n, want in ((255, 16, 0, "ff"), (5, 2, 8, "00000101"), (-7, 10, 4, "-007"), (35, 36, 0, "z"), (12, 10, 1, "12")):
        assert cook("text_from_number", {"value": V.const(float(v), "integer")}, whole=True, base=b, digits=n)["text"] == want
    with pytest.raises(GraphError, match="point to point"):
        cook("text_from_number", {"value": num("x")})


def test_tags():
    has = lambda f, t: one(cook("text_tags", {"filter": f, "tags": t})["value"])  # noqa: E731
    assert [has(f, t) for f, t in (("a", "a"), ("a", "a,b"), ("a,b", "a"), ("a, b", "a,b"), ("", "a"), ("A", "a"), ("a*", "abc"), ("a", "a/b"))] == [1, 1, 1, 1, 1, 0, 0, 0]
    assert [has(f, t) for f, t in (("a+b", "a"), ("a+b", "b,a"), ("!a", "b"), ("!a", "a"), ("c, a+!b", "a"))] == [0, 1, 1, 0, 1]


def test_filling_in():
    fill = lambda form, texts=(), **kw: cook("text_format", {**{k: V.const(float(v), "number") for k, v in kw.items()}, "texts": list(texts), "form": form})["text"]  # noqa: E731
    assert fill("Frame {a:04} of {b}, {a:.2f} m", a=12, b=240) == "Frame 0012 of 240, 12.00 m"
    assert fill("{} and {}, {{{0}}}", ["x"], a=1.5) == "1.5 and x, {1.5}"
    assert fill("{:x}|{0:>4}|{0:+}", a=255) == "ff| 255|+255"
    for bad in ("{c}", "{} {}", "{a.real}", "{", "{a!r}", "{a:9999999999}", "{a:{b}}", "{0:q}"):
        with pytest.raises(GraphError):
            fill(bad, a=1)
    assert cook("text_format", {"a": V.const(3.0, "integer")}, form="n\\t{a}")["text"] == "n\t3"


def test_lists_of_text(tmp_path):
    got = cook("text_split", {"text": "one,two,,four"})["list"]
    assert list(got.read("point", "text")) == ["one", "two", "", "four"]
    assert cook("text_join", {"texts": ["zero"], "list": got}, between="-")["text"] == "zero-one-two--four"
    item = cook("text_from_points", {"geometry": got, "index": V.const(1.0, "integer")})
    assert item["text"] == "two" and one(item["exists"]) == 1
    assert one(cook("text_from_points", {"geometry": got}, index=9)["exists"]) == 0
    assert list(cook("text_split", {"text": "abc", "at": ""})["list"].read("point", "text")) == ["a", "b", "c"]
    f = tmp_path / "a.txt"
    f.write_bytes("Hello café\r\nline two".encode())
    assert cook("text_file", file=str(f))["text"] == "Hello café\nline two" == cook("text_file", {"file": str(f)})["text"]


def test_names_of_what_a_geometry_has():
    g = Geometry.from_polys(np.eye(3), [[0, 1, 2]])
    g.set_attrib("point", "Cd", np.ones((3, 3)))
    g.set_attrib("prim", "material", np.array(["steel"], object))
    g.set_group("point", "left", np.array([True, False, False]))
    names = lambda **p: list(cook("text_names", {"geometry": g}, **p)["list"].read("point", "name"))  # noqa: E731
    assert set(names()) == {"P", "Cd", "material"} and names(on="prim") == ["material"] and names(type="text") == ["material"]
    assert names(of="groups") == ["left"] and names(of="materials") == ["steel"]
    assert "density" in list(cook("text_names", {"geometry": cook("volume_from_value", voxel=0.5)["geometry"]}, of="volume channels")["list"].read("point", "name"))


ACROSS = {"Center": "middle", "Right": "right", "Justify": "justify", "Flush": "spread"}
UP = {"Top": "top", "Middle": "middle", "Bottom Baseline": "last line", "Bottom": "bottom"}


def asked(name: str) -> tuple[str, dict]:
    """The settings here for a case of make_text.py."""
    if name.startswith("boxy"):
        return LONG, {"up": UP[name[4:]], "room": (4, 5)}
    if name.startswith("box"):
        over = {"Overflow": "overflow", "Scale To Fit": "shrink", "Truncate": "cut"}
        return LONG, {"across": ACROSS[name[3:]], "room": (4, 0)} if name[3:] in ACROSS else {"over": over[name[3:]], "room": (3, 2)}
    if name[0] in "xy":
        return BASE, {"across": ACROSS[name[1:]]} if name[0] == "x" else {"up": UP[name[1:]]}
    return BASE, {"big": {"size": 2.5}, "spaced": {"spacing": 1.5, "words": 2.0, "lines": 1.5}}.get(name, {})


@pytest.mark.parametrize("name", sorted({k.split(".")[0] for k in B.files}))
def test_letters_go_where_blender_puts_them(name):
    text, kw = asked(name)
    page = L.lay_out(L.face(), text, kerning=False, **kw)
    close(page.at, B[f"{name}.at"][:, :2], 5e-4 if kw.get("over") == "shrink" else 1e-5)
    np.testing.assert_array_equal(page.line, B[f"{name}.line"])
    seen = [not c.isspace() for c in page.letters]
    np.testing.assert_array_equal(page.word[seen], B[f"{name}.word"][seen])
    assert "".join(page.letters) + page.rest == text


def test_letters_look_like_blenders():
    box = B["plain.box"]
    for ch, want in zip(BASE, box, strict=True):
        if not ch.isspace():
            P = np.asarray(L.shape(L.face(), ch, "curves", 16, 0.0).P)
            close([*P.min(0)[:2], *P.max(0)[:2]], [want[0], want[1], want[3], want[4]], 2e-3, ch)
    g = cook("text_shape", {"text": BASE}, kerning=False, pivot="top left")["geometry"]
    close(g.read("point", "pivot"), B["pivotTop Left.pivot"][[not c.isspace() for c in BASE]], 2e-3)


def area(g):
    tris, _ = g.triangles()
    a, b, c = (np.asarray(g.P)[tris[:, k]] for k in range(3))
    return np.cross(b - a, c - a) / 2


def test_letters_have_holes_and_solid_ones_are_closed():
    flat = cook("text_shape", {"text": "o"}, make="faces")["geometry"]
    ring = L.shape(L.face(), "o", "curves", 8, 0.0)
    rings = [np.asarray(ring.P)[ring.prim_points(k)] for k in range(2)]
    sizes = [abs(np.sum(r[:, 0] * np.roll(r[:, 1], -1) - r[:, 1] * np.roll(r[:, 0], -1))) / 2 for r in rings]
    up = area(I.real(flat)).sum(0)
    assert up[2] == pytest.approx(max(sizes) - min(sizes), rel=1e-6)
    solid = I.real(cook("text_shape", {"text": "Bå&%ö"}, deep=0.25, size=2.0)["geometry"])
    tris, _ = solid.triangles()
    P = np.asarray(solid.P)
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    a, b, c = (P[tris[:, k]] for k in range(3))
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 > 0  # outward
    assert np.ptp(P[:, 2]) == pytest.approx(0.25)


def test_kerning_and_other_alphabets():
    f = L.face()
    assert f.kern("A", "V") < 0 and f.kern("H", "H") == 0
    assert L.lay_out(f, "AVA").at[-1, 0] < L.lay_out(f, "AVA", kerning=False).at[-1, 0]
    for ch in "žΩЖ":
        assert f.find(ch)[0] > 0 and f.outline(ch, 4)
    assert L.lay_out(f, "").letters == [] and I.real(cook("text_shape", {"text": ""})["geometry"]).count("point") == 0
    with pytest.raises(GeometryError, match="can't read the font"):
        cook("text_shape", font=__file__)


def test_a_word_that_is_too_long_is_cut():
    page = L.lay_out(L.face(), "extraordinary", room=(1.0, 0.0))
    assert page.line[-1] > 1 and "".join(page.letters) == "extraordinary"
    assert max(page.at[:, 0]) < 1.0


def test_rest_of_a_text():
    got = cook("text_shape", {"text": LONG}, kerning=False, width=3.0, height=2.0, over="cut")
    assert got["rest"] == "four five six seven"


def test_warning_shows_on_the_node():
    e = Engine()
    e.create_node("grid", "g")
    e.create_node("text_warning", "w", {"show": True, "message": "Too few points"})
    e.connect("g", "geometry", "w", "geometry")
    assert e.node_status()["nodes"]["w"]["note"] == "Too few points"
    assert e.node_status()["nodes"]["w"]["summary"] == "Too few points"
    e.keep_broken_edits = True
    e.set_node_param("w", "level", "error")
    assert "Too few points" in e.node_status()["nodes"]["w"]["error"]
    with pytest.raises(CommandError, match="cannot wire"):
        e.connect("g", "geometry", "w", "message")


# -- the settings of Blender's text object (tests/data/geometry/make_text_style.py) -----------------------------------------------------
STYLE = json.loads((Path(__file__).parents[1] / "data" / "geometry" / "text_style.json").read_text())


def styled(text, **kw):
    g = I.real(cook("text_shape", {"text": text}, **{"make": "faces", "font": "Rajdhani", "smooth": 12, "marks": True, **kw})["geometry"])
    P, (t, _) = np.asarray(g.P), g.triangles()
    return P.min(0), P.max(0), 0.5 * np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1).sum()


@pytest.mark.parametrize(("name", "text", "kw"), [
    ("plain", "Rag", {}), ("shear", "Rag", {"slant": 0.3}), ("thicker", "Rag", {"thicker": 0.02}), ("thinner", "Rag", {"thicker": -0.01}), ("size2 thicker", "Rag", {"thicker": 0.02, "size": 2.0}),
    ("caps", "[sc]Rag", {"small": 0.6}), ("under", "[u]Rag", {}), ("under2", "[u]Rag[/u]", {"size": 2.0, "line_at": 0.2, "line_thick": 0.1}), ("solid", "Rag", {"make": "solid", "deep": 0.2}),
    ("edge", "Rag", {"make": "solid", "deep": 0.2, "edge": 0.03, "edge_steps": 5}),
])  # fmt: skip
def test_text_settings_as_blender_does(name, text, kw):
    lo, hi, area = styled(text, **kw)
    B_ = STYLE[name]
    tol = 0.01 * kw.get("size", 1.0) * 0.5
    close(lo, B_["lo"], tol, name)
    close(hi, B_["hi"], tol, name)
    if name != "edge":  # (Blender's rounded sides cross one another in the corners, and it counts them twice)
        assert area == pytest.approx(B_["area"], rel=0.02), name


def test_marks_that_are_no_marks_stay_text():
    assert L.marked("[b]a[/] [x] [Yes] [c4]b[/c4] [k=0.2]c")[0] == "a [x] [Yes] b c"
    g = cook("text_shape", {"text": "a[c4]b[/]"}, marks=True)["geometry"]
    assert list(g.read("point", "style")) == [0, 4]
    plain = cook("text_shape", {"text": "a[c4]b[/]"})["geometry"]
    assert plain.count("point") == len("a[c4]b[/]")  # off by default: old scenes keep their brackets


def test_a_rounded_solid_is_closed():
    import manifold3d as M

    for text in ("a", "B", "%"):
        g = I.real(cook("text_shape", {"text": text}, deep=0.2, edge=0.02)["geometry"])
        t, _ = g.triangles()
        P, inv = np.unique(np.round(np.asarray(g.P), 7), axis=0, return_inverse=True)
        m = M.Manifold(M.Mesh64(P, inv.reshape(-1)[t].astype(np.uint64)))
        assert m.status() == M.Error.NoError and m.volume() > 0


def test_text_runs_along_a_curve():
    g = cook("text_shape", {"text": "round"}, size=0.2, across="left")["geometry"]
    ring = cook("curve_shape", points=200, radius=1.0)["geometry"]
    out = cook("text_along_curve", {"geometry": g, "curve": ring})["geometry"]
    mid = np.asarray(g.read("point", "pivot"), float)
    A = I.axes(out) / 0.2  # (a letter's axes are as long as it is large)
    at = np.asarray(out.P) + np.einsum("nij,nj->ni", A, mid * (1.0, 0.0, 0.0))
    close(np.linalg.norm(at[:, :2], axis=1), np.ones(len(at)), 1e-3)
    s = np.unwrap(np.arctan2(at[:, 1], at[:, 0]))
    close(np.abs(np.diff(s)), np.diff(np.asarray(g.P)[:, 0] + mid[:, 0]), 1e-3)  # as far along as they were apart
    t = np.c_[-at[:, 1], at[:, 0]] * np.sign(s[1] - s[0])
    assert (np.einsum("ni,ni->n", A[:, :2, 0], t) > 0.999).all()  # each stands along the ring
    with pytest.raises(GeometryError, match="copies"):
        cook("text_along_curve", {"geometry": ring, "curve": ring})


def test_what_does_not_fit_keeps_its_marks():
    p = {"marks": True, "over": "cut", "width": 4.0, "height": 1.0}
    src = "[b]aaa bbb [c2]ccc[k=0.2] ddd[/] eee[/] [skill]"
    out = cook("text_shape", {"text": src}, **p)
    letters, how = L.marked(src)
    n = len(L.marked(out["rest"])[0])
    assert 0 < n < len(letters) and L.marked(out["rest"]) == (letters[-n:], how[-n:])


def test_an_underline_has_no_holes_in_stretched_lines():
    g = cook("text_shape", {"text": "[u]aa bb cc dddddd eeee[/]"}, marks=True, width=3.2, across="justify")["geometry"]
    n = np.asarray(g.read("point", "instance"))
    under = n == n.max()
    line, x, wide = np.asarray(g.read("point", "line"))[under], np.asarray(g.P)[under, 0], I.axes(g)[under][:, 0, 0]
    assert (line == 0).sum() > 3
    for k in np.unique(line):
        a, b = x[line == k], (x + wide)[line == k]
        close(b[:-1], a[1:], 1e-6)


def test_bold_letters_are_as_large_as_the_bold_font_makes_them():
    a = I.real(cook("text_shape", {"text": "[b]Rag[/]"}, marks=True, font="Rajdhani")["geometry"])
    b = I.real(cook("text_shape", {"text": "Rag"}, font="Rajdhani Bold")["geometry"])
    close(np.asarray(a.P).max(0), np.asarray(b.P).max(0), 1e-6)  # (as in Blender, which sizes every font by its own box)


def test_a_font_is_read_by_several_threads_at_once():
    """fontTools reads tables late, and a second thread found them half read: 'classDefs' missing (UI stress seed 48301, 2026-12-29)."""
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    text = "AVATo Wave, LTYPE"
    was = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for name in ("Inter", "Cinzel", "EB Garamond", "Rajdhani") * 3:
            f, start = L.Face(L.own_files(name)), Barrier(6)

            def read(_, f=f, start=start):
                start.wait()
                return [f.kern(a, b) for a, b in zip(text, text[1:], strict=False)], [f.width(c) for c in text], [len(f.outline(c, 4)) for c in text]

            with ThreadPoolExecutor(6) as pool:
                got = list(pool.map(read, range(6)))
            assert all(g == got[0] for g in got)
    finally:
        sys.setswitchinterval(was)
