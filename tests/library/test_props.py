# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made models (docs/LIBRARY.md "Models"): the list, fetching, what is packed, and the Model node. Models are made here and
served from this computer; no test asks the makers' sites."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import re
import threading

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.interchange import gltf_io
from orrunfx.interchange import model as M
from orrunfx.library import props as P
from orrunfx.library import sources as SRC

REAL = P._catalogue


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def png(path, rgba) -> None:
    from PySide6.QtGui import QImage

    a = np.tile(np.array(rgba, np.uint8), (4, 4, 1))
    assert QImage(a.data, 4, 4, 16, QImage.Format.Format_RGBA8888).save(str(path))


def box(size=(1.0, 2.0, 3.0), at=(5.0, 5.0, 5.0)) -> M.Mesh:
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * size + at
    q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    n = np.repeat(np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]], float), 4, 0)
    return M.Mesh(c, np.full(6, 4), q.ravel(), uv=np.tile([[0, 0], [1, 0], [1, 1], [0, 1]], (6, 1)).astype(float), normals=n, material=np.zeros(6, int))


def make_crate(d) -> None:
    for k, c in (("c", (200, 100, 50, 255)), ("mr", (0, 128, 255, 255)), ("n", (128, 128, 255, 255))):
        png(d / f"{k}.png", c)
    im = lambda k: M.Image(k, str(d / f"{k}.png"))  # noqa: E731
    mat = M.Material("wood", metallic=1.0, roughness=0.5, images={"colour": im("c"), "metal_rough": im("mr"), "normal": im("n")})
    doc = M.Doc(materials=[mat])
    doc.add(M.Node("crate", data=box()))
    doc.add(M.Node("lid", data=box((1.0, 2.0, 0.5), (5.0, 5.0, 9.0))))
    gltf_io.write(doc, d / "crate.gltf")


def make_beast(d) -> None:
    turn = np.eye(4)
    turn[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]  # its upper bone goes over by 90 degrees about y
    up = np.eye(4)
    up[:3, 3] = [0, 0, 1.0]
    local = np.stack([np.stack([np.eye(4), up]), np.stack([np.eye(4), up @ turn])])
    doc = M.Doc(materials=[M.Material("fur")], frames=np.array([0.0, 24.0]), fps=24.0)
    sk = doc.add(M.Node("bones", data=M.Skeleton(["low", "high"], np.array([-1, 0]), np.stack([np.eye(4), up]), local)))
    m = box((0.2, 0.2, 2.0), (-0.1, -0.1, 0.0))
    w = np.where(m.points[:, 2:] > 1.0, [[0.0, 1.0]], [[1.0, 0.0]])
    m.skin = M.Skin(sk, np.tile([0, 1], (8, 1)), w)
    doc.add(M.Node("beast", data=m))
    gltf_io.write(doc, d / "beast.glb")


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """A site with a crate and a beast, and the list that names them."""
    d = tmp_path / "site"
    d.mkdir()
    make_crate(d)
    make_beast(d)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(d)))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def files(first: str, *more: str) -> list:
        return [[n, n, (d / n).stat().st_size, hashlib.sha256((d / n).read_bytes()).hexdigest()] for n in (first, *more)]

    of = [p.name for p in sorted(d.iterdir()) if p.name.startswith("crate") and p.suffix != ".gltf"]
    say = {"group": "Test", "what": "container", "tags": ["wood"], "by": ["Nobody"], "page": "https://example.org", "licence": "CC0", "faces": 12}
    whole = {"items": {"crate": {"name": "Crate", "files": "crate", "size": [1.0, 2.0, 4.5], **say},
                       "lid": {"name": "Lid", "files": "crate", "parts": "lid", "rest": [-90.0, 0.0, 0.0], "scale": 2.0, "size": [2.0, 1.0, 4.0], **say},
                       "beast": {"name": "Beast", "files": "beast", "clips": ["shot"], "size": [0.2, 0.2, 2.0], **say}},
             "files": {"crate": {"site": "polyhaven", "res": {"1k": files("crate.gltf", *of), "2k": files("crate.gltf", *of)}},
                       "beast": {"site": "polyhaven", "res": {"1k": files("beast.glb")}}}}  # fmt: skip
    monkeypatch.setenv("ORRUNFX_PROPS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.setattr(P, "_catalogue", lambda: whole)
    monkeypatch.setitem(P.SITES, "polyhaven", ("Test site", f"http://127.0.0.1:{server.server_port}/"))
    SRC._prop_rows.cache_clear()
    yield d
    server.shutdown()
    SRC._prop_rows.cache_clear()


# -- the list ----------------------------------------------------------------------------------------------------------------------
def test_every_model_is_free_named_sized_and_checked():
    c = REAL()
    assert len(c["items"]) >= 150
    assert len({p["name"] for p in c["items"].values()}) == len(c["items"])
    for k, p in c["items"].items():
        assert p["licence"] == "CC0" and p["by"] and p["page"].startswith("https://"), k
        assert p["what"] in P.KIND_WORDS and p["group"] and len(p["size"]) == 3 and 0.005 < max(p["size"]) < 60.0, k
        assert re.fullmatch(r"[\w-]+", k)
    assert {p["files"] for p in c["items"].values()} == set(c["files"])
    for k, f in c["files"].items():
        assert f["site"] in P.SITES and f["res"], k
        for res, files in f["res"].items():
            assert res in P.RESOLUTIONS and files[0][0].endswith((".gltf", ".glb"))
            assert all(size > 0 and re.fullmatch(r"[0-9a-f]{64}", sha) and ".." not in name for name, _tail, size, sha in files), k


# -- fetching ----------------------------------------------------------------------------------------------------------------------
def test_fetch_once_check_and_pack(shop):
    from PySide6.QtGui import QImage

    seen = []
    assert P.path("crate", "1k") is None and P.here("crate") == []
    f = P.fetch("crate", "1k", lambda d, t: seen.append((d, t)))
    assert f == P.path("crate", "1k") == P.path("lid", "1k") and P.here("lid") == ["1k"]
    assert seen[-1][0] == seen[-1][1] == P.bytes_of("crate", "1k")
    look = P.looks_of(f)["wood"]
    assert look["packed"] == ["rough", "metal"] and set(look["pictures"]) == {"colour", "normal"}
    c, n = (QImage(look["pictures"][k]).pixelColor(1, 1).getRgb() for k in ("colour", "normal"))
    assert c == (200, 100, 50, 128) and n == (128, 128, 255, 255)
    for x in shop.iterdir():
        x.unlink()
    assert P.fetch("crate", "1k") == f  # from this computer


def test_a_changed_file_is_refused_and_nothing_is_left(shop, tmp_path):
    (shop / "crate.bin").write_bytes(b"x" * (shop / "crate.bin").stat().st_size)
    with pytest.raises(P.PropError, match="Crate"):
        P.fetch("crate", "1k")
    assert list((tmp_path / "models").iterdir()) == [] and P.here("crate") == []


# -- the node ----------------------------------------------------------------------------------------------------------------------
def test_placing_is_one_step_and_stands_where_it_is_dropped(shop):
    e = Engine()
    before, n = json.dumps(e.scene.to_dict(), sort_keys=True), len(e.get_history()["undo"])
    out = e.library_place("prop:crate", [1.0, 2.0, 3.0], resolution="1k")
    assert len(e.get_history()["undo"]) == n + 1
    g = e.geometry(out["nodes"][0])
    assert np.allclose(g.P.min(0), [0.5, 1.0, 3.0]) and np.allclose(g.P.max(0), [1.5, 3.0, 7.5])
    assert g.has_attrib("prim", "look") and not g.has_attrib("prim", "file_material")
    assert "site" not in json.dumps(e.scene.to_dict())  # the scene keeps a name, not a path
    e.undo()
    assert json.dumps(e.scene.to_dict(), sort_keys=True) == before


def test_a_part_of_a_set_lies_down_at_its_true_size(shop):
    e = Engine()
    g = e.geometry(e.library_place("prop:lid", resolution="1k")["nodes"][0])
    assert len(g.prim_start) - 1 == 12 and np.allclose(g.P[np.unique(g.vertex_point)].max(0) - g.P[np.unique(g.vertex_point)].min(0), [2.0, 1.0, 4.0])
    assert abs(g.P[np.unique(g.vertex_point), 2].min()) < 1e-6


def test_a_model_that_is_not_here_says_so_and_can_be_fetched(shop):
    e = Engine()
    e.create_node("library_model", "m", params={"item": "crate", "detail": "2k"})
    with pytest.raises(CommandError, match="not on this computer"):
        e.describe_geometry("m")
    P.fetch("crate", "1k")
    assert "until 2k" in str(e.geometry("m").read("detail", "note")[0])  # the coarser one, and it says so
    assert e.library_fetch() == {"fetched": ["Crate"]} and e.library_fetch() == {"fetched": []}
    assert not e.geometry("m").has_attrib("detail", "note")
    for bad in ({"item": "nothing"}, {"item": "crate", "motion": "walk"}):
        e.set_node_param("m", "item", bad["item"])
        e.set_node_param("m", "motion", bad.get("motion", ""))
        with pytest.raises(CommandError):
            e.describe_geometry("m")


def test_bones_bend_points_and_normals_as_the_reader_does(shop):
    from orrunfx.core import model_nodes as MN

    m = MN.model(P.fetch("beast", "1k"), P.prop("beast"), "shot")
    assert m.moves and len(m.skins) == 1
    first, last = m.doc.frames[0], m.doc.frames[-1]
    for f in (first, 0.5 * (first + last), last):
        s = m.doc.at(f)
        i = next(i for i, n in enumerate(s.nodes) if isinstance(n.data, M.Mesh))
        assert np.allclose(m.at(f).P + m.low, s.world_points(i), atol=1e-6)  # a second way to the same points
    n = m.at(last).read("vertex", "N")
    up = np.asarray(m.still.read("vertex", "N"))[:, 2] > 0.9
    assert up.any() and np.allclose(n[up], [1.0, 0.0, 0.0], atol=1e-5)  # what faced up faces along x
    assert MN.loop(m.doc, 0.0) == first and np.isclose(MN.loop(m.doc, 1.25), MN.loop(m.doc, 0.25))


def test_what_only_walks_can_stand(shop):
    from orrunfx.core import model_nodes as MN

    m = MN.model(P.fetch("beast", "1k"), {**P.prop("beast"), "stand": "shot"}, "idle")
    a, b = m.at(0.0).P, m.at(m.doc.frames[-1]).P
    assert len(m.doc.frames) > 24 and np.allclose(a, b, atol=1e-9)  # it loops
    assert abs(np.ptp(a[np.unique(m.still.vertex_point), 2]) - 2.0) < 0.8  # near its first pose, not bent over


def test_the_library_lists_them(shop):
    e = Engine()
    r = next(x for x in e.library_search("crate", kind="model")["items"])
    assert r["ref"] == "prop:crate" and r["licence"] == "CC0" and r["source"] == "Test site" and not r["here"]
    P.fetch("crate", "1k")
    assert e.library_info("prop:crate")["here"]


def test_a_damaged_download_is_fetched_again(shop):
    f = P.fetch("crate", "1k")
    (f.parent / "0_colour.png").unlink()
    assert P.here("crate") == []
    assert P.fetch("crate", "1k") == f and (f.parent / "0_colour.png").exists()


def test_a_scene_says_what_it_lacks_and_one_unknown_name_stops_nothing(shop):
    e = Engine()
    for i, k in enumerate(("nonsense", "crate")):
        e.create_node("library_model", f"m{i}", {"item": k, "detail": "1k"})
    assert P.missing(e.scene.graph) == [("crate", "1k")]
    assert e.library_fetch() == {"fetched": ["Crate"], "unknown": ["nonsense"]}
    assert P.missing(e.scene.graph) == []


def test_a_saved_scene_brings_its_model_back(shop, tmp_path):
    e = Engine()
    n = e.library_place("prop:crate", position=[1.0, 2.0, 3.0], resolution="1k")["nodes"][0]
    was = e.geometry(n)
    e.save_scene(str(tmp_path / "a.orrun"))
    again = Engine()
    again.load_scene(str(tmp_path / "a.orrun"))
    now = again.geometry(n)
    assert np.allclose(now.P, was.P) and np.allclose(now.read("vertex", "N"), was.read("vertex", "N"))


def test_see_through_pictures_beside_the_file(shop, tmp_path):
    png(tmp_path / "crate_alpha.jpg", (64, 64, 64, 255))
    doc = M.Doc(materials=[M.Material("wood", images={"colour": M.Image("c", str(tmp_path / "c.png"))}), M.Material("flame", images={"colour": M.Image("c", str(tmp_path / "c.png"))})])
    png(tmp_path / "c.png", (200, 100, 50, 255))
    m = box()
    m.material = np.array([0, 0, 0, 1, 1, 1])
    doc.add(M.Node("crate", data=m))
    gltf_io.write(doc, tmp_path / "x.gltf")
    g = json.loads((tmp_path / "x.gltf").read_text())
    for x in g["materials"]:
        x["alphaMode"] = "BLEND"
    (tmp_path / "x.gltf").write_text(json.dumps(g))
    looks = P.pack(tmp_path / "x.gltf", tmp_path, {"wood": {"alpha": "crate_alpha"}, "flame": {"alpha": "bright", "glow": 6.0}})
    from PySide6.QtGui import QImage

    at = lambda k: QImage(str(tmp_path / looks[k]["pictures"]["clear"])).pixelColor(1, 1).alpha()  # noqa: E731
    assert abs(at("wood") - 64) <= 2 and abs(at("flame") - 200) <= 2
    from orrunfx.core import model_nodes as MN

    P_ = {k: {**v, "pictures": {n: str(tmp_path / p) for n, p in v["pictures"].items()}} for k, v in looks.items()}
    assert MN.surface(P_["wood"]).through is not None and MN.surface(P_["flame"]).emit is not None


@pytest.mark.parametrize(("turns", "frames", "comes_round"), [((0, 30, 60, 30), 5, True), ((0, 30, 60, 30, 0), 5, True), ((0, 5, 10, 15, 20, 25, 30, 35, 40), 9, False)])
def test_a_motion_comes_round_or_plays_once(turns, frames, comes_round):
    from orrunfx.core import model_nodes as MN
    from orrunfx.core.geo_nodes import _rotation

    local = np.tile(np.eye(4), (len(turns), 1, 1, 1))
    local[:, 0, :3, :3] = [_rotation((float(a), 0.0, 0.0)) for a in turns]
    doc = M.Doc(frames=np.arange(len(turns), dtype=float), fps=30.0)
    sk = doc.add(M.Node("bones", data=M.Skeleton(["one"], np.array([-1]), np.eye(4)[None], local)))
    assert MN.close(doc) is comes_round and len(doc.frames) == frames
    if comes_round:
        got = doc.nodes[sk].data.local
        assert np.allclose(got[-1], got[0], atol=1e-6)
    assert MN.loop(doc, 1e3, not comes_round) == (doc.frames[-1] if not comes_round else pytest.approx((1e3 * 30) % (frames - 1)))


def test_the_view_draws_no_wires_over_a_ready_made_model(shop):
    from orrunfx.app.geo_overlay import build

    e = Engine()
    e.library_place("prop:crate", resolution="1k")
    e.create_node("box_mesh", "mine", {})
    e.create_node("merge_geometry", "both", {})
    for n in (next(k for k, x in e.scene.graph["nodes"].items() if x["type"] == "library_model"), "mine"):
        e.connect(n, "geometry", "both", "geometry")
    alone = len(build(e.geometry("mine")).edges)
    assert alone and len(build(e.geometry("both")).edges) == alone
