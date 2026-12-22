# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint as nodes (docs/plans/painter-2.md, gates N1 to N3): every layer, folder, mask, generator and texture is a node,
the paint commands edit those nodes, and an older scene's layer data paints as it did and turns into nodes."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.nodegraph import NODE_TYPES
from orrunfx.paint import graph as PG
from orrunfx.paint.smart import builtin_names, material_layers

SCENE = Path(__file__).resolve().parents[1] / "data" / "scenes" / "format21-field-paint-v1.orrun"
EMPTY = {"enabled": True, "opacity": 1.0, "painted": {}, "alpha": {}, "masks": [], "meta": {}, "blend": {}, "values": None,
         "op": "multiply", "lo": 0.0, "hi": 1.0, "contrast": 0.0, "invert": False, "frames": "", "layers": [], "strokes": []}


def _engine(old=False):
    e = Engine()
    e.create_node("field_box", "crate", {"size": [0.1, 0.08, 0.06]})
    if old:  # the same edits kept as data, as version 1 did
        n = e.paint_add_layer("crate", {"name": "first", "channels": {"roughness": {"value": 0.5}}})["node"]
        e.paint_remove_layer("crate", 0)
        g = e.scene.graph["nodes"][n]
        g["version"] = 1
    return e


def _full(v):
    """A stack with every default written out, for comparing what is said two ways."""
    from splatchar.paint.noise import groove_spec

    from orrunfx.paint.generators import settings

    if isinstance(v, list):
        return [_full(x) for x in v]
    if not isinstance(v, dict):
        return round(float(v), 9) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    v = {k: x for k, x in v.items() if not (k in EMPTY and x == EMPTY[k])}
    if v.get("kind") == "generator":
        v["params"] = {"type": v["params"]["type"], **settings(v["params"])}
        v["params"] = {k: x for k, x in v["params"].items() if x is not None}
    if v.get("kind") == "fill":
        del v["kind"]
    if v.get("kind") in ("noise", "curvature", "ao", "facing"):
        d = {"noise": {"scale": 0.05, "octaves": 4, "roughness": 0.5, "seed": 0}, "curvature": {"side": "convex"},
             "ao": {"occluded": True}, "facing": {"direction": [0, 0, 1], "power": 1.0}}[v["kind"]]
        v["params"] = {**d, **v.get("params", {})}
    if v.get("kind") == "region":
        v["params"] = {"falloff": 0.0, **v["params"]}
    if v.get("kind") == "height":
        v["params"] = {"axis": [0, 0, 1], **v.get("params", {})}
    if isinstance(v.get("noise"), dict):
        v["noise"] = {"scale": 0.05, "octaves": 4, "roughness": 0.5, "seed": 0, **v["noise"]}
    if isinstance(v.get("bump"), dict):
        v["bump"] = {"scale": 0.01, "octaves": 3, "strength": 0.3, "seed": 0, **v["bump"]}
    if isinstance(v.get("grooves"), dict):
        v["grooves"] = {k: np.asarray(x).tolist() for k, x in groove_spec(v["grooves"]).items()}
        v = {"strength": 0.1, **v}
    return {k: _full(x) for k, x in v.items()}


def _same(a, b):
    a, b = _full(PG.plain(a)), _full(PG.plain(b))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _upstream(e, host):
    return PG._Reader(e.scene.graph).upstream(host)


@pytest.mark.parametrize("name", builtin_names())
def test_a_smart_material_is_nodes_and_says_the_same(name):
    e = _engine()
    host = e.paint_smart_material("crate", name)["node"]
    want = copy.deepcopy(material_layers(name))
    for d in want:
        d.setdefault("meta", {})["smart"] = name
    got = e.paint_layers("crate")["layers"]
    _same(got, want)
    kinds = {e.scene.graph["nodes"][k]["type"] for k in _upstream(e, host)}
    assert "paint_fill" in kinds and not {"tex_data", "mask_data"} & kinds  # real settings, not data
    assert e.scene.graph["nodes"][host]["params"]["stack"] == "[]"


MASKS = [{"kind": "generator", "params": {"type": "dirt", "amount": 0.7}}, {"kind": "generator", "params": {"type": "edge_wear"}, "invert": True},
         {"kind": "noise", "params": {"scale": 0.02, "seed": 4}, "lo": 0.3, "op": "max"}, {"kind": "height", "params": {"start": 0.0, "end": 0.02}},
         {"kind": "region", "params": {"min": [0, 0, 0], "max": [1, 0.5, 0.25]}}, {"kind": "region", "params": {"center": [0, 0, 0], "radius": 0.03}},
         {"kind": "constant", "params": {"value": 0.4}, "opacity": 0.5}, {"kind": "strokes", "params": {"dabs": [[0, 0, 0, 0.01, 0.5, 1.0]]}},
         {"kind": "feature", "params": {"name": "crate.+z", "width": 0.004}}]
SOURCES = [("roughness", {"value": 0.3}), ("albedo", {"value": [0.9, 0.1, 0.2]}), ("albedo", {"value": 0.25}),
           ("height", {"noise": {"scale": 0.01}, "lo": -0.5, "hi": 0.5}), ("normal", {"bump": {"scale": 0.004}}),
           ("metal", {"grooves": {"pattern": "milled", "pitch": 0.002}, "lo": 0.2, "hi": 0.9}),
           ("emission", {"text": {"text": "07", "origin": [0, 0, 0], "u": [0.1, 0, 0], "v": [0, 0, 0.05]}, "strength": 3.0})]


def _step(r, stack_len):
    """One random paint command, as (name, args): the same on both engines."""
    i = int(r.integers(max(stack_len, 1)))
    ch, src = SOURCES[int(r.integers(len(SOURCES)))]
    k = int(r.integers(14))
    if stack_len == 0 or k == 0:
        return "paint_add_layer", ({"name": f"L{r.integers(99)}", "channels": {ch: src}},)
    if k == 1:
        return "paint_add_mask", (i, MASKS[int(r.integers(len(MASKS)))])
    if k == 2:
        return "paint_move_layer", (i, int(r.integers(stack_len)))
    if k == 3 and stack_len > 2:
        return "paint_remove_layer", (i,)
    if k == 4:
        return "paint_set_layer", (i, {"opacity": round(float(r.random()), 3), "name": "renamed", "enabled": bool(r.random() > 0.3)})
    if k == 5:
        return "paint_add_folder", ("Group", [i])
    if k == 6:
        return "paint_smart_material", (["rust", "chipped_paint", "leather"][int(r.integers(3))],)
    if k == 7:
        return "paint_stroke", ([[0.05, -0.02, 0.0], [0.05, 0.02, 0.01]], 0.01, [0.9, 0.2, 0.1])
    if k == 8:
        return "paint_add_filter", (["blur", "warp", "hue"][int(r.integers(3))],)
    if k == 9:
        return "paint_add_filter", ("levels", {"gamma": 2.0}, None, 1.0, -1, i)
    if k == 10:
        return "paint_path", ([[0.05, -0.02, 0.0], [0.05, 0.02, 0.01]], 0.004, [0.1, 0.2, 0.9])
    if k == 11:
        return "paint_fill_region", ([0.05, 0.0, 0.0], "", "flat", 20.0, [0.4, 0.4, 0.1])
    if k == 12:
        return "paint_duplicate_layer", (i,)
    return "paint_set_mask", (i, 0, {"opacity": 0.5, "invert": True})


@pytest.mark.parametrize("seed", range(6))
def test_n2_random_edits_say_the_same_as_nodes_and_as_data(seed):
    """Every command does to the nodes what it does to the layer data; undo and redo bring the nodes back."""
    r = np.random.default_rng(seed)
    a, b = _engine(), _engine(old=True)
    for _ in range(30):
        n = len(a.paint_layers("crate")["layers"])
        name, args = _step(r, n)
        errs = []
        for e in (a, b):
            try:
                getattr(e, name)("crate", *copy.deepcopy(args))
                errs.append(None)
            except CommandError as x:
                errs.append(str(x))
        assert errs[0] == errs[1]
        _same(a.paint_layers("crate")["layers"], b.paint_layers("crate")["layers"])
        if errs[0] is None and r.random() < 0.3:
            now = json.dumps(a.scene.graph, sort_keys=True)
            a.undo()
            a.redo()
            assert json.dumps(a.scene.graph, sort_keys=True) == now
    host = a.paint_layers("crate")["node"]
    paint = {k for k, x in a.scene.graph["nodes"].items() if NODE_TYPES[x["type"]].category == "paint"}
    assert paint == _upstream(a, host)  # nothing left behind
    nets = {a.scene.graph["nodes"][k]["net"] for k in paint}
    assert len(nets) <= 1  # one subnet holds them


def test_n2_an_edit_of_a_node_shows_in_the_layers_and_stays_through_other_edits():
    e = _engine()
    e.paint_smart_material("crate", "rust")
    ly = e.paint_layers("crate")["layers"][0]
    tex = ly["channels"]["albedo"]["node"]
    e.set_node_param(ly["node"], "opacity", 0.25)
    e.set_node_param(tex, "scale", 0.07)
    e.create_node("tex_ramp", "ramp", {"low": [0.1, 0.0, 0.0]})
    e.connect(tex, "texture", "ramp", "a")
    e.connect("ramp", "texture", ly["node"], "albedo")
    got = e.paint_layers("crate")["layers"][0]
    assert got["opacity"] == 0.25 and got["channels"]["albedo"]["tex"]["a"]["noise"]["scale"] == 0.07
    before = {k: json.dumps(e.scene.graph["nodes"][k]) for k in (tex, "ramp", ly["node"])}
    e.paint_add_layer("crate", {"name": "top", "channels": {"roughness": {"value": 0.1}}})  # what isn't edited isn't touched
    assert {k: json.dumps(e.scene.graph["nodes"][k]) for k in before} == before
    e.paint_remove_layer("crate", 0)
    assert "ramp" not in e.scene.graph["nodes"] and tex not in e.scene.graph["nodes"]


@pytest.mark.parametrize("seed", range(4))
def test_n2_random_edits_of_nodes_show_in_the_layers(seed):
    """The other way round: settings changed on the nodes are what paint_layers says and what a next command keeps."""
    r = np.random.default_rng(seed)
    e = _engine()
    e.paint_smart_material("crate", "rust")
    e.paint_add_filter("crate", "blur")
    e.paint_path("crate", [[0.05, -0.02, 0.0], [0.05, 0.02, 0.01]], 0.004, [0.1, 0.2, 0.9])
    for _ in range(12):
        items = e.paint_layers("crate")["layers"]
        ly = items[int(r.integers(len(items)))]
        what = ["opacity", "bypass", "name", "mask"][int(r.integers(4))]
        if what == "opacity":
            v = round(float(r.random()), 3)
            e.set_node_param(ly["node"], "opacity", v)
            want = {**ly, "opacity": v}
        elif what == "bypass":
            on = bool(r.random() < 0.5)
            e.set_node_flag(ly["node"], "bypass", on)
            want = {**ly, "enabled": not on}
        elif what == "name":
            e.set_node_param(ly["node"], "name", f"n{r.integers(99)}")
            want = {**ly, "name": e.scene.graph["nodes"][ly["node"]]["params"]["name"]}
        elif ly.get("masks"):
            m = ly["masks"][0]
            e.set_node_flag(m["node"], "bypass", True)
            want = {**ly, "masks": [{**m, "enabled": False}, *ly["masks"][1:]]}
        else:
            continue
        i = next(k for k, x in enumerate(items) if x["node"] == ly["node"])
        _same([e.paint_layers("crate")["layers"][i]], [want])
        e.paint_add_layer("crate", {"name": "top", "channels": {"roughness": {"value": 0.1}}})
        _same([e.paint_layers("crate")["layers"][i]], [want])
        e.undo()


def test_a_filter_on_no_channel_stays_and_does_nothing(vk):
    e = _engine()
    n = e.paint_smart_material("crate", "rust")["node"]
    was = _texels(e, n)
    e.paint_add_filter("crate", "blur")
    f = e.paint_layers("crate")["layers"][-1]["node"]
    for c in ("albedo", "roughness", "metal"):
        e.set_node_param(f, f"on_{c}", False)
    e.paint_set_layer("crate", 0, {"name": "same"})
    assert e.paint_layers("crate")["layers"][-1]["node"] == f
    now = _texels(e, n)
    assert all(np.array_equal(now[k], was[k]) for k in was)
    with pytest.raises(CommandError, match="disconnect"):
        e.set_node_flag(e.paint_layers("crate")["layers"][0]["channels"]["albedo"]["node"], "bypass", True)


def test_layers_shared_by_two_objects_change_on_one_only():
    e = _engine()
    a = e.paint_smart_material("crate", "rust")["node"]
    e.create_node("field_sphere", "ball", {"radius": 0.05})
    b = e.paint_add_layer("ball", {"name": "own", "channels": {"roughness": {"value": 0.1}}})["node"]
    top = e.paint_layers("crate")["layers"][-1]["node"]
    e.connect(top, "layers", b, "layers")
    first = copy.deepcopy(e.paint_layers("crate")["layers"])
    e.paint_add_layer("ball", {"name": "over", "channels": {"roughness": {"value": 0.2}}})
    assert e.paint_layers("ball")["layers"][-2]["node"] == top, "paint on top leaves the layers shared"
    e.paint_remove_layer("ball", 0)
    _same(e.paint_layers("crate")["layers"], first)
    _same(e.paint_layers("ball")["layers"][:-1], first[1:])
    assert not _upstream(e, a) & _upstream(e, b)
    e.undo()
    _same(e.paint_layers("ball")["layers"][:-1], first)


def test_a_copied_layer_gets_nodes_of_its_own_when_it_changes():
    e = _engine()
    e.paint_smart_material("crate", "rust")
    ly = e.paint_layers("crate")["layers"][0]
    e.paint_add_layer("crate", copy.deepcopy(ly))
    a, b = e.paint_layers("crate")["layers"]
    assert a["node"] != b["node"]
    e.paint_set_mask("crate", 1, 0, {"opacity": 0.3})
    a, b = e.paint_layers("crate")["layers"]
    assert a["masks"][0].get("opacity", 1.0) == 1.0 and b["masks"][0]["opacity"] == 0.3


@pytest.fixture(scope="module")
def vk():
    pytest.importorskip("slangpy")
    from orrunfx.paint.gpu import gpu

    try:
        return gpu()
    except Exception as e:  # noqa: BLE001 - no Vulkan device at all
        pytest.skip(str(e))


def _texels(e, node):
    from orrunfx.core.import_nodes import textured_parts

    st = textured_parts(e.field(node))[0][0]
    return {k: np.asarray(v).copy() for k, v in st.levels[0].tiles.items()}


def test_n1_n3_an_old_scene_paints_as_it_did_and_its_nodes_paint_the_same_texels(vk):
    from orrunfx.paint import node as PN

    e = Engine()
    e.load_scene(str(SCENE))
    assert e.scene.graph["nodes"]["crate_paint"].get("version", 1) == 1
    e.set_node_param("crate_paint", "resolution", 64)
    want = _texels(e, "crate_paint")
    stack = e.paint_layers("crate")["layers"]
    made = e.paint_to_nodes("crate")
    assert made["layers"] == len(stack) and len(made["nodes"]) > len(stack)
    _same(e.paint_layers("crate")["layers"], stack)
    PN._DONE.clear()
    got = _texels(e, "crate_paint")
    assert got.keys() == want.keys() and "colour" in want
    assert all(np.array_equal(got[k], want[k]) for k in want)
    e.undo()
    assert e.scene.graph["nodes"]["crate_paint"].get("version", 1) == 1
    assert not made["nodes"][0] in e.scene.graph["nodes"]




@pytest.fixture(scope="module")
def samples(vk):
    from orrunfx.paint.surface import BrickSamples, ensure_layout
    from orrunfx.unified.bricks import BrickStore

    class Ball:
        def bounds(self):
            return np.full(3, -0.06), np.full(3, 0.06)

        def distance(self, p):
            return np.linalg.norm(p, axis=1) - 0.05

        def gradient(self, p):
            return p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)

        def lipschitz(self):
            return 1.0

    st = BrickStore.from_distance(Ball().distance, Ball().bounds(), 0.004)
    ensure_layout(st, Ball())
    return BrickSamples([(st, np.eye(3, 4))])


def _tex(samples, spec, ch="emission"):
    from splatchar.paint.layers import Layer

    from orrunfx.paint.stack import evaluate

    return evaluate(samples, [Layer(channels={ch: spec}, blend={ch: "normal"})])[ch]


def _noise(p, scale, seed=0, octaves=4):
    from splatchar.paint.noise import fbm

    return fbm(p, scale, octaves, 0.5, seed)


def test_n3_an_old_scene_paints_what_it_did_before_paint_was_nodes(vk):
    """Texels written by the code that shipped the version 1 painter (main at 03d17515 and after), 4096 of them."""
    from orrunfx.core.import_nodes import textured_parts
    from orrunfx.paint.surface import BrickSamples

    e = Engine()
    e.load_scene(str(SCENE))
    e.set_node_param("crate_paint", "resolution", 64)
    s = BrickSamples([(textured_parts(e.field("crate_paint"))[0][0], np.eye(3, 4))])
    with np.load(SCENE.with_suffix(".texels.npz")) as was:
        assert len(s) == int(was["n"])
        for k in ("albedo", "roughness"):
            assert np.abs(s.base()[k][was["pick"]] - was[k]).max() < 0.004, k


def test_n1_texture_nodes_match_their_numpy_reference(samples):
    P, n = samples.positions, len(samples)
    N = {"noise": {"scale": 0.05, "seed": 3}}
    x = _noise(P, 0.05, 3)
    want = {
        "levels": np.clip((x - 0.2) / 0.6, 0, 1) ** (1 / 2.0) * 0.5 + 0.1,
        "math": x * 0.5,
        "blend": x + 0.25 * (x * 0.4 - x),
    }
    specs = {
        "levels": {"op": "levels", "a": N, "in_low": 0.2, "in_high": 0.8, "gamma": 2.0, "out_low": 0.1, "out_high": 0.6},
        "math": {"op": "math", "do": "multiply", "a": N, "b": {"value": 0.5}},
        "blend": {"op": "blend", "mode": "multiply", "factor": {"value": 0.25}, "a": N, "b": {"value": 0.4}},
    }
    for k, t in specs.items():
        got = _tex(samples, {"tex": t})
        assert got.shape == (n, 3) and np.abs(got - want[k][:, None]).max() < 2e-4, k
    ramp = _tex(samples, {"tex": {"op": "ramp", "a": N, "at": 0.5, "low": [1, 0, 0], "middle": [0, 1, 0], "high": [0, 0, 1]}})
    assert np.abs(ramp[:, 0] - np.clip(1 - 2 * x, 0, 1)).max() < 4e-4 and np.abs(ramp[:, 2] - np.clip(2 * x - 1, 0, 1)).max() < 4e-4
    off = np.stack([_noise(P, 0.03, 5 + 13 * k, 2) for k in range(3)], 1)
    warp = _tex(samples, {"tex": {"op": "warp", "a": N, "amount": 0.01, "scale": 0.03, "octaves": 2, "seed": 5}})
    assert np.abs(warp[:, 0] - _noise(P + 0.01 * (2 * off - 1), 0.05, 3)).max() < 1e-3
    grey = _tex(samples, {"tex": {"op": "hue", "a": {"value": [0.4, 0.2, 0.1]}, "hue": 0.0, "saturation": 0.0, "brightness": 2.0}})
    assert np.abs(grey - grey[:, :1]).max() < 1e-6  # no colour left, twice as bright
    turned = _tex(samples, {"tex": {"op": "hue", "a": {"value": [0.4, 0.2, 0.1]}, "hue": 360.0, "saturation": 1.0, "brightness": 1.0}})
    assert np.abs(turned - [0.4, 0.2, 0.1]).max() < 1e-6
    for kind in ("distance", "edges", "cells"):
        c = _tex(samples, {"tex": {"op": "cells", "scale": 0.02, "kind": kind, "random": 1.0, "seed": 1}})[:, 0]
        assert 0 <= c.min() < 0.1 and 0.4 < c.max() <= 1.0
    m = _tex(samples, {"tex": {"op": "mask", "masks": [{"kind": "height", "params": {"start": -0.05, "end": 0.05}}]}})
    assert np.abs(m[:, 0] - np.clip((P[:, 2] + 0.05) / 0.1, 0, 1)).max() < 1e-5


def test_a_texture_drives_a_mask(samples):
    from splatchar.paint.layers import Layer, Mask

    from orrunfx.paint.stack import evaluate

    mask = Mask("texture", {"source": {"noise": {"scale": 0.05, "seed": 3}, "lo": 0.0, "hi": 1.0}})
    got = evaluate(samples, [Layer(channels={"height": {"value": 1.0}}, masks=[mask])])["height"]
    assert np.abs(got - _noise(samples.positions, 0.05, 3)).max() < 2e-4


@pytest.mark.parametrize("name", [k for k, t in NODE_TYPES.items() if t.category == "paint"])
def test_every_paint_node_cooks_wired_into_a_field(name, vk):
    e = _engine()
    host = e.paint_add_layer("crate", {"name": "base", "channels": {"roughness": {"value": 0.5}}})["node"]
    e.set_node_param(host, "resolution", 32)
    base = e.paint_layers("crate")["layers"][0]["node"]
    t = NODE_TYPES[name]
    e.create_node(name, "it", {"name": "crate"} if name in ("mask_feature_id", "mask_feature") else {})
    if t.outputs[0].type == "layers":
        e.connect(base, "layers", "it", "layers")
        e.connect("it", "layers", host, "layers")
    else:
        ch = "mask" if t.outputs[0].type == "mask" else "normal" if name == "tex_bump" else "roughness"
        e.connect("it", t.outputs[0].type, base, ch)
    assert _texels(e, host)
    before = e.paint_layers("crate")["layers"]
    e.paint_set_layer("crate", 0, {"opacity": 0.5})
    assert "it" in e.scene.graph["nodes"]
    before[0]["opacity"] = 0.5
    _same(e.paint_layers("crate")["layers"], before)


def test_a_copied_object_keeps_its_paint():
    e = _engine()
    e.paint_smart_material("crate", "rust")
    e.paint_path("crate", [[0.05, -0.02, 0.0], [0.05, 0.02, 0.01]], 0.004, [0.1, 0.2, 0.9])
    host = e.paint_layers("crate")["node"]
    got = e.paste_nodes(e.copy_nodes(["crate", host]))["pasted"]
    a, b = e.paint_layers("crate")["layers"], e.paint_layers(got[host])["layers"]
    assert len(b) == len(a) > 1
    _same(a, b)
    ours, theirs = _upstream(e, host), _upstream(e, got[host])
    assert not ours & theirs
    nets = {e.scene.graph["nodes"][k].get("net") for k in theirs}
    assert len(nets) == 1 and None not in nets and nets != {e.scene.graph["nodes"][k]["net"] for k in ours}
    e.paint_set_layer(got[host], -1, {"opacity": 0.25})  # a copy: the first object's paint stays
    assert e.paint_layers("crate")["layers"][-1].get("opacity", 1.0) == 1.0
