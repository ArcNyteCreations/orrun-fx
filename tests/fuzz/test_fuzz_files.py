# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuzz scene files and cache export.

Damaged files (flipped bytes, truncation, hand edits, hostile JSON) must be
refused with a clear CommandError and leave the open scene untouched. Cache
export must write a USD file that USD itself opens, whatever the object names.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from orrunfx_strategies import assert_scene_valid, garbage

from orrunfx_testing import examples
from orrunfx.core.commands import CommandError, Engine, InternalError
from orrunfx.core.cache import CacheRecorder
from orrunfx.scene.presets import fluid_tank_gate
from orrunfx.scene.scene import RigidBox, Scene

GOOD = json.dumps(fluid_tank_gate(spacing=0.1).to_dict(), indent=2).encode()


def _load_bytes(raw: bytes) -> Engine:
    e = Engine()
    e.new_scene("dam_break", spacing=0.1)
    before, history = e.scene.to_dict(), e.get_history()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "scene.json"
        p.write_bytes(raw)
        try:
            e.load_scene(str(p))
        except InternalError:
            raise
        except CommandError as err:
            assert str(err)
            assert e.scene.to_dict() == before and e.get_history() == history
    assert_scene_valid(e)
    return e


@settings(max_examples=examples(300))
@given(st.data())
def test_damaged_bytes(data):
    raw = bytearray(GOOD)
    for _ in range(data.draw(st.integers(1, 8))):
        op = data.draw(st.sampled_from(["flip", "cut", "insert", "delete"]))
        i = data.draw(st.integers(0, max(0, len(raw) - 1)))
        if op == "flip" and raw:
            raw[i] ^= 1 << data.draw(st.integers(0, 7))
        elif op == "cut":
            del raw[i:]
        elif op == "insert":
            raw[i:i] = data.draw(st.binary(min_size=1, max_size=8))
        elif op == "delete":
            del raw[i : i + data.draw(st.integers(1, 16))]
    _load_bytes(bytes(raw))


def _paths(node, prefix=()):
    yield prefix
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _paths(v, (*prefix, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _paths(v, (*prefix, i))


@settings(max_examples=examples(300))
@given(st.data())
def test_hand_edited_json(data):
    """Replace any value anywhere in a valid scene with something else."""
    doc = json.loads(GOOD)
    paths = [p for p in _paths(doc) if p]
    for _ in range(data.draw(st.integers(1, 3))):
        path = data.draw(st.sampled_from(paths))
        node = doc
        try:
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = data.draw(garbage)
        except (KeyError, IndexError, TypeError):
            continue  # an earlier edit removed this path
    raw = json.dumps(doc, allow_nan=True).encode()
    _load_bytes(raw)


@pytest.mark.parametrize("raw", [
    b"", b"null", b"[]", b"42", b'"scene"', b"{}", b"\xff\xfe\x00", b"[" * 100_000, b'{"a":' * 50_000,
    b'{"settings": {"fps": NaN}}', b'{"settings": {"fps": Infinity}}', b'{"rigid_boxes": "abc"}',
    b'{"rigid_boxes": [{"name": "a", "position": [0,0,0], "half_extents": [1,1,1], "solver": "cloth"}]}',
    b'{"fluids": [{"name": "w", "lo": [0,0,0], "hi": [100,100,100], "spacing": 0.005}]}',
    b'{"coupling": [{"source": "rigid", "target": "rigid", "mode": "lagged"}]}',
    b'{"markers": [{"frame": -1, "name": "", "note": ""}]}',
    # hand-edited fluid emit rows (issues 301, 310): text, null, short rows, NaN, a dict
    b'{"fluids": [{"name": "w", "lo": [0,0,0], "hi": [1,1,1], "spacing": 0.1, "emit": "abc"}]}',
    b'{"fluids": [{"name": "w", "lo": [0,0,0], "hi": [1,1,1], "spacing": 0.1, "emit": null}]}',
    b'{"fluids": [{"name": "w", "lo": [0,0,0], "hi": [1,1,1], "spacing": 0.1, "emit": [[0, 0, 0]]}]}',
    b'{"fluids": [{"name": "w", "lo": [0,0,0], "hi": [1,1,1], "spacing": 0.1, "emit": [[0,0,0,0,NaN]]}]}',
    b'{"fluids": [{"name": "w", "lo": [0,0,0], "hi": [1,1,1], "spacing": 0.1, "emit": {"t": 0}}]}',
    # characters that are not a list
    b'{"characters": 1}', b'{"characters": "abc"}', b'{"characters": {"a": 1}}',
    # settings.sleep is true or false (issue 266)
    b'{"settings": {"sleep": Infinity}}', b'{"settings": {"sleep": "yes"}}', b'{"settings": {"sleep": 1}}',
    b'{"settings": {"repeatable": Infinity}}', b'{"settings": {"repeatable": NaN}}',
    # gas_domains that is not a list (found at ORRUNFX_FUZZ_SCALE=100)
    b'{"gas_domains": true}', b'{"gas_domains": 1}', b'{"gas_domains": "abc"}', b'{"gas_domains": {"a": 1}}',
])  # fmt: skip
def test_hostile_files(raw):
    _load_bytes(raw)


def test_every_setting_refuses_what_it_is_not():
    """Any setting set to infinity, NaN, a list or an object: refused, or read as something that saves."""
    for key in json.loads(GOOD)["settings"]:
        for bad in (float("inf"), float("nan"), [1], {}, "x"):
            d = json.loads(GOOD)
            d["settings"][key] = bad
            _load_bytes(json.dumps(d).encode())
    e = Engine()
    for key, bad in (("repeatable", 1), ("sleep", "yes")):
        with pytest.raises(CommandError):
            e.set_settings(**{key: bad})


def test_every_part_of_a_file_refuses_what_it_is_not():
    """A reader meets a number, text or an object where a list belongs: the file is refused or read, no crash."""
    good = json.loads(GOOD)
    assert "format" not in good  # (a hand-written file)
    for key in good:
        for bad in (1, "x", {"a": 1}, [1]):
            _load_bytes(json.dumps({**good, key: bad}).encode())
    for nodes in (1, "x", [1], {"a": 1}):
        _load_bytes(json.dumps({**good, "graph": {"nodes": nodes}}).encode())


def test_missing_or_odd_paths(tmp_path, monkeypatch):
    e = Engine()
    for bad in [str(tmp_path / "nope.json"), str(tmp_path), "", "a\x00b", 42, None]:
        with pytest.raises(CommandError) as err:
            e.load_scene(bad)
        assert not isinstance(err.value, InternalError)
    with pytest.raises(CommandError):
        e.save_scene(str(tmp_path))  # a folder, not a file
    monkeypatch.setattr("orrunfx.core.commands.MAX_SCENE_BYTES", 1024 * 1024)
    big = tmp_path / "big.json"
    with open(big, "wb") as f:
        f.truncate(1024 * 1024 + 1)  # sparse: no disk used
    with pytest.raises(CommandError, match="larger than"):
        e.load_scene(str(big))


def test_a_scene_over_64_mb_opens(tmp_path):
    """Such a scene saved without a word and was then refused: the work was lost."""
    e = Engine()
    path = tmp_path / "long.orrun"
    e.save_scene(str(path))
    with open(path, "ab") as f:
        f.write(b" " * (65 * 1024 * 1024))  # blanks after the scene: size only, quick to read
    Engine().load_scene(str(path))


# -- cache export ---------------------------------------------------------------------------
names = st.text(st.characters(codec="utf-8", exclude_categories=["Cc", "Cs"]), min_size=1, max_size=12).filter(
    lambda s: s.strip())


class _FakeSim:
    def __init__(self, scene, frame):
        import numpy as np

        n = len(scene.rigid_boxes)
        self.scene, self.frame = scene, frame
        body = np.tile(np.array([0, 0, frame, 0, 0, 0, 1], np.float32), (n, 1))
        self.solvers = {"rigid": type("R", (), {"body_transforms": lambda s: body})()}


@settings(max_examples=examples(60))
@given(st.lists(names, min_size=1, max_size=6, unique=True))
def test_cache_export_any_names(tmp_path_factory, object_names):
    pxr = pytest.importorskip("pxr")
    from pxr import Usd

    scene = Scene()
    for n in object_names:
        scene.rigid_boxes.append(RigidBox(n, (0, 0, 0), (0.1, 0.1, 0.1)))
    rec = CacheRecorder()
    for f in range(2):
        rec.record(_FakeSim(scene, f))
    path = tmp_path_factory.mktemp("usd") / "c.usda"
    rec.write_usda(str(path), scene)
    stage = Usd.Stage.Open(str(path))
    assert stage is not None
    prims = [p for p in stage.GetPrimAtPath("/World").GetChildren()]
    assert len(prims) == len(object_names), "two objects were written to the same USD prim"
    assert pxr


def test_atomic_save_keeps_old_file_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "s.json"
    Scene().save(p)
    good = p.read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        fluid_tank_gate().save(p)
    assert p.read_bytes() == good
    assert [x.name for x in tmp_path.iterdir()] == ["s.json"], "temporary file left behind"


@pytest.mark.parametrize("bad", ["abc", None, 5, [[0, 0, 0]], [[0, 0, 0, 0, "x"]], [[0, 0, 0, 0, -1.0]]])
def test_hand_edited_drops_are_refused_clearly(bad):
    """Found by test_hand_edited_json on Windows (issue 301): broken rows of poured drops crashed validation."""
    d = json.loads(GOOD)
    d["liquid_bodies"][0] |= {"flow": "drops", "drops": bad}
    _load_bytes(json.dumps(d).encode())  # a CommandError (scene unchanged), never an InternalError


@pytest.mark.parametrize("key", ["lo", "hi", "velocity", "rotation", "cell", "flip", "most_steps", "ground", "material", "flow", "anim"])
@pytest.mark.parametrize("bad", [None, "abc", [1.0], {"a": 1}, float("nan")], ids=repr)
def test_hand_edited_water_is_refused_clearly(key, bad):
    d = json.loads(GOOD)
    d["liquid_bodies"][0][key] = bad
    _load_bytes(json.dumps(d).encode())
