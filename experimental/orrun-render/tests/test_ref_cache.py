# SPDX-License-Identifier: GPL-3.0-or-later
"""bench.ref_cache: a reference render is made once and read back while its key stays the same."""

from __future__ import annotations

import numpy as np

from orrunrender.bench import ref_cache as RC


def test_off_without_a_folder(monkeypatch):
    monkeypatch.delenv("ORRUN_REF_CACHE", raising=False)
    calls = []
    for _ in range(2):
        RC.cached("cycles", RC.key("cycles", 1), lambda: calls.append(1) or np.zeros(2))
    assert len(calls) == 2


def test_renders_once_and_reads_back(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUN_REF_CACHE", str(tmp_path))
    calls = []

    def render():
        calls.append(1)
        return np.arange(6, dtype=np.float32).reshape(2, 3)

    k = RC.key("mitsuba", {"scene": np.ones(3)}, 64, "3.6.0", "adapter source")
    a = RC.cached("mitsuba", k, render, log=lambda *_: None)
    b = RC.cached("mitsuba", k, render, log=lambda *_: None)
    assert len(calls) == 1 and np.array_equal(a, b)
    # anything in the key changing renders afresh: the scene, spp, the renderer's version, the adapter's code
    for other in (RC.key("mitsuba", {"scene": np.zeros(3)}, 64, "3.6.0", "adapter source"),
                  RC.key("mitsuba", {"scene": np.ones(3)}, 128, "3.6.0", "adapter source"),
                  RC.key("mitsuba", {"scene": np.ones(3)}, 64, "3.7.0", "adapter source"),
                  RC.key("mitsuba", {"scene": np.ones(3)}, 64, "3.6.0", "changed adapter")):
        RC.cached("mitsuba", other, render, log=lambda *_: None)
    assert len(calls) == 5


def test_a_broken_entry_renders_again(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUN_REF_CACHE", str(tmp_path))
    k = RC.key("cycles", "x")
    (tmp_path / f"cycles-{k[:32]}.pkl").write_bytes(b"not a pickle")
    assert RC.cached("cycles", k, lambda: 7, log=lambda *_: None) == 7
    assert RC.cached("cycles", k, lambda: 8, log=lambda *_: None) == 7


def test_gltf_digest_covers_its_buffers(tmp_path):
    (tmp_path / "m.gltf").write_text("{}")
    (tmp_path / "m.bin").write_bytes(b"\0" * 4)
    d0 = RC.file_digest(tmp_path / "m.gltf")
    (tmp_path / "m.bin").write_bytes(b"\1" * 4)
    assert RC.file_digest(tmp_path / "m.gltf") != d0


def test_cycles_key_sees_the_scene_and_skips_unkeyed_hooks(monkeypatch, tmp_path):
    from orrunrender.bench import cycles

    monkeypatch.setenv("ORRUN_REF_CACHE", str(tmp_path))
    calls = []
    monkeypatch.setattr(cycles, "render", lambda *a, **k: calls.append(1) or "img")
    cycles.render_cached({"s": 1}, 16, "CPU", 1, log=lambda *_: None)
    cycles.render_cached({"s": 1}, 16, "CPU", 1, log=lambda *_: None)
    cycles.render_cached({"s": 2}, 16, "CPU", 1, log=lambda *_: None)
    assert len(calls) == 2
    cycles.render_cached({"s": 1}, 16, "CPU", 1, extra=lambda bpy, sc: None)  # a hook the key can't see
    assert len(calls) == 3
