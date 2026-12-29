# SPDX-License-Identifier: GPL-3.0-or-later
"""Spill (core/spill.py): node results bigger than RAM live in nameless scratch files, with the same bits."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from orrunfx.core import spill
from orrunfx.folders import app_dir


@pytest.fixture
def forced(monkeypatch, tmp_path):
    monkeypatch.setenv("ORRUNFX_SPILL", "force")
    monkeypatch.setenv("ORRUNFX_SPILL_MIN_MB", "0.01")
    monkeypatch.setenv("ORRUNFX_SPILL_DIR", str(tmp_path / "spill"))
    return tmp_path / "spill"


def test_small_or_off_stays_in_ram(forced, monkeypatch):
    assert not spill.is_spilled(spill.empty(10))
    monkeypatch.setenv("ORRUNFX_SPILL", "0")
    assert not spill.is_spilled(spill.empty((100_000, 3)))


def test_forced_arrays_are_disk_backed_and_behave_like_ram(forced):
    a = spill.empty((100_000, 3))
    assert spill.is_spilled(a) and a.flags.writeable and a.flags.c_contiguous and type(a) is np.ndarray
    a[:] = np.arange(300_000).reshape(-1, 3)
    z = spill.zeros((50_000, 2), np.int64)
    assert spill.is_spilled(z) and not z.any()
    c = spill.copy(a)
    assert spill.is_spilled(c) and c.tobytes() == a.tobytes() and not np.shares_memory(a, c)
    assert spill.empty(100_000, object).dtype == object  # Python objects stay in RAM
    import pickle

    assert pickle.loads(pickle.dumps(a)).tobytes() == a.tobytes()


def test_scratch_files_leave_nothing_behind(forced):
    a = spill.empty((200_000, 3))
    a[:] = 1.0
    if os.name == "posix":  # nameless from the start
        assert list(forced.iterdir()) == []
    del a


def test_auto_spills_only_when_ram_is_short(monkeypatch):
    monkeypatch.delenv("ORRUNFX_SPILL", raising=False)
    monkeypatch.setattr(spill, "ram", lambda: (8 << 30, 16 << 30))
    assert not spill.would_spill(1 << 30)  # 7 GB left > 2 GB reserve
    assert spill.would_spill(7 << 30)  # 1 GB left < 2 GB reserve
    monkeypatch.setenv("ORRUNFX_SPILL_RESERVE_GB", "0.5")
    assert not spill.would_spill(7 << 30)


def test_container_limit_caps_free_ram(tmp_path):
    (tmp_path / "memory.max").write_text("8589934592\n")
    (tmp_path / "memory.current").write_text("6442450944\n")
    assert spill.cgroup_ram(tmp_path) == (2 << 30, 8 << 30)
    (tmp_path / "memory.max").write_text("max\n")
    assert spill.cgroup_ram(tmp_path) is None


def test_ram_arrays_not_yet_written_count_as_used(monkeypatch):
    monkeypatch.delenv("ORRUNFX_SPILL", raising=False)
    monkeypatch.setenv("ORRUNFX_SPILL_MIN_MB", "1")
    monkeypatch.setattr(spill, "ram", lambda: (8 << 30, 16 << 30))  # free RAM does not move: pages not committed
    monkeypatch.setattr(spill, "_pending", [])
    assert not spill.would_spill(4 << 30)
    a = spill.empty((1 << 30) // 8 * 4)  # 4 GB handed out, untouched (np.empty commits nothing yet)
    assert not spill.is_spilled(a)
    assert spill.would_spill(3 << 30)  # 8 - 4 pending - 3 < 2 GB reserve
    del a


def test_default_spill_folder_is_not_tmp(tmp_path, monkeypatch):
    monkeypatch.delenv("ORRUNFX_SPILL_DIR", raising=False)
    for name in ("LOCALAPPDATA", "XDG_CACHE_HOME"):  # a PC that had the app under its old name keeps the old folder
        monkeypatch.setenv(name, str(tmp_path))
    assert spill.spill_dir().parts[-2:] == (app_dir(tmp_path).name, "spill")  # the user's cache folder, like the node cache


def test_full_spill_disk_is_a_clear_error(forced, monkeypatch):
    monkeypatch.setattr(spill, "MIN_FREE_DISK", 1 << 62)
    with pytest.raises(spill.SpillError, match="spill disk"):
        spill.empty((100_000, 3))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/status")
def test_a_node_bigger_than_its_ram_share(tmp_path):
    """Scatter v2 then Transform on 6M points with every big array forced to disk: anonymous RAM (what cannot be
    paged out without swap) grows far less than one node's output, and the bits match the RAM cook."""
    code = textwrap.dedent("""
        import os, threading, time, numpy as np
        from orrunfx.core import geo_nodes, spill
        from orrunfx.core import nodegraph as G
        from orrunfx.core.geometry import Geometry
        def anon():
            for line in open("/proc/self/status"):
                if line.startswith("RssAnon"):
                    return int(line.split()[1]) * 1024
        rng = np.random.default_rng(0)
        g = Geometry.from_polys(rng.random((400, 3)), rng.integers(0, 400, (300, 4)))
        sc, tr = G.NODE_TYPES["scatter"], G.NODE_TYPES["transform_geometry"]
        def cook():
            out = sc.cook(G.Ctx("s"), {"geometry": g}, dict(sc.defaults, count=6_000_000, seed=2))["geometry"]
            return tr.cook(G.Ctx("t"), {"geometry": out}, dict(tr.defaults, rotate=(10, 0, 0)))["geometry"]
        base, peak, stop = anon(), [0], []
        def watch():
            while not stop:
                peak[0] = max(peak[0], anon()); time.sleep(0.002)
        th = threading.Thread(target=watch); th.start()
        got = cook()
        stop.append(1); th.join()
        assert spill.is_spilled(got.P), "P should be on disk"
        os.environ["ORRUNFX_SPILL"] = "0"
        ref = cook()
        same = all(got.read("point", k).tobytes() == ref.read("point", k).tobytes() for k in ref.attribs["point"])
        print(peak[0] - base, sum(a.nbytes for a in got.attribs["point"].values()), same)
    """)
    env = dict(os.environ, ORRUNFX_SPILL="force", ORRUNFX_SPILL_DIR=str(tmp_path), ORRUNFX_ROW_WORKERS="2")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    grew, size, same = out.stdout.split()
    assert same == "True"
    assert int(grew) < int(size) / 3, f"anonymous RAM grew {int(grew) >> 20} MB for a {int(size) >> 20} MB output"
