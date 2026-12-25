# SPDX-License-Identifier: GPL-3.0-or-later
"""tests/orrunfx_trail.py's memory line: what a CI machine that ran out of memory leaves in its log."""

import orrunfx_trail as trail


def _proc(tmp_path, sizes):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "meminfo").write_text("MemTotal: 16000000 kB\nMemAvailable: 2000000 kB\nSwapFree: 500000 kB\n")
    for pid, kb in sizes.items():
        (proc / str(pid)).mkdir()
        (proc / str(pid) / "status").write_text(f"Name:\tpython\nVmRSS:\t{kb} kB\nVmSwap:\t1000000 kB\n")
    return proc


def test_the_line_names_each_process_its_size_and_its_test(tmp_path):
    folder = tmp_path / "trail"
    folder.mkdir()
    (folder / "gw0.log").write_text("10:00:00 pid 11\n10:00:01 start tests/a.py::test_big[x y]\n")
    (folder / "gw1.log").write_text("10:00:00 pid 12\n10:00:01 start tests/b.py::t\n10:00:02 end tests/b.py::t\n")
    (folder / "gw2.log").write_text("10:00:00 pid 13\n10:00:01 start tests/c.py::gone\n")  # died: no such process
    left, line = trail.memory_line(folder, _proc(tmp_path, {11: 4_000_000, 12: 500_000}))
    assert left == 2.5
    assert line == "[memory] 2.5 GB left | gw0 5.0 tests/a.py::test_big[x y] | gw1 1.5 -"


def test_no_trail_yet_still_says_what_is_left(tmp_path):
    left, line = trail.memory_line(tmp_path / "not there", _proc(tmp_path, {}))
    assert left == 2.5 and line.startswith("[memory] 2.5 GB left")


def test_a_finished_test_file_hands_its_caches_back(monkeypatch):
    import orrunfx_memory

    from orrunfx.plants import plant, shape

    monkeypatch.setitem(shape._MADE, "a tree", object())
    monkeypatch.setitem(plant._WOOD, "its wood", object())
    orrunfx_memory.release()
    assert not shape._MADE and not plant._WOOD
