# SPDX-License-Identifier: GPL-3.0-or-later
"""The crash-safe frame cache (core/framecache.py and native/orrunfx-core/src/cache.rs).

A frame counts once it is committed; a crash or kill at any byte keeps every committed frame, and a
writer reopened on the file carries on after them. The compiled writer and the Python twin read each
other's files and, with the raw codec, write the same bytes.
"""

import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from orrunfx.core import framecache as fc
from orrunfx.core import native
from orrunfx_testing import check_speed

IMPLS = [False, pytest.param(True, marks=pytest.mark.skipif(not native.available(), reason="orrunfx_core not installed"))]


def _arrays(f):
    rng = np.random.default_rng(f)
    return {
        "fluid/P": rng.normal(size=(120_000, 3)).astype(np.float32),
        "rigid/xform": rng.normal(size=(5, 7)),
        "ids": np.arange(17, dtype=np.int64) + f,
        "scalar": np.array(float(f)),
        "empty": np.zeros((0, 3), np.float32),
        "column": np.asfortranarray(rng.normal(size=(40, 3))),
    }


def _write(path, frames, use, codec="zstd", chunk_rows=50_000):
    with fc.open_writer(path, codec=codec, chunk_rows=chunk_rows, use_native=use) as w:
        for f in frames:
            for k, v in _arrays(f).items():
                w.write_array(f, k, v)
            w.commit(f)
        return w


def _check(path, frames, use):
    r = fc.open_reader(path, use_native=use)
    assert r.frames() == list(frames)
    for f in frames:
        for k, v in _arrays(f).items():
            got = r.read_array(f, k)
            assert got.dtype == v.dtype and got.shape == v.shape and np.array_equal(got, v), (f, k)


@pytest.mark.parametrize("writer", IMPLS)
@pytest.mark.parametrize("reader", IMPLS)
@pytest.mark.parametrize("codec", ["raw", "zstd"])
def test_round_trip_between_implementations(tmp_path, writer, reader, codec):
    if codec == "zstd" and fc._zstd is None and not (writer and reader):
        pytest.skip("the Python twin has no zstd before Python 3.14")
    p = tmp_path / "c.orc"
    _write(p, range(3), writer, codec)
    _check(p, range(3), reader)


@pytest.mark.skipif(not native.available(), reason="orrunfx_core not installed")
def test_raw_files_are_byte_identical(tmp_path):
    _write(tmp_path / "a.orc", range(2), True, "raw")
    _write(tmp_path / "b.orc", range(2), False, "raw")
    assert (tmp_path / "a.orc").read_bytes() == (tmp_path / "b.orc").read_bytes()


@pytest.mark.parametrize("use", IMPLS)
def test_cut_anywhere_keeps_committed_frames(tmp_path, use):
    """Cut the file at many byte offsets (a crash mid-write): every reader sees exactly the frames whose
    commit is inside the cut, and a reopened writer carries on after them."""
    full = tmp_path / "full.orc"
    _write(full, range(3), use, "raw", chunk_rows=40_000)
    data = full.read_bytes()
    ends = []  # file length after each commit
    r = fc.open_reader(full, use_native=use)
    assert r.frames() == [0, 1, 2]
    for f in range(3):
        _write(tmp_path / f"upto{f}.orc", range(f + 1), use, "raw", chunk_rows=40_000)
        ends.append((tmp_path / f"upto{f}.orc").stat().st_size)
    rng = np.random.default_rng(1)
    cuts = sorted(set([0, 3, 19, 20, 21] + list(rng.integers(0, len(data), 40)) + [e - 1 for e in ends] + ends))
    for cut in cuts:
        p = tmp_path / "cut.orc"
        p.write_bytes(data[:cut])
        want = [f for f, e in enumerate(ends) if e <= cut]
        assert fc.open_reader(p, use_native=use).frames() == want, cut
        w = fc.open_writer(p, codec="raw", use_native=use)
        assert w.kept_frames == want and p.stat().st_size == (ends[want[-1]] if want else 0)
        w.close()


@pytest.mark.parametrize("use", IMPLS)
def test_damaged_byte_stops_the_reader_there(tmp_path, use):
    p = tmp_path / "c.orc"
    _write(p, range(3), use, "raw")
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0xFF  # flip a byte inside frame 1's data
    p.write_bytes(bytes(data))
    assert fc.open_reader(p, use_native=use).frames() == [0]


@pytest.mark.parametrize("use", IMPLS)
def test_kill_during_a_recording(tmp_path, use):
    """A process that is killed (SIGKILL, no cleanup) while writing keeps every committed frame."""
    p = tmp_path / "killed.orc"
    code = textwrap.dedent(f"""
        import os, signal, sys, numpy as np
        sys.path[:0] = {[os.path.abspath("src"), os.path.abspath("tests")]!r}
        from orrunfx.core import framecache as fc
        w = fc.open_writer({str(p)!r}, codec="raw", use_native={use!r})
        for f in range(1000):
            w.write_array(f, "P", np.full((50_000, 3), f, np.float32))
            if f == 6:
                w.write_array(f, "Q", np.ones((50_000, 3), np.float32))
                os.kill(os.getpid(), signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
            w.commit(f)
    """)
    subprocess.run([sys.executable, "-c", code], check=False, timeout=120)
    r = fc.open_reader(p, use_native=use)
    assert r.frames() == list(range(6))
    assert np.all(r.read_array(5, "P") == 5)
    with fc.open_writer(p, codec="raw", use_native=use) as w:  # the recording carries on
        assert w.kept_frames == list(range(6))
        w.write_array(6, "P", np.full((10, 3), 6, np.float32))
        w.commit(6)
    assert fc.open_reader(p, use_native=use).frames() == list(range(7))


def test_bad_input(tmp_path):
    with pytest.raises(ValueError):
        fc.open_writer(tmp_path / "x.orc", codec="lz9")
    with fc.open_writer(tmp_path / "x.orc") as w:
        with pytest.raises(TypeError):
            w.write_array(0, "o", np.array(["a"], dtype=object))
    with pytest.raises(ValueError):
        fc.open_reader(tmp_path / "x.orc").read_array(0, "nothing")


@pytest.mark.skipif(not native.available(), reason="orrunfx_core not installed")
@pytest.mark.serial
def test_phase2_gate_write_speed(tmp_path):
    """Phase 2 gate (docs/NATIVE_CORE.md): the compiled writer stores at 1 GB/s or more (zstd level 1,
    float32 positions of a smooth sim, fsync per frame)."""
    n = 4_000_000
    t = np.linspace(0, 1, n, dtype=np.float32)
    P = np.stack([np.sin(t * 40), np.cos(t * 40), t], axis=1).astype(np.float32)  # 48 MB a frame
    with fc.open_writer(tmp_path / "speed.orc", use_native=True) as w:
        start = time.perf_counter()
        for f in range(8):
            w.write_array(f, "P", P)
            w.commit(f)
        seconds = time.perf_counter() - start
    gbs = 8 * P.nbytes / seconds / 1e9
    check_speed(gbs >= 1.0, f"frame cache wrote {gbs:.2f} GB/s (gate 1.0 GB/s)")


def test_a_crafted_size_is_an_error_not_a_crash(tmp_path):
    """SEC-14 (review 2026-12-13): the Rust reader allocated whatever size a record's header claimed, so a crafted
    cache aborted the whole app (an allocation failure is not a Python exception)."""
    from orrunfx.core import framecache as fc
    from orrunfx.core import native

    if not native.available():
        pytest.skip("the compiled core is not installed")
    path = tmp_path / "evil.orc"
    head = fc._header({"codec": "zstd", "dtype": "<f4", "frame": 1, "name": "P", "part": 0, "parts": 1,
                       "raw": 1 << 50, "row0": 0, "rows": 1, "shape": [1], "shuffle": 1})
    with open(path, "wb") as f:
        for rec in (fc._record(fc.KIND_ARRAY, head, b"\x28\xb5\x2f\xfd" + b"\0" * 12),
                    fc._record(fc.KIND_COMMIT, fc._header({"frame": 1}), b"")):
            for b in rec:
                f.write(b)
    r = fc.open_reader(path, use_native=True)
    assert r.frames() == [1]
    with pytest.raises(ValueError, match="damaged or crafted"):
        r.read_array(1, "P")


def test_atomic_savez_keeps_numpys_naming_and_leaves_no_temp(tmp_path):
    from orrunfx.scene.scene import atomic_savez

    p = atomic_savez(tmp_path / "store", {"a": np.arange(3)})
    with np.load(p) as z:
        assert p.name == "store.npz" and np.array_equal(z["a"], np.arange(3))
    assert atomic_savez(tmp_path / "x.npz", {"a": np.zeros(2)}, compressed=True).name == "x.npz"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["store.npz", "x.npz"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_atomic_writes_get_the_usual_mode_unless_private(tmp_path):
    """mkstemp makes its file user-only; exports (splats, hair USD, scenes) must stay readable like a plain
    write, and only settings with tokens stay private."""
    import stat

    from orrunfx.scene import scene

    usual = 0o666 & ~scene._UMASK
    scene.atomic_write_text(tmp_path / "a.usda", "#usda 1.0\n")
    assert stat.S_IMODE((tmp_path / "a.usda").stat().st_mode) == usual
    assert stat.S_IMODE(scene.atomic_savez(tmp_path / "b", {"a": np.zeros(1)}).stat().st_mode) == usual
    scene.atomic_write_text(tmp_path / "s.json", "{}", private=True)
    assert stat.S_IMODE((tmp_path / "s.json").stat().st_mode) == 0o600


@pytest.mark.skipif(not native.available(), reason="orrunfx_core not installed")
@pytest.mark.parametrize("parts", [
    [(1 << 62, "raw", 16)], [(1 << 40, "raw", 16)], [(1 << 62, "zstd", 16)],
    [(1 << 63, "raw", 16), (1 << 63, "raw", 16)],  # the sum wraps to 0 without checked arithmetic
])
def test_crafted_sizes_never_abort_the_process(tmp_path, parts):
    """Rust judging round (2026-12-13): these files, with valid CRCs, aborted the whole app (SIGABRT) or raised a
    PanicException (a BaseException) where the Python twin raised OSError. Run in a subprocess so an abort fails
    this test instead of killing pytest."""
    path = tmp_path / "evil.orc"
    with open(path, "wb") as f:
        for i, (raw, codec, plen) in enumerate(parts):
            head = fc._header({"codec": codec, "dtype": "|u1", "frame": 1, "name": "P", "part": i,
                               "parts": len(parts), "raw": raw, "row0": i, "rows": 1, "shape": [1],
                               "shuffle": 1})
            for b in fc._record(fc.KIND_ARRAY, head, b"\0" * plen):
                f.write(b)
        for b in fc._record(fc.KIND_COMMIT, fc._header({"frame": 1}), b""):
            f.write(b)
    code = textwrap.dedent(f"""
        from orrunfx.core import framecache as fc
        try:
            fc.open_reader({str(path)!r}, use_native=True).read_array(1, "P")
        except Exception as e:
            print("refused", type(e).__name__)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.startswith("refused"), (out.returncode, out.stdout, out.stderr[-500:])
