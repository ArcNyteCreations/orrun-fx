# SPDX-License-Identifier: GPL-3.0-or-later
"""Nothing panics or aborts across the compiled core's Python boundary (backlog B46).

A Rust panic reaches Python as pyo3's PanicException, a BaseException that slips past ``except Exception``;
a failed allocation aborts the whole app. So every ``#[pyfunction]`` body runs through ``guard`` (a panic
becomes ValueError) and every size a caller gives is allocated with ``filled``/``count`` (ValueError when
the memory can't be had). The calls run in a subprocess, so an abort fails the test instead of killing pytest.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "native" / "orrunfx-core" / "src"


def test_every_pyfunction_body_runs_through_guard():
    unguarded = []
    for f in sorted(SRC.glob("*.rs")):
        text = f.read_text(encoding="utf-8")
        for m in re.finditer(r"^#\[pyfunction\].*?\bfn (\w+)\b.*?\{\n(.*?)\n", text, re.DOTALL | re.MULTILINE):
            if not m.group(2).strip().startswith(f'guard("{m.group(1)}"'):
                unguarded.append(f"{f.name}:{m.group(1)}")
    assert not unguarded, f"#[pyfunction] bodies not wrapped in guard(...): {unguarded}"


def test_no_vec_macro_sized_by_a_caller_in_the_kernels_entry_points():
    """``vec![x; n]`` aborts the process when n is huge; caller-sized outputs use ``filled``."""
    text = (SRC / "lib.rs").read_text(encoding="utf-8")
    assert not re.findall(r"vec!\[[^\]]*;\s*n_out", text)


HOSTILE = r"""
import numpy as np, orrunfx_core as c
owner = np.zeros(4, np.int64)


def _splat(w=4, h=4, **other):
    two = np.ones(2)
    a = dict(xy=np.ones((2, 2)), z=two, size=two, reach=np.ones(2, np.int64), lean=np.zeros((2, 2)), squash=two, cell=two, shade=np.ones((2, 3)))
    return c.splat_cells(*(a | other).values(), w, h)


calls = {
    "segment_first huge n_out": lambda: c.segment_first(owner, 2**62),
    "segment_reduce n_out*k overflows": lambda: c.segment_reduce(np.zeros((4, 8)), owner, 2**62, "sum"),
    "segment_reduce bad op": lambda: c.segment_reduce(np.zeros((4, 1)), owner, 4, "mean"),
    "chunk_bounds chunk 0": lambda: c.chunk_bounds(np.zeros((4, 3), np.float32), 0),
    "sdf_eval bad program": lambda: c.sdf_eval("{", np.zeros((4, 3))),
    "sdf_eval loop": lambda: c.sdf_eval('{"root": 0, "nodes": [{"kind": "offset", "child": 0, "amount": 1}]}',
                                        np.zeros((4, 3))),
    "sdf_eval mesh index": lambda: c.sdf_eval('{"root": 0, "nodes": [{"kind": "mesh", "mesh": 0}]}', np.zeros((4, 3)),
                                              [(np.zeros((3, 3)), np.array([[0, 1, 7]], np.int64))]),
    "brick_build huge grid": lambda: c.brick_build('{"root": 0, "nodes": [{"kind": "sphere", "radius": 1}]}',
                                                   [0.0, 0.0, 0.0], 1.0, 2, 4.0, 1.0, 1.8, True, True, [0, 0, 0],
                                                   [2**19, 2**19, 2**19], 1000),
    "brick_edges ragged levels": lambda: c.brick_edges('{"root": 0, "nodes": [{"kind": "sphere", "radius": 1}]}',
                                                       [np.zeros((1, 3), np.int32)], [np.zeros((2, 512), np.uint8)],
                                                       [0.0, 0.0, 0.0], 1.0, 4.0, True, [0, 0, 0], [1, 1, 1], 4.0,
                                                       0.8, 0.98, 1000, 64),
    "skin_follow part of a tile": lambda: c.skin_follow(np.ones((5, 6)), np.zeros((5, 3), np.float32), 4, 2, [[0.1, 1.0]] * 6,
                                                         np.zeros(192, np.float32), 4.0, [1.0, 1.0, 1.0]),
    "skin_follow short table": lambda: c.skin_follow(np.ones((16, 6)), np.zeros((16, 3), np.float32), 4, 2, [[0.1, 1.0]] * 6,
                                                     np.zeros(191, np.float32), 4.0, [1.0, 1.0, 1.0]),
    "facing_normals vertex out of range": lambda: c.facing_normals(
        np.array([[0, 1, 9]], np.int64), np.ones((3, 3)), np.ones((3, 4)), np.zeros(1, np.int64), np.ones((1, 3)),
        np.zeros((1, 3), np.float32), np.zeros(1, np.int64)),
    "facing_near not a number": lambda: c.facing_near(np.full((2, 3), np.nan), np.zeros((2, 3)), 4, 0.1),
    "facing_near far apart": lambda: c.facing_near(np.array([[0.0, 0, 0], [1e9, 0, 0]]), np.zeros((2, 3)), 4, 1e-3),
    "wish_equations vertex out of range": lambda: c.wish_equations(np.full((1, 6), 7, np.int64), np.ones((1, 6)), np.ones((1, 3)),
                                                                   np.ones(1), np.ones(1), 3),
    "tile_lsq texel in another tile": lambda: c.tile_lsq(np.array([[0, 1, 2, 16]], np.int32),
                                                          np.full((1, 4), 0.25, np.float32), np.zeros((1, 3), np.float32),
                                                          np.zeros((32, 3), np.float32), 16, 5, 0.1),
    "tile_raster vertex out of range": lambda: c.tile_raster(np.zeros((1, 3)), np.zeros((1, 3)),
                                                              np.array([[0, 0, 1, 1]], np.int64), np.zeros(1, np.int64),
                                                              np.zeros((3, 3)), np.zeros((3, 2)),
                                                              np.array([[0, 1, 9]], np.int64), [0.0, 0.0, 0.0],
                                                              np.zeros((2, 2, 3), np.uint8)),
    "tile_raster huge box": lambda: c.tile_raster(np.zeros((2, 3)), np.zeros((2, 3)),
                                                  np.array([[0, 0, 2**40, 2**40]] * 2, np.int64),
                                                  np.zeros(2, np.int64), np.zeros((3, 3)), np.zeros((3, 2)),
                                                  np.array([[0, 1, 2]], np.int64), [0.0, 0.0, 0.0],
                                                  np.zeros((2, 2, 3), np.uint8)),
    "tile_fit_prep outside the grid": lambda: c.tile_fit_prep(np.full((2, 3), -5, np.float32), np.zeros(2, np.int64),
                                                              np.zeros((2, 3), np.float32), 1.0, 4),
    "tile_fit_prep r 0": lambda: c.tile_fit_prep(np.zeros((2, 3), np.float32), np.zeros(2, np.int64),
                                                 np.zeros((2, 3), np.float32), 1.0, 0),
    "tile_dilate shapes": lambda: c.tile_dilate(np.zeros((2, 4, 4, 3), np.float32), np.zeros((2, 4, 3), bool)),
    "bc7_decode other mode": lambda: c.bc7_decode(np.zeros((1, 16), np.uint8)),
    "bc4_encode shape": lambda: c.bc4_encode(np.zeros((2, 15), np.float32)),
    "winding_inside face out of range": lambda: c.winding_inside(np.zeros((1, 3)), np.zeros((3, 3)),
                                                                 np.array([[0, 1, 3]], np.int64)),
    "simplify triangle out of range": lambda: c.simplify(np.zeros((3, 3)), np.array([[0, 1, 3]], np.int64), np.zeros(1, np.int64), [1]),
    "simplify not a number": lambda: c.simplify(np.full((3, 3), np.nan), np.array([[0, 1, 2]], np.int64), np.zeros(1, np.int64), [1]),
    "simplify labels": lambda: c.simplify(np.eye(3), np.array([[0, 1, 2]], np.int64), np.zeros(2, np.int64), [1]),
    "voxel_fill negative face": lambda: c.voxel_fill(np.zeros((3, 3)), np.array([[0, 1, -1]], np.int64), [0.0] * 3, [1.0] * 3,
                                                     [1, 1, 1]),
    "voxel_fill huge grid": lambda: c.voxel_fill(np.eye(3), np.array([[0, 1, 2]], np.int64), [0.0] * 3, [1.0] * 3, [2**40, 1, 1]),
    "voxel_fill grid overflows": lambda: c.voxel_fill(np.eye(3), np.array([[0, 1, 2]], np.int64), [0.0] * 3, [1.0] * 3,
                                                      [2**40, 2**40, 1]),
    "voxel_fill flat cells": lambda: c.voxel_fill(np.eye(3), np.array([[0, 1, 2]], np.int64), [0.0] * 3, [1.0, 0.0, 1.0],
                                                  [1, 1, 1]),
    "quad_positions neighbour out of range": lambda: c.quad_positions(
        *(np.zeros((1, 3)) for _ in range(4)), np.ones(1), np.zeros(1, np.uint8), np.array([0, 1], np.int64), np.array([5], np.int64),
        np.ones(1), np.array([0], np.int64), np.array([0, 1], np.int64), 1),
    "rock_waves columns": lambda: c.rock_waves(np.zeros((2, 2), np.float32), *(np.ones(1, np.float32) for _ in range(4)),
                                               np.zeros((1, 2), np.uint32)),
    "rock_waves short wave list": lambda: c.rock_waves(
        np.zeros((2, 3), np.float32), np.ones(2, np.float32), *(np.ones(1, np.float32) for _ in range(3)),
        np.zeros((2, 2), np.uint32)),
    "ground_heights lengths": lambda: c.ground_heights(*[np.zeros((2, 2), np.float32)] * 2, 0.0, np.zeros(2), np.zeros(1), 0),
    "ground_heights square": lambda: c.ground_heights(*[np.zeros((2, 3), np.float32)] * 2, 0.0, np.zeros(2), np.zeros(2), 0),
    "phasor_sums lengths": lambda: c.phasor_sums(np.zeros(2), np.zeros(1), np.zeros(2), np.zeros(2), 1.0, 1.0, 0),
    "phasor_sums radius": lambda: c.phasor_sums(*(np.zeros(2) for _ in range(4)), 1.0, 0.0, 0),
    "splat_cells rows": lambda: _splat(z=np.ones(3)),
    "splat_cells columns": lambda: _splat(xy=np.zeros((2, 3))),
    "splat_cells reach": lambda: _splat(reach=np.array([1, 1 << 40], np.int64)),
    "splat_cells no picture": lambda: _splat(w=0),
    "splat_cells picture too large": lambda: _splat(w=1 << 40, h=1 << 40),
    "feather_beside shapes": lambda: c.feather_beside(*[np.zeros((2, 4, 3))] * 3, np.zeros((2, 5, 3)), np.zeros((2, 2, 4)),
                                                      np.ones(2), np.ones(2), np.array([0], np.int64), np.zeros((1, 3))),
    "feather_beside sheet number": lambda: c.feather_beside(*[np.zeros((2, 4, 3))] * 4, np.zeros((2, 2, 4)), np.ones(2),
                                                            np.ones(2), np.array([2], np.int64), np.zeros((1, 3))),
    "feather_beside points": lambda: c.feather_beside(*[np.zeros((2, 4, 3))] * 4, np.zeros((2, 2, 4)), np.ones(2),
                                                      np.ones(2), np.array([0, 1], np.int64), np.zeros((3, 3))),
    "triplanar_read weights": lambda: c.triplanar_read(np.zeros((2, 2, 4)), np.zeros((3, 3)), np.zeros((2, 3))),
    "triplanar_read no image": lambda: c.triplanar_read(np.zeros((0, 2, 4)), np.zeros((3, 3)), np.zeros((3, 3))),
    "land_noise lengths": lambda: c.land_noise(np.zeros(2), np.zeros(1), 0, 3, 2.0, 0.5, 0, False),
    "land_noise octaves": lambda: c.land_noise(np.zeros(2), np.zeros(2), 0, 0, 2.0, 0.5, 0, False),
    "land_layers kinds": lambda: c.land_layers(np.zeros((2, 3, 3)), [True], np.zeros(1), np.zeros(1)),
    "land_layers one row": lambda: c.land_layers(np.zeros((1, 1, 3)), [True], np.zeros(1), np.zeros(1)),
    "tiff_lzw size": lambda: c.tiff_lzw(b"", 1 << 40),
    "Erosion shapes": lambda: c.Erosion(np.zeros((8, 8)), 1.0, *(np.zeros((8, 7)) for _ in range(3)), np.zeros((8, 8), bool), np.zeros((8, 8)), 1),
    "Erosion not a number": lambda: c.Erosion(np.full((8, 8), np.nan), 1.0, *(np.zeros((8, 8)) for _ in range(3)), np.zeros((8, 8), bool),
                                              np.zeros((8, 8)), 1),
    "Erosion cell": lambda: c.Erosion(np.zeros((8, 8)), 0.0, *(np.zeros((8, 8)) for _ in range(3)), np.zeros((8, 8), bool), np.zeros((8, 8)), 1),
    "quad_positions falling offsets": lambda: c.quad_positions(
        *(np.zeros((2, 3)) for _ in range(4)), np.ones(2), np.zeros(2, np.uint8), np.array([0, 2, 1], np.int64), np.array([1], np.int64),
        np.ones(1), np.array([0, 1], np.int64), np.array([0, 2], np.int64), 1),
}
for name, call in calls.items():
    try:
        call()
    except Exception as e:  # a PanicException (BaseException) would escape this and fail the run
        print(name, "->", type(e).__name__)
    else:
        print(name, "-> no error")
"""


def test_hostile_sizes_raise_value_error_not_panic_or_abort():
    r = subprocess.run([sys.executable, "-c", HOSTILE], capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, f"the core aborted or panicked (rc {r.returncode}):\n{r.stdout}\n{r.stderr[-2000:]}"
    lines = r.stdout.strip().splitlines()
    assert len(lines) == 57, r.stdout
    for line in lines:
        assert line.endswith("-> ValueError"), line


def test_no_unsafe_without_a_safety_note():
    for f in sorted(SRC.rglob("*.rs")):
        lines = f.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            code = line.split("//")[0]
            if re.search(r"\bunsafe\b", code):
                assert i and "SAFETY:" in lines[i - 1], f"{f.name}:{i + 1}: unsafe without a // SAFETY: note"
