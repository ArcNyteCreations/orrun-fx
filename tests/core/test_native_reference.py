# SPDX-License-Identifier: GPL-3.0-or-later
"""Every kernel of the compiled core gives the answers saved in tests/data/native/reference.npz (native_cases.py),
and a missing or outdated core is refused with a message that says what to do."""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import numpy as np
import pytest

import native_cases as N
from orrunfx.core import native

ROOT = Path(__file__).resolve().parents[2]

# Answers that are the same bits everywhere: whole numbers, or sums and products of the inputs in a fixed order.
EXACT = {
    "transform_points", "unit_rows", "any_out_of_range", "segment_first", "segment_reduce", "segment_reduce_into",
    "chunk_bounds", "morton_order", "morton_codes", "lod_cluster", "lod_select", "unique_pairs", "pack_splats",
    "unpack_splats", "quantize_chunks", "dequantize_chunks", "concat_bytes", "concat_offset_i64", "CacheWriter",
    "CacheReader", "tile_dilate", "bc7_encode", "bc7_decode", "bc4_encode", "bc4_decode", "triplanar_read",
    "chunks with NaN and a box", "lod_select tables", "pack_splats limits", "cache file bytes", "brick edits",
}
# Written to agree within rounding only (docs/NATIVE_CORE.md): solvers, eigenvectors, a hierarchy's own order.
ROUNDED = {"splat_levels", "sdf_eval", "SdfProgram", "tile_lsq", "MeshBvh", "winding_inside", "cliff_cut", "ground_heights",
           "splat_levels shapes"}
# The others have the same bits on one machine, but their inputs use sines, whose last bit depends on the machine.


@cache
def _reference() -> dict[str, list[np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {}
    with np.load(N.REFERENCE) as z:
        for key in z.files:
            name, _, i = key.rpartition(".")
            out.setdefault(name, {})[int(i)] = z[key]
    return {k: [v[i] for i in range(len(v))] for k, v in out.items()}


def _agree(got: np.ndarray, want: np.ndarray, name: str) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, name
    if name in EXACT or got.dtype.kind not in "fiub":
        assert got.tobytes() == want.tobytes() or np.array_equal(got, want, equal_nan=got.dtype.kind == "f"), name
    elif got.dtype.kind == "f":
        rtol, atol = (1e-3, 1e-5) if name in ROUNDED else (1e-5, 1e-5) if got.dtype == np.float32 else (1e-9, 1e-9)
        np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, err_msg=name)
    else:  # a sine's last bit may turn a rounding, once in a while
        assert np.count_nonzero(got != want) <= 0.002 * got.size, name


@pytest.mark.parametrize("name", [*sorted(N.CALLS), *N.MORE])
def test_the_core_gives_the_saved_answers(name, monkeypatch):
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 0)  # the compiled concat at any size
    for got, want in zip(N.answers(name), _reference()[name], strict=True):
        _agree(got, want, name)


def _kernels() -> set[str]:
    stub = (ROOT / "native" / "orrunfx-core" / "orrunfx_core.pyi").read_text(encoding="utf-8")
    return set(re.findall(r"^(?:def|class) (\w+)", stub, re.MULTILINE))


# Sculpt and the FBX reader: tests/sculpt, tests/interchange/test_fbx.py
OWN_TESTS = {"SculptStroke", "sculpt_changed", "sculpt_correction", "sculpt_correction_stats", "sculpt_layer_distance", "fbx_scene"}


def test_every_kernel_is_listed_used_and_checked():
    public = {n for n in dir(native._core) if not n.startswith("_") and callable(getattr(native._core, n))}
    assert public == _kernels(), public ^ _kernels()
    source = "\n".join(f.read_text(encoding="utf-8") for f in (ROOT / "src").rglob("*.py"))
    used = set(re.findall(r'\bcore\("(\w+)"\)', source)) | set(re.findall(r"\b(?:core|_core\(\))\.(\w+)\(", source))
    assert not (public - used), f"kernels nothing in the app calls: {public - used}"
    assert public - OWN_TESTS == set(N.CALLS), (public - OWN_TESTS) ^ set(N.CALLS)
    assert EXACT | ROUNDED <= set(N.CALLS) | set(N.MORE)


def test_a_missing_core_says_how_to_get_it(monkeypatch):
    monkeypatch.setattr(native, "_core", None)
    with pytest.raises(native.NativeCoreMissing, match=r"not installed.*'unit_rows'.*prebuilt wheel"):
        native.unit_rows(np.ones((1, 3)))


def test_an_outdated_core_says_what_it_lacks(monkeypatch):
    import types

    monkeypatch.setattr(native, "_core", types.SimpleNamespace(__version__="0.0.1"))
    with pytest.raises(native.NativeCoreMissing, match="too old: it lacks 'unit_rows'"):
        native.unit_rows(np.ones((1, 3)))


def test_sculpt_and_fbx_say_so_too(monkeypatch):
    from orrunfx.interchange import InterchangeError, fbx_in
    from orrunfx.sculpt import gens
    from orrunfx.sculpt.brushes import StrokeError

    monkeypatch.setattr(native, "_core", None)
    for module, error in ((gens, StrokeError), (fbx_in, InterchangeError)):
        with pytest.raises(error, match="compiled core"):
            module._core()
