# SPDX-License-Identifier: GPL-3.0-or-later
"""int32 limits for arrays sent to Warp/Newton (backlog B36): checked casts, and no raw cast of mesh indices."""

import re
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.limits import INT32_MAX, SizeLimitError, check_warp_cap, index32

SRC = Path(__file__).resolve().parents[2] / "src" / "orrunfx"


def test_index32_casts_in_range():
    a = np.array([[0, 1, 2], [2, 1, INT32_MAX]], np.int64)
    out = index32(a, ravel=True)
    assert out.dtype == np.int32 and out.shape == (6,) and out[-1] == INT32_MAX


def test_index32_keeps_int32_without_copy():
    a = np.arange(6, dtype=np.int32)
    assert index32(a) is a


def test_index32_refuses_overflow_instead_of_wrapping():
    a = np.array([0, INT32_MAX + 1], np.int64)
    assert a.astype(np.int32)[1] < 0  # what the raw cast did: a silent wrap to a negative index
    with pytest.raises(SizeLimitError, match="outside int32"):
        index32(a, "test triangles")


def test_index32_refuses_floats():
    with pytest.raises(SizeLimitError, match="integers"):
        index32(np.array([0.5, 1.0]))


def test_warp_cap_counts_flattened_values():
    check_warp_cap(INT32_MAX)
    # 3 indices per triangle: 716M triangles is fine one by one but too many flattened
    with pytest.raises(SizeLimitError, match="at most"):
        check_warp_cap(716_000_000 * 3, "triangle indices")


# a cast of a triangle/face/index array to int32 that skips index32 (wraps silently past 2**31 - 1)
_RAW = re.compile(r"\b[\w.]*(tri|face|indices)\w*\)?\.astype\(np\.int32\)"
                  r"|np\.(asarray|ascontiguousarray|array)\([\w.]*(tri|face|indices)\w*, (dtype=)?np\.int32\)")
_DIRS = ("solvers", "hair", "gas", "fields", "coupling", "core", "destruction", "cloth", "character")


def test_no_raw_int32_cast_of_mesh_indices():
    hits = []
    assert _RAW.search("t = np.asarray(roots.tri, np.int32)") and _RAW.search("x = surf.tris.astype(np.int32).ravel()")
    for d in _DIRS:
        for f in sorted((SRC / d).rglob("*.py")) if (SRC / d).is_dir() else ():
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if _RAW.search(line) and "index32" not in line:
                    hits.append(f"{f.relative_to(SRC)}:{i}: {line.strip()}")
    assert not hits, ("cast mesh index arrays with orrunfx.core.limits.index32, which refuses values past int32 "
                      "instead of wrapping:\n" + "\n".join(hits))
