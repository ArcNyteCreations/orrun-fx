# SPDX-License-Identifier: GPL-3.0-or-later
"""Size limits for arrays handed to Warp and Newton, checked before the cast instead of after the crash.

Warp indexes an array with a signed 32-bit int, so one array holds at most ``WARP_MAX_ELEMENTS`` scalars, and
mesh indices travel as int32. A flattened triangle index array has 3 entries per triangle, so it overflows at
about 715 million triangles even though each index alone still fits. ``numpy.astype(np.int32)`` wraps
silently past 2**31 - 1; the result is a corrupt mesh or a kernel reading out of bounds, not an error.

Every index array that goes to Warp or Newton is cast with :func:`index32`, which raises a clear
:class:`SizeLimitError` instead. ``tests/core/test_limits.py`` fails on a raw ``.astype(np.int32)`` of a mesh
index array in the solvers.
"""

from __future__ import annotations

import numpy as np

INT32_MAX = int(np.iinfo(np.int32).max)
WARP_MAX_ELEMENTS = INT32_MAX


class SizeLimitError(ValueError):
    """An array too big for Warp's 32-bit indexing; the message says which one and by how much."""


def check_warp_cap(n: int, what: str = "array") -> int:
    """Raise if ``n`` scalars (elements x components) don't fit one Warp array; return ``n``."""
    n = int(n)
    if n > WARP_MAX_ELEMENTS:
        raise SizeLimitError(f"{what} has {n:,} values; one Warp array holds at most {WARP_MAX_ELEMENTS:,}. "
                             "Split the object into chunks or lower the count.")
    return n


def index32(a, what: str = "index array", *, ravel: bool = False) -> np.ndarray:
    """``a`` as int32 (flattened if ``ravel``), after checking that no value and no length overflows."""
    a = np.asarray(a)
    if ravel:
        a = a.ravel()
    check_warp_cap(a.size, what)
    if a.size and a.dtype != np.int32:
        if not np.issubdtype(a.dtype, np.integer):
            raise SizeLimitError(f"{what} must hold integers; got {a.dtype}")
        lo, hi = int(a.min()), int(a.max())
        if hi > INT32_MAX or lo < -INT32_MAX - 1:
            raise SizeLimitError(f"{what} holds index {hi if hi > INT32_MAX else lo:,}, outside int32; "
                                 "the mesh is too big for one Warp array. Split it into chunks.")
    return a.astype(np.int32, copy=False)
