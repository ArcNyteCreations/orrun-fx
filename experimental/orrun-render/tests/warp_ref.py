"""Frozen pictures of the retired Warp renderer, the oracle the Slang renderer was ported against.

The Warp renderer is gone (owner, 2026-12-15: everything but the simulations moves off Warp). Its pictures for the
test scenes were captured once, with the same seeds and sample streams the Slang renderer draws, and live in
``tests/data/warp_ref/<key>.npz``. A test asks ``warp_ref(key, make)``: ``make`` is only called (and the file written)
with ``ORRUN_CAPTURE_WARP_REF=1`` on a tree that still had Warp. Without the file the test fails: a missing oracle
is a broken test, not a skip.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DIR = Path(__file__).parent / "data" / "warp_ref"


def warp_ref(key: str, make) -> dict[str, np.ndarray]:
    """The arrays Warp produced for ``key`` (a dict name -> array; a single picture is under "img")."""
    f = DIR / f"{key}.npz"
    if os.environ.get("ORRUN_CAPTURE_WARP_REF") == "1":
        out = make()
        out = out if isinstance(out, dict) else {"img": out}
        DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **{k: np.asarray(v) for k, v in out.items()})
    if not f.exists():
        raise FileNotFoundError(f"no frozen Warp reference {f.name} (captured once while Warp existed)")
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def warp_img(key: str, make) -> np.ndarray:
    return warp_ref(key, make)["img"]
