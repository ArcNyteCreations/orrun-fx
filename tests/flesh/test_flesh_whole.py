# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole way with nothing stubbed: a body mesh goes in, its flesh is set up, an elbow bends, and a shot
carried on from a checkpoint is the shot that never stopped."""

from pathlib import Path

import numpy as np
import pytest

from orrunfx.core import checkpoint
from orrunfx.core.commands import Engine

BODIES = Path(__file__).resolve().parents[1] / "data" / "bodies" / "makehuman.npz"

pytestmark = [pytest.mark.nightly, pytest.mark.timeout(1500)]


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    d = np.load(BODIES)
    path = tmp_path_factory.mktemp("body") / "ann.obj"
    path.write_text("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in d["woman_points"])
                    + "".join("f " + " ".join(str(i + 1) for i in f) + "\n" for f in d["faces"]))
    e = Engine()
    e.import_body(str(path), "Ann", up="z", look=False)
    e.flesh_setup("Ann")
    e.flesh_set("Ann", settings={"region": "left elbow"})  # a tenth of the body: minutes on a processor, not an hour
    return e


def test_the_elbow_bends(engine):
    """The skin's marks are judged on the whole body (experimental/flesh-body/gpu_check.py): an arm cut off by itself misses
    them where it is cut."""
    r = engine.flesh_test("Ann", ["elbow"])["tests"]["elbow"]
    assert "broke_down" not in r["misses"] and r["worst_inside_out_pct"] < 3 and r["stretch_p99"] < 2, r


def test_a_shot_carries_on_from_a_checkpoint(engine):
    def sim():
        engine.build()
        return engine.sim

    a = sim()
    a.step(2)
    arrays, scalars = checkpoint.snapshot(a)
    a.step(2)
    want, _ = checkpoint.snapshot(a)
    b = sim()
    checkpoint.resume(b, arrays, scalars)
    b.step(2)
    got, _ = checkpoint.snapshot(b)
    assert [k for k in want if k not in got or not np.array_equal(want[k], got[k], equal_nan=want[k].dtype.kind in "fc")] == []
