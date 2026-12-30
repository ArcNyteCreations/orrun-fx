# SPDX-License-Identifier: GPL-3.0-or-later
"""The smoke step nodes against the answers of the Warp solver they ran on before (gas_node_cases.py), node by node and
setting by setting."""

import numpy as np
import pytest
from gas_node_cases import ANSWERS, CASES, fields, run, volume


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("case", CASES)
def test_a_node_gives_what_it_gave(case):
    got = fields(CASES[case]())
    with np.load(ANSWERS) as want:
        assert len(got["voxel"]) == want[f"{case}|count"]
        for name, a in got.items():
            a, b = a[::5], want[f"{case}|{name}"]  # every fifth voxel, to keep the file small
            if name == "pressure":  # in a closed box it is known up to a constant, which differs between machines
                a, b = a - a.mean(), b - b.mean()
            err = np.sort(np.abs(a - b).reshape(len(a), -1).max(1))  # NaN sorts last
            if case == "advect fast":
                # 31 passes: rounding alone can flip the slope limiter in a voxel (so do inputs off by 1e-5)
                assert err[-1] <= 0.2 * np.abs(b).max() + 1e-6, name
                err = err[: -len(err) // 200]  # (8 of 2765 on an RTX 4090)
            assert err[-1] <= 5e-5 * np.abs(b).max() + 1e-6, name


def test_a_node_says_it_needs_a_driver(monkeypatch):
    from orrunfx.simkit import device

    def none(*a, **k):
        raise RuntimeError("no Vulkan device for the sims")

    monkeypatch.setattr(device, "sim_device", none)
    with pytest.raises(RuntimeError, match="The gas nodes need a Vulkan graphics driver"):
        run("gas_emit", volume())
