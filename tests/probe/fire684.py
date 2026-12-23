"""Issue 684: is the fire test's miss on a card only rounding? Largest difference after each step, as a share of the field's
largest value: the Vulkan twin, and Warp itself on the card, both against Warp on the processor."""
import sys

import numpy as np

sys.path[:0] = ["tests/gas", "tests"]
import test_vk_twin as V

from orrunfx.gas.solver import GasSolver

F = ("density", "temperature", "fuel", "flame", "w")


def measure(a, b, steps, names, **kw):
    for n in range(steps):
        a.step(1 / 48), b.step(1 / 48)
        print("RES", LABEL, n + 1, " ".join(f"{f} {np.abs(a.grid.dense(f) - b.grid.dense(f)).max() / max(np.abs(a.grid.dense(f)).max(), 1e-6):.1e}" for f in names), flush=True)


V._compare = measure
LABEL = "Vulkan against Warp cpu"
V.test_fire_with_turbulence_and_a_box_source_matches_warp()
pair, real = V._pair, V.vk


def warp_pair(st, chans, sources, fire=False, turbulence=False):
    a, b = pair(st, chans, sources, fire, turbulence)
    b.close()
    out = []
    for dev in ("cpu", "cuda:0"):
        s = GasSolver(st, [V.Channel(**vars(c)) for c in chans], device=dev)
        s.sources = [V.Source(**vars(x)) for x in sources]
        s.reactions.append(V.Combustion())
        s.forces.append(V.Turbulence(strength=4.0, size=0.2, seed=5))
        out.append(s)
    return tuple(out)


V._pair = warp_pair
LABEL = "Warp cuda against Warp cpu"
V.test_fire_with_turbulence_and_a_box_source_matches_warp()
