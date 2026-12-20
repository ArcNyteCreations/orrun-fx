# SPDX-License-Identifier: GPL-3.0-or-later
"""The 4090 gates for flow-map air motion as a plain script (slang-render's cmd input runs a file without
arguments): leapfrogging at R/dx 16 and 24, judged at 24 (ring speed passed on the
4090 in run 50103003692; ``python -m orrunfx.gas.ring_gate --full`` runs it again), then the plume gate with flow maps
(``python -m orrunfx.gas.plume_gate --full``) at inflow turbulence 0.3 (the shipped value, judged) and 0.15."""

import sys

from orrunfx.gas import plume_gate, ring_gate

if __name__ == "__main__":
    rings = ring_gate.main(["--full", "--no-speed", "--leapfrog-r-dx", "16,24"])
    plume = plume_gate.main(["--full", "--turbulence", "0.3,0.15"])
    print("FLOW MAP GATES", "PASS" if rings == 0 and plume == 0 else "FAIL", flush=True)
    sys.exit(rings or plume)
