# SPDX-License-Identifier: GPL-3.0-or-later
"""Which setting moves the unified solver's shapes towards ZOZO's (slang-render cmd=, MoonHome): the side-by-side's
tunic and drape against ZOZO, for the unified solver as it is and with one setting changed at a time. Distance =
mean over the snapshots (side_by_side.py), ZOZO against a nudged ZOZO = the chaos floor."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import side_by_side as sbs  # noqa: E402

from orrunfx.cloth import materials  # noqa: E402
from orrunfx.solvers import cloth_unified  # noqa: E402

BASE_SHEETS = dict(materials.SHEETS)
_init = cloth_unified.UnifiedClothSolver.__init__


def variant(name: str) -> None:
    """Set one variant up (module state, before the Simulation is built)."""
    materials.SHEETS.clear()
    materials.SHEETS.update(BASE_SHEETS)
    opts = {}
    for part in name.split("+"):
        if part == "damp0":  # no membrane/bending damping (ZOZO takes none)
            for k, m in BASE_SHEETS.items():
                materials.SHEETS[k] = dataclasses.replace(materials.SHEETS[k], damping=0.0)
        elif part == "air0":
            opts["air_drag"] = 0.0
        elif part.startswith("fric"):  # friction x the number
            f = float(part[4:])
            for k in BASE_SHEETS:
                materials.SHEETS[k] = dataclasses.replace(materials.SHEETS[k], friction=BASE_SHEETS[k].friction * f)
        elif part.startswith("bend"):
            f = float(part[4:])
            for k in BASE_SHEETS:
                materials.SHEETS[k] = dataclasses.replace(materials.SHEETS[k], bend=BASE_SHEETS[k].bend * f)
        elif part.startswith("str"):
            f = float(part[3:])
            for k in BASE_SHEETS:
                materials.SHEETS[k] = dataclasses.replace(materials.SHEETS[k], stretch=BASE_SHEETS[k].stretch * f)
        elif part != "base":
            raise ValueError(part)

    def init(self, *a, **k):
        _init(self, *a, **{**k, **{kk: v for kk, v in opts.items()}})

    cloth_unified.UnifiedClothSolver.__init__ = init


def dist(r, ref) -> float:
    k = min(len(r["snaps"]), len(ref))
    return round(1000 * float(np.mean([np.linalg.norm(r["snaps"][i] - ref[i], axis=1).mean() for i in range(k)])), 2)


def main() -> int:
    from orrunfx.solvers import cloth_zozo

    if not cloth_zozo.available()[0]:
        sbs.main.__globals__["OUT"].mkdir(exist_ok=True)
        import importlib
        import subprocess
        import tomllib

        extra = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"][
            "optional-dependencies"]["zozo"]
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *extra], check=False)
        os.environ["ORRUNFX_ZOZO_ROOT"] = cloth_zozo.install(str(Path("zozo-install").resolve()))
        importlib.reload(cloth_zozo)
    rows = []
    for case in os.environ.get("CAL_CASES", "tunic,drape,layers").split(","):
        variant("base")
        ref = sbs.run(case, "zozo")["snaps"]
        floor = dist(sbs.run(case, "zozo", nudge=1e-4), ref)
        print(f"{case}: ZOZO chaos floor {floor} mm", flush=True)
        # round 1 (run 50776279372): ZOZO has no material damping and no air drag; without them the distance fell
        # 29 -> 21 mm (tunic) and 62 -> 24 mm (drape); friction and bending alone moved nothing much
        default = "damp0+air0,damp0+air0+str0.5,damp0+air0+bend2,damp0+air0+str0.5+bend2"
        for v in os.environ.get("CAL_VARIANTS", default).split(","):
            variant(v)
            try:
                r = sbs.run(case, "unified")
                row = {"case": case, "variant": v, "mm_vs_zozo": dist(r, ref), "floor": floor,
                       "crossings": r["crossings"], "penetrations": r["penetrations"]}
            except Exception as exc:  # noqa: BLE001
                row = {"case": case, "variant": v, "error": f"{type(exc).__name__}: {exc}"}
            print(row, flush=True)
            rows.append(row)
    print(json.dumps(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
