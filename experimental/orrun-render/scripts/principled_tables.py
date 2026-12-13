"""Convert Cycles' precomputed BSDF tables (intern/cycles/scene/shader.tables, Apache-2.0, Blender
Foundation) into ``orrunrender/data/principled_tables.npz``.

Usage: ``python scripts/principled_tables.py path/to/shader.tables``. The file is fetched from
https://raw.githubusercontent.com/blender/blender/main/intern/cycles/scene/shader.tables. Only the tables
the Principled BSDF port uses are kept (GGX energy, glass energy both ways, generalized Schlick albedo,
Zeltner 2022 sheen LTC). Layout is Cycles' own: index = x + nx * (y + ny * z), x fastest.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

KEEP = ("ggx_E", "ggx_Eavg", "ggx_glass_E", "ggx_glass_Eavg", "ggx_glass_inv_E", "ggx_glass_inv_Eavg",
        "ggx_gen_schlick_ior_s", "ggx_gen_schlick_s", "sheen_ltc")


def parse(text: str) -> dict[str, np.ndarray]:
    out = {}
    for m in re.finditer(r"static const float table_(\w+)\[(\d+)\]\s*=\s*\{(.*?)\};", text, re.S):
        name, n, body = m.group(1), int(m.group(2)), m.group(3)
        if name not in KEEP:
            continue
        vals = np.array([float(v.rstrip("f")) for v in re.findall(r"-?[\d.]+(?:e[-+]?\d+)?f?", body)],
                        dtype=np.float32)
        if vals.size != n:
            raise ValueError(f"{name}: {vals.size} values, expected {n}")
        out[name] = vals
    missing = set(KEEP) - set(out)
    if missing:
        raise ValueError(f"tables not found: {sorted(missing)}")
    return out


def main() -> None:
    src = Path(sys.argv[1])
    tabs = parse(src.read_text())
    dst = Path(__file__).resolve().parents[1] / "src" / "orrunrender" / "data" / "principled_tables.npz"
    np.savez_compressed(dst, source="Blender Cycles intern/cycles/scene/shader.tables (Apache-2.0)", **tabs)
    print(dst, {k: v.size for k, v in tabs.items()})


if __name__ == "__main__":
    main()
