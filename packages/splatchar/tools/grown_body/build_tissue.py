# SPDX-License-Identifier: GPL-3.0-or-later
"""Build ``data/grown_body_tissue.json``: the published numbers grown muscle and fat (P3) are sized and checked by.

    python -I tools/grown_body/build_tissue.py <ANSUR II CSV folder> src/splatchar/data/grown_body_tissue.json

* **Girth levels** (ANSUR II, public domain): the height of each trunk girth's landmark as a share of stature, per
  sex (chest at the bust point / nipple, waist at the omphalion, buttock at its greatest protrusion, the thigh girth
  just below the gluteal furrow, taken at crotch height).
* **Subcutaneous fat per body segment**: Störchle et al. 2018, Sci Rep 8:16268 (CC BY 4.0), Table 5: ultrasound at
  216 random sites in ten young men (BMI 20.0-28.4), SAT thickness with embedded fibrous structures (``d_IM,BS``),
  mm: the ten men's minimum, maximum and mean per segment. The same paper: SAT is about 80% of total body fat.
* **Female / male SAT ratio** at the eight standard ultrasound sites: Sengeis et al. 2019, Scand J Med Sci Sports
  29:1774 (open access), medians of adult female vs male elite judokas.
* **Densities**: Siri's two-compartment model (fat 0.9007 kg/L, fat-free mass 1.100 kg/L).
* **Lung air**: functional residual capacity (ECCS, Quanjer et al. 1993): FRC = a H + b age + c (H in m, litres).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

LEVELS = ("chestheight", "waistheightomphalion", "buttockheight", "crotchheight")

# Störchle 2018 Table 5, d_IM,BS (mm) for P1..P10
STORCHLE_SEGMENTS = {
    "head": (0.52, 1.08, 1.27, 0.49, 2.20, 2.91, 1.25, 0.40, 1.06, 1.54),
    "neck": (0.50, 1.20, 1.51, 1.19, 2.09, 2.45, 0.67, 0.79, 3.14, 1.43),
    "anterior_trunk": (1.98, 3.19, 4.13, 2.90, 4.14, 4.84, 5.27, 6.40, 6.12, 7.98),
    "posterior_trunk": (2.66, 2.03, 3.56, 3.20, 2.84, 4.04, 3.86, 4.54, 4.99, 5.91),
    "upper_arm": (0.97, 2.19, 2.02, 2.74, 3.29, 2.65, 3.49, 2.90, 4.19, 5.53),
    "forearm": (0.52, 0.58, 1.37, 0.63, 0.99, 1.30, 1.61, 0.73, 2.41, 1.37),
    "hand": (0.22, 0.26, 0.19, 0.36, 0.45, 0.58, 0.55, 0.20, 0.28, 0.22),
    "buttock": (7.71, 8.10, 7.92, 12.62, 10.83, 12.85, 16.99, 17.93, 11.08, 14.36),
    "thigh": (2.57, 3.28, 3.80, 4.58, 4.25, 4.52, 8.49, 7.06, 7.59, 11.08),
    "leg": (1.53, 1.48, 1.56, 2.03, 3.23, 2.64, 4.08, 2.22, 3.60, 5.63),
    "foot": (0.19, 0.24, 0.24, 0.37, 0.84, 0.50, 0.56, 0.33, 0.35, 0.31),
}
STORCHLE_BMI = (20.0, 21.1, 21.8, 25.8, 25.8, 20.4, 28.4, 22.7, 23.2, 27.0)
# Sengeis 2019: medians (mm) of adult females / males at the eight standard sites
SENGEIS_SITES = {
    "upper_abdomen": (4.9, 2.2),
    "lower_abdomen": (12.1, 5.1),
    "erector_spinae": (5.9, 3.7),
    "distal_triceps": (6.0, 2.3),
    "brachioradialis": (2.1, 0.5),
    "lateral_thigh": (22.5, 4.2),
    "front_thigh": (8.2, 2.5),
    "medial_calf": (4.9, 1.4),
}


def levels(path: Path) -> dict[str, float]:
    with open(path, encoding="latin-1", newline="") as fh:
        rows = list(csv.DictReader(fh))
    st = np.array([float(r["stature"]) for r in rows])
    return {k: round(float(np.mean([float(r[k]) for r in rows] / st)), 4) for k in LEVELS}


def build(folder: Path) -> dict:
    seg = {k: {"min": min(v), "max": max(v), "mean": round(float(np.mean(v)), 3)} for k, v in STORCHLE_SEGMENTS.items()}
    return {
        "source": "built by tools/grown_body/build_tissue.py; sources in its docstring and below",
        "levels": {
            "source": "ANSUR II (Gordon et al. 2014), public domain: landmark height / stature, mean per sex",
            "male": levels(folder / "ANSUR II MALE Public.csv"),
            "female": levels(folder / "ANSUR II FEMALE Public.csv"),
        },
        "sat_segments_male_mm": {
            "source": "Stoerchle et al. 2018, Sci Rep 8:16268 (CC BY 4.0), Table 5 d_IM,BS; ten men, BMI "
            f"{min(STORCHLE_BMI)}-{max(STORCHLE_BMI)}",
            "segments": seg,
        },
        "sat_share_of_body_fat": {"value": 0.8, "source": "Stoerchle et al. 2018 (as cited there, refs 35-37)"},
        "sat_female_male_ratio": {
            "source": "Sengeis et al. 2019, Scand J Med Sci Sports 29:1774, medians of adult judokas (female, male mm)",
            "sites": {k: {"female": f, "male": m, "ratio": round(f / m, 3)} for k, (f, m) in SENGEIS_SITES.items()},
        },
        "density_kg_per_l": {"fat": 0.9007, "fat_free": 1.100, "source": "Siri 1961 two-compartment model"},
        "frc_l": {
            "source": "ECCS reference equations (Quanjer et al. 1993, Eur Respir J 6 Suppl 16): FRC = a H + b age + c",
            "male": {"a": 2.34, "b": 0.009, "c": -1.09},
            "female": {"a": 2.24, "b": 0.001, "c": -1.00},
            "age": 30,
        },
    }


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    d = build(src)
    dst.write_text(json.dumps(d, indent=1) + "\n")
    print(f"wrote {dst}: levels {d['levels']['male']} / {d['levels']['female']}")
