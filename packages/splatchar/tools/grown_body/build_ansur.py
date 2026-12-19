# SPDX-License-Identifier: GPL-3.0-or-later
"""Build ``data/grown_body_ansur.json``: the population statistics a grown skeleton is sized from.

Source: ANSUR II, the 2012 US Army anthropometric survey (Gordon et al. 2014), public domain (a work of the US
government): 4,082 men and 1,986 women, measures in mm. The public CSVs ("ANSUR II MALE Public.csv",
"ANSUR II FEMALE Public.csv") are published by the OPEN Design Lab (Penn State); any copy of those two files works,
for example ``git clone https://github.com/senihberkay/US-Army-ANSUR-II``.

    python -I tools/grown_body/build_ansur.py <folder with the two CSVs> src/splatchar/data/grown_body_ansur.json

Writes, per sex, the mean and SD (metres) of each skeletal measure in ``MEASURES``, the pooled within-sex
correlation matrix, its Cholesky factor (each measure = its regression on the measures before it + its own part),
and every measure's heritability with its source. ``own_heritability`` is the heritability each measure's own
part needs so that the whole measure (stature's share plus its own) inherits with the published value.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

# order matters: each measure is conditioned on the ones before it (stature first, as the hand does)
# Segments between landmarks are differences of ANSUR heights; the neck and head (stature minus cervicale height) is
# what stature leaves, so it is not a measure of its own (the set would be singular).
SEGMENTS = {
    "ankle_height": ("lateralmalleolusheight", None),
    "shank": ("lateralfemoralepicondyleheight", "lateralmalleolusheight"),
    "thigh": ("trochanterionheight", "lateralfemoralepicondyleheight"),
    "pelvis": ("iliocristaleheight", "trochanterionheight"),
    "trunk": ("cervicaleheight", "iliocristaleheight"),
}
MEASURES = (
    "stature",
    "ankle_height",
    "shank",
    "thigh",
    "pelvis",
    "trunk",
    "acromionradialelength",
    "radialestylionlength",
    "biacromialbreadth",
    "bicristalbreadth",
    "chestbreadth",
    "chestdepth",
    "footlength",
    "footbreadthhorizontal",
    "bimalleolarbreadth",
    "headlength",
    "headbreadth",
    "tragiontopofhead",
    "bizygomaticbreadth",
    "mentonsellionlength",
)
# P3: soft-tissue measures, after every skeletal one (so the skeleton's Cholesky block is unchanged): each is its
# regression on the skeleton (and the girths before it) plus its own part, the heritable ``tissue_<m>`` trait.
# ANSUR's waist circumference and depth are taken at the omphalion (navel), so they are the belly's girth and depth.
TISSUE = (
    "waistcircumference",
    "bicepscircumferenceflexed",
    "waistdepth",
    "buttockcircumference",
    "thighcircumference",
    "calfcircumference",
    "forearmcircumferenceflexed",
    "chestcircumference",
    "neckcircumference",
)
ALL = MEASURES + TISSUE
WEIGHT = "weightkg"  # kept as a reference statistic (not a measure): the field body's mass is checked against it

TWINS_UK = "Chinappen-Horsley et al. 2008, PLoS ONE 3(3):e1752 (TwinsUK DXA, 3,751 women; CC BY)"
BELGIAN = (
    "Dupae, Defrise-Gussenhoven and Susanne 1982, Acta Genet Med Gemellol 31 "
    "(Falconer 2(rMZ-rDZ), capped at rMZ, mean of sexes)"
)
PEROLA = "Perola et al. 2007, PLoS Genet 3(6):e97 (stature, 8 countries), as cited by Chinappen-Horsley 2008"
ASSUMED = "assumed: no twin estimate found; typical of skeletal breadths (0.6)"
SELBY = "Selby et al. 1990, Int J Obes 14:593 (NHLBI male twins: adjusted waist index 0.46, skinfolds ~0.6)"
NARKIEWICZ = "Narkiewicz et al. 1999, J Hypertens 17:27 (female twins: BMI 0.79, waist and hip significant)"
FAT_H2 = (0.6, "between " + SELBY + " and " + NARKIEWICZ)
MUSCLE_H2 = (0.6, "assumed: no twin estimate for limb girths found; set as the fat girths' value")


def falconer(mz: float, dz: float) -> float:
    return min(2.0 * (mz - dz), mz)


def _belgian(m: tuple[float, float], f: tuple[float, float]) -> float:
    return round(0.5 * (falconer(*m) + falconer(*f)), 3)


# heritability of each measure: (value, source). Segment lengths take the bone that spans them.
HERITABILITY = {
    "stature": (0.81, PEROLA),
    "ankle_height": (0.6, ASSUMED),
    "shank": (0.65, TWINS_UK + ", tibia length"),
    "thigh": (0.73, TWINS_UK + ", femur length"),
    "pelvis": (0.6, ASSUMED),
    "trunk": (0.65, TWINS_UK + ", spine length"),
    "acromionradialelength": (0.57, TWINS_UK + ", humerus length"),
    "radialestylionlength": (0.68, TWINS_UK + ", radius length"),
    "biacromialbreadth": (_belgian((0.741, 0.259), (0.697, 0.284)), BELGIAN + ", biacromial diameter"),
    "bicristalbreadth": (_belgian((0.787, 0.279), (0.842, 0.586)), BELGIAN + ", biiliac diameter"),
    "chestbreadth": (0.6, ASSUMED),
    "chestdepth": (0.6, ASSUMED),
    "footlength": (0.6, ASSUMED),
    "footbreadthhorizontal": (0.6, ASSUMED),
    "bimalleolarbreadth": (0.6, ASSUMED),
    "headlength": (_belgian((0.857, 0.414), (0.783, 0.480)), BELGIAN + ", head length"),
    "headbreadth": (_belgian((0.833, 0.355), (0.771, 0.485)), BELGIAN + ", head breadth"),
    "tragiontopofhead": (0.6, ASSUMED),
    "bizygomaticbreadth": (0.6, ASSUMED),
    "mentonsellionlength": (0.6, ASSUMED),
    "waistcircumference": FAT_H2,
    "waistdepth": FAT_H2,
    "buttockcircumference": FAT_H2,
    "thighcircumference": FAT_H2,
    "bicepscircumferenceflexed": MUSCLE_H2,
    "calfcircumference": MUSCLE_H2,
    "forearmcircumferenceflexed": MUSCLE_H2,
    "chestcircumference": MUSCLE_H2,
    "neckcircumference": MUSCLE_H2,
}


def read(path: Path) -> np.ndarray:
    with open(path, encoding="latin-1", newline="") as fh:
        rows = list(csv.DictReader(fh))

    def value(r, m):
        if m in SEGMENTS:
            top, low = SEGMENTS[m]
            return float(r[top]) - (float(r[low]) if low else 0.0)
        return float(r[m])

    return np.array([[value(r, m) for m in ALL] for r in rows]) / 1000.0


def read_weight(path: Path) -> np.ndarray:
    with open(path, encoding="latin-1", newline="") as fh:
        return np.array([float(r[WEIGHT]) / 10.0 for r in csv.DictReader(fh)])  # ANSUR stores 0.1 kg


def own_heritability(chol: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Heritability of each measure's own part so the whole measure's mid-parent slope is ``h``: the slope of
    z_k = sum_i L_ki u_i is sum_i L_ki^2 h_own_i when the own parts u_i are inherited independently."""
    out = np.zeros(len(h))
    for k in range(len(h)):
        rest = float(np.sum(chol[k, :k] ** 2 * out[:k]))
        out[k] = np.clip((h[k] - rest) / chol[k, k] ** 2, 0.05, 0.98)
    return out


def build(folder: Path) -> dict:
    data = {
        "male": read(folder / "ANSUR II MALE Public.csv"),
        "female": read(folder / "ANSUR II FEMALE Public.csv"),
    }
    out = {
        "source": "ANSUR II (US Army 2012 anthropometric survey, Gordon et al. 2014), public domain; "
        "built by tools/grown_body/build_ansur.py",
        "license": "public-domain",
        "measures": list(ALL),
        "tissue": list(TISSUE),
        "segments": {k: list(v) for k, v in SEGMENTS.items()},
        "units": "m",
    }
    zs, n = [], []
    for sex, x in data.items():
        w = read_weight(folder / f"ANSUR II {sex.upper()} Public.csv")
        out[sex] = {
            "n": len(x),
            "mean": x.mean(0).round(5).tolist(),
            "sd": x.std(0, ddof=1).round(5).tolist(),
            "weight_kg": [round(float(w.mean()), 2), round(float(w.std(ddof=1)), 2)],
        }
        zs.append(np.corrcoef(x, rowvar=False) * (len(x) - 1))
        n.append(len(x) - 1)
    corr = sum(zs) / sum(n)
    chol = np.linalg.cholesky(corr)
    h = np.array([HERITABILITY[m][0] for m in ALL])
    out["correlation"] = corr.round(4).tolist()
    out["cholesky"] = chol.round(5).tolist()
    out["heritability"] = {m: {"h2": HERITABILITY[m][0], "source": HERITABILITY[m][1]} for m in ALL}
    out["own_heritability"] = own_heritability(chol, h).round(4).tolist()
    return out


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    d = build(src)
    dst.write_text(json.dumps(d, indent=1) + "\n")
    print(f"wrote {dst}: {len(d['measures'])} measures, n = {d['male']['n']} men, {d['female']['n']} women")
    print("own heritability:", dict(zip(d["measures"], d["own_heritability"], strict=True)))
