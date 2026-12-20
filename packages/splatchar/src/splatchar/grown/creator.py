# SPDX-License-Identifier: GPL-3.0-or-later
"""The character creator on grown skeletons (P2): sliders, presets and the genome a grown character keeps.

A grown character's creator state is its **genome** (L0 traits, never baked): sex (0 female .. 1 male), stature
(m) and the own parts of every skeleton measure and of the hand (``grown.skeleton``, ``grown.hand``). Sliders read
and move measures in population SDs (0 = the average of that sex, +-1 covers two people in three):

- each body or face slider is the mean z-score of its measures (``SLIDERS``);
- ``solve`` moves the targeted sliders with the smallest change of the own parts (the measures are linear in
  them: ``z = L u``). Height scales the body as the population does; every other slider holds the rest, and the
  neck and head height, so no segment is squeezed to make room (a longer leg makes a taller body);
- ``hand_size`` is the grown hand's length z-score (its own trait), kept when stature changes.

The genome travels in the character package's measurements (``genome_measurements`` / ``genome_from``), so a
saved character is re-derived from its traits, never from a baked shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import skeleton as G

# id, label, panel, measures (ANSUR names, see grown_body_ansur.json); cm shows the slider's mean measure
SLIDERS = (
    ("height", "Height", "body", ("stature",)),
    ("shoulder_width", "Shoulder width", "body", ("biacromialbreadth",)),
    ("chest", "Chest size", "body", ("chestbreadth", "chestdepth")),
    ("hips", "Hip width", "body", ("bicristalbreadth",)),
    ("torso_length", "Torso length", "body", ("pelvis", "trunk")),
    ("arm_length", "Arm length", "body", ("acromionradialelength", "radialestylionlength")),
    ("leg_length", "Leg length", "body", ("thigh", "shank")),
    ("hand_size", "Hand size", "body", ()),
    ("foot_size", "Foot size", "body", ("footlength", "footbreadthhorizontal")),
    ("head_length", "Head length", "face", ("headlength",)),
    ("head_width", "Head width", "face", ("headbreadth",)),
    ("head_height", "Head height", "face", ("tragiontopofhead",)),
    ("cheekbones", "Cheekbone width", "face", ("bizygomaticbreadth",)),
    ("face_length", "Face length", "face", ("mentonsellionlength",)),
    # P3 physique: girths (ANSUR II). Muscle and Body fat are the mean of their girths; moving one releases the
    # girths it is made of (and moving a girth releases them), every other slider holds
    (
        "muscle",
        "Muscle",
        "physique",
        ("bicepscircumferenceflexed", "forearmcircumferenceflexed", "calfcircumference", "neckcircumference"),
    ),
    (
        "body_fat",
        "Body fat",
        "physique",
        ("waistcircumference", "waistdepth", "buttockcircumference", "thighcircumference"),
    ),
    ("neck", "Neck", "physique", ("neckcircumference",)),
    ("chest_girth", "Chest girth", "physique", ("chestcircumference",)),
    ("waist", "Waist", "physique", ("waistcircumference",)),
    ("belly", "Belly", "physique", ("waistdepth",)),
    ("hip_girth", "Hip girth", "physique", ("buttockcircumference",)),
    ("thighs", "Thighs", "physique", ("thighcircumference",)),
    ("calves", "Calves", "physique", ("calfcircumference",)),
    ("upper_arms", "Upper arms", "physique", ("bicepscircumferenceflexed",)),
    ("forearms", "Forearms", "physique", ("forearmcircumferenceflexed",)),
    # breast form (MakeHuman's CC0 breast targets on the real-scan skin, ``tissue.breast_form``): own traits, no
    # survey measure; a woman's only (no effect on a man's or a child's body)
    ("breast_size", "Breast size", "physique", ()),
    ("breast_firmness", "Breast firmness", "physique", ()),
    ("breast_spacing", "Breast spacing", "physique", ()),
    ("breast_projection", "Breast projection", "physique", ()),
    ("breast_shape", "Breast shape (round / teardrop)", "physique", ()),
    ("breast_height", "Breast height", "physique", ()),
)
FORM = tuple(s[0] for s in SLIDERS if s[0].startswith("breast_"))  # sliders that are own traits, not measures
LIMIT = 3.0  # sliders run -3..3 SD
HAND = "hand_size"

PRESETS = (
    {"id": "tall", "label": "Tall", "panel": "body", "values": {"height": 1.8}},
    {
        "id": "petite",
        "label": "Petite",
        "panel": "body",
        "values": {"height": -1.6, "shoulder_width": -1.0, "hips": -0.6},
    },
    {"id": "long_legs", "label": "Long legs", "panel": "body", "values": {"leg_length": 1.6, "torso_length": -0.8}},
    {"id": "broad", "label": "Broad shoulders", "panel": "body", "values": {"shoulder_width": 2.0, "chest": 1.2}},
    {
        "id": "stocky",
        "label": "Stocky",
        "panel": "body",
        "values": {"height": -0.8, "chest": 1.5, "hips": 1.2, "leg_length": -1.2},
    },
    {"id": "long_head", "label": "Long head", "panel": "face", "values": {"head_length": 1.8, "head_width": -0.8}},
    {"id": "broad_face", "label": "Broad face", "panel": "face", "values": {"cheekbones": 1.8, "head_width": 1.2}},
    {
        "id": "small_head",
        "label": "Small head",
        "panel": "face",
        "values": {"head_length": -1.5, "head_width": -1.5, "head_height": -1.2},
    },
    {"id": "athletic", "label": "Athletic", "panel": "physique", "values": {"muscle": 1.5, "body_fat": -1.0}},
    {"id": "heavy", "label": "Heavy", "panel": "physique", "values": {"body_fat": 2.0, "belly": 2.2, "muscle": 0.5}},
    {"id": "slim", "label": "Slim", "panel": "physique", "values": {"body_fat": -1.3, "muscle": -0.6}},
    {
        "id": "curvy",
        "label": "Curvy",
        "panel": "physique",
        "values": {"hip_girth": 1.6, "thighs": 1.0, "waist": -0.6, "belly": -0.6},
    },
)
ADULT_AGE = 18.0
GENOME_PREFIX = "grown_"  # measurements keys: grown_sex, grown_stature, grown_trait_<name>


@dataclass
class Genome:
    """A grown character's L0 traits: sex, stature (m) and the own parts (``bone_*``, ``tissue_*``, the hand's)."""

    sex: float = 0.5
    stature: float | None = None
    traits: dict[str, float] = field(default_factory=dict)
    sculpt: dict[int, float] = field(default_factory=dict)  # L2: skin point -> outward offset (m), never inherited
    age: float = 30.0  # years; below ADULT_AGE the sex layer (genitals, breast form) is off

    @property
    def adult(self) -> bool:
        """Owner rule: intimate anatomy only on adult members; a child's body has no sex layer."""
        return float(self.age) >= ADULT_AGE

    def skeleton(self) -> G.GrownSkeleton:
        return G.grow_skeleton(self.sex, self.stature, self.traits)

    def body(self, name: str = "Grown", ligaments: bool = True):
        """The whole grown body (``grown.tissue.grow_body``): skeleton, muscle, fat and skin."""
        from .tissue import grow_body

        return grow_body(self.sex, self.stature, self.traits, self.sculpt, name=name, ligaments=ligaments)


def _spec(sid: str) -> tuple:
    return next(s for s in SLIDERS if s[0] == sid)


def _u(g: Genome) -> np.ndarray:
    names = G.measure_names()
    u = np.array([float(g.traits.get(G.trait_name(n), 0.0)) for n in names])
    mean, sd = G.mean_sd(g.sex)
    st = mean[0] if g.stature is None else g.stature
    u[0] = (st - mean[0]) / sd[0] / G.chol()[0, 0]
    return u


def _set_u(g: Genome, u: np.ndarray) -> Genome:
    names = G.measure_names()
    mean, sd = G.mean_sd(g.sex)
    t = dict(g.traits)
    t.update({G.trait_name(n): float(v) for n, v in zip(names[1:], u[1:], strict=True)})
    return replace(g, stature=float(mean[0] + sd[0] * G.chol()[0, 0] * u[0]), traits=t)


def _rows(sliders: list[str]) -> np.ndarray:
    """Each slider as a row over the measures' z-scores (its mean)."""
    names = G.measure_names()
    A = np.zeros((len(sliders), len(names)))
    for i, sid in enumerate(sliders):
        ms = _spec(sid)[3]
        for m in ms:
            A[i, names.index(m)] = 1.0 / len(ms)
    return A


def _stature(g: Genome) -> float:
    return float(G.mean_sd(g.sex)[0][0]) if g.stature is None else float(g.stature)


def _hand_z(g: Genome) -> float:
    """The hand's length z-score (P1's own table; its stature table is a hair off ANSUR's skeleton means, so the
    average body's hand reads about 0.005 SD)."""
    from .hand import HAND_STATURE_R, reference

    m, s = reference(g.sex, "stature")
    zs = (_stature(g) - m) / s
    return float(HAND_STATURE_R * zs + np.sqrt(1 - HAND_STATURE_R**2) * float(g.traits.get("hand_length", 0.0)))


def _with_hand_z(g: Genome, z: float) -> Genome:
    from .hand import HAND_STATURE_R, reference

    m, s = reference(g.sex, "stature")
    zs = (_stature(g) - m) / s
    t = dict(g.traits)
    t["hand_length"] = float((z - HAND_STATURE_R * zs) / np.sqrt(1 - HAND_STATURE_R**2))
    return replace(g, traits=t)


def read(g: Genome) -> dict[str, float]:
    """Every slider's value (SD) for a genome."""
    z = G.chol() @ _u(g)
    ids = [s[0] for s in SLIDERS if s[0] != HAND and s[0] not in FORM]
    out = dict(zip(ids, (_rows(ids) @ z).tolist(), strict=True))
    out[HAND] = _hand_z(g)
    out.update({k: float(g.traits.get(k, 0.0)) for k in FORM})
    return {s[0]: out[s[0]] for s in SLIDERS}


LENGTHS = ("torso_length", "leg_length")  # sliders whose change makes the body taller (stature is their sum)
CERVICALE = ("ankle_height", "shank", "thigh", "pelvis", "trunk")  # stature minus these = neck and head


def _neck_row(sex: float) -> np.ndarray:
    """The neck-and-head height (stature minus the cervicale's height) as a row over the measures' z-scores (m)."""
    names = G.measure_names()
    _mean, sd = G.mean_sd(sex)
    r = np.zeros(len(names))
    r[0] = sd[0]
    for k in CERVICALE:
        r[names.index(k)] = -sd[names.index(k)]
    return r


TARGET_W, HOLD_W, HARD_W = 10.0, 1.0, 100.0


def _overlapping(ids: set[str]) -> set[str]:
    """Sliders sharing a measure with any of ``ids`` (Body fat and Waist...): they move together, so neither holds
    the other."""
    ms = {m for sid in ids for m in _spec(sid)[3]}
    return {s[0] for s in SLIDERS if s[0] not in ids and set(s[3]) & ms}


def _held_rows(sex: float) -> np.ndarray:
    """Rows (over z) no slider may trade away: the neck and head height, the ankle height (in no slider) and the
    split between the measures of each two-measure slider (thigh against shank, pelvis against trunk...)."""
    names = G.measure_names()
    rows = [_neck_row(sex), np.eye(len(names))[names.index("ankle_height")]]
    for _sid, _label, _panel, ms in SLIDERS:
        if len(ms) == 2:
            r = np.zeros(len(names))
            r[names.index(ms[0])], r[names.index(ms[1])] = 1.0, -1.0
            rows.append(r)
    return np.array(rows)


def solve(g: Genome, targets: dict[str, float]) -> dict:
    """Move the targeted sliders to their values (clamped to +-3 SD) with the smallest change of the own parts.

    - ``height`` scales the body as the population does: every other measure keeps its own part, so lengths and
      breadths follow stature by the survey's correlations (their slider values move with it).
    - Any other slider holds every other slider where it was, the neck and head height and the ankle height.
      Moving torso or leg
      length releases height instead (stature is the sum of the segments, so a longer leg makes a taller body).

    Returns the new genome, every slider's value and the largest miss (SD)."""
    unknown = set(targets) - {s[0] for s in SLIDERS}
    if unknown:
        raise ValueError(f"unknown sliders {sorted(unknown)}; sliders: {[s[0] for s in SLIDERS]}")
    want = {k: float(np.clip(v, -LIMIT, LIMIT)) for k, v in targets.items()}
    if "height" in want:
        hand = read(g)[HAND]
        mean, sd = G.mean_sd(g.sex)
        g = _with_hand_z(replace(g, stature=float(mean[0] + sd[0] * want["height"])), hand)
    form = {k: v for k, v in want.items() if k in FORM}
    if form:
        g = replace(g, traits={**g.traits, **form})
    rest = {k: v for k, v in want.items() if k not in ("height", HAND) and k not in FORM}
    if rest:
        now = read(g)
        free = {"height"} if (set(rest) & set(LENGTHS)) and "height" not in want else set()
        free |= {k for k in _overlapping(set(rest)) if k not in want}
        ids = [s[0] for s in SLIDERS if s[0] != HAND and s[0] not in FORM and s[0] not in free]
        L = G.chol()
        held = _held_rows(g.sex)
        # weights: what the body cannot give (neck, ankle, each slider's split) >> the moved sliders >> the rest
        w = np.array([TARGET_W if k in want else HOLD_W for k in ids] + [HARD_W] * len(held))
        A = np.vstack([_rows(ids) @ L, held @ L])
        u = _u(g)
        z = L @ u
        goal = np.concatenate([[rest.get(k, now[k]) for k in ids], held @ z])
        du = np.linalg.lstsq(w[:, None] * A, w * (goal - A @ u), rcond=None)[0]
        hand = now[HAND] if HAND not in want else want[HAND]
        g = _with_hand_z(_set_u(g, u + du), hand)
    if HAND in want:
        g = _with_hand_z(g, want[HAND])
    got = read(g)
    return {"genome": g, "values": got, "error": float(max((abs(got[k] - v) for k, v in want.items()), default=0.0))}


def describe(g: Genome) -> list[dict]:
    """Slider specs for the Create panel: id, label, panel, min, max, default, value and the measure in cm."""
    vals = read(g)
    m = G.measures_from(g.sex, g.stature, g.traits)
    mean, sd = G.mean_sd(g.sex)
    names = G.measure_names()
    out = []
    for sid, label, panel, ms in SLIDERS:
        if sid in FORM:
            cm, per = 0.0, 0.0
        elif sid == HAND:
            gs_hand = G._hand_ratio(g.sex, m["stature"], g.traits)
            cm, per = 100.0 * gs_hand[2], 100.0 * gs_hand[2] * 0.05
        else:
            cm = 100.0 * float(np.mean([m[k] for k in ms]))
            per = 100.0 * float(np.mean([sd[names.index(k)] for k in ms]))
        out.append(
            {
                "id": sid,
                "label": label,
                "panel": panel,
                "min": -LIMIT,
                "max": LIMIT,
                "default": 0.0,
                "value": round(vals[sid], 4),
                "cm": round(cm, 2),
                "cm_per_unit": round(per, 3),
            }
        )
    return out


def presets() -> list[dict]:
    return [dict(p) for p in PRESETS]


def apply_preset(g: Genome, preset: str, amount: float = 1.0) -> dict:
    p = next((p for p in PRESETS if p["id"] == preset), None)
    if p is None:
        raise ValueError(f"unknown preset {preset!r}; presets: {[q['id'] for q in PRESETS]}")
    now = read(g)
    a = float(np.clip(amount, 0.0, 1.0))
    return solve(g, {k: now[k] + a * (v - now[k]) for k, v in p["values"].items()})


# The default woman's build (owner choice 2026-12-20): the private female reference sculpt's girths, measured on
# the average woman's skeleton, as survey z-scores. Against the army survey she is very thin (forearm -3.9 SD), but
# the army's spread is narrow (fitness and weight standards): against US civilian women (CDC NHANES 2017-2018, ages
# 20-60, weighted) her waist and hips are at the 1.8th percentile and her upper arm at the 15th, a real slim woman.
# Her full girths would weigh 44 kg at 1.63 m (BMI 16.6, underweight), so her z-scores are scaled by REFERENCE_SCALE
# to the WHO healthy floor (BMI 18.5): her proportions on a slim healthy woman. Only these numbers come from the
# sculpt. The army average stays Genome(0.0) and is reachable with the sliders.
REFERENCE_WOMAN_Z = {
    "neckcircumference": 0.75, "chestcircumference": -2.67, "waistcircumference": -1.69, "waistdepth": -1.53,
    "buttockcircumference": -2.24, "thighcircumference": -3.05, "calfcircumference": -3.75,
    "bicepscircumferenceflexed": -1.27, "forearmcircumferenceflexed": -3.88, "chestdepth": -2.18,
    "chestbreadth": -1.16,
}
REFERENCE_SCALE = 2.2 / 3.88


def default_genome(sex: float) -> Genome:
    """A new character's genome with nothing drawn: a woman (sex < 0.5) has the reference build
    (``REFERENCE_WOMAN_Z``), stature and bones at the survey mean; anyone else is the survey average."""
    if sex >= 0.5:
        return Genome(float(sex))
    names = G.measure_names()
    mean, sd = G.mean_sd(sex)
    m = G.measures_from(sex)
    for k, z in REFERENCE_WOMAN_Z.items():
        i = names.index(k)
        m[k] = float(mean[i] + sd[i] * z * REFERENCE_SCALE)
    t = {k: v for k, v in G.own_parts(sex, m).items() if k != G.trait_name(names[0])}
    return Genome(float(sex), None, t)


def random_genome(seed: int, sex: float | None = None) -> Genome:
    """A member of the population: stature and every own part drawn from the survey (seeded)."""
    rng = np.random.default_rng(int(seed))
    s = float(rng.integers(0, 2)) if sex is None else float(sex)
    mean, sd = G.mean_sd(s)
    names = G.measure_names()
    t = {G.trait_name(n): float(rng.standard_normal()) for n in names[1:]}
    t["hand_length"], t["hand_breadth"] = float(rng.standard_normal()), float(rng.standard_normal())
    return Genome(s, float(mean[0] + sd[0] * rng.standard_normal()), t)


def genome_measurements(g: Genome) -> dict[str, float]:
    m = G.measures_from(g.sex, g.stature, g.traits)
    out = {GENOME_PREFIX + "sex": float(g.sex), GENOME_PREFIX + "stature": float(m["stature"]),
           GENOME_PREFIX + "age": float(g.age)}
    out.update({f"{GENOME_PREFIX}trait_{k}": float(v) for k, v in g.traits.items()})
    out.update({f"{GENOME_PREFIX}sculpt_{int(k)}": float(v) for k, v in g.sculpt.items() if v != 0.0})
    return out


def genome_from(measurements: dict) -> Genome | None:
    """The genome a grown character's package keeps, or None for a character that was not grown."""
    if GENOME_PREFIX + "stature" not in measurements:
        return None
    pre = f"{GENOME_PREFIX}trait_"
    t = {k[len(pre) :]: float(v) for k, v in measurements.items() if k.startswith(pre)}
    sex = float(measurements.get(GENOME_PREFIX + "sex", 0.5))
    sp = f"{GENOME_PREFIX}sculpt_"
    sc = {int(k[len(sp) :]): float(v) for k, v in measurements.items() if k.startswith(sp)}
    age = float(measurements.get(GENOME_PREFIX + "age", 30.0))
    return Genome(sex, float(measurements[GENOME_PREFIX + "stature"]), t, sc, age)


__all__ = [
    "Genome",
    "PRESETS",
    "SLIDERS",
    "apply_preset",
    "describe",
    "genome_from",
    "genome_measurements",
    "presets",
    "random_genome",
    "read",
    "solve",
]
