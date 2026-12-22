# SPDX-License-Identifier: GPL-3.0-or-later
"""The body's rigid parts, which rig joint moves each, and where every muscle starts and ends."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "flesh-fit")]
import shapes  # noqa: E402

MID = ("pelvis", "loin", "chest", "neck", "skull")
SIDE = ("clavicle", "scapula", "humerus", "forearm", "hand", "thigh", "shank", "foot")
GROUPS = [*MID, *(f"{s} {k}" for s in ("left", "right") for k in SIDE)]
_JOINT = {"clavicle": ("clavicle",), "humerus": ("uparm",), "forearm": ("lowarm",), "hand": ("wrist", "thumb", "index", "middle", "ring", "pinky"),
          "thigh": ("upleg",), "shank": ("lowleg",), "foot": ("foot", "talocrural", "subtalar", "transversetarsal", "ball")}


def of_joint(name):
    """The part a rig joint belongs to (the shoulder blade has no joint of its own)."""
    if name[:2] in ("l_", "r_") and "eye" not in name:
        side = "left " if name[0] == "l" else "right "
        for k, names in _JOINT.items():
            if any(n in name for n in names):
                return side + k
    for k, part in (("c_spine0", "loin"), ("c_spine1", "loin"), ("c_spine", "chest"), ("c_neck", "neck")):
        if name.startswith(k):
            return part
    return "pelvis" if name in ("body_world", "root") else "skull"


def of_bone(name):
    side = "right " if "right" in name.lower() else "left "
    for keys, part in ((("clavicle",), "clavicle"), (("scapula",), "scapula"), (("humerus",), "humerus"), (("radius", "ulna"), "forearm"),
                       (("femur",), "thigh"), (("patella", "tibia", "fibula"), "shank")):
        if any(k in name for k in keys):
            return side + part
    if name in shapes.LEG_BONES:
        return side + "foot"
    for names, part in ((shapes.SKULL, "skull"), (shapes.PELVIS, "pelvis")):
        if name in names:
            return part
    return "loin" if "lumbar" in name else "neck" if "cervical" in name or name in ("Atlas", "Axis") else "chest"


# start and end: P pelvis, B loin, T chest, N neck, K skull, C collarbone, S blade, H upper arm, F forearm, A hand, E thigh, L shank, O foot
_KEY = dict(zip("PBTNK", MID)) | dict(zip("CSHFAELO", SIDE))
_ENDS = {
    "TS": "pectoralis minor|serratus anterior|Ascending part of trapezius|Transverse part of trapezius", "TC": "subclavius",
    "NK SC": "Descending part of trapezius", "N S": "levator scapulae", "TN S": "rhomboid major|rhomboid minor",
    "PT": "external oblique|iliocostalis lumborum|longissimus thoracis|rectus abdominis|internal abdominal oblique|quadratus lumborum", "PB": "multifidus lumborum",
    "TN": "semispinalis thoracis|splenius cervicis", "TN K": "semispinalis capitis|splenius capitis", "TC K": "sternocleidomastoid",
    "NT": "scalenus anterior|scalenus medius|scalenus posterior|serratus posterior superior", "BT": "serratus posterior inferior", "BE": "psoas major",
    "PBT H": "latissimus dorsi", "SH": "Acromial part of deltoid|Spinal part of deltoid|subscapularis|supraspinatus|infraspinatus muscle|teres minor|teres major|coracobrachialis",
    "CH": "Clavicular part of deltoid|Clavicular part of pectoralis major", "TH": "Sternocostal part of pectoralis major|Abdominal part of pectoralis major",
    "SF": "Long head of biceps brachii|Short head of biceps brachii|Long head of triceps brachii",
    "HF": "brachialis|Lateral head of triceps brachii|Medial head of triceps brachii|anconeus|brachioradialis|supinator|Humeral head of pronator teres",
    "PE": "gluteus maximus|gluteus medius|gluteus minimus|tensor fasciae latae|iliacus|piriformis|obturator internus|obturator externus|quadratus femoris|pectineus"
          "|adductor longus|adductor brevis|adductor magnus|adductor minimus",
    "PL": "sartorius|rectus femoris|gracilis|Long head of biceps femoris|semitendinosus|semimembranosus",
    "EL": "vastus lateralis|vastus medialis|vastus intermedius|Short head of biceps femoris|popliteus",
}
_BY = {m: tuple(tuple(_KEY[c] for c in e) for e in (k.split() if " " in k else k)) for k, names in _ENDS.items() for m in names.split("|")}
PASSIVE = ("iliotibial tract", "calcaneal tendon", "transversus abdominis")  # sheets and tendons: they stretch but do not pull


def ends(muscle):
    """(parts it starts on, parts it ends on); None for a muscle that runs into the hand, the foot or along one part."""
    side = "right " if "right" in muscle.lower() else "left "
    plain = muscle.replace("Left ", "").replace("Right ", "").replace("left ", "").replace("right ", "")
    if plain not in _BY:
        return None
    return tuple(tuple(k if k in MID else side + k for k in e) for e in _BY[plain])


if __name__ == "__main__":
    print("known ends:", sum(ends(m) is not None for m in shapes.MUSCLES), "of", len(shapes.MUSCLES))
    print(sorted(set(_BY) - {m.replace("Left ", "").replace("left ", "") for m in shapes.MUSCLES}))
    print([m for m in shapes.MUSCLES if ends(m) is None and "ight" not in m])
    print({b: of_bone(b) for b in shapes.BONES if "ight" not in b and "rib" not in b})
