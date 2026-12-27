# SPDX-License-Identifier: GPL-3.0-or-later
"""The bones and muscles of a character's flesh: which skin each one follows, the body's rigid parts, the rig joint that moves
each part, and where every muscle starts and ends. Hands, face, throat and pelvic floor are left out."""

from __future__ import annotations

ORD = ["First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth", "Eleventh", "Twelfth"]


def _sides(names):
    """Left names, then their right twins."""
    return [*names, *(n.replace("Left", "Right").replace("left", "right") for n in names)]


def _low(names):
    return [n.lower() for n in names]


SPINE = ["Atlas", "Axis", *(f"{o} cervical vertebra" for o in ORD[2:7]), *(f"{o} thoracic vertebra" for o in ORD), *(f"{o} lumbar vertebra" for o in ORD[:5])]
SKULL = ["Frontal bone", "Occipital bone", "Sphenoid bone", "Mandible", *_sides(["Left parietal bone", "Left temporal bone", "Left maxilla", "Left zygomatic bone", "Left nasal bone"])]
PELVIS = ["Sacrum", *_sides(["Left hip bone"])]
RIBS = _sides([f"Left {o} rib" for o in _low(ORD)])
FOOT = ["Left talus", "Left calcaneus", "Navicular bone of left foot", "Left cuboid bone", "Left medial cuneiform bone", "Left intermediate cuneiform bone",
        "Left lateral cuneiform bone", *(f"Left {o} metatarsal bone" for o in _low(ORD[:5]))]

# bones that move as one piece are fitted as one piece
WHOLE = {"skull": SKULL, "pelvis": PELVIS, "left foot": FOOT, "right foot": _sides(FOOT)[len(FOOT):]}
ARM_BONES = _sides(["Left humerus", "Left radius", "Left ulna"])
LEG_BONES = _sides(["Left femur", "Left patella", "Left tibia", "Left fibula", *FOOT])
BONES = [*SKULL, *SPINE, "Manubrium", "Body of sternum", *RIBS, *_sides(["Left clavicle", "Left scapula"]), *PELVIS, *ARM_BONES, *LEG_BONES]

TRUNK = _sides([
    "Left pectoralis minor", "Left serratus anterior", "Left subclavius", "Ascending part of left trapezius", "Transverse part of left trapezius",
    "Descending part of left trapezius", "Left levator scapulae", "Left rhomboid major", "Left rhomboid minor", "Left external oblique",
    "Left iliocostalis lumborum", "Left iliocostalis thoracis", "Left longissimus thoracis", "Left semispinalis capitis", "Left semispinalis thoracis",
    "Left splenius capitis", "Left splenius cervicis", "Left sternocleidomastoid", "Left scalenus anterior", "Left scalenus medius", "Left scalenus posterior",
    "Left serratus posterior inferior", "Left serratus posterior superior", "Left psoas major"])
SHOULDER = _sides([
    "Acromial part of left deltoid", "Clavicular part of left deltoid", "Spinal part of left deltoid", "Clavicular part of left pectoralis major",
    "Sternocostal part of left pectoralis major", "Abdominal part of left pectoralis major", "Left subscapularis", "Left supraspinatus",
    "Left infraspinatus muscle", "Left teres minor", "Left teres major", "Left coracobrachialis"])
ARM = _sides([
    "Long head of left biceps brachii", "Short head of left biceps brachii", "Left brachialis", "Long head of left triceps brachii",
    "Lateral head of left triceps brachii", "Medial head of left triceps brachii", "Left anconeus", "Left brachioradialis", "Left supinator",
    "Humeral head of left pronator teres", "Left flexor carpi radialis", "Left palmaris longus", "Humeral head of left flexor carpi ulnaris",
    "Ulnar head of left flexor carpi ulnaris", "Left flexor digitorum superficialis", "Left flexor digitorum profundus", "Left flexor pollicis longus",
    "Left extensor carpi radialis longus", "Left extensor carpi radialis brevis", "Left extensor digitorum", "Left extensor carpi ulnaris",
    "Left abductor pollicis longus", "Left extensor pollicis longus"])
HIP = _sides([
    "Left gluteus maximus", "Left gluteus medius", "Left gluteus minimus", "Left tensor fasciae latae", "Left iliotibial tract", "Left iliacus",
    "Left piriformis", "Left obturator internus", "Left obturator externus", "Left quadratus femoris"])
LEG = _sides([
    "Left sartorius", "Left rectus femoris", "Left vastus lateralis", "Left vastus medialis", "Left vastus intermedius", "Left pectineus", "Left gracilis",
    "Left adductor longus", "Left adductor brevis", "Left adductor magnus", "Left adductor minimus", "Long head of left biceps femoris",
    "Short head of left biceps femoris", "Left semitendinosus", "Left semimembranosus", "Left popliteus", "Lateral head of left gastrocnemius",
    "Medial head of left gastrocnemius", "Left soleus", "Left plantaris", "Left calcaneal tendon", "Left tibialis anterior", "Left tibialis posterior",
    "Left extensor digitorum longus", "Left extensor hallucis longus", "Left fibularis longus", "Left fibularis brevis", "Left flexor digitorum longus",
    "Left flexor hallucis longus", "Left abductor hallucis", "Left flexor digitorum brevis"])
# not in BodyParts3D 4.0; from Z-Anatomy (atlas_z.npz)
EXTRA = _sides(["Left latissimus dorsi", "Left rectus abdominis", "Left internal abdominal oblique", "Left transversus abdominis",
                "Left quadratus lumborum", "Left multifidus lumborum"])
MUSCLES = [*TRUNK, *EXTRA, *SHOULDER, *ARM, *HIP, *LEG]


# the broad back muscle lies on the trunk; only its end at the arm bone goes with the shoulder
ARM_END = {f"{s} latissimus dorsi": (f"{s} humerus", f"{s.lower()} shoulder", 0.05) for s in ("Left", "Right")}  # bone, skin, reach [m]


def follows(name):
    """Whose skin a shape goes with: its own limb's, the trunk's, or the trunk's and one limb's."""
    side = "right" if "right" in name.lower() else "left"
    for part, names in (("arm", ARM_BONES + ARM), ("shoulder", SHOULDER), ("leg", LEG_BONES + LEG), ("hip", HIP)):
        if name in names:
            return f"{side} {part}"
    return "trunk"


MID = ("pelvis", "loin", "chest", "neck", "skull")
SIDE = ("clavicle", "scapula", "humerus", "forearm", "hand", "thigh", "shank", "foot", "kneecap")
PARTS = [*MID, *(f"{s} {k}" for s in ("left", "right") for k in SIDE)]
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
                       (("femur",), "thigh"), (("patella",), "kneecap"), (("tibia", "fibula"), "shank")):
        if any(k in name for k in keys):
            return side + part
    if name in LEG_BONES:
        return side + "foot"
    for names, part in ((SKULL, "skull"), (PELVIS, "pelvis")):
        if name in names:
            return part
    return "loin" if "lumbar" in name else "neck" if "cervical" in name or name in ("Atlas", "Axis") else "chest"


# start and end: P pelvis, B loin, T chest, N neck, K skull, C collarbone, S blade, H upper arm, F forearm, A hand, E thigh, L shank, O foot, Q kneecap
_KEY = dict(zip("PBTNK", MID)) | dict(zip("CSHFAELOQ", SIDE))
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
    "P QL": "rectus femoris", "PL": "sartorius|gracilis|Long head of biceps femoris|semitendinosus|semimembranosus",
    "E QL": "vastus lateralis|vastus medialis|vastus intermedius", "EL": "Short head of biceps femoris|popliteus",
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
