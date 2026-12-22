# SPDX-License-Identifier: GPL-3.0-or-later
"""The atlas shapes the body needs, and which skin each one follows. Hands, face, throat and pelvic floor are left out."""
import numpy as np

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
GROUPS = {"skull": SKULL, "pelvis": PELVIS, "left foot": FOOT, "right foot": _sides(FOOT)[len(FOOT):]}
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
# not in BodyParts3D 4.0; from Z-Anatomy through extra.py
EXTRA = _sides(["Left latissimus dorsi", "Left rectus abdominis", "Left internal abdominal oblique", "Left transversus abdominis",
                "Left quadratus lumborum", "Left multifidus lumborum"])
MUSCLES = [*TRUNK, *EXTRA, *SHOULDER, *ARM, *HIP, *LEG]


# the broad back muscle lies on the trunk; only its end at the arm bone goes with the shoulder
ARM_END = {f"{s} latissimus dorsi": (f"{s} humerus", f"{s.lower()} shoulder", 0.05) for s in ("Left", "Right")}  # bone, skin, reach [m]


def atlas(zip_, extra):
    """name -> (vertices [mm], faces), both sources."""
    from build_arm import load

    parts, e = load(zip_, [n for n in [*BONES, *MUSCLES] if n not in EXTRA]), np.load(extra)
    return parts | {n: (e[n + "|v"].astype(float), e[n + "|f"]) for n in EXTRA}


def follows(name):
    """Whose skin a shape goes with: its own limb's, the trunk's, or the trunk's and one limb's."""
    side = "right" if "right" in name.lower() else "left"
    for part, names in (("arm", ARM_BONES + ARM), ("shoulder", SHOULDER), ("leg", LEG_BONES + LEG), ("hip", HIP)):
        if name in names:
            return f"{side} {part}"
    return "trunk"
