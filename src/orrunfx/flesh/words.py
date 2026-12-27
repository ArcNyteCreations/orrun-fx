# SPDX-License-Identifier: GPL-3.0-or-later
"""Muscles and bones in plain words: what each is called, where it runs, what it moves, and the joint to pose it with."""

from __future__ import annotations

import re

from .pose import DRIVER
from .shapes import BONES, MUSCLES, ends, follows, of_bone

# what most people call them; the rest keep their own name
COMMON = {
    "long head of biceps brachii": "biceps, long head", "short head of biceps brachii": "biceps, short head", "brachialis": "brachialis, under the biceps",
    "long head of triceps brachii": "triceps, long head", "lateral head of triceps brachii": "triceps, outer head", "medial head of triceps brachii": "triceps, inner head",
    "acromial part of deltoid": "shoulder muscle, outer", "clavicular part of deltoid": "shoulder muscle, front", "spinal part of deltoid": "shoulder muscle, back",
    "clavicular part of pectoralis major": "chest muscle, upper", "sternocostal part of pectoralis major": "chest muscle, middle", "abdominal part of pectoralis major": "chest muscle, lower",
    "ascending part of trapezius": "trapezius, lower", "transverse part of trapezius": "trapezius, middle", "descending part of trapezius": "trapezius, upper",
    "latissimus dorsi": "broad back muscle", "rectus abdominis": "belly muscle", "external oblique": "side belly muscle, outer", "internal abdominal oblique": "side belly muscle, inner",
    "transversus abdominis": "deep belly wall", "gluteus maximus": "buttock, large", "gluteus medius": "buttock, middle", "gluteus minimus": "buttock, small",
    "rectus femoris": "front thigh, middle", "vastus lateralis": "front thigh, outer", "vastus medialis": "front thigh, inner", "vastus intermedius": "front thigh, deep",
    "long head of biceps femoris": "back thigh, outer, long head", "short head of biceps femoris": "back thigh, outer, short head", "semitendinosus": "back thigh, inner",
    "semimembranosus": "back thigh, inner, deep", "lateral head of gastrocnemius": "calf, outer", "medial head of gastrocnemius": "calf, inner", "soleus": "calf, deep",
    "calcaneal tendon": "Achilles tendon", "tibialis anterior": "shin muscle", "sternocleidomastoid": "neck muscle, front",
    "humerus": "upper arm bone", "radius": "forearm bone, thumb side", "ulna": "forearm bone, little finger side", "femur": "thigh bone", "patella": "kneecap", "tibia": "shin bone",
    "fibula": "calf bone", "clavicle": "collarbone", "scapula": "shoulder blade", "calcaneus": "heel bone", "mandible": "jaw", "sacrum": "base of the spine",
}
ENDS = {"pelvis": "the hips", "loin": "the lower back", "chest": "the ribs", "neck": "the neck", "skull": "the skull", "clavicle": "the collarbone", "scapula": "the shoulder blade",
        "humerus": "the upper arm", "forearm": "the forearm", "hand": "the hand", "thigh": "the thigh", "shank": "the shin", "foot": "the foot", "kneecap": "the kneecap"}
MOVED = {"pelvis": "hips", "loin": "lower back", "chest": "chest", "neck": "neck", "skull": "head", "clavicle": "collarbone", "scapula": "shoulder", "humerus": "shoulder", "forearm": "elbow",
         "hand": "wrist", "thigh": "hip", "shank": "knee", "foot": "ankle", "kneecap": "knee"}


def _bare(name: str) -> tuple[str, str]:
    """(the side or nothing, the name without it, small letters)."""
    side = next((s for s in ("left", "right") if re.search(rf"\b{s}\b", name.lower())), "")
    return side, " ".join(w for w in name.lower().split() if w != side)


def plain(name: str) -> str:
    """What to call a muscle, bone or soft part, its side last."""
    side, bare = _bare(name)
    said = COMMON.get(bare, bare.removesuffix(" bone") if bare not in COMMON and " of foot" in bare else bare)
    said = said[0].upper() + said[1:]
    return f"{said} ({side})" if side else said


def _part(name: str) -> str | None:
    """The part of the body that moves when this muscle pulls, or that this bone belongs to."""
    if name in BONES:
        return of_bone(name)
    if name not in MUSCLES:
        return None
    e = ends(name)
    if e is not None:
        return e[1][-1]
    group = follows(name)  # it runs into the hand or the foot
    side = group.split()[0]
    return {"arm": f"{side} hand", "leg": f"{side} foot"}.get(group.split()[-1])


def joint_of(name: str) -> str | None:
    """The rig's joint to turn to see this muscle or bone move; None for a soft part."""
    part = _part(name)
    if part is None:
        return None
    if part.endswith("foot"):
        return f"{part[0]}_talocrural"  # the ankle
    return DRIVER.get(part.replace("scapula", "humerus").replace("kneecap", "shank"))


def about(name: str | None) -> str:
    """Where it runs and what it moves, in a sentence."""
    if name is None:
        return ""
    part = _part(name)
    if part is None:
        return "Soft: it hangs, swings and settles with the motion."
    key = part.split()[-1]
    if name in BONES:
        return f"Turns with the {MOVED[key]}."
    e = ends(name)
    if e is None:
        return f"Runs into {ENDS[key]}. Moves the {MOVED[key]}{' and fingers' if key == 'hand' else ' and toes' if key == 'foot' else ''}."
    begins = " and ".join(dict.fromkeys(ENDS[k.split()[-1]] for k in e[0]))
    into = " and ".join(dict.fromkeys(ENDS[k.split()[-1]] for k in e[1]))
    return f"Runs from {begins} to {into}. Moves the {MOVED[key]}."
