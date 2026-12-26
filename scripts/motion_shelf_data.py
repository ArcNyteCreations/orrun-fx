# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes the motion shelf (``src/orrunfx/character/data/motions/shelf.npz`` and ``shelf.json``) and the takes that walks and turns are
put together from (``going.npz``) from free motion capture:

    python scripts/motion_shelf_data.py <folder for downloads>

Sources, as glTF skeletons with the captured rotations (Hugging Face ``codepawl/cmu-mocap-glb`` and
``codepawl/100style-glb``, unchanged motion): CMU Graphics Lab Motion Capture Database (free for all uses, may be included in
products, the data itself may not be resold, even converted) and 100STYLE (CC BY 4.0).

A clip is kept as the places of 23 points of the person (``POINTS``) at 30 frames a second: metres, Z up, the floor at 0,
starting at the origin and facing -Y. That is all the fitting needs, whatever body it goes on."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

FPS = 30
OUT = Path(__file__).parents[1] / "src/orrunfx/character/data/motions"
HUB = "https://huggingface.co/datasets/codepawl"
POINTS = ("pelvis l_hip l_knee l_ankle l_ball r_hip r_knee r_ankle r_ball chest l_shoulder l_elbow l_wrist l_knuckle l_thumb "
          "r_shoulder r_elbow r_wrist r_knuckle r_thumb head crown nose").split()  # fmt: skip
CMU = {"l_hip": "lfemur", "l_knee": "ltibia", "l_ankle": "lfoot", "l_ball": "ltoes", "l_shoulder": "lhumerus",
       "l_elbow": "lradius", "l_wrist": "lwrist", "chest": "lowerneck", "head": "head"}  # fmt: skip
STYLE = {"l_hip": "LeftHip", "l_knee": "LeftKnee", "l_ankle": "LeftAnkle", "l_ball": "LeftToe", "l_shoulder": "LeftShoulder",
         "l_elbow": "LeftElbow", "l_wrist": "LeftWrist", "chest": "LeftCollar", "head": "Head"}  # fmt: skip

# name: (capture, from s, to s, loop, group, what it is)
ACTIONS = {
    "stand": ("Neutral_ID", 0, 14, 1, "standing", "Standing at ease, breathing"),
    "stand_proud": ("Proud_ID", 0, 7, 1, "standing", "Standing tall, chest out"),
    "stand_old": ("Old_ID", 0, 14, 1, "standing", "An old person standing bent, a hand on the back"),
    "stand_sad": ("Depressed_ID", 1, 13, 1, "standing", "Standing with the head down"),
    "stand_angry": ("Angry_ID", 1, 12, 1, "standing", "Standing tense and angry"),
    "stand_drunk": ("Drunk_ID", 0, 12, 1, "standing", "Swaying on the feet"),
    "arms_folded": ("ArmsFolded_ID", 0, 12, 1, "standing", "Standing with folded arms"),
    "hands_on_hips": ("Akimbo_ID", 0, 11, 1, "standing", "Standing with hands on the hips"),
    "wait": ("141_20", 0.6, 6.2, 0, "standing", "Waiting, looking at the time"),
    "wave": ("141_16", 0.0, 2.4, 0, "hands", "A friendly wave, right hand"),
    "wave_big": ("143_25", 0.2, 5.2, 0, "hands", "Waving with both arms to be seen from far away"),
    "bow": ("113_02", 0.1, 3.4, 0, "hands", "A deep bow"),
    "shrug": ("141_21", 0.2, 1.7, 0, "hands", "A shrug: no idea"),
    "talk": ("19_08", 1.2, 16.6, 0, "hands", "Telling a story with the hands"),
    "argue": ("18_10", 0.6, 6.8, 0, "hands", "Arguing, arms thrown wide"),
    "shake_hands": ("79_06", 2.0, 8.4, 0, "hands", "Shaking hands"),
    "comfort": ("22_05", 0.8, 4.3, 0, "hands", "Both hands on someone's shoulders"),
    "kneel_down": ("23_03", 0.0, 5.4, 0, "hands", "Kneeling down to someone and rising again"),
    "peek_a_boo": ("143_33", 0.1, 2.6, 0, "hands", "Peek-a-boo with a small child"),
    "pick_up": ("64_26", 1.0, 4.3, 0, "work", "Picking something small off the ground, right hand"),
    "pick_up_box": ("115_06", 0.1, 2.0, 0, "work", "Lifting a box with both hands, knees bent"),
    "throw": ("113_24", 5.0, 7.6, 0, "work", "Throwing with the right hand"),
    "drink": ("79_38", 0.9, 8.1, 0, "work", "Drinking from a cup"),
    "eat": ("79_12", 1.5, 15.6, 0, "work", "Eating with knife and fork"),
    "chop_wood": ("79_01", 0.6, 8.6, 0, "work", "Chopping wood"),
    "dig": ("79_04", 1.2, 14.4, 0, "work", "Digging with a spade"),
    "sweep": ("79_55", 1.6, 9.6, 0, "work", "Sweeping the floor"),
    "sew": ("79_05", 2.0, 15.4, 0, "work", "Sewing by hand"),
    "knead_dough": ("79_14", 0.8, 10.8, 0, "work", "Kneading dough at a table"),
    "hammer": ("62_07", 3.0, 13.8, 0, "work", "Hammering a nail"),
    "hold_baby": ("79_89", 1.0, 13.0, 0, "work", "Rocking a baby in the arms"),
    "fish": ("80_12", 2.0, 14.0, 0, "work", "Casting a fishing line and waiting"),
    "play_violin": ("79_17", 1.6, 12.6, 0, "work", "Playing the violin"),
    "laugh": ("79_70", 1.2, 11.2, 0, "feelings", "Laughing, bent double"),
    "cry": ("80_45", 1.6, 14.0, 0, "feelings", "Crying into the hands"),
    "cheer": ("79_69", 1.4, 9.0, 0, "feelings", "So happy the arms fly up"),
    "scared": ("79_73", 1.0, 11.6, 0, "feelings", "Frightened, arms held close"),
    "cold": ("79_68", 1.4, 12.0, 0, "feelings", "Freezing, rubbing the arms"),
    "yawn": ("111_32", 0.0, 5.0, 0, "feelings", "A stretch and a yawn"),
    "dance": ("113_04", 0.0, 7.6, 0, "feelings", "Dancing"),
    "jump": ("16_01", 0.2, 2.4, 0, "feelings", "A jump on the spot"),
    "sit_down": ("143_18", 0.5, 2.0, 0, "sitting", "Sitting down on a chair behind"),
    "sit": ("14_31", 3.2, 6.6, 1, "sitting", "Sitting, hands on the knees"),
    "stand_up": ("143_18", 2.3, 3.4, 0, "sitting", "Standing up from a chair"),
    "guard": ("77_03", 5.0, 14.0, 1, "fight", "Ready to fight, light on the feet"),
    "punch": ("143_23", 1.6, 4.2, 0, "fight", "Two punches"),
    "kick": ("143_24", 1.4, 4.0, 0, "fight", "A high kick"),
    "box": ("14_01", 25.0, 34.0, 0, "fight", "Boxing"),
    "punch_kick": ("141_14", 0.6, 4.4, 0, "fight", "A punch, then a kick"),
    "sword": ("02_08", 0.6, 10.8, 0, "fight", "Sword strokes, right hand"),
    "sword_duel": ("02_09", 0.6, 8.0, 0, "fight", "Sword fight with turns and a low cut"),
    "bow_and_arrow": ("79_86", 1.8, 10.0, 0, "fight", "Drawing a bow and letting fly"),
}  # fmt: skip
QUICK = {"punch", "kick", "box", "punch_kick", "sword", "sword_duel", "throw", "jump"}
# name: (capture, what it is): one or two steady strides cut out by themselves
GAITS = {
    "walk": ("Neutral_FW", "An easy walk"), "jog": ("Neutral_FR", "Jogging"), "run": ("35_17", "Running"),
    "walk_rushed": ("Rushed_FW", "Walking in a hurry"), "walk_old": ("Old_FW", "An old person's walk"),
    "walk_sad": ("Depressed_FW", "Trudging, head down"), "walk_happy": ("Elated_FW", "A happy walk, arms swinging"),
    "walk_angry": ("Angry_FW", "Stamping along"), "walk_proud": ("Proud_FW", "Walking tall"),
    "strut": ("Strutting_FW", "Strutting"), "march": ("March_FW", "Marching"),
    "sneak": ("Crouched_FW", "Sneaking, crouched"), "tiptoe": ("Tiptoe_FW", "On tiptoe"),
    "limp": ("LimpLeft_FW", "Limping on the left leg"), "walk_with_stick": ("WalkingStickRight_FW", "Leaning on a stick, right hand"),
    "walk_drunk": ("Drunk_FW", "Staggering"), "walk_heavy": ("Heavyset_FW", "A heavy person's walk"),
    "walk_hands_in_pockets": ("HandsInPockets_FW", "Hands in the pockets"), "walk_in_the_dark": ("InTheDark_FW", "Feeling the way in the dark"),
    "skip": ("Skip_FW", "Skipping"), "zombie": ("Zombie_FW", "Arms out, like a zombie"),
}  # fmt: skip
# name: (capture, at s, what it is)
POSES = {
    "relaxed": ("Neutral_ID", 5, "Standing at ease"), "proud": ("Proud_ID", 3, "Tall, chest out"),
    "hands_on_hips": ("Akimbo_ID", 5, "Hands on the hips"), "arms_folded": ("ArmsFolded_ID", 5, "Folded arms"),
    "hands_behind_back": ("ArmsBehindBack_ID", 5, "Hands behind the back"), "hands_in_pockets": ("HandsInPockets_ID", 5, "Hands in the pockets"),
    "praying": ("Monk_ID", 5, "Hands together, head bowed"), "looking_up": ("LookUp_ID", 5, "Looking up at the sky"),
    "head_down": ("Depressed_ID", 9, "Head hanging"), "old": ("Old_ID", 10, "Bent with age"),
    "arms_up": ("ArmsAboveHead_ID", 5, "Both arms straight up"), "star": ("Star_ID", 5, "Arms and legs spread"),
    "leaning_back": ("LeanBack_ID", 5, "Leaning back"), "crouching": ("Crouched_ID", 5, "Crouched, ready to creep"),
    "shielding": ("ShieldedLeft_ID", 5, "Left arm up as a shield"), "on_the_phone": ("OnPhoneRight_ID", 5, "A hand at the right ear"),
    "arms_out": ("Zombie_ID", 5, "Arms held out in front"), "leaning_on_stick": ("WalkingStickRight_ID", 5, "Leaning on a stick"),
    "waving": ("141_16", 0.5, "A hand up in greeting"), "bowing": ("113_02", 1.6, "Deep in a bow"),
    "arms_wide": ("79_69", 6.8, "Arms thrown wide for joy"), "kneeling": ("23_03", 2.7, "Down on one knee, a hand out"),
    "crying": ("80_45", 8, "Face in the hands"), "freezing": ("79_68", 7.9, "Arms wrapped round the body"),
    "sitting": ("14_31", 5.2, "Sitting on a chair, hands on the knees"), 
    "fighting_stance": ("14_01", 28, "Fists up, feet apart"), "punching": ("143_23", 2.7, "A punch landing"),
    "high_kick": ("143_24", 2.5, "A high kick"), "sword_raised": ("02_08", 7.5, "A sword stroke, arms raised"),
    "drawing_a_bow": ("79_86", 6.8, "A bow drawn"), "reaching_down": ("64_26", 2.6, "A hand down to the ground"),
}  # fmt: skip

# What ``character/going.py`` puts walks, turns, starts and stops together from. name: takes as (capture, from s, to s); None: all of it.
# "": people starting, stopping, going round corners and turning on the spot, for every way of walking. Each other way has its own
# recording: up and down with turns of every size to both sides.
TAKES = {
    "": [*((f"69_0{i}", 0, None) for i in range(1, 6)), *((f"83_{i}", 0, None) for i in range(36, 40)), ("91_29", 2.2, 10.6), ("91_31", 4.5, None),
         ("91_34", 2.2, None), *((f"69_{i}", 0, None) for i in (13, 14, 15, 16, 17, 18, 19))],
    "walk": [("69_10", 0, 24), ("69_12", 0, 21), *((f"69_{i}", 0, None) for i in range(20, 34))],
    "run": [*((f"16_{i}", 0, None) for i in (*range(35, 47), *range(48, 57))), *((f"09_0{i}", 0, None) for i in range(1, 7)), ("35_17", 0, None), ("35_18", 0, None),
            *((f"127_{i:02}", 0, None) for i in (*range(3, 13), *range(15, 21))), *((f"104_{i}", 0, None) for i in range(53, 58)),
            ("143_04", 0, None)],
    "jog": [("Neutral_FR", 0, 45), ("104_53", 0, None), ("104_54", 0, None), ("104_55", 0, None), ("104_56", 0, None), ("104_57", 0, None)],
    **{n: [(x[0], 0, 100 if n == "walk_old" else 60 if n in ("walk_in_the_dark", "zombie", "limp") else 46)] for n, x in GAITS.items()
       if n not in ("walk", "run", "jog")},
}  # fmt: skip


def fetch(folder: Path) -> dict[str, Path]:
    """The captures named above, downloaded once."""
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "cmu.jsonl"
    if not index.is_file():
        subprocess.run(["curl", "-sfL", "-o", index, f"{HUB}/cmu-mocap-glb/resolve/main/metadata.jsonl"], check=True)
    ids = {r["id"].split("-")[0]: r["files"]["skeleton"] for r in map(json.loads, index.open(encoding="utf-8"))}
    want = {x[0] for t in (ACTIONS, GAITS, POSES) for x in t.values()} | {x[0] for t in TAKES.values() for x in t}

    def get(k: str) -> tuple[str, Path]:
        style = k[0].isalpha()
        at = f"skeleton/{k}/{k}_skeleton.glb" if style else ids[k]
        p = folder / f"{k}.glb"
        if not p.is_file():
            subprocess.run(
                [
                    "curl",
                    "-sfL",
                    "--retry",
                    "3",
                    "-o",
                    p,
                    f"{HUB}/{'100style' if style else 'cmu-mocap'}-glb/resolve/main/{at}",
                ],
                check=True,
            )
        return k, p

    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(get, sorted(want)))


FLAT = np.radians(28.0)  # how far a foot standing flat falls from the ankle joint to the ball, on a person
LEVEL = {"cmu": 12.0, "style": 19.0}  # degrees a head that looks straight ahead points down in each source (people
# standing at ease: Neutral_ID and the CMU subjects used here)
STYLE_FEET = (np.radians(-29.0), np.radians(-29.0))  # one skeleton for all of it, measured on Neutral_ID


def tidy_feet(p: np.ndarray, flat: tuple[float, float] | None = None) -> None:
    """Captured feet are calibrated badly now and then (toes in the air on a foot that stands). Where the ankle is low
    and slow the foot is flat: every frame of that foot is turned by what is missing there. ``flat``: known already."""
    for k, (a, b) in enumerate(((3, 4), (7, 8))):
        d = p[:, b] - p[:, a]
        size = np.linalg.norm(d, axis=1)
        pitch = np.arcsin(np.clip(d[:, 2] / size, -1, 1))
        if flat is None:
            slow = np.linalg.norm(np.gradient(p[:, a], axis=0), axis=1) * FPS < 0.15
            z = p[:, a, 2]
            low = z < np.percentile(z[slow] if slow.sum() > 5 else z, 20) + 0.015
            here = float(np.median(pitch[low & slow] if (low & slow).sum() > 5 else pitch[low]))
        else:
            here = flat[k]
        new = np.clip(pitch - here - FLAT, -1.5, 1.2)
        side = d[:, :2] / np.maximum(np.linalg.norm(d[:, :2], axis=1, keepdims=True), 1e-6)
        p[:, b] = p[:, a] + size[:, None] * np.c_[np.cos(new)[:, None] * side, np.sin(new)]
    floor = [float(np.percentile(p[:, b, 2], 5)) for b in (4, 8)]
    for k, f in enumerate(floor):  # one leg a little longer than the other to the capture: its foot down to the floor
        if (gap := f - min(floor)) < 0.06:
            p[:, [3 + 4 * k, 4 + 4 * k], 2] -= gap


def points(path: Path, quick: bool = False) -> np.ndarray:
    """(F, 23, 3) the person's points in a capture, at FPS."""
    from orrunfx.interchange import read
    from orrunfx.interchange.model import Skeleton

    d = read(path, fps=FPS)
    i, node = next((i, n) for i, n in enumerate(d.nodes) if isinstance(n.data, Skeleton))
    sk, w = node.skeleton(), d.world(i)
    W = w if w.ndim == 3 else w[None]
    P = W[:, None] @ sk.posed()
    B = W[0] @ sk.bind
    ix = [str(n) for n in sk.names].index
    cmu = "lfemur" in [str(n) for n in sk.names]
    out = np.zeros((len(P), len(POINTS), 3))
    at = POINTS.index
    names = CMU if cmu else STYLE
    for k, v in names.items():
        out[:, at(k)] = P[:, ix(v), :3, 3]
        if k.startswith("l_"):
            out[:, at("r" + k[1:])] = P[:, ix("r" + v[1:] if cmu else v.replace("Left", "Right")), :3, 3]
    if not cmu:
        out[:, at("chest")] = 0.5 * (P[:, ix("LeftCollar"), :3, 3] + P[:, ix("RightCollar"), :3, 3])
    out[:, 0] = 0.5 * (out[:, at("l_hip")] + out[:, at("r_hip")])

    def turn(j: int) -> np.ndarray:
        return P[:, j, :3, :3] @ np.linalg.inv(B[j, :3, :3])

    tidy_feet(out, None if cmu else STYLE_FEET)
    ahead = np.array([0.0, -1.0, 0.0])
    h = ix("head" if cmu else "Head")
    tip = -np.radians(LEVEL["cmu" if cmu else "style"])
    out[:, at("nose")] = P[:, h, :3, 3] + turn(h) @ (0.12 * np.array([0.0, -np.cos(tip), -np.sin(tip)]))
    out[:, at("crown")] = P[:, h, :3, 3] + turn(h) @ (0.12 * np.array([0.0, -np.sin(tip), np.cos(tip)]))
    for s, side in (("l", 1.0), ("r", -1.0)):  # captures have no fingers: the hand's own turn, palms down in the T pose
        j = ix(s + "wrist" if cmu else ("Left" if s == "l" else "Right") + "Wrist")
        hand = np.array([0.09 * side, 0.0, 0.0])
        out[:, at(s + "_knuckle")] = P[:, j, :3, 3] + turn(j) @ hand
        out[:, at(s + "_thumb")] = P[:, j, :3, 3] + turn(j) @ (0.5 * hand + 0.05 * ahead)
    return gaussian_filter1d(out, 0.5 if quick else 0.8, axis=0, mode="nearest")


def heading(p: np.ndarray) -> np.ndarray:
    d = p[:, 1] - p[:, 5]
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def level(p: np.ndarray, floor_of: np.ndarray, yaw: float) -> np.ndarray:
    """The clip on the floor, from the origin, facing -Y."""
    floor = float(np.percentile(np.minimum(floor_of[:, 4, 2], floor_of[:, 8, 2]), 5))
    c, s = np.cos(-yaw), np.sin(-yaw)
    return (p - np.r_[p[0, 0, :2], floor]) @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T


def build(whole: np.ndarray) -> dict[str, float]:
    """What the fitting needs to know of the person: how high the ankle joint is over a flat foot's ball, and how far the
    shoulders sit above the base of the neck when they are let down (metres)."""
    floor = np.percentile(np.minimum(whole[:, 4, 2], whole[:, 8, 2]), 5)
    a, b = (
        np.concatenate([whole[:, 3, 2], whole[:, 7, 2]]) - floor,
        np.concatenate([whole[:, 4, 2], whole[:, 8, 2]]) - floor,
    )
    up = whole[:, 9] - whole[:, 0]
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    lift = np.concatenate([((whole[:, k] - whole[:, 9]) * up).sum(1) for k in (10, 15)])
    return {
        "ankle": round(float(np.percentile(a[b < 0.03], 10)), 4),
        "shoulder": round(float(np.percentile(lift, 25)), 4),
    }


def hug(stand: np.ndarray) -> np.ndarray:
    """Our own: the arms open, close round someone in front (the right one higher), hold, and let go; on top of the
    standing person's breathing."""
    from scipy.spatial.transform import Rotation

    t = np.arange(int(4.6 * FPS) + 1) / FPS
    p = stand[: len(t)].copy()
    at = POINTS.index
    when = [0.0, 0.75, 1.35, 3.3, 3.9, 4.6]
    lean = np.interp(gaussian_filter1d(np.interp(t, when, [0, 3, 9, 9, 3, 0]), 4), [0, 9], [0, 9])
    R = Rotation.from_euler("x", lean[:, None], degrees=True).as_matrix()
    for k in range(9, len(POINTS)):
        p[:, k] = p[:, 0] + np.einsum("fab,fb->fa", R, p[:, k] - p[:, 0])
    for s, side, high in (("l", 1.0, 0.0), ("r", -1.0, 1.0)):
        chain = [at(f"{s}_{q}") for q in ("shoulder", "elbow", "wrist", "knuckle", "thumb")]
        # directions: to the person's own side, ahead, up
        open_ = [(0.62, 0.70, -0.28 + 0.3 * high), (0.30, 0.90, 0.10 + 0.25 * high)]
        shut = [(0.66, 0.62, -0.42 + 0.22 * high), (-0.72, 0.68, 0.10 + 0.08 * high)]
        bones = []
        for i in (0, 1):
            d = p[:, chain[i + 1]] - p[:, chain[i]]
            size = np.linalg.norm(d, axis=1).mean()
            rest = (d / np.linalg.norm(d, axis=1, keepdims=True)).mean(0)
            keys = [rest, open_[i], shut[i], shut[i], open_[i], rest]
            v = np.array([k if j in (0, 5) else (k[0] * side, -k[1], k[2]) for j, k in enumerate(keys)], float)
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            u = gaussian_filter1d(np.stack([np.interp(t, when, v[:, a]) for a in range(3)], 1), 4, axis=0)
            bones.append(size * u / np.linalg.norm(u, axis=1, keepdims=True))
        hand = p[:, chain[3]] - p[:, chain[2]], p[:, chain[4]] - p[:, chain[2]]
        k = np.interp(t, when, [0, 0.7, 1, 1, 0.7, 0])
        flat = 0.09 * bones[1] / np.linalg.norm(bones[1], axis=1, keepdims=True)  # the palm towards the one being held
        up = np.array([0.0, 0.0, 0.05]) + 0.5 * flat
        p[:, chain[1]] = p[:, chain[0]] + bones[0]
        p[:, chain[2]] = p[:, chain[1]] + bones[1]
        p[:, chain[3]] = p[:, chain[2]] + (1 - k)[:, None] * hand[0] + k[:, None] * flat
        p[:, chain[4]] = p[:, chain[2]] + (1 - k)[:, None] * hand[1] + k[:, None] * up
    return p


def over_legs(p: np.ndarray, legs: np.ndarray) -> np.ndarray:
    """Trunk, arms and head of a clip on the hips and legs of another (for one whose person stood with crossed feet)."""
    q = legs[: len(p)].copy()
    turned = []
    for x in (p, q):
        d = x[:, POINTS.index("l_hip")] - x[:, POINTS.index("r_hip")]
        turned.append(np.arctan2(d[:, 1], d[:, 0]))
    a = turned[1] - turned[0]
    R = np.zeros((len(p), 3, 3))
    R[:, 0, 0] = R[:, 1, 1] = np.cos(a)
    R[:, 1, 0], R[:, 0, 1], R[:, 2, 2] = np.sin(a), -np.sin(a), 1.0
    top = POINTS.index("chest")
    q[:, top:] = q[:, :1] + np.einsum("fab,fkb->fka", R, p[:, top:] - p[:, :1])
    return q


def close(p: np.ndarray, travel: bool) -> np.ndarray:
    """A loop: the difference between its first and last frame is spread over it (its travel kept, straight ahead)."""
    F = len(p) - 1
    gap = p[-1] - p[0]
    step = np.zeros(3)
    if travel:
        step[:2] = gap[0, :2]
    return p - (np.arange(F + 1) / F)[:, None, None] * (gap - step)


def best_loop(p: np.ndarray, least: float) -> np.ndarray:
    """The part of an idle, at least ``least`` of its length, whose end is most like its start."""
    F = len(p)
    q = p - p[:, :1] * [1, 1, 0]
    v = np.gradient(q, axis=0) * 4
    f = np.concatenate([q, v], 1).reshape(F, -1)
    best = min(((np.linalg.norm(f[a] - f[b]), a, b) for a in range(0, int(F * (1 - least)) + 1, 2)
                for b in range(a + int(F * least), F, 2)), default=(0, 0, F - 1))  # fmt: skip
    return p[best[1] : best[2] + 1]


def strides(p: np.ndarray, count: int = 2) -> np.ndarray:
    """``count`` strides from the steadiest, straightest stretch of a walk back and forth, from one left foot landing to
    another, turned so that they travel along -Y."""
    yaw = heading(p)
    rel = p - p[:, :1] * [1, 1, 0]
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.zeros((len(p), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1
    own = np.einsum("fab,fpb->fpa", R, rel)
    ahead = -(own[:, 3, 1] - own[:, 7, 1])  # how far the left foot is in front
    ahead = gaussian_filter1d(ahead, 2)
    tops = [
        f
        for f in range(2, len(p) - 2)
        if ahead[f] >= ahead[f - 1] and ahead[f] > ahead[f + 1] and ahead[f] > 0.4 * ahead.max()
    ]
    best = None
    for i in range(len(tops) - count):
        a, b = tops[i], tops[i + count]
        gaps = np.diff(tops[i : i + count + 1])
        if (b - a) > 30 * 2.6 * count or gaps.min() < 8:
            continue
        way = p[b, 0, :2] - p[a, 0, :2]
        path = p[a : b + 1, 0, :2]
        dist = np.linalg.norm(way)
        if dist < 0.25 * count:
            continue
        n = np.array([-way[1], way[0]]) / dist
        bend = np.ptp((path - path[0]) @ n)
        cost = (
            np.linalg.norm(own[a] - own[b], axis=1).mean()
            + abs(yaw[a] - yaw[b])
            + 0.5 * np.ptp(gaussian_filter1d(yaw[a : b + 1], 6))
            + 0.3 * bend
            + 0.2 * np.ptp(gaps) / gaps.mean()
        )
        if best is None or cost < best[0]:
            best = (cost, a, b, np.arctan2(way[1], way[0]) + np.pi / 2)
    _cost, a, b, way = best
    print(f"   stride cost {_cost:.3f}, {(b - a) / FPS:.2f} s, from {a / FPS:.1f} s")
    return close(level(p[a : b + 1], p, way), True)


def pack(clips: dict[str, np.ndarray], fps: int = FPS) -> dict[str, np.ndarray]:
    """16-bit tenths of a millimetre round the hips, the hips' path as numbers of their own."""
    at, path, rel = {}, [], []
    n = 0
    for k, p in clips.items():
        hips = p[:, 0].astype(np.float32).copy()
        hips[:, 2] = 0
        at[k] = (n, n + len(p))
        n += len(p)
        path.append(hips[:, :2])
        rel.append(np.round((p - hips[:, None]) * 1e4).astype(np.int16))
    r = np.concatenate(rel)
    return {"points": np.array(POINTS), "names": np.array(list(at)), "spans": np.array(list(at.values()), np.int32),
            "path": np.concatenate(path), "rel": np.diff(r, axis=0, prepend=np.zeros_like(r[:1])), "fps": np.array(fps)}  # fmt: skip


def going(files: dict[str, Path]) -> None:
    """``going.npz``: the takes at half the frames (all of them where people run), and what the fitting needs to know of each person."""
    slow, fast, about = {}, {}, {}
    for way, takes in TAKES.items():
        for i, (src, a, b) in enumerate(takes):
            whole = points(files[src], way in ("run", "jog"))
            p = whole[int(a * FPS) : None if b is None else int(b * FPS) + 1]
            name = f"{way}/{i}"
            (fast if way in ("run", "jog") else slow)[name] = level(p, whole, heading(p)[0])[
                :: 1 if way in ("run", "jog") else 2
            ]
            about[name] = {"source": src, **build(whole)}
    both = {
        f"{k}_{n}": v
        for k, (c, f) in {"slow": (slow, FPS // 2), "fast": (fast, FPS)}.items()
        for n, v in pack(c, f).items()
    }
    np.savez_compressed(OUT / "going.npz", about=np.array(json.dumps(about)), **both)
    print(
        "going",
        sum(map(len, slow.values())) * 2 / FPS + sum(map(len, fast.values())) / FPS,
        "s",
        (OUT / "going.npz").stat().st_size / 1e6,
        "MB",
    )


def main(folder: Path) -> None:
    files = fetch(folder)
    going(files)
    clips, about = {}, {"motions": [], "poses": []}
    for name, (src, a, b, loop, group, text) in ACTIONS.items():
        whole = points(files[src], name in QUICK)
        p = whole[int(a * FPS) : int(b * FPS) + 1]
        if loop:
            p = close(best_loop(p, 0.6), False)
        clips[name] = level(p, whole, heading(p)[0])
        about["motions"].append(
            {
                "name": name,
                "group": group,
                "seconds": round((len(p) - 1) / FPS, 3),
                "loop": bool(loop),
                "about": text,
                "source": src,
                **build(whole),
            }
        )
    clips["wave"] = over_legs(clips["wave"], clips["stand"])
    by = {m["name"]: m for m in about["motions"]}
    by["wave"].update(ankle=by["stand"]["ankle"], source=f"{by['wave']['source']} over {by['stand']['source']}")
    clips["hug"] = hug(clips["stand"])
    about["motions"].append({**about["motions"][0], "name": "hug", "group": "hands", "seconds": round((len(clips["hug"]) - 1) / FPS, 3), "loop": False,
                             "about": "Arms round someone standing in front, held, and let go", "source": "Orrun FX over Neutral_ID"})  # fmt: skip
    for name, (src, text) in GAITS.items():
        print(name)
        whole = points(files[src])
        p = clips[name] = strides(whole, 1 if src == "35_17" else 2)
        t = (len(p) - 1) / FPS
        about["motions"].append({"name": name, "group": "going", "seconds": round(t, 3), "loop": True, "speed": round(float(-p[-1, 0, 1] / t), 3),
                                 "about": text, "source": src, **build(whole)})  # fmt: skip
    for name, (src, a, text) in POSES.items():
        whole = points(files[src])
        p = whole[int(a * FPS)][None]
        clips["pose:" + name] = level(p, whole, heading(p)[0])
        about["poses"].append({"name": name, "about": text, "source": src, **build(whole)})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "shelf.npz", **pack(clips))
    (OUT / "shelf.json").write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8")
    print(
        len(clips),
        "clips",
        sum(len(p) for p in clips.values()) / FPS,
        "s",
        (OUT / "shelf.npz").stat().st_size / 1e6,
        "MB",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
