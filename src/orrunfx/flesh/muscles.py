# SPDX-License-Identifier: GPL-3.0-or-later
"""Which muscle of the character's rig each fitted muscle shape is, so the rig's efforts drive the flesh."""

from __future__ import annotations

import re

import numpy as np

_SAME = {"external oblique": "external abdominal oblique", "infraspinatus muscle": "infraspinatus",
         "clavicular part of pectoralis major": "clavicular head of pectoralis major",
         "sternocostal part of pectoralis major": "sternocostal head of pectoralis major",
         "humeral head of pronator teres": "superficial head of pronator teres", "splenius cervicis": "splenius colli",
         "semispinalis capitis": "semispinalis colli", "spinal part of deltoid": "scapular spinal part of deltoid"}


def _ours(name: str) -> tuple[str, str]:
    side = "R" if "right" in name.lower() else "L"
    plain = re.sub(r"\s+", " ", re.sub(r"\b(left|right)\b", "", name.lower())).strip()
    return _SAME.get(plain, plain), side


def _theirs(name: str) -> tuple[str, str]:
    base, _, side = name.partition(".")
    return re.sub(r"__s\d+$", "", base).replace("_", " "), side


def effort_map(names, rig_names) -> list[list[int]]:
    """For every fitted muscle in ``names``: the rows of ``rig_names`` that are its strands (same muscle, same side)."""
    rows: dict = {}
    for i, n in enumerate(rig_names):
        rows.setdefault(_theirs(n), []).append(i)
    out = []
    for n in names:
        plain, side = _ours(n)
        got = rows.get((plain, side))
        if got is None:  # a head of it on either side of the match: "humeral head of extensor carpi ulnaris"
            got = [i for (q, s), k in rows.items() if s == side and (q.endswith(" of " + plain) or plain.endswith(" of " + q)) for i in k]
        out.append(got)
    return out


def efforts(rows, rig_names, activation: dict | None) -> np.ndarray:
    """Effort 0..1 of every fitted muscle: the mean of its strands."""
    if not activation:
        return np.zeros(len(rows), np.float32)
    a = np.array([activation.get(n, 0.0) for n in rig_names])
    return np.array([a[r].mean() if r else 0.0 for r in rows], np.float32).clip(0.0, 1.0)
