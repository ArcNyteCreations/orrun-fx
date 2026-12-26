# SPDX-License-Identifier: GPL-3.0-or-later
"""Bone ends along each traced ray: narrow dark gaps in the bone core, chosen with the grown skeleton's bone
lengths as a prior. Usage: bone_ends.py vol.npy prof.npz grown_rest.npz out_prefix
(grown_rest.npz comes from grown_rest.py)"""

import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.signal import find_peaks, peak_prominences

vol = np.load(sys.argv[1], mmap_mode="r")
P = np.load(sys.argv[2])
G = np.load(sys.argv[3])
out = sys.argv[4]
VOX = 0.5
L = dict(zip([str(b) for b in G["bones"]], G["half"] * 2000.0, strict=False))  # grown bone lengths, mm
res = {}


def solve(r, prior=None, quiet=False):
    """bone ends along ray r; ``prior``: the hand's scale against the grown bones (from the other rays)"""
    q = P[r]
    q = q[q[:, 3] > 0]
    m0 = ndi.median_filter(q[:, 1], 9)
    m2 = ndi.median_filter(q[:, 2], 9)
    brk = np.nonzero((np.hypot(np.diff(m0), np.diff(m2)) > 20) | (np.diff(q[:, 0]) > 6))[0]
    edges = np.r_[0, brk + 1, len(q)]
    a, b = max(zip(edges[:-1], edges[1:], strict=False), key=lambda t: t[1] - t[0])
    q = q[a:b]
    y = q[:, 0]
    c0 = ndi.median_filter(q[:, 1], 5)
    c2 = ndi.median_filter(q[:, 2], 5)
    area = q[:, 3]
    xyz = np.stack([c0, y, c2], 1) * VOX
    s_ = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(ndi.uniform_filter1d(xyz, 7, axis=0), axis=0), axis=1))
    ]  # arc length, mm
    core = (
        np.array(
            [
                np.asarray(vol[int(u) - 3 : int(u) + 4, int(t) - 1 : int(t) + 2, int(w) - 3 : int(w) + 4]).mean()
                for t, u, w in zip(y, c0, c2, strict=False)
            ]
        )
        / 100.0
    )
    core = core * (60.0 / np.median(core[core > 0.35 * np.median(core)]))  # scans differ in brightness: bone marrow ~60
    pk, _ = find_peaks(-core)
    prom = peak_prominences(-core, pk, wlen=41)[0]
    lo_, hi_ = (0.72, 1.1) if prior is None else (0.88 * prior, 1.12 * prior)

    def best(lo, hi, need=6.0):
        m = (s_[pk] >= lo) & (s_[pk] <= hi) & (prom >= need)
        return int(pk[m][np.argmax(prom[m])]) if m.any() else None

    def at(s):
        return int(np.argmin(np.abs(s_ - s)))

    if r == "thumb":

        def pairs(lo, hi):
            return [
                (prom[i] + prom[j], int(pk[i]), int(pk[j]))
                for i in range(len(pk))
                for j in range(len(pk))
                if prom[i] > 18 and prom[j] > 18 and lo * L["pp_thumb"] < s_[pk[j]] - s_[pk[i]] < hi * L["pp_thumb"]
            ]

        # the thumb's proportions vary more than the fingers': if nothing fits the hand's scale, take the free fit
        cand = pairs(lo_, max(hi_, 1.2 if prior is None else 0)) or pairs(0.72, 1.2)
        _, mcp, ip = max(cand)
        sc = (s_[ip] - s_[mcp]) / L["pp_thumb"]
        chain = [("pp_thumb", mcp, ip)]
        prox, dist, mc, dp = mcp, ip, "mc_thumb", "dp_thumb"
    else:
        big = [(prom[i], int(k)) for i, k in enumerate(pk) if area[k] > 0.45 * np.percentile(area, 97) and prom[i] > 18]
        mcp = max(big)[1]
        pip = best(s_[mcp] + lo_ * L["pp_" + r], s_[mcp] + hi_ * L["pp_" + r])
        if pip is None:
            pip = at(s_[mcp] + prior * L["pp_" + r])
        sc = (s_[pip] - s_[mcp]) / L["pp_" + r]
        dip = best(s_[pip] + 0.78 * sc * L["mp_" + r], s_[pip] + 1.22 * sc * L["mp_" + r])
        if dip is None:
            dip = at(s_[pip] + sc * L["mp_" + r])
        chain = [("pp_" + r, mcp, pip), ("mp_" + r, pip, dip)]
        prox, dist, mc, dp = mcp, dip, "mc_" + r, "dp_" + r
    if prior is not None:
        sc = prior if r == "thumb" else 0.5 * (sc + prior)
    # tip of the distal phalanx: the last tissue-bright core within the expected range
    w = np.nonzero((s_ > s_[dist] + 0.65 * sc * L[dp]) & (s_ < s_[dist] + 1.3 * sc * L[dp]) & (core > 30))[0]
    tip = int(w.max()) if len(w) else len(s_) - 1 if s_[-1] < s_[dist] + sc * L[dp] else at(s_[dist] + sc * L[dp])
    tip_pt = xyz[tip]
    note = ""
    if s_[tip] - s_[dist] < 0.75 * sc * L[dp]:  # the trace stopped short of the tip: carry on straight
        u = xyz[tip] - xyz[at(s_[tip] - 6.0)]
        u /= np.linalg.norm(u)
        tip_pt = xyz[dist] + u * 0.9 * sc * L[dp]
        note += " (tip extended)"
    cmc = best(s_[prox] - 1.15 * sc * L[mc], s_[prox] - 0.85 * sc * L[mc], need=10.0)
    if cmc is None:
        cmc = at(s_[prox] - sc * L[mc])
        note += " (cmc predicted)"
    chain = [(mc, cmc, prox)] + chain + [(dp, dist, tip)]
    ends = {b: np.stack([xyz[i], tip_pt if b == dp else xyz[j]]) / 1000.0 for b, i, j in chain}
    if not quiet:
        print(
            r,
            "scale",
            round(sc, 3),
            " ".join(
                f"{b} y{int(y[i])}-{int(y[j])} {np.linalg.norm(ends[b][1] - ends[b][0]) * 1e3:.1f}mm"
                for b, i, j in chain
            ),
            note,
        )
    return sc, ends


first = {}
for r in P.files:
    try:
        first[r] = solve(r, quiet=True)[0]
    except Exception:
        pass
prior = float(np.median([v for k, v in first.items() if k != "thumb"]))
print("hand scale against grown bones", round(prior, 3), {k: round(v, 2) for k, v in first.items()})
for r in P.files:
    res.update(solve(r, prior)[1])
np.savez(out + ".npz", **res)
THIN = int(np.load(sys.argv[2].replace(".npz", ".thin.npy")))
base = np.asarray(vol).max(THIN).astype(np.float32)
base = base.T if THIN == 0 else base
kx, ky = 1024 / base.shape[1], 736 / base.shape[0]
A = 2 if THIN == 0 else 0
im = Image.fromarray((np.clip(base / 14000, 0, 1) * 255).astype(np.uint8)).convert("RGB").resize((1024, 736))
d = ImageDraw.Draw(im)
for _b, e in res.items():
    px = [(p[1] * 2000 * kx, p[A] * 2000 * ky) for p in e]
    d.line(px, fill=(0, 255, 255), width=2)
    for x_, y_ in px:
        d.ellipse((x_ - 5, y_ - 5, x_ + 5, y_ + 5), outline=(255, 60, 60), width=2)
im.save(out + ".png")
