"""Skin-to-bone depth at landmarks from one TotalSegmentator CT (supine)."""

import json
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage as nd

root = sys.argv[1]


def load(p):
    im = nib.as_closest_canonical(nib.load(p))
    return im


ct = load(f"{root}/ct.nii.gz")
sp = np.array(ct.header.get_zooms()[:3], float)
hu = np.asarray(ct.dataobj, dtype=np.int16)
# CT noise (+-100 HU on thin-slice scans) breaks thresholds voxel by voxel: smooth first
hs = nd.gaussian_filter(hu.astype(np.float32), 1.0)
body = hs > -400
for z in range(body.shape[2]):
    body[:, :, z] = nd.binary_fill_holes(body[:, :, z])
lab, n = nd.label(body)
sizes = nd.sum(body, lab, range(1, n + 1))
body = lab == (1 + int(np.argmax(sizes)))
for z in range(body.shape[2]):
    body[:, :, z] = nd.binary_fill_holes(body[:, :, z])
depth = nd.distance_transform_edt(body, sampling=sp)
# voxels where the body touches the image side: lateral measures there are clipped
edge = np.zeros_like(body)
edge[:3] = edge[-3:] = True
edge[:, :3] = edge[:, -3:] = True
# a bone cut by the top or bottom of the scan has its landmark out of view (s0321 starts mid-sternum)
zcut = np.zeros_like(body)
zcut[:, :, :3] = zcut[:, :, -3:] = True
clipped_cols = nd.binary_dilation(body & edge, iterations=4)


def seg(name):
    try:
        return np.asarray(load(f"{root}/segmentations/{name}.nii.gz").dataobj) > 0
    except FileNotFoundError:
        return None


out = {}


def put(k, m, whole=None):
    if m is None or m.sum() < 20:
        return
    if ((m if whole is None else whole) & zcut).any():
        return
    if (m & nd.binary_dilation(edge, iterations=8)).any():
        return
    if (m & ~body).any() and (m & ~body).sum() > 0.05 * m.sum():
        return
    out[k] = round(float(depth[m].min()), 1)


def ijk(m):
    return np.argwhere(m)


def top(m, mm):  # superior part
    z = ijk(m)[:, 2]
    zt = z.max()
    k = np.zeros_like(m)
    k[:, :, max(0, int(zt - mm / sp[2])) :] = True
    return m & k


def ant(m, mm):
    y = ijk(m)[:, 1]
    yt = y.max()
    k = np.zeros_like(m)
    k[:, max(0, int(yt - mm / sp[1])) :, :] = True
    return m & k


def lat(m, mm, side):
    x = ijk(m)[:, 0]
    k = np.zeros_like(m)
    if side == "right":
        k[: int(x.min() + mm / sp[0]) + 1] = True  # RAS: right = low x
    else:
        k[int(x.max() - mm / sp[0]) :] = True
    return m & k


for s in ("left", "right"):
    c = seg(f"clavicula_{s}")
    put(f"clavicle_{s}", c)
    h = seg(f"hip_{s}")
    if h is not None and h.any():
        put(f"asis_{s}", ant(h, 10), h)
        put(f"iliac_crest_{s}", top(h, 15), h)
    f = seg(f"femur_{s}")
    if f is not None and f.any():
        put(f"greater_trochanter_{s}", lat(top(f, 80), 10, s), top(f, 80))
    sc = seg(f"scapula_{s}")
    if sc is not None and sc.any():
        put(f"acromion_{s}", top(sc, 20), sc)
    hu_ = seg(f"humerus_{s}")
    if hu_ is not None and hu_.any():
        put(f"humeral_head_{s}", lat(top(hu_, 60), 10, s), top(hu_, 60))
    r = seg(f"rib_{s}_8")
    put(f"rib8_{s}", r)
    if r is not None and r.any():  # back part of the rib (supine: the table squashes it, so a lower bound)
        y = ijk(r)[:, 1]
        k = np.zeros_like(r)
        k[:, : int(np.percentile(y, 20)) + 1, :] = True
        put(f"rib8_posterior_{s}", r & k, r)
hl, hr = seg("hip_left"), seg("hip_right")
if hl is not None and hr is not None and hl.any() and hr.any():  # pubic symphysis: front of the two pubic bones
    hb = hl | hr
    z0 = ijk(hb)[:, 2].min()
    low = np.zeros_like(hb)
    low[:, :, : int(z0 + 60 / sp[2])] = True
    xm = 0.5 * (ijk(hl)[:, 0].mean() + ijk(hr)[:, 0].mean())
    mid = np.zeros_like(hb)
    mid[max(0, int(xm - 20 / sp[0])) : int(xm + 20 / sp[0])] = True
    put("pubic_symphysis", ant(hb & low & mid, 10) if (hb & low & mid).any() else None, hb)
st = seg("sternum")
if st is not None and st.any():
    put("sternal_notch", top(st, 10), st)
    zs = np.unique(ijk(st)[:, 2])
    mid = zs[len(zs) // 3 : 2 * len(zs) // 3]
    v = [depth[:, :, z][st[:, :, z]].min() for z in mid if st[:, :, z].any()]
    if v and not (st & (nd.binary_dilation(edge, iterations=8) | zcut)).any():
        out["presternal_median"] = round(float(np.median(v)), 1)
put("c7_posterior", seg("vertebrae_C7"))
l3p = seg("vertebrae_L3")
if l3p is not None and l3p.any():  # spinous process tip (supine: a lower bound)
    y = ijk(l3p)[:, 1]
    k = np.zeros_like(l3p)
    k[:, : int(y.min() + 10 / sp[1]) + 1, :] = True
    put("l3_spinous", l3p & k, l3p)
    put("sacrum_posterior", seg("sacrum"))
    put("costal_margin", seg("costal_cartilages"))
# build proxy: anterior subcutaneous fat at L3, midline
l3 = seg("vertebrae_L3")
if l3 is not None and l3.any():
    c = ijk(l3).mean(0).astype(int)
    z = c[2]
    # over the rectus muscles, 4 cm either side of the midline (the linea alba is too thin to stop on)
    sats = []
    for x in (c[0] - int(40 / sp[0]), c[0] + int(40 / sp[0])):
        ys = np.nonzero(body[x, :, z])[0]
        if not len(ys):
            continue
        y = ys.max()
        while y > 0 and hs[x, y, z] <= -30 or y > ys.max() - int(3 / sp[1]):
            y -= 1
        sats.append((ys.max() - y) * sp[1])
    if sats:
        out["sat_l3_mm"] = round(float(np.mean(sats)), 1)
        out["waist_area_cm2"] = round(float(body[:, :, z].sum() * sp[0] * sp[1] / 100), 0)
    # tape girth at L3 (a tape bridges hollows: the convex hull's perimeter), comparable to the survey's waist;
    # dropped when the body touches the image side (cut off)
    if not (body[:, :, z] & edge[:, :, z]).any():
        from scipy.spatial import ConvexHull

        lab2, n2 = nd.label(body[:, :, z])  # the trunk only: arms lying beside it are their own pieces
        big = 1 + int(np.argmax(nd.sum(body[:, :, z], lab2, range(1, n2 + 1))))
        q = np.argwhere(lab2 == big) * sp[:2]
        out["waist_girth_cm"] = round(float(ConvexHull(q).area / 10), 1)
print(json.dumps(out))
