"""Skin-to-bone depth at landmarks from one TotalSegmentator CT (supine)."""
import sys, json, numpy as np, nibabel as nib
from scipy import ndimage as nd
root = sys.argv[1]
def load(p):
    im = nib.as_closest_canonical(nib.load(p)); return im
ct = load(f'{root}/ct.nii.gz'); sp = np.array(ct.header.get_zooms()[:3], float)
hu = np.asarray(ct.dataobj, dtype=np.int16)
body = hu > -400
for z in range(body.shape[2]): body[:, :, z] = nd.binary_fill_holes(body[:, :, z])
lab, n = nd.label(body); sizes = nd.sum(body, lab, range(1, n + 1)); body = lab == (1 + int(np.argmax(sizes)))
for z in range(body.shape[2]): body[:, :, z] = nd.binary_fill_holes(body[:, :, z])
depth = nd.distance_transform_edt(body, sampling=sp)
# voxels where the body touches the image side: lateral measures there are clipped
edge = np.zeros_like(body); edge[:3] = edge[-3:] = True; edge[:, :3] = edge[:, -3:] = True
clipped_cols = nd.binary_dilation(body & edge, iterations=4)
def seg(name):
    try: return np.asarray(load(f'{root}/segmentations/{name}.nii.gz').dataobj) > 0
    except FileNotFoundError: return None
out = {}
def put(k, m):
    if m is None or m.sum() < 20: return
    if (m & nd.binary_dilation(edge, iterations=8)).any(): return
    if (m & ~body).any() and (m & ~body).sum() > 0.05 * m.sum(): return
    out[k] = round(float(depth[m].min()), 1)
ijk = lambda m: np.argwhere(m)
def top(m, mm):  # superior part
    z = ijk(m)[:, 2]; zt = z.max(); k = np.zeros_like(m); k[:, :, max(0, int(zt - mm / sp[2])):] = True; return m & k
def ant(m, mm):
    y = ijk(m)[:, 1]; yt = y.max(); k = np.zeros_like(m); k[:, max(0, int(yt - mm / sp[1])):, :] = True; return m & k
def lat(m, mm, side):
    x = ijk(m)[:, 0]
    k = np.zeros_like(m)
    if side == 'right': k[:int(x.min() + mm / sp[0]) + 1] = True  # RAS: right = low x
    else: k[int(x.max() - mm / sp[0]):] = True
    return m & k
for s in ('left', 'right'):
    c = seg(f'clavicula_{s}'); put(f'clavicle_{s}', c)
    h = seg(f'hip_{s}')
    if h is not None and h.any():
        put(f'asis_{s}', ant(h, 10)); put(f'iliac_crest_{s}', top(h, 15))
    f = seg(f'femur_{s}')
    if f is not None and f.any():
        put(f'greater_trochanter_{s}', lat(top(f, 80), 10, s))
    sc = seg(f'scapula_{s}')
    if sc is not None and sc.any(): put(f'acromion_{s}', top(sc, 20))
    hu_ = seg(f'humerus_{s}')
    if hu_ is not None and hu_.any(): put(f'humeral_head_{s}', lat(top(hu_, 60), 10, s))
    r = seg(f'rib_{s}_8'); put(f'rib8_{s}', r)
st = seg('sternum')
if st is not None and st.any():
    put('sternal_notch', top(st, 10))
    zs = np.unique(ijk(st)[:, 2]); mid = zs[len(zs) // 3: 2 * len(zs) // 3]
    v = [depth[:, :, z][st[:, :, z]].min() for z in mid if st[:, :, z].any()]
    if v and not (st & nd.binary_dilation(edge, iterations=8)).any(): out['presternal_median'] = round(float(np.median(v)), 1)
put('c7_posterior', seg('vertebrae_C7')); put('sacrum_posterior', seg('sacrum')); put('costal_margin', seg('costal_cartilages'))
# build proxy: anterior subcutaneous fat at L3, midline
l3 = seg('vertebrae_L3')
if l3 is not None and l3.any():
    c = ijk(l3).mean(0).astype(int); x, z = c[0], c[2]
    col = body[x, :, z]; ys = np.nonzero(col)[0]
    if len(ys):
        yskin = ys.max(); t = 0
        for y in range(yskin - int(3 / sp[1]), 0, -1):
            if hu[x, y, z] > -30: break
            t += 1
        out['sat_l3_mm'] = round(t * sp[1] + 3.0, 1)
        out['waist_area_cm2'] = round(float(body[:, :, z].sum() * sp[0] * sp[1] / 100), 0)
print(json.dumps(out))
