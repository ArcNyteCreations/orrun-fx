import numpy as np


def render(P, F, N, view, H=900, ss=6, center=None, extent=None, light=None):
    fwd, up = view
    fwd = np.asarray(fwd, float)
    up = np.asarray(up, float)
    right = np.cross(fwd, up)
    rng = np.random.default_rng(0)
    u, v = rng.random((2, ss, 1))
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    na, nb, nc = N[F[:, 0]], N[F[:, 1]], N[F[:, 2]]
    X = np.concatenate([a + u[i] * (b - a) + v[i] * (c - a) for i in range(ss)] + [a])
    NN = np.concatenate([na + u[i] * (nb - na) + v[i] * (nc - na) for i in range(ss)] + [na])
    NN /= np.linalg.norm(NN, axis=1, keepdims=True)
    if center is None:
        center = 0.5 * (P.min(0) + P.max(0))
    q = X - center
    x = q @ right
    y = q @ up
    z = q @ fwd
    if extent is None:
        extent = 1.04 * max(np.abs(x).max(), np.abs(y).max())
    W = int(H * np.abs(x).max() / np.abs(y).max() * 1.05) + 8 if extent is None else H
    s = H / (2 * extent)
    W = H
    px = np.round(x * s + W / 2).astype(int)
    py = np.round(H / 2 - y * s).astype(int)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    px, py, z, NN = px[ok], py[ok], z[ok], NN[ok]
    idx = py * W + px
    o = np.lexsort((z, idx))
    idx, NN, z = idx[o], NN[o], z[o]
    first = np.r_[True, idx[1:] != idx[:-1]]
    zb = np.full(H * W, np.inf)
    zb[idx[first]] = z[first]
    nb = np.zeros((H * W, 3))
    nb[idx[first]] = NN[first]
    zb = zb.reshape(H, W)
    nb = nb.reshape(H, W, 3)
    for _ in range(3):  # holes between splats show the far side: take the nearest neighbour's sample instead
        pad = np.pad(zb, 1, constant_values=np.inf)
        npad = np.pad(nb, ((1, 1), (1, 1), (0, 0)))
        best = zb.copy()
        bn = nb.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                zz = pad[1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
                m = zz < best - 0.004
                best[m] = zz[m]
                bn[m] = npad[1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W][m]
        zb, nb = best, bn
    idx = np.nonzero(np.isfinite(zb.ravel()))[0]
    NN = nb.reshape(-1, 3)[idx]
    first = np.ones(len(idx), bool)
    NN /= np.maximum(np.linalg.norm(NN, axis=1, keepdims=True), 1e-9)
    img = np.full((H * W, 3), 0.12)
    L1 = -fwd * 0.6 + up * 0.55 - right * 0.5
    L1 /= np.linalg.norm(L1)
    L2 = -fwd * 0.3 - up * 0.2 + right * 0.8
    L2 /= np.linalg.norm(L2)
    n = NN[first]
    dif = 0.75 * np.clip(n @ L1, 0, 1) + 0.25 * np.clip(n @ L2, 0, 1) + 0.08
    hv = -fwd + L1
    hv /= np.linalg.norm(hv)
    spec = 0.12 * np.clip(n @ hv, 0, 1) ** 30
    col = np.array([0.80, 0.68, 0.60])
    img[idx[first]] = np.clip(dif[:, None] * col + spec[:, None], 0, 1)
    return (img.reshape(H, W, 3) ** (1 / 2.2) * 255).astype(np.uint8)
