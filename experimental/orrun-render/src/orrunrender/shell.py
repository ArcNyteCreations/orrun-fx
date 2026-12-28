"""FR9: posed bodies through shell maps (CPU reference and the shell's own geometry).

A character's brick stores hold its rest pose. Each frame the skin solver's posed surface (a triangle sheet: the
XPBD skin sheet, or any posed mesh with the rest mesh's triangles) is extruded into a thin shell of two prism
layers, one under the sheet and one over it, and every prism is cut into three tetrahedra. The sheet is the face
between the two layers, so a point on the rest sheet maps onto the posed sheet exactly (C3: with one prism through
the whole thickness the sheet cut its tets, and where a pose bends the skin harder than at rest it landed up to a
quarter of the layer off it). A tet is an exact affine map between its posed and its rest shape, so a ray
crossing a posed tet is a straight segment in rest space with the same ray parameter ``t``: the renderer marches the
rest bricks along it, and nothing is re-voxelized per frame (Porumbescu et al., "Shell Maps", SIGGRAPH 2005).

Renderer conditions (agreed with the Characters thread), and where they are met:

- **No tet facets in shading.** The map is only C0 across tet faces, so the surface it carries kinks a little
  there. Shading never sees a tet: the shading normal maps the rest normal by a *blended* inverse deformation
  gradient, interpolated from the shell vertices (each vertex: the posed-volume weighted mean of its tets' maps), so
  it is continuous across tets. The geometric normal (``ng``: the side rays leave on) is the hit tet's own map, the
  surface actually hit.
- **Per-brick displacement bounds.** Relief (FR6 detail recipe) is added at hit time in rest space, and each brick
  keeps its depth and slope bounds there. The shell must hold the displaced surface: ``coverage`` checks that every
  level-0 surface cell lies inside the rest shell with at least the store's deepest relief (plus a margin) to
  spare, and that no rest point lies in two tets (overlapping shells would show a surface twice).
- **Seamless recipe filter.** Recipe channels are read at the rest point, and neighbouring tets map their shared
  face identically, so the pattern is continuous across tets by construction.
- **Fade by footprint.** Relief finer than a pixel fades by its footprint *in rest units*: the world footprint
  divided by the tet's stretch (``fp_scale`` = cube root of |det| of posed -> rest).

Prisms are split by a global rule (each triangle's corners in vertex-id order a < b < c; tets (a,b,c,A), (b,c,A,B),
(c,A,B,C) with A = the copy of a one layer out), so the two prisms on a shared edge cut their shared quad along the same
diagonal and the tets meet face to face: the map is continuous everywhere.

Shell thickness is per vertex: at most ``inner`` / ``outer``, and less where the surface faces another part of the
body (under half the clear room to it, in any direction, so shells of two fingers never overlap) or curves tightly
(half the radius of curvature, so a layer never folds; in a pose, a crease tighter than at rest squeezes it too).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

INNER = 0.002  # default shell depth under the surface, scene units (2 mm in metres); cost grows with thickness
OUTER = 0.002  # ... and above it
FREE_SHARE = 0.45  # a layer takes at most this share of the clear room to another part of the sheet
CURVE_SHARE = 0.5  # at most this share of the radius of curvature under the inner layer
SUBDIVIDE = 1  # Loop steps between the solver's sheet and the shell (``ShellMap.build``)
MIN_LAYER = 0.02  # a posed layer comes in to at least this share of its rest depth in a tight crease
MIN_DET = 1e-3  # a posed tet thinner than this share of its rest volume is reported as folded


def vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals of a triangle sheet."""
    v = np.asarray(verts, np.float64)
    p = v[tris]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.zeros_like(v)
    for c in range(3):
        np.add.at(n, tris[:, c], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-30)


def prism_tets(tris: np.ndarray, nv: int, layers: int = 2) -> np.ndarray:
    """(3 T layers, 4) tets of the prisms over triangles ``tris``, ``layers`` prisms deep: shell vertex l nv + v is
    sheet vertex v's copy in vertex layer l (0 = inner). Per triangle its prisms from the inside out, 3 tets each."""
    t = np.sort(np.asarray(tris, np.int64).reshape(-1, 3), axis=1)
    out = []
    for lay in range(layers):
        a, b, c = t[:, 0] + lay * nv, t[:, 1] + lay * nv, t[:, 2] + lay * nv
        A, B, C = a + nv, b + nv, c + nv
        out.append(np.stack([np.stack([a, b, c, A], 1), np.stack([b, c, A, B], 1), np.stack([c, A, B, C], 1)], 1))
    return np.concatenate(out, 1).reshape(-1, 4)


def _edges(tris: np.ndarray) -> np.ndarray:
    a, b = tris.ravel(), tris[:, [1, 2, 0]].ravel()
    n = int(tris.max(initial=0)) + 1
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)  # one number an edge: numpy sorts those without Python's lock, pairs not
    return np.stack(np.divmod(np.unique(key), n), 1).astype(tris.dtype, copy=False)


def tet_maps(Y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per tet the affine map from its posed corners ``Y`` (t, 4, 3) to its rest corners ``X``: rest = A x + b.
    Returns A (t, 3, 3), b (t, 3) and det(A) (rest volume / posed volume; <= 0 where the posed tet is folded)."""
    Dp = np.swapaxes(Y[:, 1:] - Y[:, :1], 1, 2)
    Dr = np.swapaxes(X[:, 1:] - X[:, :1], 1, 2)
    detp = np.linalg.det(Dp)
    ok = np.abs(detp) > 1e-300
    A = np.zeros_like(Dp)
    A[ok] = Dr[ok] @ np.linalg.inv(Dp[ok])
    b = X[:, 0] - np.einsum("tij,tj->ti", A, Y[:, 0])
    det = np.where(ok, np.linalg.det(Dr) / np.where(ok, detp, 1.0), 0.0)
    return A, b, det


def ray_tet(o: np.ndarray, d: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    """Ray parameter interval (ta, tb) of o + t d inside the tet with corners ``Y`` (4, 3); ta >= tb: missed."""
    ta, tb = -np.inf, np.inf
    c = Y.mean(0)
    for k in range(4):
        f = [j for j in range(4) if j != k]
        n = np.cross(Y[f[1]] - Y[f[0]], Y[f[2]] - Y[f[0]])
        if np.dot(n, c - Y[f[0]]) > 0:
            n = -n  # outward
        den = float(np.dot(n, d))
        num = float(np.dot(n, Y[f[0]] - o))
        if den == 0.0:
            if num < 0.0:
                return 1.0, 0.0
            continue
        t = num / den
        if den < 0:
            ta = max(ta, t)
        else:
            tb = min(tb, t)
    return ta, tb


@dataclass
class ShellMap:
    """A prism-tet shell over a triangle sheet. ``rest`` (v, 3) and ``tris`` (t, 3): the sheet at rest, in the
    rest world of the stores it carries (the space their instance matrices place them in). ``h_in`` / ``h_out``
    (v,): the shell's depth under and height over each vertex (``auto_thickness`` fills them). ``pose`` moves it."""
    rest: np.ndarray
    tris: np.ndarray
    h_in: np.ndarray
    h_out: np.ndarray
    rest_normals: np.ndarray | None = None
    name: str = "shell"
    posed: np.ndarray = field(default=None, repr=False)  # (v, 3) the sheet now (None = rest)
    posed_normals: np.ndarray | None = field(default=None, repr=False)
    # the sheet is an open mesh (or touches itself) and trims its stores: what they have over its openings isn't drawn,
    # so the renderer doesn't ask that the shell holds all of their surface
    trims: bool = False
    depths: tuple | None = field(default=None, repr=False)  # the layers' measured depths (``build``)
    subdiv: LinOp | None = field(default=None, repr=False)  # Loop operator coarse -> fine (``build``), or None
    # the sheet at the previous / next frame (v, 3), for motion vectors (Vector pass, denoiser); None = as now
    prev: np.ndarray | None = field(default=None, repr=False)
    next: np.ndarray | None = field(default=None, repr=False)
    # C3: per sheet vertex the share of its inner / outer layer a pose keeps where the full layer's tets would fold
    # (``pose`` sets them; None = all kept)
    keep_in: np.ndarray | None = field(default=None, repr=False)
    keep_out: np.ndarray | None = field(default=None, repr=False)
    # one sheet carrying several stores, each inside its own triangles only (``carve``): the whole posed shell this one is
    # a piece of. The pieces share its vertices and normals, so they meet without a gap or a kink.
    whole: ShellMap | None = field(default=None, repr=False)
    tet_tri: np.ndarray | None = field(default=None, repr=False)  # each tet's triangle, once some tets are left out

    # its store has no shape of its own beyond the sheet (an imported mesh with pictures): the sheet itself is drawn and the
    # store only colours it (``on_sheet``). No crossing is lost where two surfaces lie closer than the store's cells.
    sheet: bool = False
    # (v, 3) how far each of its store's three wrinkle sets (``field_tiles.WRINKLES``) is in at each sheet vertex, 0..1
    wrinkle: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        self.rest = np.asarray(self.rest, np.float64).reshape(-1, 3)
        self.tris = np.asarray(self.tris, np.int64).reshape(-1, 3)
        nv = len(self.rest)
        if self.tris.min(initial=0) < 0 or self.tris.max(initial=-1) >= nv:
            raise ValueError("shell triangles index past the vertices")
        self.h_in = np.broadcast_to(np.asarray(self.h_in, np.float64), (nv,)).copy()
        self.h_out = np.broadcast_to(np.asarray(self.h_out, np.float64), (nv,)).copy()
        if (self.h_in <= 0).any() or (self.h_out <= 0).any():
            raise ValueError("shell depth and height must be > 0 at every vertex")
        if self.rest_normals is None:
            self.rest_normals = vertex_normals(self.rest, self.tris)
        self.rest_normals = np.asarray(self.rest_normals, np.float64).reshape(-1, 3)
        self.tets = prism_tets(self.tris, nv)  # inner prism (inner layer -> sheet), outer (sheet -> outer layer)
        self.rest_shell = self.layers(self.rest, self.rest_normals)
        self._untwist()
        if self.posed is None:
            self.posed = self.rest.copy()
            self.posed_normals = self.rest_normals.copy()

    def _untwist(self, rounds: int = 16) -> None:
        """C3: a prism whose layer is deep for how fast the normals turn across its small triangle (a fingertip on a
        coarse sheet) twists, and its three tets disagree in sign: the rest shell would map a piece of rest space
        twice. Thin those vertices' layers (halving, smoothly over neighbours) until every tet has its prism's
        sign. A straight prism's tets all share the sign of its sorted triangle's normal against the vertex normals."""
        nv = len(self.rest)
        t = np.sort(self.tris, axis=1)
        fn = np.cross(self.rest[t[:, 1]] - self.rest[t[:, 0]], self.rest[t[:, 2]] - self.rest[t[:, 0]])
        want = np.sign((fn * self.rest_normals[t].sum(1)).sum(1))
        want = np.repeat(want, len(self.tets) // max(len(t), 1))  # each triangle's tets, inside out
        e = _edges(self.tris)
        for _ in range(rounds):
            X = self.rest_shell[self.tets]
            vol = np.einsum("ni,ni->n", np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), X[:, 3] - X[:, 0])
            bad = (np.sign(vol) != want) & (want != 0)  # a degenerate triangle has no side to agree with
            if not bad.any():
                return
            tv = self.tets[bad]
            for k, side in ((self.h_in, tv[tv < nv]), (self.h_out, tv[tv >= 2 * nv] - 2 * nv)):
                f = np.ones(nv)
                f[np.unique(side)] = 0.5
                for _s in range(2):
                    np.minimum.at(f, e[:, 0], np.minimum(f[e[:, 1]] * 1.5, 1.0))
                    np.minimum.at(f, e[:, 1], np.minimum(f[e[:, 0]] * 1.5, 1.0))
                k *= f
            self.rest_shell = self.layers(self.rest, self.rest_normals)

    # -- construction ------------------------------------------------------------------------------------------
    @classmethod
    def build(cls, rest, tris, inner: float = INNER, outer: float = OUTER, normals=None, name: str = "shell",
              subdivide: int = SUBDIVIDE, least: float = 0.0, depths=None):
        """A shell with per-vertex thickness from ``auto_thickness`` (at most ``inner`` / ``outer``) over the sheet
        Loop-subdivided ``subdivide`` times. The posed sheet goes through the same subdivision (``pose`` takes the
        solver's own vertices), so the tets are finer than the solver's sheet: a piecewise-linear map kinks the
        surface at every tet face by the posed turn between neighbouring triangles, and each step quarters the
        kinks' depth (a 50 deg bend over 2.5 mm rings: 12 deg, ~50 um deep, at 0 steps; ~3 deg, ~3 um at 2).
        Each step also makes 4x the tets, and a ray's cost grows with the tets it crosses (posed finger, CPU:
        2-3x a plain store at 0 steps, 5-7x at 1, 14-27x at 2, for 0.5-1 mm layers): 1 by default, 2 for macro
        hero stores. ``least``: a layer is never thinner than this, also where the sheet touches itself (closed lips,
        eyelids), which has no clear room at all: the shells overlap there by that much.
        ``depths``: the ``depths`` of a shell built from the same sheet before, instead of measuring them again."""
        rest = np.asarray(rest, np.float64).reshape(-1, 3)
        tris = np.asarray(tris, np.int64).reshape(-1, 3)
        S = None
        for _ in range(int(subdivide)):
            tris, Sk = loop_subdivide(tris, len(rest) if S is None else S.shape[0])
            S = Sk if S is None else Sk @ S
        fine = rest if S is None else S @ rest
        n = vertex_normals(fine, tris) if normals is None or S is not None else np.asarray(normals, np.float64)
        if depths is not None and all(np.shape(h) == (len(fine),) and np.isfinite(h).all() for h in depths):
            h_in, h_out = depths
        else:
            h_in, h_out = auto_thickness(fine, tris, n.reshape(-1, 3), inner, outer)
        sh = cls(fine, tris, np.maximum(h_in, least), np.maximum(h_out, least), n, name)
        sh.depths = (h_in, h_out)
        sh.subdiv = S
        return sh

    def layers(self, verts: np.ndarray, normals: np.ndarray, keep_in=None, keep_out=None) -> np.ndarray:
        """(3 v, 3) shell vertices: the inner layer (v - h_in n), the sheet (v), the outer layer (v + h_out n). Skin keeps its
        thickness when it stretches, so the posed shell uses the rest depths along the posed normals, except where
        the pose curves the sheet tighter than at rest (the inside of a bent joint): there a layer comes in to
        ``CURVE_SHARE`` of the posed radius of curvature, so it never folds. The sheet itself (where the surface
        is) is a layer of its own, so it maps onto itself either way; only the room over or under it is squeezed."""
        v = np.asarray(verts, np.float64)
        n = np.asarray(normals, np.float64)
        h_in, h_out = self.h_in, self.h_out
        kv, kc = curvatures(v, self.tris, n)  # (the rest shell goes through the same rule, so a rest pose is exact)
        h_in = np.where(kv > 0, np.clip(CURVE_SHARE / np.maximum(kv, 1e-300), MIN_LAYER * h_in, h_in), h_in)
        h_out = np.where(kc > 0, np.clip(CURVE_SHARE / np.maximum(kc, 1e-300), MIN_LAYER * h_out, h_out), h_out)
        if keep_in is not None:
            h_in = h_in * keep_in
        if keep_out is not None:
            h_out = h_out * keep_out
        return np.concatenate([v - n * h_in[:, None], v, v + n * h_out[:, None]])

    def crease(self, gains) -> None:
        """How far each wrinkle set is in, one row a vertex of the solver's sheet (it is subdivided as a pose is), or of
        this one: 1 is all of it, more goes past it. None: the resting skin."""
        if gains is None:
            self.wrinkle = None
            return
        g = np.asarray(gains, np.float64).reshape(-1, 3)
        if self.subdiv is not None and len(g) == self.subdiv.shape[1]:
            g = self.subdiv @ g
        if len(g) != len(self.rest):
            raise ValueError(f"shell {self.name}: wrinkles for {len(g)} vertices; it has {len(self.rest)}")
        self.wrinkle = np.maximum(g, 0.0)

    # -- posing --------------------------------------------------------------------------------------------------
    def pose(self, verts, normals=None) -> None:
        """The sheet's posed vertices (v, 3) (and normals; default: area-weighted from the posed triangles). A shell
        built with ``subdivide`` takes the solver's own (coarse) vertices and subdivides them the same way."""
        v = np.asarray(verts, np.float64).reshape(-1, 3)
        if self.subdiv is not None and len(v) == self.subdiv.shape[1]:
            if normals is not None:
                raise ValueError(f"shell {self.name}: normals go with the subdivided sheet ({len(self.rest)} "
                                 f"vertices, ShellMap.fine), not the solver's {len(v)}")
            v = self.subdiv @ v
        if v.shape != self.rest.shape:
            raise ValueError(f"posed sheet has {len(v)} vertices; the shell was built on {len(self.rest)}")
        self.posed = v.copy()
        self.posed_normals = (vertex_normals(v, self.tris) if normals is None
                              else np.asarray(normals, np.float64).reshape(-1, 3))
        self.keep_in = self.keep_out = None
        self._squeeze()

    def drop_inverted(self) -> int:
        """Leaves out the tets this pose turns inside out, which a renderer can't trace, and returns how many there
        were: skin folded flat onto itself (deep in a closed fist) has no side for a layer to stand on, however thin.
        For a shell that is posed once (a copy: the tets stay gone)."""
        _A, _b, det = self.maps()
        good = det > 0
        self.keep_tets(good)
        return int((~good).sum())

    def keep_tets(self, keep: np.ndarray) -> None:
        """Leaves out the tets not in ``keep``, remembering which triangle each of the rest stands on."""
        self.tet_tri = self.tets_triangles()[keep]
        self.tets = self.tets[keep]

    def on_sheet(self) -> None:
        """Draw the sheet's own triangles: keeps, for each, the tet of the outer prism that stands on it (its first three
        vertices are the triangle's). A pose may fold the layers then; nothing is looked up through them."""
        nv, t = len(self.rest), self.tets
        self.keep_tets((t[:, :3] // nv == 1).all(1) & (t[:, 3] == t[:, 0] + nv))
        self.sheet = True

    def tets_triangles(self) -> np.ndarray:
        """The sheet triangle each tet stands on."""
        if self.tet_tri is not None:
            return self.tet_tri
        return np.arange(len(self.tets)) // max(len(self.tets) // max(len(self.tris), 1), 1)

    def carve(self, tris: np.ndarray, name: str = "") -> ShellMap:
        """The piece of this shell over the triangles of the *unsubdivided* sheet in ``tris`` (a mask, one a triangle)."""
        import copy

        want = np.asarray(tris, bool)
        steps, left = divmod(len(self.tris), max(len(want), 1))
        if left:
            raise ValueError(f"shell {self.name}: {len(want)} triangles don't match its {len(self.tris)}")
        out = copy.copy(self)
        out.whole, out.name = self, name or self.name
        out.keep_tets(np.tile(want, steps)[self.tets_triangles()])
        return out

    def _squeeze(self, rounds: int = 16) -> None:
        """C3: where the posed layers' tets would fold (a joint bent so far that the sheet turns faster than the
        curvature rule sees, between its vertices: the sides of a clenched finger), halve both layers at those
        tets' sheet vertices, round by round, down to ``MIN_LAYER`` of them. The sheet is a layer of its own, so it
        still maps onto the posed sheet; only the room over and under the skin gets thinner."""
        nv = len(self.rest)
        if np.array_equal(self.posed, self.rest):
            return
        k = np.ones(nv)
        e = _edges(self.tris)
        ratio = np.empty(len(self.tets))
        ps, ids = None, np.arange(len(self.tets))
        for _ in range(rounds):
            now = self.layers(self.posed, self.posed_normals, k, k)
            if ps is not None:  # only the tets a thinned layer moved
                ids = np.nonzero((now != ps).any(1)[self.tets].any(1))[0]
            ps = now
            _A, _b, det = tet_maps(ps[self.tets[ids]], self.rest_shell[self.tets[ids]])
            ratio[ids] = np.where(det > 0, 1.0 / np.maximum(det, 1e-300), -1.0)
            bad = ratio < 4 * MIN_DET
            if not bad.any():
                break
            vi = np.unique(self.tets[bad] % nv)
            was = k.copy()
            k[vi] = np.maximum(k[vi] * 0.5, MIN_LAYER)
            for _s in range(2):  # a layer comes in smoothly: a step between neighbours twists their prisms
                np.minimum.at(k, e[:, 0], np.maximum(k[e[:, 1]] * 1.5, MIN_LAYER))
                np.minimum.at(k, e[:, 1], np.maximum(k[e[:, 0]] * 1.5, MIN_LAYER))
            if np.array_equal(k, was):  # at the floor: nothing left to thin
                break
        if (k < 1).any():
            self.keep_in, self.keep_out = k, k.copy()

    def fine(self, verts) -> np.ndarray:
        """The shell's own sheet vertices for ``verts`` (the solver's, subdivided like ``pose`` does; as is if
        already fine)."""
        v = np.asarray(verts, np.float64).reshape(-1, 3)
        if self.subdiv is not None and len(v) == self.subdiv.shape[1]:
            return self.subdiv @ v
        return v

    def normals_of(self, verts) -> np.ndarray:
        """Vertex normals of the sheet at ``verts`` (as ``pose`` makes them)."""
        return vertex_normals(self.fine(verts), self.tris)

    def shell_at(self, verts) -> np.ndarray:
        """Shell vertices (3 v, 3) for the sheet at ``verts`` (e.g. ``prev`` / ``next``): the posed shell itself when
        ``verts`` is the posed sheet (same normals, so a still body has no motion), else with computed normals."""
        v = self.fine(verts)
        if self.posed is not None and v.shape == self.posed.shape and np.array_equal(v, self.posed):
            return self.posed_shell
        return self.layers(v, vertex_normals(v, self.tris), self.keep_in, self.keep_out)

    @property
    def posed_shell(self) -> np.ndarray:
        return self.layers(self.posed, self.posed_normals, self.keep_in, self.keep_out)

    def maps(self, posed_shell: np.ndarray | None = None):
        """Per tet: A, b (rest = A x + b) and det(A) for the shell now (or ``posed_shell``)."""
        Y = (self.posed_shell if posed_shell is None else posed_shell)[self.tets]
        return tet_maps(Y, self.rest_shell[self.tets])

    def vertex_maps(self, posed_shell: np.ndarray | None = None) -> np.ndarray:
        """(3 v, 3, 3) per shell vertex: its tets' linear maps A averaged by posed volume (the blended inverse
        deformation gradient the shading normal uses)."""
        if self.whole is not None:
            return self.whole.vertex_maps(posed_shell)
        ps = self.posed_shell if posed_shell is None else posed_shell
        Y = ps[self.tets]
        A, _b, det = tet_maps(Y, self.rest_shell[self.tets])
        vol = np.abs(np.linalg.det(np.swapaxes(Y[:, 1:] - Y[:, :1], 1, 2))) / 6.0
        if self.sheet:  # a folded layer says nothing about how its triangle turned
            vol[det <= 0] = 0.0
        acc = np.zeros((len(ps), 3, 3))
        w = np.zeros(len(ps))
        for k in range(4):
            np.add.at(acc, self.tets[:, k], A * vol[:, None, None])
            np.add.at(w, self.tets[:, k], vol)
        return acc / np.maximum(w, 1e-300)[:, None, None]

    def check(self, posed_shell: np.ndarray | None = None) -> dict:
        """Folded or crushed tets in the shell now: the smallest posed/rest volume ratio, the count below ``MIN_DET``
        (``folded``: a folded tet maps part of the rest store twice or inside out; a layer squeezed to its floor in
        squeezed skin can also come this thin) and the count turned inside out (``inverted``: the renderer refuses
        a pose with any)."""
        _A, _b, det = self.maps(posed_shell)
        ratio = np.where(det > 0, 1.0 / np.maximum(det, 1e-300), -1.0)
        return {"tets": len(det), "min_volume_ratio": float(ratio.min()), "folded": int((ratio < MIN_DET).sum()),
                "inverted": int((ratio < 0).sum())}

    # -- point maps (CPU) --------------------------------------------------------------------------------------------
    def locate(self, P, shell_verts: np.ndarray):
        """For points ``P`` (n, 3): (tet id, barycentrics (n, 4)) in the shell with vertices ``shell_verts``; tet -1
        where no tet holds the point (to 1e-9 in barycentrics). ``self.holders`` counts the tets holding each point
        strictly inside (0 on a shared face or edge, 1 inside a tet; 2 or more only where the shell overlaps itself)."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        X = np.asarray(shell_verts, np.float64)[self.tets]
        t, b, self.holders = _locate(P, X)
        return np.where(b.min(1) >= -1e-9, t, -1), b

    def to_rest(self, P):
        """Posed world points -> rest world (nan where the shell doesn't hold them)."""
        tid, bary = self.locate(P, self.posed_shell)
        out = np.einsum("nk,nki->ni", bary, self.rest_shell[self.tets[np.maximum(tid, 0)]])
        out[tid < 0] = np.nan
        return out

    def to_posed(self, P, shell_verts: np.ndarray | None = None):
        """Rest world points -> posed world (or the shell ``shell_verts``, e.g. last frame's), nan outside."""
        tid, bary = self.locate(P, self.rest_shell)
        sv = self.posed_shell if shell_verts is None else shell_verts
        out = np.einsum("nk,nki->ni", bary, sv[self.tets[np.maximum(tid, 0)]])
        out[tid < 0] = np.nan
        return out

    # -- CPU reference trace ---------------------------------------------------------------------------------------
    def trace(self, instances, origins, dirs, tmax: float = np.inf) -> dict:
        """First crossing of the posed body (the stores of ``instances`` = (BrickSet, 3x4 local -> rest world)
        pairs, all carried by this shell) by each ray: ``t``, the hit tet, the posed point, the geometric normal (the
        tet's own map) and the shading normal (blended vertex maps), both unit and posed-world; the rest point."""
        from .field import intersect

        o = np.asarray(origins, np.float64).reshape(-1, 3)
        d = np.asarray(dirs, np.float64).reshape(-1, 3)
        n = len(o)
        ps = self.posed_shell
        Y = ps[self.tets]
        A, bb, _det = tet_maps(Y, self.rest_shell[self.tets])
        VA = self.vertex_maps(ps)
        lo, hi = Y.min(1), Y.max(1)
        out = {"t": np.full(n, np.inf), "tet": np.full(n, -1), "x": np.full((n, 3), np.nan),
               "ng": np.zeros((n, 3)), "n": np.zeros((n, 3)), "rest": np.full((n, 3), np.nan)}
        locals_ = []
        for bs, m in instances:
            m4 = np.eye(4)
            m4[:3] = np.asarray(m, np.float64).reshape(3, 4)
            locals_.append((bs, np.linalg.inv(m4)))
        with np.errstate(divide="ignore", invalid="ignore"):
            for r in range(n):
                inv = 1.0 / d[r]
                t0 = (lo - o[r]) * inv
                t1 = (hi - o[r]) * inv
                tn = np.nanmax(np.minimum(t0, t1), axis=1)
                tf = np.nanmin(np.maximum(t0, t1), axis=1)
                cand = np.nonzero((tn <= tf) & (tf > 0) & (tn < tmax))[0]
                best = min(tmax, np.inf)
                for k in cand[np.argsort(tn[cand])]:
                    if tn[k] >= best:
                        break
                    ta, tb = ray_tet(o[r], d[r], Y[k])
                    ta, tb = max(ta, 0.0), min(tb, best)
                    if ta >= tb:
                        continue
                    ro = A[k] @ o[r] + bb[k]
                    rd = A[k] @ d[r]
                    for bs, inv4 in locals_:
                        ol = inv4[:3, :3] @ ro + inv4[:3, 3]
                        dl = inv4[:3, :3] @ rd
                        h = intersect(bs, ol[None], dl[None], tmax=tb, tmin=ta)
                        if h.hit[0] and h.t[0] < best:
                            best = float(h.t[0])
                            g_rest = inv4[:3, :3].T @ h.normal[0]  # local -> rest world normal
                            x = o[r] + d[r] * best
                            Xp = Y[k]
                            T = (Xp[1:] - Xp[:1]).T
                            w = np.linalg.solve(T, x - Xp[0])
                            beta = np.array([1 - w.sum(), *w])
                            Ab = np.einsum("k,kij->ij", beta, VA[self.tets[k]])
                            ng = A[k].T @ g_rest
                            ns = Ab.T @ g_rest
                            out["t"][r], out["tet"][r], out["x"][r] = best, k, x
                            out["ng"][r] = ng / np.linalg.norm(ng)
                            out["n"][r] = ns / np.linalg.norm(ns)
                            out["rest"][r] = ro + rd * best
        return out

    # -- C3 dynamic wrinkles -----------------------------------------------------------------------------------------
    def stretch(self, verts: np.ndarray | None = None) -> np.ndarray:
        """(v, 2) per sheet vertex the principal in-plane stretches (lmin, lmax) of the posed sheet (or ``verts``)
        against the rest sheet: each triangle's 2D deformation gradient, its singular values averaged over the
        vertex's triangles by rest area. 1 = unchanged, < 1 compressed, > 1 stretched."""
        P = self.posed if verts is None else self.fine(verts)
        R = self.rest
        t = self.tris
        e1, e2 = R[t[:, 1]] - R[t[:, 0]], R[t[:, 2]] - R[t[:, 0]]
        u = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-300)
        nrm = np.cross(e1, e2)
        area = 0.5 * np.linalg.norm(nrm, axis=1)
        w = np.cross(nrm, u)
        w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-300)
        Dm = np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1),
                       np.stack([(e1 * w).sum(1), (e2 * w).sum(1)], 1)], 1)  # (t, 2, 2) rest edges in-plane
        Ds = np.stack([P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]], 2)  # (t, 3, 2)
        ok = np.abs(np.linalg.det(Dm)) > 1e-300
        F = np.zeros((len(t), 3, 2))
        F[ok] = Ds[ok] @ np.linalg.inv(Dm[ok])
        sv = np.linalg.svd(F, compute_uv=False)  # (t, 2), descending
        acc = np.zeros((len(R), 2))
        wsum = np.zeros(len(R))
        for k in range(3):
            np.add.at(acc, t[:, k], sv[:, ::-1] * area[:, None])
            np.add.at(wsum, t[:, k], area)
        out = np.ones((len(R), 2))
        has = wsum > 0
        out[has] = acc[has] / wsum[has, None]
        return out

    def wrinkle_gains(self, verts: np.ndarray | None = None) -> np.ndarray:
        """(v, 2) per sheet vertex the C3 dynamic wrinkle gains (creases, relief) of the pose (``recipe.wrinkle_gain``
        of :meth:`stretch`); all 1 at rest."""
        from .recipe import wrinkle_gain

        st = self.stretch(verts)
        return wrinkle_gain(st[:, 0], st[:, 1])

    def corner_gains(self, bricks, matrix=None, gains: np.ndarray | None = None) -> np.ndarray:
        """(rows, 8, 2) wrinkle gains at the corners of the store's level-0 bricks (store placed in the rest world
        by ``matrix``): each corner's closest point on the rest sheet, the gains of that triangle's vertices
        interpolated there. Corners shared by two bricks get the same value, so the trilinear read
        (``recipe.gain_at``) is continuous across bricks."""
        from .recipe import brick_corners

        g = self.wrinkle_gains() if gains is None else np.asarray(gains, np.float64).reshape(-1, 2)
        m = np.eye(4) if matrix is None else np.vstack([np.asarray(matrix, np.float64).reshape(3, 4), [0, 0, 0, 1]])
        c = brick_corners(bricks)
        if not len(c):
            return np.ones((0, 8, 2))
        cache = self.__dict__.setdefault("_corner_cache", {})  # the corners' rest-sheet points never move
        key = (id(bricks), len(c), m.tobytes())
        if key not in cache:
            pw = c.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
            uniq, inv = np.unique(np.round(pw, 9), axis=0, return_inverse=True)
            face, bary = self.closest_on_rest(uniq)
            cache[key] = (bricks, np.asarray(inv).ravel(), face, bary)
        _bs, inv, face, bary = cache[key]
        gv = np.einsum("nk,nkc->nc", bary, g[self.tris[face]])
        return gv[inv].reshape(len(c), 8, 2)

    def closest_on_rest(self, P) -> tuple[np.ndarray, np.ndarray]:
        """(triangle, barycentrics (n, 3)) of each point's closest point on the rest sheet."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        corners = self.rest[self.tris]
        if getattr(self, "_rest_tree", None) is None:
            reach = float(np.linalg.norm(corners - corners.mean(1, keepdims=True), axis=2).max())
            self._rest_tree = (cKDTree(corners.mean(1)), reach)
        tree, reach = self._rest_tree
        # the nearest centroid bounds the answer: every triangle within that distance plus a triangle's reach
        d0, _ = tree.query(P)
        lists = tree.query_ball_point(P, d0 + reach + 1e-12)
        cnt = np.fromiter((len(x) for x in lists), int, len(lists))
        pi = np.repeat(np.arange(len(P)), cnt)
        ti = np.fromiter((t for x in lists for t in x), int, int(cnt.sum()))
        a, b, c = corners[ti, 0], corners[ti, 1], corners[ti, 2]
        q = closest_point_triangle(P[pi], a, b, c)
        d = np.linalg.norm(q - P[pi], axis=1)
        order = np.lexsort((ti, d, pi))
        first = order[np.r_[True, pi[order][1:] != pi[order][:-1]]]
        face = ti[first]
        w = _tri_bary(q[first], a[first], b[first], c[first])
        return face, w

    # -- coverage ------------------------------------------------------------------------------------------------
    def coverage(self, bricks, matrix=None, relief: float = 0.0, margin: float = 0.0, samples: int | None = 20000,
                 seed: int = 0, per_brick: int | None = None) -> dict:
        """Does the rest shell hold the store's surface? Samples level-0 surface points of ``bricks`` (placed in
        rest world by ``matrix``) and checks each lies in exactly one rest tet, at least ``relief`` (the deepest
        detail-recipe displacement, scene units: one value, or one per level-0 brick) + ``margin`` inside the
        shell's inner layer and ``margin`` under its
        outer one (``samples`` None: every surface cell; ``per_brick``: at most that many a level-0 brick, so every
        brick is seen at a bounded cost). Returns counts and the worst clearances; ``ok`` when every
        sample passes; ``brick_inner``: per level-0 brick the least clearance above the inner layer (inf where no
        sample)."""
        from .field import BRICK

        m = np.eye(4) if matrix is None else np.vstack([np.asarray(matrix, np.float64).reshape(3, 4), [0, 0, 0, 1]])
        lv = bricks.levels[0]
        c = bricks.cell_at(0)
        a = bricks.apron(0)
        sl = (slice(None),)
        mn = np.minimum.reduce([a[(*sl, slice(i, i + BRICK), slice(j, j + BRICK), slice(k, k + BRICK))]
                                for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        mx = np.maximum.reduce([a[(*sl, slice(i, i + BRICK), slice(j, j + BRICK), slice(k, k + BRICK))]
                                for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        bi, cx, cy, cz = np.nonzero((mn < 0) & (mx >= 0))
        rng = np.random.default_rng(seed)
        if per_brick is not None:
            rank = np.empty(len(bi), np.int64)
            order = np.lexsort((rng.random(len(bi)), bi))
            first = np.r_[0, np.flatnonzero(np.diff(bi[order])) + 1]
            rank[order] = np.arange(len(bi)) - np.repeat(first, np.diff(np.r_[first, len(bi)]))
            keep = rank < per_brick
            bi, cx, cy, cz = bi[keep], cx[keep], cy[keep], cz[keep]
        if samples is not None and len(bi) > samples:
            pick = rng.choice(len(bi), samples, replace=False)
            bi, cx, cy, cz = bi[pick], cx[pick], cy[pick], cz[pick]
        p = bricks.origin + (lv.coord[bi] * BRICK + np.stack([cx, cy, cz], 1) + 0.5) * c
        for _ in range(3):  # project the cell centres onto the surface, at most a cell per step
            g = bricks.gradient(p)
            gl = np.linalg.norm(g, axis=1, keepdims=True)
            step = bricks.sample(p)[:, None] * g / np.maximum(gl, 1e-30) ** 2
            sn = np.linalg.norm(step, axis=1, keepdims=True)
            p = p - step * np.minimum(1.0, c / np.maximum(sn, 1e-30))
        # cells that straddle a band edge (the clamped distance flips sign there with no surface) don't project
        # onto anything: only samples that reached the surface count
        on = np.abs(bricks.sample(p)) < 0.25 * c
        p, bi = p[on], bi[on]
        pw = p @ m[:3, :3].T + m[:3, 3]
        tid, bary = self.locate(pw, self.rest_shell)
        holders = self.holders
        # clearance to the inner / outer layer along the shell's thickness: each corner of the hit tet's height
        # over the inner layer (0, h_in or h_in + h_out by its vertex layer), interpolated
        nv = len(self.rest)
        tv = self.tets[np.maximum(tid, 0)]
        lay = tv // nv
        rs = self.rest_shell  # the layers as built (curvature may have thinned them past h_in / h_out)
        h_in = np.linalg.norm(rs[:nv] - self.rest, axis=1)
        h_out = np.linalg.norm(rs[2 * nv:] - self.rest, axis=1)
        hin, hout = h_in[tv % nv], h_out[tv % nv]
        height = np.where(lay == 0, 0.0, np.where(lay == 1, hin, hin + hout))
        inner_w = (bary * height).sum(1)  # distance above the inner layer
        outer_w = (bary * (hin + hout - height)).sum(1)  # distance below the outer layer
        rel = np.asarray(relief, np.float64)
        need_in = (rel[bi] if rel.ndim else rel) + margin  # per level-0 brick, or one depth for all
        bad = (tid < 0) | (holders > 1) | (inner_w < need_in) | (outer_w < margin)
        brick_inner = np.full(len(lv), np.inf)
        np.minimum.at(brick_inner, bi, np.where(tid >= 0, inner_w, 0.0))
        return {"samples": len(pw), "outside": int((tid < 0).sum()), "overlap": int((holders > 1).sum()),
                "min_inner": float(inner_w[tid >= 0].min(initial=np.inf)),
                "min_outer": float(outer_w[tid >= 0].min(initial=np.inf)), "bad": int(bad.sum()), "ok": not bad.any(),
                "brick_inner": brick_inner}


def curvatures(v, tris, n) -> tuple[np.ndarray, np.ndarray]:
    """Per vertex the tightest convex and concave normal curvature over its edges (1 / radius; 0 if none): along
    an edge the normal turns by dn over dv, and dn . dv / |dv|^2 > 0 where the surface bends away from its normal
    (convex: the inner layer folds at radius 1 / kappa), < 0 where it bends toward it (concave: the outer one)."""
    e = _edges(np.asarray(tris, np.int64))
    dv = v[e[:, 1]] - v[e[:, 0]]
    dn = n[e[:, 1]] - n[e[:, 0]]
    kappa = (dn * dv).sum(1) / np.maximum((dv * dv).sum(1), 1e-300)
    kv = np.zeros(len(v))
    kc = np.zeros(len(v))
    np.maximum.at(kv, e[:, 0], kappa)
    np.maximum.at(kv, e[:, 1], kappa)
    np.maximum.at(kc, e[:, 0], -kappa)
    np.maximum.at(kc, e[:, 1], -kappa)
    return kv, kc


@dataclass
class LinOp:
    """A sparse linear map (rows, cols, vals, shape): ``op @ x`` for (n,) or (n, k) arrays; ``a @ b`` composes."""
    rows: np.ndarray
    cols: np.ndarray
    vals: np.ndarray
    shape: tuple

    def __matmul__(self, x):
        if isinstance(x, LinOp):  # (self @ x)[r, c] = sum_k self[r, k] x[k, c]
            order = np.argsort(x.rows, kind="stable")
            xr, xc, xv = x.rows[order], x.cols[order], x.vals[order]
            start = np.searchsorted(xr, np.arange(x.shape[0] + 1))
            cnt = (start[1:] - start[:-1])[self.cols]
            rep_ = np.repeat(np.arange(len(self.rows)), cnt)
            first = np.cumsum(cnt) - cnt
            idx = np.repeat(start[self.cols], cnt) + np.arange(int(cnt.sum())) - np.repeat(first, cnt)
            rows, cols, vals = self.rows[rep_], xc[idx], self.vals[rep_] * xv[idx]
            key = rows * x.shape[1] + cols
            u, inv = np.unique(key, return_inverse=True)
            return LinOp(u // x.shape[1], u % x.shape[1], np.bincount(inv.ravel(), vals), (self.shape[0], x.shape[1]))
        x = np.asarray(x, np.float64)
        out = np.zeros((self.shape[0],) + x.shape[1:])
        np.add.at(out, self.rows, self.vals.reshape((-1,) + (1,) * (x.ndim - 1)) * x[self.cols])
        return out


def loop_subdivide(tris: np.ndarray, nv: int):
    """One step of Loop subdivision of a triangle sheet, as a linear operator: (new triangles, sparse S) with new
    vertices = S @ old vertices (old vertices first, then one per edge). Boundary edges and vertices use the curve
    rules (1/2, 1/2 and 1/8, 3/4, 1/8), so open sheets keep their rims. An edge of three or more faces is split in the
    middle and a rim point without exactly two rim neighbours stays put (the scan importer's rules)."""
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    he = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])  # half edges, face f's k-th edge at k*nf + f
    opp = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])  # the corner opposite each half edge
    key = np.sort(he, axis=1)
    edges, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    ne = len(edges)
    rows, cols, vals = [], [], []
    # edge points: interior 3/8 a + 3/8 b + 1/8 c + 1/8 d, boundary 1/2 a + 1/2 b
    bnd_e, straight = cnt == 1, cnt != 2
    for k in range(2):
        rows.append(nv + np.arange(ne))
        cols.append(edges[:, k])
        vals.append(np.where(straight, 0.5, 0.375))
    rows.append(nv + inv[~straight[inv]])
    cols.append(opp[~straight[inv]])
    vals.append(np.full(int((~straight[inv]).sum()), 0.125))
    # vertex points: Warren's beta over the ring; boundary vertices 3/4 self + 1/8 each rim neighbour
    nbr = [set() for _ in range(nv)]
    for a, b in edges:
        nbr[a].add(b)
        nbr[b].add(a)
    on_rim = np.zeros(nv, bool)
    rim_nbr = [[] for _ in range(nv)]
    for a, b in edges[bnd_e]:
        on_rim[a] = on_rim[b] = True
        rim_nbr[a].append(b)
        rim_nbr[b].append(a)
    for v in range(nv):
        if on_rim[v] and len(rim_nbr[v]) == 2:
            rows += [np.array([v])] + [np.array([v])] * len(rim_nbr[v])
            cols += [np.array([v])] + [np.array([u]) for u in rim_nbr[v]]
            vals += [np.array([0.75])] + [np.array([0.125])] * len(rim_nbr[v])
            continue
        n = len(nbr[v])
        if n == 0 or on_rim[v]:
            rows.append(np.array([v]))
            cols.append(np.array([v]))
            vals.append(np.array([1.0]))
            continue
        beta = 3.0 / 16.0 if n == 3 else 3.0 / (8.0 * n)
        rows.append(np.full(n + 1, v))
        cols.append(np.array([v, *sorted(nbr[v])]))
        vals.append(np.array([1.0 - n * beta] + [beta] * n))
    S = LinOp(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals).astype(np.float64), (nv + ne, nv))
    nf = len(t)
    e0, e1, e2 = (nv + inv[k * nf:(k + 1) * nf] for k in range(3))  # edge points of (0,1), (1,2), (2,0)
    new = np.concatenate([np.stack([t[:, 0], e0, e2], 1), np.stack([t[:, 1], e1, e0], 1),
                          np.stack([t[:, 2], e2, e1], 1), np.stack([e0, e1, e2], 1)])
    return new, S


def auto_thickness(rest, tris, normals, inner: float = INNER, outer: float = OUTER):
    """Per-vertex shell depth and height: at most ``inner`` / ``outer``; at most ``CURVE_SHARE`` of the radius of
    the tightest curve that would fold the layer; and at most ``FREE_SHARE`` of the clear room to any other part of
    the sheet (fingers side by side, an arm against the body), measured in every direction (``_clear_depth``)."""
    v = np.asarray(rest, np.float64)
    n = np.asarray(normals, np.float64)
    nv = len(v)
    h_in = np.full(nv, float(inner))
    h_out = np.full(nv, float(outer))
    kv, kc = curvatures(v, tris, n)
    conv = kv > 0
    h_in[conv] = np.minimum(h_in[conv], CURVE_SHARE / kv[conv])
    cc = kc > 0
    h_out[cc] = np.minimum(h_out[cc], CURVE_SHARE / kc[cc])
    # clear room: no other part of the sheet nearer the layer than the vertex's own surface (in any direction)
    h_in = _clear_depth(v, tris, n, -1.0, h_in)
    h_out = _clear_depth(v, tris, n, 1.0, h_out)
    return h_in, h_out


PAIRS = 4_000_000  # point-element pairs a search holds at once


class _Nearby:
    """Elements (triangles, tets) near points, by their centres and sizes (centre to farthest corner). Elements are
    searched in classes of like size, each with its own reach: one big triangle on a body doesn't widen the search
    among the small ones of its hands. ``pairs`` gives (point, element) indices for all elements that may come within
    ``r`` of a point, a batch of whole points at a time."""

    def __init__(self, centre, size):
        size = np.asarray(size, np.float64)
        cls = np.floor(np.log2(np.maximum(size, 1e-30))).astype(np.int64)
        self.groups = []
        for c in np.unique(cls):
            ids = np.nonzero(cls == c)[0]
            self.groups.append((ids, cKDTree(centre[ids]), float(size[ids].max())))

    def pairs(self, q, r):
        r = np.broadcast_to(np.asarray(r, np.float64), (len(q),))
        cnt = np.zeros(len(q), np.int64)
        for _ids, tree, reach in self.groups:
            cnt += tree.query_ball_point(q, r + reach, return_length=True, workers=-1)
        batch = np.cumsum(cnt) // PAIRS
        for k in np.unique(batch):
            sel = np.nonzero(batch == k)[0]
            pi, ei = [], []
            for ids, tree, reach in self.groups:
                lists = tree.query_ball_point(q[sel], r[sel] + reach, workers=-1)
                m = np.fromiter((len(x) for x in lists), np.int64, len(lists))
                pi.append(np.repeat(sel, m))
                ei.append(ids[np.fromiter((t for x in lists for t in x), np.int64, int(m.sum()))])
            yield np.concatenate(pi), np.concatenate(ei)


def _clear_depth(v, tris, n, sign: float, hmax, share: float = None) -> np.ndarray:
    """Per-vertex layer depth on the ``sign`` side (+1 out, -1 in): at most ``hmax`` and ``share`` of the clear room
    (``_clear_depth``), so two parts' shells never meet."""
    share = FREE_SHARE if share is None else share
    v = np.asarray(v, np.float64)
    n = np.asarray(n, np.float64)
    tris = np.asarray(tris, np.int64)
    hi = np.asarray(hmax, np.float64).copy()
    lo = np.zeros(len(v))
    corners = v[tris]
    mid = corners.mean(1)
    near = _Nearby(mid, np.linalg.norm(corners - mid[:, None], axis=2).max(1))
    # the smallest cosine between the vertex normal and its faces' normals: at a kink of a coarse sheet the
    # probe's own one-ring comes nearer than r, and counts as its own (a fold sharper than 120 degrees is a fold)
    fn = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    cm = np.ones(len(v))
    for k in range(3):
        np.minimum.at(cm, tris[:, k], (fn * n[tris[:, k]]).sum(1))
    cm = np.clip(cm, 0.5, 1.0)
    out = np.empty(len(v))
    todo = np.arange(len(v))
    for k in range(20):
        h = hi[todo] if k == 0 else 0.5 * (lo[todo] + hi[todo])
        r = h / share
        ok = _clear(v[todo] + n[todo] * (sign * r)[:, None], r, corners, near, cm[todo])
        if k == 0:  # the full depth is clear: done
            out[todo[ok]] = hi[todo[ok]]
            todo = todo[~ok]
            continue
        lo[todo[ok]] = h[ok]
        hi[todo[~ok]] = h[~ok]
    out[todo] = lo[todo]
    return out


def _clear(q, r, corners, nearby, cmin=1.0) -> np.ndarray:
    """True where no triangle comes nearer the probe ``q`` than ``0.98 r cmin``."""
    r = 0.98 * r * cmin
    near = np.full(len(q), np.inf)
    for qi, ti in nearby.pairs(q, r):
        a, b, c = corners[ti, 0], corners[ti, 1], corners[ti, 2]
        np.minimum.at(near, qi, np.linalg.norm(closest_point_triangle(q[qi], a, b, c) - q[qi], axis=1))
    return ~(near < r)


def _locate(P, X):
    """(tet id, barycentrics, holders) for points ``P`` in tets ``X`` (m, 4, 3): the tet whose smallest barycentric is
    largest (lowest id on a tie) among the tets whose box holds the point; holders counts tets holding it strictly
    inside (smallest barycentric > 1e-7)."""
    tid = np.full(len(P), -1)
    bary = np.zeros((len(P), 4))
    holders = np.zeros(len(P), int)
    if not len(P) or not len(X):
        return tid, bary, holders
    lo, hi = X.min(1) - 1e-9, X.max(1) + 1e-9
    centre = 0.5 * (lo + hi)
    for pi, ki in _Nearby(centre, np.linalg.norm(hi - centre, axis=1)).pairs(P, 0.0):
        inbox = np.all((P[pi] >= lo[ki]) & (P[pi] <= hi[ki]), axis=1)
        pi, ki = pi[inbox], ki[inbox]
        w = bary4(P[pi], X[ki])
        m = w.min(1)
        np.add.at(holders, pi, m > 1e-7)
        order = np.lexsort((ki, -m, pi))  # per point: largest m first, then lowest tet id
        first = order[np.r_[True, pi[order][1:] != pi[order][:-1]]] if len(order) else order
        tid[pi[first]] = ki[first]
        bary[pi[first]] = w[first]
    return tid, bary, holders


def bary4(x, T) -> np.ndarray:
    """Barycentrics of points ``x`` (n, 3) in tets ``T`` (n, 4, 3); (0, 0, 0, -1) for a flat tet."""
    a = T[:, 0]
    m = np.stack([T[:, 1] - a, T[:, 2] - a, T[:, 3] - a], axis=2)
    det = np.linalg.det(m)
    flat = det == 0.0
    m[flat] = np.eye(3)
    w = np.linalg.solve(m, (x - a)[..., None])[..., 0]
    out = np.column_stack([1.0 - w.sum(1), w])
    out[flat] = (0.0, 0.0, 0.0, -1.0)
    return out


def _tri_bary(p, a, b, c) -> np.ndarray:
    """Barycentrics (n, 3) of points ``p`` lying on triangles abc."""
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) > 1e-300, d00 * d11 - d01 * d01, 1.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1.0 - v - w, v, w], 1)


def closest_point_triangle(p, a, b, c) -> np.ndarray:
    """Vectorised closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(denom != 0, vb / denom, 0.0)
        w = np.where(denom != 0, vc / denom, 0.0)
        out = a + ab * v[:, None] + ac * w[:, None]
        t_ab = np.clip(d1 / (d1 - d3), 0, 1)
        t_ac = np.clip(d2 / (d2 - d6), 0, 1)
        t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)
    on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    on_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    out = np.where(on_bc[:, None], b + (c - b) * np.nan_to_num(t_bc)[:, None], out)
    out = np.where(on_ac[:, None], a + ac * np.nan_to_num(t_ac)[:, None], out)
    out = np.where(on_ab[:, None], a + ab * np.nan_to_num(t_ab)[:, None], out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, out)
    return out
