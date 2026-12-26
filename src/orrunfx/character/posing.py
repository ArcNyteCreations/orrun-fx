# SPDX-License-Identifier: GPL-3.0-or-later
"""C3: a character posed through a shell (docs/characters/C3.md; plan "Photoreal humans on bricks").

The brick stores (C1) never move: they hold the rest body. A pose moves a *sheet* of the skin, and Orrastra Render's
shell map (FR9, ``orrunrender.shell.ShellMap``) carries the rest stores through it: each posed sheet triangle is
extruded into a prism, cut into tets, and a camera ray crossing a posed tet marches the rest bricks along the same
ray mapped exactly to rest space. Detail (C2 recipe: ridges, pores, furrows, creases) is read at the rest point,
so it rides the skin and never swims.

What moves the sheet, in order:

1. **The rig and the flesh.** Joint world matrices (``hand_pose`` makes a fist; any rig pose works) drive the
   member's XPBD fat-and-skin solver (``orrunfx.character.core.flesh``, settled at the pose) on the member mesh. ``solver="lbs"``
   is the solver's own skinning-only mode (no field), for poses where flesh doesn't matter.
2. **The smooth skin.** The posed member vertices go through the same interpolating Loop surface C1 bakes the
   stores from (``SkinSurface.moved``), here ``SHEET_LEVELS`` deep: about 1.1 mm triangles on the hands, 2 mm on
   the body. Its points are on the limit surface itself, so the rest sheet lies on the stores' skin (within the
   chord's sag, ~0.02 mm on a finger), and skin that touches in contact touches in the stores too. (FR9's own
   approximating Loop step would pull the sheet 0.1-0.3 mm inside the skin at the fingers, so it is off here.)
3. **Skin contact.** Fingers pressed into the palm and the two sides of a flexed joint would pass through each
   other (a fist without contact sinks fingertips 10 mm into the palm). ``resolve_contact`` pushes every sheet
   vertex that lies inside another part of the body out along its normal, half the depth each side, smoothing the
   push over its neighbours, until no vertex is more than ``CONTACT_TOL`` inside: the skin flattens against
   itself as it does. The push per vertex (``PosedSheet.contact``) is the contact pressure C5's blanching reads.
4. **Sliding and smoothing.** Skin squeezed past 30 % of its length slides to share the squeeze (tangential
   smoothing), and a contact patch's crumpled triangles are laid out again (``relax_sheet``): the shell's prisms
   over them would fold. The shell itself thins its layers where a tight bend would still fold them (FR9
   ``ShellMap.pose``).
5. **The shell.** ``ShellMap.pose`` takes the sheet; the renderer's ``pose_shell`` uploads it. The pose also sets the **dynamic wrinkles**:
   the sheet's compression deepens the stores' creases and microrelief and its stretch smooths them
   (``orrunrender.recipe.wrinkle_gain``), so a fist's palm-side creases deepen and its knuckles go smooth.

A sheet can be cropped to a region (``CharacterPose.build(..., region=box)``): the renderer then needs only the
tets near the stores it carries. Every store carried by one shell must lie inside the cropped sheet's shell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.limits import index32
from .skin_surface import CharacterSource, SkinSurface

SHEET_LEVELS = 3  # Loop levels from the member mesh (LOD 4 hands ~8.8 mm edges -> ~1.1 mm; body ~2 mm)
SHELL_SUBDIVIDE = 0  # no approximating Loop step on top: the sheet's points stay on the skin the stores bake from
SHELL_IN = 0.002  # shell depth under the skin and height over it (FR9 defaults; capped near other skin)
SHELL_OUT = 0.002
CONTACT_EPS = 0.0002  # a vertex is tested 0.2 mm out along its normal (its own skin is then behind it)
CONTACT_TOL = 0.00005  # contact is resolved to 0.05 mm
CONTACT_ITERS = 80
CONTACT_SPREAD = 30  # rounds that spread each push over neighbours
CONTACT_SMOOTH = 2  # neighbour passes spreading each push (skin pressed in drags its neighbours along)
CRUMPLE_COS = 0.3  # a sheet triangle more than ~73 degrees off a corner's normal is crumpled
RELAX_LIMIT = 0.3  # skin squeezed below 30 % of its length slides to share the squeeze
RELAX_ITERS = 60
# a clenched fist (degrees of flexion at each finger's MCP, PIP and DIP joint): the ulnar fingers flex further at
# the knuckle, as in a real fist (Hume et al. 1990, functional ranges); ``clench`` opens PIP and DIP until each
# fingertip rests on the palm
FIST = {
    "index": (85.0, 105.0, 65.0),
    "middle": (90.0, 105.0, 65.0),
    "ring": (95.0, 105.0, 60.0),
    "pinky": (100.0, 100.0, 55.0),
}
FIST_THUMB = 0.019  # the thumb pad lies this far out from the index and middle fingers' middle segments
FIST_PRESS = 0.004  # a fingertip presses this deep into the palm's soft tissue (contact flattens it)
FINGERS = ("index", "middle", "ring", "pinky")


# -- poses ----------------------------------------------------------------------------------------------------------
def _rot(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(deg)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def _subtree(parents, j: int) -> np.ndarray:
    out = np.zeros(len(parents), bool)
    for d in range(len(parents)):
        q = d
        while q >= 0:
            if q == j:
                out[d] = True
                break
            q = parents[q]
    return out


def rotate_joint(world: np.ndarray, parents, j: int, R: np.ndarray) -> np.ndarray:
    """``world`` (J, 4, 4) with joint ``j`` and everything below it turned by ``R`` (world axes) about joint j."""
    W = np.array(world, np.float64)
    p = W[j, :3, 3].copy()
    sel = _subtree(parents, j)
    W[sel, :3, :3] = R @ W[sel, :3, :3]
    W[sel, :3, 3] = (W[sel, :3, 3] - p) @ R.T + p
    return W


def hand_pose(
    src: CharacterSource,
    skeleton,
    side: str = "l",
    curl: float = 1.0,
    world=None,
    fingers=None,
    thumb=FIST_THUMB,
    reach: float | None = None,
) -> np.ndarray:
    """Joint world matrices (J, 4, 4) with one hand curled into a fist: ``curl`` 0 = rest, 1 = clenched. Each
    finger joint flexes about the rig's own hinge axis (the joint frame's local y, as MHR authors its fingers), from
    the knuckle out, so each child follows its parent; the thumb's pad (the middle of its distal segment) reaches
    across the curled index and middle fingers' middle segments, ``thumb`` m out from them (None leaves it), ``reach``
    (default ``curl``) of the way from rest."""
    sk = skeleton
    fingers = FIST if fingers is None else fingers
    W = np.array(sk.bind if world is None else world, np.float64)
    pn = src.palm_normal(side)

    def flex(W, name, child, deg):
        j, c = sk.index(name), sk.index(child)
        bone = W[c, :3, 3] - W[j, :3, 3]
        a = W[j, :3, 1] / np.linalg.norm(W[j, :3, 1])
        pnj = W[j, :3, :3] @ (sk.bind[j, :3, :3].T @ pn)  # the palm normal as this joint's frame carries it
        if np.dot(np.cross(a, bone), pnj) < 0:  # flexing moves the tip toward the palm side
            a = -a
        return rotate_joint(W, sk.parents, j, _rot(a, deg * curl))

    for f in FINGERS:
        if f not in fingers:
            continue
        for k, deg in zip("123", fingers[f], strict=True):
            child = f"{side}_{f}{int(k) + 1}" if k != "3" else f"{side}_{f}_null"
            W = flex(W, f"{side}_{f}{k}", child, deg)
    reach = curl if reach is None else reach
    if thumb is not None and f"{side}_thumb1" in sk.joints and reach > 0:
        mids = [
            0.5 * (W[sk.index(f"{side}_{f}2"), :3, 3] + W[sk.index(f"{side}_{f}3"), :3, 3]) for f in ("index", "middle")
        ]
        m = 0.5 * (mids[0] + mids[1])
        seg = W[sk.index(f"{side}_index3"), :3, 3] - W[sk.index(f"{side}_index2"), :3, 3]
        seg /= np.linalg.norm(seg)
        palm = 0.5 * (W[sk.index(f"{side}_wrist"), :3, 3] + W[sk.index(f"{side}_middle1"), :3, 3])  # posed
        out = m - palm
        out -= seg * (out @ seg)  # outward from the fist, across the segments
        out /= np.linalg.norm(out)
        t3, tip = sk.index(f"{side}_thumb3"), sk.index(f"{side}_thumb_null")
        rest_pad = 0.5 * (W[t3, :3, 3] + W[tip, :3, 3])
        goal = rest_pad + (m + out * thumb - rest_pad) * min(reach, 1.0)
        chain = [sk.index(f"{side}_thumb{k}") for k in "123"]
        for _it in range(20):  # cyclic coordinate descent, each turn at most 30 degrees
            for j in reversed(chain):
                p = W[j, :3, 3]
                a, b = 0.5 * (W[t3, :3, 3] + W[tip, :3, 3]) - p, goal - p
                ax_ = np.cross(a, b)
                sn = np.linalg.norm(ax_)
                if sn < 1e-12:
                    continue
                W = rotate_joint(W, sk.parents, j, _rot(ax_, min(float(np.degrees(np.arctan2(sn, a @ b))), 30.0)))
    return W


# -- the sheet ------------------------------------------------------------------------------------------------------
@dataclass
class PosedSheet:
    """One pose of the shell's (fine) sheet: vertices (v, 3), the contact push per vertex (m) and how far the
    deepest vertex still lies inside other skin (m) after contact, with the solver's own report. ``closed``: the
    whole closed skin surface in this pose (the shell's region relaxed in it; when the shell subdivides, as
    contact left it), for inside tests: a cropped sheet has no inside."""

    verts: np.ndarray
    contact: np.ndarray
    residual: float
    iterations: int
    solver: dict = field(default_factory=dict)
    closed: np.ndarray | None = None


def _shell_class(shell_map):
    """The FR9 shell class the caller handed in (``orrunrender.shell.ShellMap``, or anything with its ``build``)."""
    if shell_map is None:
        raise ValueError(
            "pass shell_map=orrunrender.shell.ShellMap: orrunfx may not import the isolated renderer itself"
        )
    return shell_map


@dataclass
class CharacterPose:
    """A member's posing sheet and its shell. Build with :meth:`build`; pose with :meth:`pose`."""

    src: CharacterSource
    character: Any  # orrunfx.character.core.package.Character of the member (skeleton, body = the member mesh)
    surface: SkinSurface
    keep: np.ndarray  # sheet vertices of the whole surface the (cropped) shell uses
    tris: np.ndarray  # the shell sheet's triangles (indices into ``keep``)
    shell: Any  # orrunrender.shell.ShellMap (experimental package: untyped here)
    last: PosedSheet | None = None
    rest_inside: np.ndarray | None = None  # sheet vertices inside other skin at rest (contact leaves them)
    contact_reach: float = 0.02  # how far a vertex inside other skin looks for the skin it went in at
    contact_method: str = "nearest"  # or "ray" (resolve_contact)
    sheet_inside: np.ndarray | None = None  # the same for the shell's own (fine) sheet

    @classmethod
    def build(
        cls,
        src: CharacterSource,
        character=None,
        region=None,
        levels: int = SHEET_LEVELS,
        inner: float = SHELL_IN,
        outer: float = SHELL_OUT,
        subdivide: int = SHELL_SUBDIVIDE,
        name: str = "skin",
        shell_map=None,
    ):
        """The member's skin sheet (its interpolating Loop surface ``levels`` deep) and the FR9 shell over it.
        ``region``: (lo, hi) world box; the shell keeps the triangles with a corner inside it (default: all).
        ``character``: the member's Character (skeleton and flesh); default from ``src``.
        ``shell_map``: the shell class (``orrunrender.shell.ShellMap``); the caller passes it because nothing in
        ``orrunfx`` may import the isolated renderer (tests/test_layering.py)."""
        ShellMap = _shell_class(shell_map)
        surf = SkinSurface.from_mesh(src.mesh_points, src.mesh_faces, levels)
        tris = np.asarray(surf.faces, np.int64)
        if region is not None:
            lo, hi = (np.asarray(x, np.float64) for x in region)
            inside = ((surf.points >= lo) & (surf.points <= hi)).all(1)
            tris = tris[inside[tris].any(1)]
        keep, local = np.unique(tris, return_inverse=True)
        tris = local.reshape(-1, 3)
        sh = ShellMap.build(surf.points[keep], tris, inner=inner, outer=outer, subdivide=subdivide, name=name)
        return cls(src, character, surf, keep, tris, sh)

    # -- posing ---------------------------------------------------------------------------------------------------
    def member_points(self, world: np.ndarray, solver: str = "flesh", device: str | None = None) -> tuple:
        """The member mesh's vertices at joint world matrices ``world``: the settled XPBD flesh (``flesh``) or the
        solver's skinning-only mode (``lbs``). Returns (points (V, 3), report)."""
        ch = self.character
        if ch is None:
            raise ValueError(
                "this pose has no Character: build it with character= (orrunfx.character.core.family.export.member_character)"
            )
        if solver == "lbs":
            from .core.skinning import lbs

            b = ch.body
            return lbs(b.points, ch.skeleton, b.joint_indices, b.joint_weights, world), {"solver": "lbs"}
        if solver != "flesh":
            raise ValueError(f"solver {solver!r}: flesh or lbs")
        from .core.flesh.pose import pose_skin

        r = pose_skin(ch, world, device=device or "cpu")
        return np.asarray(r.points, np.float64), {
            "solver": "flesh",
            "frames": int(r.frames),
            "settled": bool(r.settled),
        }

    def sheet_points(self, member_points: np.ndarray) -> np.ndarray:
        """The whole sheet (all its vertices) for posed member vertices: the interpolating surface through them."""
        return self.surface.moved(member_points)

    def pose(
        self, world: np.ndarray, solver: str = "flesh", contact: bool = True, device: str | None = None
    ) -> PosedSheet:
        """Pose the sheet (rig -> flesh -> smooth skin -> contact) and the shell with it."""
        mp, rep = self.member_points(world, solver, device)
        full = self.sheet_points(mp)
        push = np.zeros(len(full))
        res, it = 0.0, 0
        if contact:
            faces = np.asarray(self.surface.faces, np.int64)
            if self.rest_inside is None:
                self.rest_inside = inside_other_skin(self.surface.points, faces)
            full, push, res, it = resolve_contact(full, faces, skip=self.rest_inside, reach=self.contact_reach,
                                                  method=self.contact_method)
        v = full[self.keep]
        sh = self.shell
        fine = sh.fine(v)
        fine, rel = relax_sheet(sh.rest, fine, sh.tris)
        if contact:
            # relaxing can lay a crumple back into the skin it pressed on: contact again on the shell's own sheet
            # (then relax again, should that crumple it), a few rounds
            tris = np.asarray(sh.tris, np.int64)
            if self.sheet_inside is None:
                self.sheet_inside = inside_other_skin(sh.rest, tris)
            before = sh.fine(v)  # the contact-resolved sheet: only what relaxing moved can be newly inside
            for _ in range(3):
                moved = np.linalg.norm(fine - before, axis=1) > 1e-9
                if not moved.any():
                    break
                fine, _p, res2, it2 = resolve_contact(fine, tris, skip=self.sheet_inside, only=moved,
                                                      reach=self.contact_reach, method=self.contact_method)
                res, it = max(res, res2), it + it2
                if not crumpled(fine, tris).any():
                    break
                before = fine
                fine, rel = relax_sheet(sh.rest, fine, tris)
        sh.pose(fine)
        rep.update(rel)
        pf = push[self.keep] if sh.subdiv is None else sh.subdiv @ push[self.keep]
        closed = full.copy()
        if sh.subdiv is None:
            closed[self.keep] = fine
        self.last = PosedSheet(fine, np.asarray(pf, np.float64), res, it, rep, closed)
        return self.last

    def rest_pose(self) -> None:
        self.shell.pose(self.shell.rest)  # the shell's own (fine) rest sheet
        self.last = None


# -- skin contact ---------------------------------------------------------------------------------------------------
def vertex_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    fn = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def _inside_kernel():
    import warp as wp

    @wp.kernel
    def inside(
        mesh: wp.uint64,
        p: wp.array(dtype=wp.vec3),
        n: wp.array(dtype=wp.vec3),
        eps: float,
        reach: float,
        out: wp.array(dtype=int),
    ):
        """1 where p + eps n (off its own skin, which then lies behind it) is inside the closed sheet: another part of
        the body holds it."""
        i = wp.tid()
        s = wp.mesh_query_point_sign_winding_number(mesh, p[i] + n[i] * eps, reach, 2.0, 0.5)
        out[i] = 0
        if s.result and s.sign < 0.0:  # ty: ignore[missing-attribute]
            out[i] = 1

    return inside


_KERNEL = None


def _warp_mesh(v, tris):
    import warp as wp

    return wp.Mesh(points=wp.array(np.asarray(v, np.float32), dtype=wp.vec3, device="cpu"),
                   indices=wp.array(index32(tris, "skin triangles", ravel=True), dtype=int, device="cpu"))


def inside_other_skin(verts, tris, at=None, normals=None, eps: float = CONTACT_EPS, reach: float = 1.0, mesh=None):
    """Per point (``at``, default the sheet's vertices; ``normals`` theirs) whether it lies inside another part of
    the closed sheet (``verts``, ``tris``): tested ``eps`` out along its normal. ``mesh``: the sheet's Warp mesh,
    when the caller already built it."""
    import warp as wp

    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _inside_kernel()
    wp.init()
    v = np.asarray(verts, np.float64)
    if at is not None and normals is None:
        raise ValueError("inside_other_skin: points given with ``at`` need their own ``normals``")
    p = v if at is None else np.asarray(at, np.float64).reshape(-1, 3)
    n = vertex_normals(v, tris) if normals is None else np.asarray(normals, np.float64).reshape(-1, 3)
    dev = "cpu"
    if mesh is None:
        mesh = _warp_mesh(v, tris)

    def run(sl):
        out = wp.zeros(sl.stop - sl.start, dtype=int, device=dev)
        wp.launch(
            _KERNEL,
            dim=sl.stop - sl.start,
            device=dev,
            inputs=[
                mesh.id,
                wp.array(p[sl].astype(np.float32), dtype=wp.vec3, device=dev),
                wp.array(n[sl].astype(np.float32), dtype=wp.vec3, device=dev),
                float(eps),
                float(reach),
                out,
            ],
        )
        return out.numpy().astype(bool)

    # Warp's CPU launches are single-threaded and release the GIL: split the points over the cores
    import os
    from concurrent.futures import ThreadPoolExecutor

    k = max(1, min(8, os.cpu_count() or 1)) if len(p) > 20_000 else 1
    if k > 1:
        wp.load_module(_KERNEL.module, device=dev)  # compile once here, not from every thread at once
    cuts = np.linspace(0, len(p), k + 1).astype(int)
    parts = [slice(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]
    if len(parts) <= 1:
        return run(slice(0, len(p))) if len(p) else np.zeros(0, bool)
    with ThreadPoolExecutor(len(parts)) as ex:
        return np.concatenate(list(ex.map(run, parts)))


def closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest points on triangles (a, b, c) to points p (all (n, 3)): Ericson's region test, vectorised."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-300, va + vb + vc, 1e-300)
    v = vb / den
    w = vc / den
    out = a + ab * v[:, None] + ac * w[:, None]  # inside the face
    with np.errstate(divide="ignore", invalid="ignore"):
        e_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        out = np.where(e_bc[:, None], b + (c - b) * t[:, None], out)
        e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = d2 / (d2 - d6)
        out = np.where(e_ac[:, None], a + ac * t[:, None], out)
        e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = d1 / (d1 - d3)
        out = np.where(e_ab[:, None], a + ab * t[:, None], out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, out)
    return out


def _ray_kernel():
    import warp as wp

    @wp.kernel
    def back_hit(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), reach: float,
                 depth: wp.array(dtype=float), target: wp.array(dtype=wp.vec3)):
        """From a vertex inside other skin, back along its own normal to the first face that faces against it:
        where it went in."""
        i = wp.tid()
        d = -n[i]
        o = p[i] + d * 0.00002
        travelled = float(0.00002)
        depth[i] = -1.0
        going = int(1)
        for _k in range(8):
            if going == 1:
                q = wp.mesh_query_ray(mesh, o, d, reach - travelled)
                if not q.result:  # ty: ignore[missing-attribute]
                    going = 0
                else:
                    hit = o + d * q.t  # ty: ignore[missing-attribute]
                    if wp.dot(q.normal, n[i]) < -0.2:  # ty: ignore[missing-attribute]
                        depth[i] = travelled + q.t  # ty: ignore[missing-attribute]
                        target[i] = hit
                        going = 0
                    else:
                        o = hit + d * 0.00002
                        travelled = travelled + q.t + 0.00002  # ty: ignore[missing-attribute]

    return back_hit


_RAY = None


def penetration_ray(verts, tris, normals=None, eps: float = CONTACT_EPS, reach: float = 0.02, only=None):
    """``penetration`` found by a ray per vertex instead of the nearest opposing face: from a vertex inside other
    skin back along its normal to the first face that faces against it (pressed skin lies along the normals, so
    this is the same point within the contact's tolerance; Warp BVH, linear in the vertices inside)."""
    import warp as wp

    global _RAY
    if _RAY is None:
        _RAY = _ray_kernel()
    v = np.asarray(verts, np.float64)
    tris = np.asarray(tris, np.int64)
    n = vertex_normals(v, tris) if normals is None else normals
    mesh = _warp_mesh(v, tris)
    ins = np.arange(len(v)) if only is None else np.nonzero(only)[0]
    ins = ins[inside_other_skin(v, tris, at=v[ins], normals=n[ins], eps=eps, mesh=mesh)]
    depth = np.zeros(len(v))
    target = np.full((len(v), 3), np.nan)
    if not len(ins):
        return depth, target
    dev = "cpu"
    dd = wp.zeros(len(ins), dtype=float, device=dev)
    tt = wp.zeros(len(ins), dtype=wp.vec3, device=dev)
    wp.launch(_RAY, dim=len(ins), device=dev,
              inputs=[mesh.id, wp.array(v[ins].astype(np.float32), dtype=wp.vec3, device=dev),
                      wp.array(n[ins].astype(np.float32), dtype=wp.vec3, device=dev), float(reach), dd, tt])
    d = dd.numpy().astype(np.float64)
    ok = d > 0
    depth[ins[ok]] = d[ok]
    target[ins[ok]] = tt.numpy()[ok]
    return depth, target


def penetration(verts, tris, normals=None, eps: float = CONTACT_EPS, reach: float = 0.02, only=None):
    """Skin inside other skin: per sheet vertex its depth (m; 0 outside) and the point it went in at (the
    closest point of the skin it is inside: the nearest face within ``reach`` facing against its own normal,
    since its own skin faces with it). ``only``: a mask of the vertices to test. Returns (depth (v,), target (v, 3); nan where none)."""
    from scipy.spatial import KDTree

    v = np.asarray(verts, np.float64)
    tris = np.asarray(tris, np.int64)
    n = vertex_normals(v, tris) if normals is None else normals
    ins = np.arange(len(v)) if only is None else np.nonzero(only)[0]
    ins = ins[inside_other_skin(v, tris, at=v[ins], normals=n[ins], eps=eps)]
    depth = np.zeros(len(v))
    target = np.full((len(v), 3), np.nan)
    if not len(ins):
        return depth, target
    T = v[tris]
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    cen = T.mean(1)
    fr = np.linalg.norm(T - cen[:, None], axis=2).max(1)
    # a face can hold the closest point only if its centroid is within reach + its own radius: two trees, one for
    # the ordinary faces (search radius from their 99th percentile) and one for the few big (stretched) ones
    cut = float(np.percentile(fr, 99))
    tiers = []
    for sel in (fr <= cut, fr > cut):
        idx = np.nonzero(sel)[0]
        if len(idx):
            tiers.append((KDTree(cen[idx]), idx, reach + float(fr[idx].max())))
    # vectorised over (vertex, candidate face) pairs, in chunks of vertices
    step = 256
    for s0 in range(0, len(ins), step):
        chunk = ins[s0:s0 + step]
        vis, fs = [], []
        for tree, idx, r in tiers:
            cand = tree.query_ball_point(v[chunk], r)
            cnt = np.array([len(c) for c in cand])
            if cnt.sum():
                vis.append(np.repeat(chunk, cnt))
                fs.append(idx[np.concatenate([np.asarray(c, np.int64) for c in cand if len(c)])])
        if not vis:
            continue
        vi, f = np.concatenate(vis), np.concatenate(fs)
        ok = (fn[f] * n[vi]).sum(1) < -0.2  # faces facing against the vertex: the other skin
        vi, f = vi[ok], f[ok]
        if not len(f):
            continue
        q = closest_on_triangles(v[vi], T[f, 0], T[f, 1], T[f, 2])
        dd = np.linalg.norm(q - v[vi], axis=1)
        order = np.lexsort((dd, vi))  # by vertex, nearest first
        first = order[np.r_[True, vi[order][1:] != vi[order][:-1]]]
        depth[vi[first]], target[vi[first]] = dd[first], q[first]
    return depth, target


def _neighbours(nv: int, tris: np.ndarray):
    from scipy import sparse

    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    a = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()
    a.data[:] = 1.0
    deg = np.asarray(a.sum(1)).ravel()
    return a, deg


def resolve_contact(
    verts: np.ndarray,
    tris: np.ndarray,
    tol: float = CONTACT_TOL,
    iters: int = CONTACT_ITERS,
    smooth: int = CONTACT_SMOOTH,
    skip=None,
    reach: float = 0.02,
    method: str = "nearest",
    only=None,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Skin pressed against skin: every vertex inside another part of the closed sheet moves half way to the
    point it went in at (the other side moves the other half), the pushes smoothed over ``smooth`` rings of
    neighbours (so the contact patch flattens evenly instead of crumpling), until none is more than ``tol``
    inside. ``skip``: vertices already inside other skin at rest (folds the body has at rest: eyelids, lips), never
    pushed. ``method``: ``nearest`` (the nearest opposing face, ``penetration``) or ``ray`` (``penetration_ray``,
    for whole hands). ``only``: test just these vertices (and those a push moves), for skin that was clear before
    a local change. Returns (vertices, push per vertex (m), the deepest left, iterations)."""
    pen = penetration_ray if method == "ray" else penetration
    v = np.array(verts, np.float64)
    only = None if only is None else np.array(only, bool)
    tris = np.asarray(tris, np.int64)
    a, deg = _neighbours(len(v), tris)
    push = np.zeros(len(v))
    res = 0.0
    for it in range(1, iters + 1):
        d, tgt = pen(v, tris, reach=reach, only=only)
        if skip is not None:
            d[skip] = 0.0
        res = float(d.max(initial=0.0))
        if res <= tol:
            return v, push, res, it - 1
        on = d > 0
        dv = np.zeros_like(v)
        dv[on] = 0.5 * (tgt[on] - v[on]) * (1.0 + 0.5 * tol / np.maximum(d[on], 1e-12))[:, None]
        # spread each push over its neighbours (contact flattens a patch, not a point); after CONTACT_SPREAD
        # rounds the last few vertices go straight out (spread pushes dilute on a lone vertex and stall)
        for _ in range(smooth if it <= CONTACT_SPREAD else 0):
            dv = 0.5 * dv + 0.5 * (a @ dv) / np.maximum(deg, 1)[:, None]
        v += dv
        push += np.linalg.norm(dv, axis=1)
        if only is not None:
            only |= np.linalg.norm(dv, axis=1) > 0
    d = pen(v, tris, reach=reach, only=only)[0]
    if skip is not None:
        d[skip] = 0.0
    return v, push, float(d.max(initial=0.0)), iters


def tri_stretch(rest: np.ndarray, posed: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """(t, 2) per triangle the principal in-plane stretches (smaller first) of ``posed`` against ``rest``."""
    e1, e2 = rest[tris[:, 1]] - rest[tris[:, 0]], rest[tris[:, 2]] - rest[tris[:, 0]]
    u = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-300)
    w = np.cross(np.cross(e1, e2), u)
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-300)
    Dm = np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1), np.stack([(e1 * w).sum(1), (e2 * w).sum(1)], 1)], 1)
    Ds = np.stack([posed[tris[:, 1]] - posed[tris[:, 0]], posed[tris[:, 2]] - posed[tris[:, 0]]], 2)
    ok = np.abs(np.linalg.det(Dm)) > 1e-300
    F = np.zeros((len(tris), 3, 2))
    F[ok] = Ds[ok] @ np.linalg.inv(Dm[ok])
    return np.linalg.svd(F, compute_uv=False)[:, ::-1]


def crumpled(verts: np.ndarray, tris: np.ndarray, cmin: float = CRUMPLE_COS) -> np.ndarray:
    """Triangles whose normal turns more than acos(``cmin``) from one of their corners' vertex normals (a sheet
    folded on itself in a crease: its shell prisms would fold)."""
    n = vertex_normals(verts, tris)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    return np.einsum("tki,ti->tk", n[tris], fn).min(1) < cmin


RELAX_MAX_RINGS = 5  # widest harmonic patch round a crumple, in rings


def relax_sheet(
    rest: np.ndarray,
    posed: np.ndarray,
    tris: np.ndarray,
    limit: float = RELAX_LIMIT,
    iters: int = RELAX_ITERS,
    rate: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Skin slides to share a squeeze, and crumples smooth out. Where the posed sheet is compressed past ``limit``
    (smaller stretch), its vertices and their neighbours move toward their neighbours' centre within their tangent
    plane (the surface keeps its shape; only the triangles even out) for ``iters`` rounds; then the corners of
    crumpled triangles (and their neighbours) move straight to their neighbours' centre until none is crumpled,
    smoothing the fold away. The fold a compression stands for is drawn as wrinkles (the recipe's gains), not as
    crumpled geometry. Returns (vertices, counts)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    v = np.array(posed, np.float64)
    tris = np.asarray(tris, np.int64)
    a, deg = _neighbours(len(v), tris)

    def face_n(x):
        f = np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]])
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-300)

    def step(bad, along):
        sel = np.zeros(len(v), bool)
        sel[tris[bad].ravel()] = True
        sel |= (a @ sel.astype(np.float64)) > 0
        d = (a @ v) / np.maximum(deg, 1)[:, None] - v
        if along:
            n = vertex_normals(v, tris)
            d -= n * (d * n).sum(1, keepdims=True)
        f0 = face_n(v)
        ok0 = ~crumpled(v, tris)
        move = np.where(sel[:, None], rate * d, 0.0)
        for _ in range(4):  # never flip a triangle: a step that would turn one over is held back at its corners
            flip = ok0 & ((face_n(v + move) * f0).sum(1) < 0.2)
            if not flip.any():
                break
            move[tris[flip].ravel()] = 0.0
        v[:] = v + move

    k = 0
    for k in range(iters):
        bad = tri_stretch(rest, v, tris)[:, 0] < limit
        if not bad.any():
            break
        step(bad, True)
    j = 0
    for j in range(20):
        cr = crumpled(v, tris)
        if not cr.any():
            break
        # a crumple and two rings round it are laid out again as a harmonic patch inside the third ring (held
        # fixed): a convex combination of a fixed rim can't fold (Tutte), so the patch comes out smooth
        inner = np.zeros(len(v), bool)
        inner[tris[cr].ravel()] = True
        # patches stay small (a wide patch on a curved finger is not a flat disc: its harmonic layout shrinks
        # toward the rim's chord and folds), and a round is kept only where it leaves fewer crumples
        for _ in range(2 + min(j, RELAX_MAX_RINGS - 2)):
            grown = inner | ((a @ inner.astype(np.float64)) > 0)
            if not ((a @ (~grown).astype(np.float64)) > 0)[grown].any():
                break  # the patch would cover its whole piece of sheet: keep a rim to hold
            inner = grown
        ii = np.nonzero(inner)[0]
        aii = a[ii][:, ii]
        lap = sp.diags(np.asarray(deg, np.float64)[ii]) - aii
        rhs = a[ii] @ np.where(inner[:, None], 0.0, v)  # the fixed rim's pull
        x = spla.spsolve(lap.tocsc(), rhs).reshape(len(ii), 3)
        if not np.isfinite(x).all():
            break
        trial = v.copy()
        trial[ii] = x
        if crumpled(trial, tris).sum() < cr.sum():
            v[:] = trial
        else:  # a crumple the patch can't open (skin squeezed to a few % at a pressed tip): smooth it straight
            step(cr, False)
    return v, {"slide_rounds": int(k), "smooth_rounds": int(j), "crumpled": int(crumpled(v, tris).sum())}


def tip_press(src: CharacterSource, character, surface: SkinSurface, world: np.ndarray, finger: str, side="l") -> float:
    """How deep (m) a finger's last segment sinks into other skin at ``world``: the member mesh skinned, through
    the smooth skin surface (what the stores show)."""
    from .core.skinning import lbs

    b = character.body
    sk = character.skeleton
    v = surface.moved(lbs(b.points, sk, b.joint_indices, b.joint_weights, world))
    d, _t = penetration(v, np.asarray(surface.faces, np.int64))
    ends = [world[sk.index(f"{side}_{finger}3"), :3, 3], world[sk.index(f"{side}_{finger}_null"), :3, 3]]
    near = np.min([np.linalg.norm(v - e, axis=1) for e in ends], 0) < 0.012
    return float(d[near].max(initial=0.0))


def clench(
    src: CharacterSource, character, side: str = "l", curl: float = 1.0, press: float = FIST_PRESS, steps: int = 6
) -> tuple[np.ndarray, dict]:
    """A fist: ``FIST`` scaled by ``curl`` at the knuckles; each finger's PIP and DIP close as far as they can
    with its fingertip pressing at most ``press`` into the palm (bisection over ``steps``, thumb out of the way),
    then the thumb pad goes across the index and middle fingers. Skin contact flattens what touches. Returns
    (joint world matrices, the angles used and each fingertip's press)."""
    surface = SkinSurface.from_mesh(src.mesh_points, src.mesh_faces, 2)
    fingers = {f: np.asarray(FIST[f], np.float64) * curl for f in FINGERS}
    pressed = {}
    for f in FINGERS:
        lo, hi = 0.3, 1.0
        full = fingers[f].copy()
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            trial = {**fingers, f: np.array([full[0], full[1] * mid, full[2] * mid])}
            W = hand_pose(src, character.skeleton, side, 1.0, fingers=trial, thumb=None)
            if tip_press(src, character, surface, W, f, side) > press:
                hi = mid
            else:
                lo = mid
        if (
            tip_press(
                src,
                character,
                surface,
                hand_pose(src, character.skeleton, side, 1.0, fingers=fingers, thumb=None),
                f,
                side,
            )
            > press
        ):
            fingers[f] = np.array([full[0], full[1] * lo, full[2] * lo])
        W = hand_pose(src, character.skeleton, side, 1.0, fingers=fingers, thumb=None)
        pressed[f] = tip_press(src, character, surface, W, f, side)
    W = hand_pose(src, character.skeleton, side, 1.0, fingers=fingers, thumb=FIST_THUMB, reach=curl)
    return W, {
        "fingers": {f: [round(float(x), 1) for x in fingers[f]] for f in FINGERS},
        "tip_press_mm": {f: round(x * 1e3, 2) for f, x in pressed.items()},
    }
