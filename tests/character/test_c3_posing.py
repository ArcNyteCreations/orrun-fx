# SPDX-License-Identifier: GPL-3.0-or-later
"""C3: a family member posed through the FR9 shell. The fist closes until the fingers meet the palm, skin contact
flattens what still overlaps, the shell over the posed sheet has no inverted tets, the palm side of a clenched joint
compresses (its creases deepen) and the back stretches (its wrinkles flatten), and skin detail stays in rest space.
Coarse sheets and stores keep it quick; docs/characters/C3.md has the full-resolution numbers (c3_bench)."""

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("splatchar")
pytest.importorskip("orrunrender")

from orrunfx.character import c3_bench as C3  # noqa: E402
from orrunfx.character import posing as P  # noqa: E402


@pytest.fixture(scope="module")
def member():
    return C3.founder()


@pytest.fixture(scope="module")
def fist(member):
    src, ch = member
    return P.clench(src, ch, "l")


@pytest.fixture(scope="module")
def posed(member, fist):
    src, ch = member
    cp = P.CharacterPose.build(src, ch, region=C3.hand_region(src), levels=1)
    ps = cp.pose(fist[0], "lbs")
    return cp, ps


def test_hand_pose_curls_toward_the_palm(member):
    src, ch = member
    sk = ch.skeleton
    W = P.hand_pose(src, sk, "l", 1.0)
    pn = src.palm_normal("l")
    w = src.joint("l_wrist")
    for f in P.FINGERS:
        j = sk.index(f"l_{f}_null")
        assert (W[j, :3, 3] - w) @ pn > (sk.bind[j, :3, 3] - w) @ pn + 0.03  # the tips come round over the palm
    assert np.allclose(P.hand_pose(src, sk, "l", 0.0), sk.bind)  # curl 0 is the rest pose
    # only the hand moves
    other = [i for i, nm in enumerate(sk.joints) if not nm.startswith("l_") or "leg" in nm or "foot" in nm]
    assert np.allclose(W[other], sk.bind[other])


def test_fist_closes_until_the_fingers_meet_the_palm(member, fist):
    src, ch = member
    W, info = fist
    assert max(info["penetration_mm"].values()) <= 3.0
    assert info["fingers"]["index"][1] > 60  # still a fist, not an open hand
    # the full fist without the stop sinks fingers deep into the palm
    deep = P.finger_penetration(src, ch, P.hand_pose(src, ch.skeleton, "l", 1.3), "l")
    assert max(deep.values()) > 0.003


def test_contact_flattens_skin_against_skin(member, fist):
    src, ch = member
    from orrunfx.character.skin_surface import SkinSurface

    surf = SkinSurface.from_mesh(src.mesh_points, src.mesh_faces, 1)
    cp = P.CharacterPose(src, ch, surf, np.arange(len(surf.points)), surf.faces, None)
    full = cp.sheet_points(cp.member_points(P.hand_pose(src, ch.skeleton, "l", 1.15), "lbs")[0])
    tris = np.asarray(surf.faces, np.int64)
    before, _ = P.penetration(full, tris)
    v, push, res, it = P.resolve_contact(full, tris)
    assert before.max() > 0.001 and res <= P.CONTACT_TOL and it > 0
    assert push.max() < 2 * before.max() + 1e-3  # half a depth each side, plus the smoothing
    moved = np.linalg.norm(v - full, axis=1)
    assert (moved > 1e-6).mean() < 0.2  # only the skin in contact (and its neighbours) moves


def test_posed_shell_has_no_inverted_tets(posed):
    cp, ps = posed
    g = C3.shell_gate(cp)
    assert g["inverted"] == 0 and g["crumpled"] == 0, g
    assert ps.residual <= P.CONTACT_TOL
    # the rest shell has no twisted prisms: every tet keeps its prism's sign
    sh = cp.shell
    X = sh.rest_shell[sh.tets]
    vol = np.einsum("ni,ni->n", np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), X[:, 3] - X[:, 0])
    assert (np.sign(vol).reshape(-1, 3) == np.sign(vol).reshape(-1, 3)[:, :1]).all()


def test_wrinkles_deepen_on_the_compressed_side(member, posed):
    src, _ch = member
    cp, _ps = posed
    sh = cp.shell
    g, st = sh.wrinkle_gains(), sh.stretch()
    pn = src.palm_normal("l")
    palm_g, back_g = [], []
    for f in P.FINGERS:
        near = C3.near_joint(src, "l", f, 2, sh.rest)
        palm = near & (sh.rest_normals @ pn > 0.5)
        back = near & (sh.rest_normals @ pn < -0.5)
        assert np.median(st[palm, 0]) < np.median(st[back, 0])  # the palm side squeezes
        assert np.median(st[back, 1]) > 1.0  # the back stretches
        palm_g.append(np.median(g[palm, 0]))
        back_g.append(np.median(g[back, 0]))
    assert np.median(palm_g) > 1.2 and np.median(back_g) < 1.0


def test_rest_pose_is_the_rest_shell(member):
    src, ch = member
    cp = P.CharacterPose.build(src, ch, region=C3.hand_region(src), levels=1)
    ps = cp.pose(ch.skeleton.bind, "lbs")
    assert np.abs(ps.verts - cp.shell.rest).max() < 1e-9
    assert np.allclose(cp.shell.wrinkle_gains(), 1.0)
    assert cp.shell.keep_in is None and cp.shell.keep_out is None


def test_pores_stay_in_rest_space(member, posed, fist, tmp_path):
    """A finger store at 1 mm (coarse, quick) carried by the posed shell: rays aimed at rest pad points in two
    poses hit within 20 um of them (tangentially, in rest space; a pore is ~50-100 um across). What is left is
    the relief depth times the small turn between the posed ray and the rest normal, not drift."""
    src, ch = member
    cp, _ = posed
    from orrunfx.character import recipe_maps as RM

    st, xf, _box = C3.finger_store(src, RM.recipe_source(src), cell=0.001)
    bs = C3.to_render(st, tmp_path / "finger")
    fist_v = cp.shell.posed.copy()
    cp2 = P.CharacterPose(src, ch, cp.surface, cp.keep, cp.tris, cp.shell)
    cp2.pose(P.clench(src, ch, "l", curl=0.5)[0], "lbs")
    half_v = cp.shell.posed.copy()
    try:
        r = C3.pores_fixed(src, cp, bs, xf, {"fist": fist_v, "half": half_v})
    finally:
        cp.shell.pose(fist_v)  # the shared fixture's shell goes back to the fist for later tests
    for name in ("fist", "half"):
        assert "refused" not in r[name], r[name]
        assert r[name]["hits"] > 0.9 * r[name]["of"] and r[name]["p99"] < 20.0, r[name]
