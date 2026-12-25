# SPDX-License-Identifier: GPL-3.0-or-later
"""The face of an imported body (docs/plans/import-face.md): a free body goes out as an FBX built the way Character Creator
builds one (its names, jaw and eye bones, sizes in the bones) and comes back through Import Body."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.character import face as F
from orrunfx.character import import_face as I
from orrunfx.character import person as P
from orrunfx.core import native
from orrunfx.core.commands import Engine
from orrunfx.interchange import fbx_out
from orrunfx.interchange.model import Doc, Mesh, Node, Skeleton, Skin
from orrunfx.interchange.props import body_scene

pytestmark = pytest.mark.skipif(not native.available(), reason="needs the compiled core")

BONES = ["CC_Base_Hip", "CC_Base_Head", "CC_Base_JawRoot", "CC_Base_L_Eye", "CC_Base_R_Eye"]
LEG, HEAD = 0.92, 0.95  # sizes the bones carry
QUARTERS = {"mouthFunnel": "Mouth_Funnel_{}_{}", "mouthPucker": "Mouth_Pucker_{}_{}"}


def extended(name: str) -> tuple[str, ...]:
    """What Character Creator's Extended profile calls one of our shapes."""
    if name in QUARTERS:
        return tuple(QUARTERS[name].format(u, s) for u in ("Up", "Down") for s in "LR")
    return I.SHAPES[name][-1] if name in ("browInnerUp",) else next(w for w in I.SHAPES[name] if "_" in "".join(w))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """(the FBX, its points as they stand, what jawOpen and eyeBlinkLeft should do to them, eyeball point numbers)."""
    d = P.data()
    names = list(d["part_names"])
    p = P.shape(P.Spec(age=30, base_layer=True)).astype(float)
    p[:, 2] -= p[:, 2].min()
    ids, moves = d["face_ids"], P.carry_face(p)
    eye, mouth = P.part_points("eye"), np.concatenate([P.part_points("teeth"), P.part_points("tongue")])
    left, right = (eye[s * d["points"][eye, 0] > 0] for s in (1, -1))
    place = np.zeros((5, 3))
    top = p[:, 2].max()
    place[1] = [0, p[eye, 1].mean() + 0.08, top - 0.26]
    place[2] = [0, p[eye, 1].mean() + 0.075, p[eye, 2].mean() - 0.035]
    place[3], place[4] = (I._ball(p[e])[0] for e in (left, right))
    # bones: the head and what hangs from it, the jaw over the chin, an eye each
    w = np.zeros((len(p), 5))
    head = np.clip((p[:, 2] - place[1, 2]) / 0.03, 0, 1)
    jaw = moves[list(d["face_names"]).index("jawOpen")]
    drop = np.zeros(len(p))
    drop[ids] = np.clip(-jaw[:, 2] / np.abs(jaw[:, 2]).max(), 0, 1)
    low = mouth[p[mouth, 2] < np.median(p[mouth, 2])]
    drop[mouth] = 0.0
    drop[low] = 1.0
    w[:, 2], w[:, 1], w[:, 0] = drop * head, (1 - drop) * head, 1 - head
    for k, e in ((3, left), (4, right)):
        w[e] = 0.0
        w[e, k] = 1.0
    bind = np.tile(np.eye(4), (5, 1, 1))
    bind[:, :3, 3] = place
    parents = np.array([-1, 0, 1, 1, 1])
    local = np.stack([bind[j] if q < 0 else np.linalg.inv(bind[q]) @ bind[j] for j, q in enumerate(parents)])
    local[0, :3, :3] *= LEG
    local[1, :3, :3] *= HEAD
    standing = local.copy()
    # at the first frame the head is turned aside: the sizes must come in, not the pose
    c30, s30 = np.cos(np.pi / 6), np.sin(np.pi / 6)
    local[1, :3, :3] = np.array([[c30, -s30, 0], [s30, c30, 0], [0, 0, 1]]) @ local[1, :3, :3]
    # one mesh for the body, one each for the eyes and the mouth, as Character Creator has them
    part = {n: np.unique(d["quads"][d["part"] == names.index(n)]) for n in ("body", "eye", "teeth", "tongue")}
    doc = Doc()
    doc.add(Node("Armature", -1, np.eye(4), Skeleton(BONES, parents, bind, local)))
    keep = []
    for n, own in part.items():
        lut = np.full(len(p), -1)
        lut[own] = np.arange(len(own))
        shapes = {}
        for s, m in zip(d["face_names"], moves, strict=True):
            at = lut[ids]
            on = (at >= 0) & (np.abs(m).max(1) > 1e-6)
            if n in ("eye", "teeth") or not on.any() or (n == "tongue" and s != "tongueOut"):
                continue
            by = m[on] * (0.1 if s == "jawOpen" else 1.0)  # the bone does the rest
            parts = extended(str(s))
            for t in parts:
                shapes[t] = (at[on], by / len(parts))
        q = lut[d["quads"][d["part"] == names.index(n)]]
        ji = np.tile(np.arange(5), (len(own), 1))
        doc.add(Node(f"CC_Base_{n}", -1, np.eye(4), Mesh(p[own], np.full(len(q), 4), q.ravel(), skin=Skin(0, ji, w[own]),
                                                        shapes=shapes)))
        keep.append(own)
    out = tmp_path_factory.mktemp("cc") / "figure.fbx"
    fbx_out.write(doc, out)
    keep = np.concatenate(keep)
    m = np.einsum("nk,kab->nab", w[keep], Skeleton(BONES, parents, bind, standing).posed() @ np.linalg.inv(bind))

    def stands(x):
        return np.einsum("nab,nb->na", m[:, :3, :3], x[keep]) + m[:, :3, 3]

    def moved(name):
        x = p.copy()
        x[ids] += moves[list(d["face_names"]).index(name)]
        return stands(x) - stands(p)

    return {"path": out, "points": stands(p), "blink": moved("eyeBlinkLeft"), "smile": moved("mouthSmileRight"),
            "funnel": moved("mouthFunnel"), "eyes": np.isin(keep, eye), "low": np.isin(keep, low), "height": np.ptp(p[:, 2])}


@pytest.fixture(scope="module")
def body(made, tmp_path_factory):
    """(package, report) of that file, through Import Body."""
    from orrunfx.character.import_body import import_package

    return import_package(made["path"], "Figure", tmp_path_factory.mktemp("chars"), look=False)


def test_every_profile_is_understood():
    """Character Creator's four facial profiles, and the spellings other programs use for the ARKit names."""
    for names in (list(I.SHAPES), [w for s in I.SHAPES for w in extended(s)]):
        assert set(I.match(names)) == set(I.SHAPES)
    got = I.match(["Face.A14_Eye_Blink_Left", "blendShape1.jawOpen", "eyeBlink_R", "Mouth_Funnel_UL", "Eye_L_Look_L", "Eye_L_Look_R",
                   "Eye_Look_Left_R", "V_Open", "Mouth_L", "Head_L"])  # fmt: skip
    assert got == {"eyeBlinkLeft": ("Face.A14_Eye_Blink_Left",), "jawOpen": ("blendShape1.jawOpen",), "eyeBlinkRight": ("eyeBlink_R",),
                   "eyeLookOutLeft": ("Eye_L_Look_L",), "eyeLookInLeft": ("Eye_L_Look_R",), "eyeLookInRight": ("Eye_Look_Left_R",),
                   "mouthLeft": ("Mouth_L",)}  # fmt: skip


def test_the_body_keeps_the_size_in_its_bones(made, body):
    from orrunfx.scene.usd_character import read_body

    p = read_body(body[0]).frames[0]
    assert len(p) == len(made["points"])
    assert np.ptp(p[:, 2]) == pytest.approx(np.ptp(made["points"][:, 2]), abs=1e-4)
    assert np.ptp(p[:, 2]) < 0.95 * made["height"]


def test_shapes_arrive_through_the_bones(made, body):
    assert body[1]["face"]["shapes"] == 52 and body[1]["face"]["can"] == ["blink", "look", "talk"], body[1]["face"]
    f = F.find(body[0])
    for name, want in (("eyeBlinkLeft", "blink"), ("mouthSmileRight", "smile"), ("mouthFunnel", "funnel")):
        got = np.zeros((f.points, 3))
        got[f.ids] = f.shapes.reshape(52, -1, 3)[f.index[name]]
        assert np.abs(got - made[want]).max() < 1e-4, name


def test_the_jaw_bone_opens_the_mouth(made, body):
    """The lower teeth and tongue turn with the jaw, chin down and back; the upper teeth stay."""
    f = F.find(body[0])
    got = np.zeros((f.points, 3))
    got[f.ids] = f.moves(f.vector({"jawOpen": 1.0}))
    low = got[made["low"]]
    assert low[:, 2].max() < -0.002 and low[:, 2].mean() < -0.01 and low[:, 1].mean() > 0.0
    assert body[1]["face"]["jaw_bone"]


def test_eyes_turn_and_lids_stay_out(made, body):
    f = F.find(body[0])
    ball, c, lids, least = f.eyes[0]
    assert len(ball) and len(lids) and c[0] > 0
    front = ball[np.argmin(f.rest[ball, 1])]
    m = f.moves(f.vector({"eyeLookOutLeft": 1.0}))
    assert m[front, 0] > 0.004  # the person's left is +X
    m = f.moves(f.vector({"eyeBlinkLeft": 1.0, "eyeLookDownLeft": 1.0}))
    assert (np.linalg.norm(f.rest[lids] + m[lids] - c, axis=1) > least - 1e-6).all()


def test_a_shape_that_holds_the_jaw_is_not_opened_twice(made):
    """Character Creator's "Mouth Open as Morph" export puts the jaw bone's turn into the shape itself."""
    s = body_scene(made["path"])
    from orrunfx.interchange.props import body_parts

    parts = body_parts(s)
    _, w = I._jaw(s, parts, np.eye(4)[:3])
    assert w[0].max() > 0.9 and not w[1].any()


def test_the_commands_run_on_an_imported_body(body):
    e = Engine()
    e.create_object("character", "Figure", package=body[0], tier="far", output="mesh")
    e.character_look_at("Figure", [0.6, -3.0, 1.9], frame=10, seconds=0.5)
    e.face_blink("Figure", at=[30])
    e.face_expression("Figure", "smile", frame=20)
    c, f = next(c for c in e.scene.characters if c.name == "Figure"), F.find(body[0])
    assert F.plays(c)
    rate = float(e.scene.settings.fps)
    w = np.max([F.weights_at(c, f, k / rate) for k in range(30, 40)], 0)
    assert w[f.index["eyeBlinkLeft"]] > 0.8 and w[f.index["mouthSmileLeft"]] > 0.2


def test_a_file_without_shapes_says_so(made, body):
    s = body_scene(made["path"])
    for n in s.nodes:
        if isinstance(n.data, Mesh):
            n.data.shapes = {}
    r = I.bring(s, body[0])
    assert r["shapes"] == 0 and "no blend shapes" in r["notes"][0]


def test_a_scaled_prop_does_not_pose_the_body(made):
    """A few points on a stretched bone (hair, a sword) are no proportion of the figure."""
    from orrunfx.interchange.props import body_parts

    s = body_scene(made["path"])
    for n in s.nodes:
        if isinstance(n.data, Skeleton):
            n.data.local[:2, :3, :3] = np.eye(3)
            n.data.local[3, :3, :3] *= 1.3  # one eye
    assert all(m.ndim == 2 for _, _, m in body_parts(s))


@pytest.mark.parametrize("sized", [True, False])
def test_brows_bound_apart_from_the_body_sit_on_its_face(made, tmp_path, monkeypatch, sized):
    """Character Creator binds brows (and hair) in a pose of their own: the same head bone, 33 mm further forward."""
    from orrunfx.interchange.props import body_parts, through

    doc = body_scene(made["path"])
    k = next(i for i, n in enumerate(doc.nodes) if isinstance(n.data, Skeleton))
    sk = doc.nodes[k].data
    if not sized:
        sk.local[:2, :3, :3] = np.eye(3)
    head = BONES.index("CC_Base_Head")
    on_face = sk.bind[head][:3, 3] + np.array([[-0.05, -0.17, 0.15], [-0.02, -0.18, 0.15], [-0.02, -0.18, 0.16], [-0.05, -0.17, 0.16]])
    skin = Skin(k, np.full((4, 1), head), np.ones((4, 1)))
    doc.add(Node("Female_Brow", -1, np.eye(4), Mesh(on_face + [0.0, -0.0332, -0.0007], np.array([4]), np.arange(4), skin=skin)))
    doc.add(Node("On_The_Body", -1, np.eye(4), Mesh(on_face, np.array([4]), np.arange(4), skin=skin)))
    write = fbx_out._Writer._skin

    def bound_apart(self, geo, model, name, s, home, stand):
        bind = self.d.nodes[s.skeleton].skeleton().bind  # in the file's axes and units
        own = bind.copy()
        if name == "Female_Brow":
            mesh = {n.name: n.data.points[0] for n in self.d.nodes if isinstance(n.data, Mesh)}
            bind[head, :3, 3] += mesh["Female_Brow"] - mesh["On_The_Body"]
        write(self, geo, model, name, s, home, stand)
        bind[:] = own

    monkeypatch.setattr(fbx_out._Writer, "_skin", bound_apart)
    fbx_out.write(doc, tmp_path / "b.fbx")
    back = body_scene(tmp_path / "b.fbx")
    assert sum(isinstance(n.data, Skeleton) for n in back.nodes) == 2
    at = {n.name: through(m, x.points) for n, x, m in body_parts(back)}
    assert np.abs(at["Female_Brow"] - at["On_The_Body"]).max() < 1e-5
    body = [through(m, x.points) for n, x, m in body_parts(body_scene(made["path"])) if n.name == "CC_Base_body"][0]
    if sized:  # and the body stays where it was
        assert np.abs(at["CC_Base_body"] - body).max() < 1e-5


def test_an_fbx_gets_its_opacity_pictures_from_the_settings_beside_it(tmp_path):
    """Lashes and brows are cards: without the picture they would be solid strips."""
    import json

    from dressed_body import write_png

    from orrunfx.character import cc_look
    from orrunfx.character.look_read import FileLook, Material

    a = np.zeros((8, 8), np.uint8)
    a[:, ::2] = 200
    write_png(tmp_path / "o.png", np.repeat(a[..., None], 3, 2))
    (tmp_path / "b.json").write_text(json.dumps({"b": {"Materials": {"Female_Brow": {"Textures": {"Opacity": {"Texture Path": "o.png"}}}}}}))
    flat = np.full((4, 4, 3), 90, np.uint8)
    m = Material("Female_Brow", flat, flat, np.full((4, 4), 255, np.uint8), mapped=True)
    cc_look.finish(FileLook(np.zeros(0, int), np.zeros((0, 3, 2)), [m]), tmp_path / "b.fbx")
    assert m.alpha.shape == (8, 8) and set(np.unique(m.alpha)) == {0, 200}
