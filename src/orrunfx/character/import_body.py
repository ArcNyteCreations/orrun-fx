# SPDX-License-Identifier: GPL-3.0-or-later
"""A finished body mesh as a posable character (docs/plans/import-body-rig.md).

``build_character`` keeps every point of the mesh and puts our skeleton, joint limits, bones, muscles, ligaments and
organs in it: joints and skin weights are measured from the mesh (``orrunfx.character.core.bodyrig``), limits are shifted to its own
rest pose and bones sized to it (``skeleton.attach_to_body``). The mesh file itself is only read; the character
package holds its points, in metres with Z up."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..core import progress
from ..skeleton import AttachedBody, BodyMesh, attach_to_body, from_character

UPS = ("auto", "z", "y")
TRUNK = ("root", "c_spine0", "c_spine1", "c_spine2", "c_spine3")
UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def upright(points: np.ndarray, faces: np.ndarray, up: str = "auto", height_m: float = 0.0) -> tuple[np.ndarray, dict]:
    """The mesh in metres, Z up, facing -Y, and what was done to it. Points already so come back unchanged.

    ``up``: the file's up axis (auto: the taller of Y and Z). ``height_m``: the person's height; 0 keeps the file's
    size, reading it as metres, centimetres or millimetres by how tall it is. Only whole-body turns and one scale."""
    if up not in UPS:
        raise ValueError(f"up must be one of {UPS}")
    p = np.asarray(points, np.float64)
    used = np.unique(faces)  # a stray point that no triangle uses is no part of the person
    if not len(used):
        raise ValueError("the mesh has no triangles")
    size = np.ptp(p[used], axis=0)
    if up == "auto":
        up = "y" if size[1] > 1.2 * size[2] else "z"
    done: dict = {"up": up, "turned_deg": 0, "scale": 1.0}
    if up == "y":
        p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)
    h = float(np.ptp(p[used, 2]))
    if not h > 0:
        raise ValueError("the mesh is flat")
    if height_m:
        if not 0.4 < height_m < 3.0:
            raise ValueError("height_m must be a person's height in meters (0.4 to 3)")
        k = height_m / h
    else:
        k = next((u for u in UNITS.values() if 0.4 < h * u < 3.0), 0.0)
        if not k:
            raise ValueError(f"the mesh is {h:g} units tall, which is no person in m, cm or mm; give height_m")
    if k != 1.0:
        p = p * k
        done["scale"] = k
    turn = _facing(p[used])
    if turn:
        c, s = {90: (0, 1), 180: (-1, 0), 270: (0, -1)}[turn]
        p = np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]], 1)
        done["turned_deg"] = turn
    return p, done


def _facing(p: np.ndarray) -> int:
    """Degrees (0, 90, 180, 270) to turn a standing body about Z so it faces -Y: shoulders run along X and the feet
    reach further forward of the shins than back."""
    z = p[:, 2] - p[:, 2].min()
    h = z.max()
    turn = 0
    trunk = p[z > 0.3 * h]
    if np.ptp(trunk[:, 1]) > 1.2 * np.ptp(trunk[:, 0]):
        turn = 90
        p = np.stack([-p[:, 1], p[:, 0], p[:, 2]], 1)
    foot, shin = p[z < 0.04 * h, 1], p[(z > 0.1 * h) & (z < 0.2 * h), 1]
    if len(foot) and len(shin):
        mid = 0.5 * (shin.min() + shin.max())
        if foot.max() - mid > mid - foot.min():
            turn += 180
    return turn


FAR = 0.2  # of the upper arm's or thigh's length: a real joint lies about 0.1 from where the skin puts it
OUT, TURN = 10.0, 45.0  # [mm] a forearm bone may stick out of the skin, [degrees] the radius may lie off the thumb's side


def on_the_bones(r, log=None):
    """The measured rig with its shoulders, elbows, hips and knees moved to where the real bones inside this body turn. An arm that turns
    about any other point leaves its socket, or pushes the forearm into the hand (docs/plans/flesh-sim.md), and a shin leaves its thigh.
    The skin, its weights, the wrists and the ankles stay; the bones' own directions follow. A limb whose joints would move by more than
    FAR of its upper bone, or whose forearm does not lie in the skin as it should, keeps the measured ones: then the bones were fitted
    wrong, and the report says so."""
    import dataclasses

    from .core.bodyrig.register import shortest_arc

    from ..flesh.fit import arm_joints, leg_joints

    bind, sizes, at = r.bind.copy(), r.sizes.copy(), r.bind[:, :3, 3]
    (new, lies), moved, kept = arm_joints(r), {}, {"arm": [], "leg": []}
    new |= leg_joints(r)
    for s, limb, upper, chained in ((s, *x) for s in ("l_", "r_") for x in (("arm", ("uparm", "lowarm"), ("clavicle", "uparm", "lowarm", "wrist")),
                                                                            ("leg", ("upleg", "lowleg"), ("upleg", "lowleg", "foot")))):  # fmt: skip
        length = np.linalg.norm(at[r.joints.index(s + upper[1])] - at[r.joints.index(s + upper[0])])
        far = {s + n: float(np.linalg.norm(new[s + n] - at[r.joints.index(s + n)])) for n in upper}
        moved |= {n: round(1e3 * d, 1) for n, d in far.items()}
        out, turn = lies["left" if s == "l_" else "right"] if limb == "arm" else (0.0, 0.0)
        if max(far.values()) > FAR * length or out > OUT or turn > TURN:
            kept[limb].append(s[0])
            continue
        chain = [r.joints.index(s + n) for n in chained]
        goal = [new.get(r.joints[j], at[j]) for j in chain]
        for k, (a, b) in enumerate(zip(chain[:-1], chain[1:], strict=True)):
            old, now = at[b] - at[a], goal[k + 1] - goal[k]
            R, part = shortest_arc(old, now), r.joints[a]
            for j, n in enumerate(r.joints):
                if n == part or n.startswith(part + "_") or (part == s + "lowarm" and n == s + "wrist_twist"):  # and its twist joints
                    t = np.clip((at[j] - at[a]) @ old / (old @ old), 0, 1)
                    bind[j, :3, :3] = R @ r.bind[j, :3, :3]
                    bind[j, :3, 3] = at[j] + (1 - t) * (goal[k] - at[a]) + t * (goal[k + 1] - at[b])
                    sizes[j] *= np.linalg.norm(now) / np.linalg.norm(old)
    for limb, sides in kept.items():
        if sides and log:
            log(f"The bones of {len(sides)} {limb}(s) do not sit well in this body, so its joints were left as measured")
    return dataclasses.replace(r, bind=bind, sizes=sizes, report={**r.report, "joints_moved_mm": moved, "arms_kept": kept["arm"], "legs_kept": kept["leg"],
                                                                       "forearm_out_mm": [lies[k][0] for k in ("left", "right")],
                                                                       "forearm_turn_deg": [lies[k][1] for k in ("left", "right")]})  # fmt: skip


def rig_body(points: np.ndarray, faces: np.ndarray, template=None, log=None, go=progress.check) -> tuple[AttachedBody, dict]:
    """Our skeleton (with every attachment) and weights on a body in metres, Z up, facing -Y; ``points`` is held, not
    copied. ``template``: a schema skeleton of our anatomical body (made when None). ``go`` is called once the joints are
    fitted, before the bones are placed."""
    from .core.bodyrig import rig_mesh

    if template is None:
        from .core.full_body import zanatomy_body

        template = from_character(zanatomy_body(ligaments=False))

    def each_round(words: str) -> None:
        progress.check()  # the fit takes seconds: Cancel answers within a round of it
        if log is not None:
            log(words)

    fitted = rig_mesh(points, faces, log=each_round)
    go()
    r = on_the_bones(fitted, log)
    body = BodyMesh(points, faces, r.joint_indices, r.joint_weights, list(r.joints))
    sizes = {n: float(k) for n, k in zip(r.joints, r.sizes, strict=True)}
    best: tuple | None = None
    for k in np.arange(1.0, 0.84, -0.03):  # a rib cage deeper than this chest shrinks as a whole until it is inside
        progress.check()
        trial = {n: v * k if n in TRUNK else v for n, v in sizes.items()}
        att = attach_to_body(template, body, {n: r.bind[i, :3, 3] for i, n in enumerate(r.joints)},
                             joint_frames={n: r.bind[i, :3, :3] for i, n in enumerate(r.joints)}, joint_sizes=trial)
        inside = bones_inside(att, r.skin, r.skin_faces, TRUNK)
        if best is None or inside > best[0]:
            best = (inside, att, trial)
        if inside > 0.99:
            break
    assert best is not None
    _, att, sizes = best
    return att, {**r.report, "bones_inside": bones_inside(att, r.skin, r.skin_faces), "sizes": sizes}


def bones_inside(att: AttachedBody, skin: np.ndarray, faces: np.ndarray, joints=None) -> float:
    """Share of the bone points under ``skin`` at rest (all bones, or those riding ``joints``)."""
    from .core.bodyrig.mesh import Surface

    got = att.skeleton.attachment_points(kinds=("bone",))
    p = np.concatenate([x for n, x in got.items() if joints is None or n.split(":")[1] in joints])
    s = Surface(skin, faces)
    tri, w, _d, _a = s.closest(p, np.zeros_like(p))
    f = s.f[tri]
    away = np.einsum("nd,nd->n", p - np.einsum("nk,nkd->nd", w, s.v[f]), np.einsum("nk,nkd->nd", w, s.vn[f]))
    return float((away <= 0).mean())


def build_character(name: str, points: np.ndarray, faces: np.ndarray, log=None, steps: progress.Steps | None = None,
                    fitted: Callable[[], None] | None = None):
    """(the character core's ``Character``, report) of an upright body mesh. ``steps``: the import's, whose next four are made here.
    ``fitted`` is called once the skeleton is in."""
    go = steps.next if steps is not None else progress.check
    import dataclasses

    from .core.full_body import zanatomy_body
    from .core.package import Body
    from .core.rig.autoligament import grow_ligaments_for
    from .core.rig.biarticular import fit_two_joint_for, free_fists, reaches
    from .core.rig.collar import SHARE

    go()
    ch = zanatomy_body(name=name, ligaments=False)
    att, report = rig_body(points, faces, from_character(ch), log=log, go=go)
    if fitted is not None:
        fitted()
    sk, by = att.skeleton, {a.name: a for a in att.skeleton.attachments}
    ch.skeleton = type(ch.skeleton)(list(sk.names), [j.parent for j in sk.joints], sk.bind.copy())
    for s in ch.joint_specs:
        j = sk.joint(s.joint)
        s.dofs = [dataclasses.replace(d, min_deg=n.min, max_deg=n.max, rest_deg=n.rest)
                  for d, n in zip(s.dofs, j.dofs, strict=True)]  # fmt: skip
        bones = [by[f"bone:{s.joint}:{k}"] for k in range(len(s.bone_chains))]
        s.bone_chains = [(b.anchors[0].points, np.asarray(b.radii)) for b in bones]
        s.extra_segments = [tuple(map(tuple, by[f"bone_segment:{s.joint}:{k}"].anchors[0].points.tolist()))
                            for k in range(len(s.extra_segments))]  # fmt: skip
    size = report.pop("sizes")
    for m in ch.muscles:
        a = by[f"muscle:{m.name}"].anchors
        m.origin_offset, m.insertion_offset = tuple(a[0].points[0].tolist()), tuple(a[-1].points[0].tolist())
        m.via = [(x.joint, tuple(x.points[0].tolist())) for x in a[1:-1]]
        m.radii = m.radii * 0.5 * (size[m.origin_joint] + size[m.insertion_joint])
        m.rest_volume = None
    for o in ch.organs:
        o.points, o.radii = by[f"organ:{o.name}"].anchors[0].points, np.asarray(by[f"organ:{o.name}"].radii)
    ch.body = Body(points=np.asarray(points, np.float64), face_counts=np.full(len(faces), 3),
                   face_indices=np.asarray(faces, np.int64).ravel(), joint_indices=att.joint_indices,
                   joint_weights=att.joint_weights)  # fmt: skip
    ch.measurements = {"height_cm": 100.0 * float(np.ptp(np.asarray(points)[np.unique(faces), 2]))}
    ch.source = "Imported body mesh (its own license applies); " + ch.source
    go()
    ch.ligaments = grow_ligaments_for(ch, whole_range=True)
    go()
    lim = reaches(ch)
    fit_two_joint_for(ch, lim)
    free_fists(ch, lim)
    ch.skeleton.collar = SHARE  # last: what the joints allow is measured without it
    return ch, report


def visible_meshes(stage) -> list:
    """The mesh prims of a USD stage that a viewer would draw, in file order."""
    from pxr import UsdGeom

    out = []
    for p in stage.Traverse():
        im = UsdGeom.Imageable(p)
        if p.IsA(UsdGeom.Mesh) and im.ComputeVisibility() != "invisible" and im.ComputePurpose() not in ("proxy", "guide"):
            out.append(p)
    return out


def read_body(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Points and triangles of every visible mesh in a body file, in the file's own axes."""
    from ..cloth.hardware import read_mesh

    ext = Path(path).suffix.lower()
    if ext in (".gltf", ".glb"):
        v, f = read_mesh(str(path))
        return np.column_stack([v[:, 0], v[:, 2], -v[:, 1]]), f  # the reader turned it Z up; ``upright`` does that
    if not ext.startswith(".usd"):
        return read_mesh(str(path))
    from pxr import Usd

    stage = Usd.Stage.Open(str(path)) if Path(path).is_file() else None
    if stage is None:
        raise ValueError("cannot open the file")
    vs, fs, at = [], [], 0
    for p in visible_meshes(stage):
        v, f = read_mesh(str(path), str(p.GetPath()))
        vs.append(v)
        fs.append(f + at)
        at += len(v)
    if not vs:
        raise ValueError("the file holds no visible mesh")
    return np.concatenate(vs), np.concatenate(fs)


def import_package(path: str | Path, name: str, out_root: Path, up: str = "auto", height_m: float = 0.0,
                   look: bool = True, skin_mm: float = 0.0, bump: float = 1.0, micro_bump: float = 1.0,
                   skin_roughness: float = 0.0, shaped: Callable[[np.ndarray, np.ndarray], None] | None = None) -> tuple[str, dict]:  # fmt: skip
    """:func:`_import_package` for every kind of file: an FBX or Alembic body goes through USD on the way. ``shaped`` gets
    the body's points and triangles as soon as its skeleton is in, minutes before its textures are."""
    rest = (name, out_root, up, height_m, look, skin_mm, bump, micro_bump, skin_roughness, shaped)
    posed = Path(path).suffix.lower() in (".fbx", ".abc")
    steps = progress.Steps([f"Reading {Path(path).name}", "Fitting the skeleton", "Placing bones and muscles", "Growing the ligaments",
                            "Measuring how far the joints reach", "Saving the body",
                            *(["Bringing its skin, eyes, hair and clothes"] if look else []), *(["Bringing its face shapes"] if posed else [])])
    steps.next()
    if not posed:
        return _import_package(path, path, *rest, steps)
    import tempfile

    from ..interchange.props import body_scene, body_usd
    from . import import_face
    from .core.package import unpublish

    scene = body_scene(path)
    with tempfile.TemporaryDirectory(prefix="orrunfx-body-") as tmp:
        package, report = _import_package(body_usd(path, tmp, scene), path, *rest, steps)
    try:
        steps.next()
        report["face"] = import_face.bring(scene, package)
    except progress.Stopped:
        unpublish(package)
        raise
    except Exception as e:  # noqa: BLE001 - the body itself is in; an odd face shape must not lose it
        report["face"] = {"shapes": 0, "notes": [f"its face shapes were not brought in: {e or type(e).__name__}"]}
    return package, report


def _import_package(path: str | Path, source: str | Path, name: str, out_root: Path, up: str, height_m: float, look: bool,
                    skin_mm: float, bump: float, micro_bump: float, skin_roughness: float,
                    shaped: Callable[[np.ndarray, np.ndarray], None] | None, steps: progress.Steps) -> tuple[str, dict]:  # fmt: skip
    """Read a mesh file, rig it and publish it as a character package: (root layer, report). ``look`` also brings its
    textures and materials (``body_look``); a file whose look can't be read still imports, and the report says why.
    ``source``: the file the user picked, which ``path`` may be a converted copy of."""
    from .core.bodyrig import inside_out
    from .core.package import publish, unpublish

    from . import body_look

    v, f = read_body(path)
    p, done = upright(v, f, up, height_m)
    flip = inside_out(p, f)
    if flip:
        f, done["faces_flipped"] = f[:, ::-1], True
    ch, report = build_character(name, p, f, steps=steps, fitted=None if shaped is None else lambda: shaped(p, f))
    steps.next()
    pub = publish(ch, out_root, note=f"imported body {Path(path).name}")
    report = {**report, **done}
    if look:
        from .cc_look import finish
        from .look_read import read_look

        try:
            steps.next()
            got = read_look(path)
            if flip:
                got.uv = got.uv[:, ::-1]
            finish(got, source, bump, micro_bump)
            got.skin_roughness = float(skin_roughness)
            report["look"] = body_look.bake(pub.path, p, f, got, skin_mm)
            progress.check()
        except progress.Stopped:
            unpublish(pub.path)
            raise
        except Exception as e:  # noqa: BLE001 - the body itself is in; an odd texture must not lose it
            report["look"] = {"parts": [], "notes": [f"its textures were not brought in: {e or type(e).__name__}"]}
    return str(pub.path), report
