# SPDX-License-Identifier: GPL-3.0-or-later
"""Check a character package and return structured issues.

Agents and people get the same list: a stable ``code``, a severity, the prim path
and a sentence. An empty list of errors means the package follows the spec.
"""

from __future__ import annotations

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel

from orrunfx.character.core import conventions as C
from orrunfx.character.core.anatomy import PROFILES
from orrunfx.character.core.issues import Issue
from orrunfx.character.core.package import read_sheet
from orrunfx.character.core.skeleton import anny_joint_names


def validate_stage(stage: Usd.Stage) -> list[Issue]:
    out: list[Issue] = []

    def err(code, path, msg):
        out.append(Issue(code, "error", str(path), msg))

    def warn(code, path, msg):
        out.append(Issue(code, "warning", str(path), msg))

    if UsdGeom.GetStageMetersPerUnit(stage) != C.METERS_PER_UNIT:
        err("units", "/", f"metersPerUnit is {UsdGeom.GetStageMetersPerUnit(stage)}, must be 1")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        err("up_axis", "/", f"upAxis is {UsdGeom.GetStageUpAxis(stage)}, must be Z")
    root = stage.GetDefaultPrim()
    if not root:
        err("no_default_prim", "/", "the package has no defaultPrim")
        return out
    rp = root.GetPath()
    if not root.IsA(UsdSkel.Root):
        err("root_type", rp, "the default prim must be a SkelRoot")
    fmt = root.GetAttribute(f"{C.NS}:format")
    if not fmt or fmt.Get() != C.FORMAT:
        err("format", rp, f"missing {C.NS}:format = {C.FORMAT!r}")
    fv = root.GetAttribute(f"{C.NS}:formatVersion")
    if fv and fv.Get() not in C.READABLE_FORMAT_VERSIONS:
        warn("format_version", rp, f"format version {fv.Get()!r} is newer than this reader ({C.FORMAT_VERSION})")

    body_prim = stage.GetPrimAtPath(rp.AppendPath(f"{C.GEO}/{C.BODY}"))
    if not body_prim or not body_prim.IsA(UsdGeom.Mesh):
        err("no_body", rp, f"missing mesh {C.GEO}/{C.BODY}")
        return out
    body = UsdGeom.Mesh(body_prim)
    points = np.asarray(body.GetPointsAttr().Get() or [], np.float64)
    if len(points) == 0 or not np.isfinite(points).all():
        err("body_points", body_prim.GetPath(), "body has no points or non-finite points")
        return out
    counts = np.asarray(body.GetFaceVertexCountsAttr().Get() or [])
    idx = np.asarray(body.GetFaceVertexIndicesAttr().Get() or [])
    if counts.sum() != len(idx) or (len(idx) and (idx.min() < 0 or idx.max() >= len(points))):
        err("body_topology", body_prim.GetPath(), "face counts and indices do not describe a valid mesh")
    if points[:, 2].min() < -0.02:
        warn("below_floor", body_prim.GetPath(), "body goes below Z = 0; rest pose should stand on the floor")

    proxy = stage.GetPrimAtPath(rp.AppendPath(f"{C.GEO}/{C.BODY}{C.PROXY_SUFFIX}"))
    if not proxy or not proxy.GetAttribute(f"{C.IO}:collider").Get():
        warn("no_proxy", rp, f"no {C.BODY}{C.PROXY_SUFFIX} tagged {C.IO}:collider; Orrun FX cannot collide with it")

    # skeleton and skinning
    skel_prim = stage.GetPrimAtPath(rp.AppendPath(C.SKEL))
    joints: list[str] = []
    names: list[str] = []
    if not skel_prim or not skel_prim.IsA(UsdSkel.Skeleton):
        err("no_skeleton", rp, f"missing Skeleton {C.SKEL}")
    else:
        skel = UsdSkel.Skeleton(skel_prim)
        joints = list(skel.GetJointsAttr().Get() or [])
        ok, why = UsdSkel.Topology(joints).Validate()
        if not ok:
            err("skeleton_topology", skel_prim.GetPath(), why)
        names = list(skel_prim.GetAttribute(f"{C.IO}:jointNames").Get() or [])
        if len(names) != len(joints):
            err("joint_names", skel_prim.GetPath(), f"{C.IO}:jointNames must list one name per joint")
        model = root.GetAttribute(C.BODY_MODEL).Get()
        if model not in C.BODY_MODELS:
            err("body_model", rp, f"{C.BODY_MODEL} must be one of {', '.join(C.BODY_MODELS)}")
        reference = set(anny_joint_names()) if model == "anny" else None
        unknown = [n for n in names if reference is not None and n not in reference]
        if unknown:
            warn(
                "non_anny_joints",
                skel_prim.GetPath(),
                f"{len(unknown)} joints are not Anny joints (fine for creatures): {', '.join(unknown[:5])}",
            )
        for attr in ("bindTransforms", "restTransforms"):
            v = skel_prim.GetAttribute(attr).Get()
            if v is None or len(v) != len(joints):
                err("skeleton_transforms", skel_prim.GetPath(), f"{attr} must have one matrix per joint")
        binding = UsdSkel.BindingAPI(body_prim)
        ji, jw = binding.GetJointIndicesPrimvar(), binding.GetJointWeightsPrimvar()
        if ji and ji.Get() is not None:
            k = ji.GetElementSize()
            ind = np.asarray(ji.Get()).reshape(-1, k)
            wts = np.asarray(jw.Get()).reshape(-1, k)
            if k > C.MAX_INFLUENCES:
                err("too_many_influences", body_prim.GetPath(), f"{k} influences, at most {C.MAX_INFLUENCES}")
            if len(ind) != len(points) or wts.shape != ind.shape:
                err("skin_size", body_prim.GetPath(), "skin weights must have one row per body point")
            else:
                if ind.min() < 0 or ind.max() >= len(joints):
                    err("skin_index", body_prim.GetPath(), "joint index out of range")
                bad = np.abs(wts.sum(1) - 1) > 1e-3
                if bad.any():
                    err("skin_weights", body_prim.GetPath(), f"{int(bad.sum())} points have weights not summing to 1")
        else:
            warn("unskinned", body_prim.GetPath(), "body has no skin weights")

    # anatomy
    jset = set(names)
    muscles = stage.GetPrimAtPath(rp.AppendPath(f"{C.ANATOMY}/{C.MUSCLES}"))
    if muscles:
        path_to_name = dict(zip(joints, names, strict=False))
        for m in muscles.GetChildren():
            a = f"{C.NS}:muscle"
            o, i = m.GetAttribute(f"{a}:origin").Get(), m.GetAttribute(f"{a}:insertion").Get()
            for end, j in (("origin", o), ("insertion", i)):
                if j not in path_to_name:
                    err("muscle_joint", m.GetPath(), f"{end} {j!r} is not a joint of the skeleton")
            if o == i:
                err("muscle_span", m.GetPath(), "origin and insertion are on the same joint, so it moves nothing")
            prof = m.GetAttribute(f"{a}:profile").Get()
            if prof not in PROFILES:
                err("muscle_profile", m.GetPath(), f"unknown profile {prof!r}")
            radii = np.asarray(m.GetAttribute(f"{a}:radii").Get() or [])
            if len(radii) == 0 or (radii <= 0).any():
                err("muscle_radii", m.GetPath(), "radii must be positive")
            vol = m.GetAttribute(f"{a}:restVolume").Get()
            if vol is None or not vol > 0:
                err("muscle_volume", m.GetPath(), "restVolume must be positive")
    elif jset:
        warn("no_muscles", rp, "no muscles; the body will deform by skinning only")
    fat = body_prim.GetAttribute(C.FAT_THICKNESS).Get()
    if fat is not None:
        fat = np.asarray(fat)
        if len(fat) != len(points) or (fat < 0).any():
            err("fat_thickness", body_prim.GetPath(), "fat thickness must be one non-negative value per point")

    # anatomy rules (structural for every body, population data for humans)
    if not any(i.severity == "error" for i in out):
        from orrunfx.character.core.anatomy_rules import check_character
        from orrunfx.character.core.package import read_character

        try:
            ch = read_character(stage)
        except Exception as e:  # malformed anatomy that the checks above did not catch
            err("anatomy_unreadable", rp, f"cannot read the anatomy: {e}")
        else:
            out.extend(check_character(ch))

    # the skin sheet
    if stage.GetPrimAtPath(rp.AppendPath(f"{C.GEO}/{C.SKIN_SHEET}")):
        _check_sheet(stage, rp, err)
    return out


def _check_sheet(stage, rp, err):
    """Unit normals, edges between two existing particles, weights that sum to 1."""
    path = rp.AppendPath(f"{C.GEO}/{C.SKIN_SHEET}")
    sheet = read_sheet(stage)
    n = len(sheet)
    if len(sheet.rest_normals) != n or (np.abs(np.linalg.norm(sheet.rest_normals, axis=1) - 1) > 1e-3).any():
        err("sheet_normals", path, "every sheet particle needs a unit rest normal")
    e = sheet.edges
    if len(e) == 0:
        err("sheet_edges", path, "the skin sheet has no edges")
    elif e.min() < 0 or e.max() >= n or (e[:, 0] == e[:, 1]).any():
        err("sheet_edges", path, "sheet edges must join two different, existing particles")
    if (np.abs(sheet.joint_weights.sum(1) - 1) > 1e-3).any():
        err("sheet_weights", path, "sheet anchor skin weights must sum to 1")
    if sheet.fat_depth is not None and len(sheet.fat_depth) != n:
        err("sheet_fat_depth", path, "fatDepth needs one value per particle")


def validate_path(path) -> list[Issue]:
    try:
        stage = Usd.Stage.Open(str(path))
    except Exception:
        stage = None
    if stage is None:
        return [Issue("open_failed", "error", "/", f"cannot open {path}")]
    return validate_stage(stage)
