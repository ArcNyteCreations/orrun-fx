# SPDX-License-Identifier: GPL-3.0-or-later
"""Write tests/data/motion/biped_walk.usda: the BVH walk as UsdSkel (Y up, centimetres), as other tools write one.

    python tests/data/motion/make_usd_walk.py tests/data/motion/biped_walk.bvh tests/data/motion/biped_walk.usda
"""
import sys, numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel
from orrunfx.character.core.rig.bvh import Y_UP, read_bvh
from orrunfx.character.core.skeleton import joint_paths
clip = read_bvh(open(sys.argv[1]).read())
R, t = clip.world()
M = Y_UP.T
R = np.einsum("ab,fjbc,cd->fjad", M, R, M.T); t = 100.0 * np.einsum("ab,fjb->fja", M, t)
par = np.asarray(clip.parents); paths = joint_paths(list(clip.names), list(clip.parents))
def local(Rf, tf):
    out = []
    for j, p in enumerate(par):
        Rl, tl = (Rf[j], tf[j]) if p < 0 else (Rf[p].T @ Rf[j], Rf[p].T @ (tf[j] - tf[p]))
        m = np.eye(4); m[:3, :3], m[3, :3] = Rl.T, tl
        out.append(Gf.Matrix4d(m.tolist()))
    return out
rest_t = 100.0 * (clip.rest() @ M.T)
F = len(R); fps = round(clip.fps)
stage = Usd.Stage.CreateNew(sys.argv[2])
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y); UsdGeom.SetStageMetersPerUnit(stage, 0.01)
stage.SetTimeCodesPerSecond(fps); stage.SetFramesPerSecond(fps); stage.SetStartTimeCode(1); stage.SetEndTimeCode(F)
stage.SetMetadata("comment", "Orrun FX test clip: our own biped walk (tests/data/motion/biped_walk.bvh) as UsdSkel, Y up, cm")
UsdSkel.Root.Define(stage, "/Walker")
skel = UsdSkel.Skeleton.Define(stage, "/Walker/Skel")
skel.CreateJointsAttr(paths)
skel.CreateRestTransformsAttr(local(np.broadcast_to(np.eye(3), (len(par), 3, 3)), rest_t))
bw = []
for j in range(len(par)):
    m = np.eye(4); m[3, :3] = rest_t[j]; bw.append(Gf.Matrix4d(m.tolist()))
skel.CreateBindTransformsAttr(bw)
anim = UsdSkel.Animation.Define(stage, "/Walker/Skel/Anim"); anim.CreateJointsAttr(paths)
for f in range(F):
    anim.SetTransforms(local(R[f], t[f]), Usd.TimeCode(f + 1))
UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([Sdf.Path("/Walker/Skel/Anim")])
stage.GetRootLayer().Save()
