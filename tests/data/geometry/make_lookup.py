# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa
"""Makes lookup.npz with Blender 5.3.1 (pip install bpy): python make_lookup.py lookup.npz"""
import sys
from blender_geometry import *
rng = np.random.default_rng(5)
n = 9
xy = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) / (n - 1) * 2 - 1
G = np.column_stack([xy, 0.3 * np.sin(3 * xy[:, 0]) * np.cos(2 * xy[:, 1])]).astype(np.float32)
q = np.arange(n * n).reshape(n, n); Q = np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 4)
uv = (xy[Q.ravel()] * 0.5 + 0.5).astype(np.float32)
P = rng.uniform(-1.3, 1.3, (60, 3)).astype(np.float32)
ids = rng.integers(0, 3, 60).astype(np.int32); val = rng.normal(size=60).astype(np.float32); vec = rng.normal(size=(60, 3)).astype(np.float32)
gval = rng.normal(size=81).astype(np.float32); gid = (np.arange(64) % 2).astype(np.int32)
tgt = mesh("tgt", G, Q, uv=uv, gval=("POINT", gval), gid=("FACE", gid))
pts = mesh("pts", P, [], ids=("POINT", ids), val=("POINT", val), vec=("POINT", vec))
out = dict(G=G, Q=Q, uv=uv, P=P, ids=ids, val=val, vec=vec, gval=gval, gid=gid)
t = T(pts); g = t.obj_geo(tgt); V = "FLOAT_VECTOR"
for e in ("FACES", "EDGES", "POINTS"):
    x = t.n("GeometryNodeProximity", {0: g}, target_element=e); t.store("prox_p_" + e, x.outputs[0], V); t.store("prox_d_" + e, x.outputs[1])
x = t.n("GeometryNodeProximity", {0: g, "Group ID": t.attr("gid", "INT"), "Sample Group ID": t.attr("ids", "INT")}); t.store("proxg_p", x.outputs[0], V); t.store("proxg_ok", x.outputs[2], "BOOLEAN")
r = t.n("GeometryNodeRaycast", {"Target Geometry": g, "Attribute": t.attr("gval"), "Ray Direction": (0.2, 0.1, -1.0), "Ray Length": 1.5})
for a, ty in (("Is Hit", "BOOLEAN"), ("Hit Position", V), ("Hit Normal", V), ("Hit Distance", "FLOAT"), ("Attribute", "FLOAT")): t.store("ray_" + a.split()[-1], t.out(r, a), ty)
for d in ("POINT", "FACE", "CORNER"): t.store("near_" + d, t.n("GeometryNodeSampleNearest", {0: g}, domain=d).outputs[0], "INT")
x = t.n("GeometryNodeSampleNearestSurface", {"Mesh": g, "Value": t.attr("gval")}); t.store("surf", t.out(x, "Value"))
sep = t.n("ShaderNodeVectorMath", {0: t.n("GeometryNodeInputPosition").outputs[0], 1: (0.5, 0.5, 0.0)}, operation="MULTIPLY_ADD"); sep.inputs[2].default_value = (0.5, 0.5, 0)
x = t.n("GeometryNodeSampleUVSurface", {"Mesh": g, "Value": t.attr("gval"), "UV Map": t.attr("uv", V), "Sample UV": sep.outputs[0]}); t.store("uvs", t.out(x, "Value")); t.store("uvs_ok", t.out(x, "Is Valid"), "BOOLEAN")
x = t.n("GeometryNodeSampleIndex", {"Geometry": g, "Value": t.attr("gval"), "Index": t.attr("ids", "INT")}); t.store("at", t.out(x, "Value"))
x = t.n("GeometryNodeIndexOfNearest"); t.store("nn", x.outputs[0], "INT")
x = t.n("GeometryNodeIndexOfNearest", {"Group ID": t.attr("ids", "INT")}); t.store("nng", x.outputs[0], "INT")
for k, a, ty in (("s", "val", "FLOAT"), ("v", "vec", V)):
    x = t.n("GeometryNodeAccumulateField", {"Value": t.attr(a, ty), "Group ID": t.attr("ids", "INT")}, data_type=ty)
    for o in ("Leading", "Trailing", "Total"): t.store(f"acc_{k}_{o}", t.out(x, o), ty)
    x = t.n("GeometryNodeFieldVariance", {"Value": t.attr(a, ty), "Group ID": t.attr("ids", "INT")}, data_type=ty); t.store(f"var_{k}", t.out(x, "Variance"), ty); t.store(f"dev_{k}", t.out(x, "Standard Deviation"), ty)
m = t.n("FunctionNodeCombineTransform", {"Translation": t.attr("vec", V), "Rotation": t.n("FunctionNodeEulerToRotation", {0: t.attr("vec", V)}).outputs[0]})
x = t.n("GeometryNodeAccumulateField", {"Value": m.outputs[0], "Group ID": t.attr("ids", "INT")}, data_type="TRANSFORM")
for o in ("Leading", "Trailing", "Total"): t.store(f"acc_m_{o}", t.out(x, o), "FLOAT4X4")
x = t.n("GeometryNodeClusterByDistance", {"Distance": 0.6}); t.store("clus", x.outputs[0], "INT")
x = t.n("GeometryNodeClusterByConnected", {"Distance": 0.4}); t.store("clus_c", x.outputs[0], "INT")
r = t.run().mesh
for a in r.attributes:
    if a.name not in out and not a.name.startswith(".") and a.name != "position": out[a.name] = get(r, a.name)
t = T(tgt)
x = t.n("GeometryNodeBlurAttribute", {"Value": t.attr("gval"), "Iterations": 5, "Weight": 0.7}); t.store("blur", x.outputs[0])
x = t.n("GeometryNodeBlurAttribute", {"Value": t.attr("gval"), "Iterations": 3, "Weight": 1.0}); t.store("blur_f", x.outputs[0], dom="FACE")
r = t.run().mesh; out["blur"] = get(r, "blur"); out["blur_f"] = get(r, "blur_f")
np.savez_compressed(sys.argv[1], **out)
print({k: v.shape for k, v in out.items()})
