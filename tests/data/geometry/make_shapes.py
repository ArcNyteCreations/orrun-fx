# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa
"""Makes shapes.npz with Blender 5.3.1 (pip install bpy): python make_shapes.py shapes.npz"""
import sys
from blender_geometry import *

V = "FLOAT_VECTOR"
rng = np.random.default_rng(11)
n = 8
xy = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) / (n - 1) * 2 - 1
G = np.column_stack([xy, 0.4 * np.sin(3 * xy[:, 0]) * np.cos(2 * xy[:, 1])]).astype(np.float32)
q = np.arange(n * n).reshape(n, n)
Q = np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 4)
uv = (xy[Q.ravel()] @ np.array([[0.4, 0.2], [-0.1, 0.45]]) + 0.5).astype(np.float32)
P = rng.uniform(-1, 1, (80, 3)).astype(np.float32)
cost = rng.uniform(0.2, 3, n * n).astype(np.float32)
end = np.zeros(n * n, np.int32); end[[0, 37]] = 1
line = np.array([[0, 0, 0], [1, 0, 0], [1.2, 1, 0.3], [0.5, 1.5, 1], [0.4, 0.2, 1.4], [0, 1, 2]], np.float32)
out = dict(G=G, Q=Q, uv=uv, P=P, cost=cost, end=end, line=line)
new = lambda name, p, f, **k: mesh(name + str(rng.integers(1 << 30)), p, f, **k)


def fin(t, keys, dom="mesh"):
    e = t.run()
    m = getattr(e, dom)
    return m, {k: get(m, k) for k in keys}


t = T(new("g", G, Q, uv=uv, cost=("POINT", cost), end=("POINT", end)))
x = t.n("GeometryNodeInputShortestEdgePaths", {"End Vertex": t.attr("end", "INT")})
t.store("next", x.outputs[0], "INT"); t.store("total", x.outputs[1])
sel = t.n("GeometryNodeEdgePathsToSelection", {"Start Vertices": t.n("FunctionNodeCompare", {"A": t.n("GeometryNodeInputIndex").outputs[0], "B": 63}, data_type="INT", operation="EQUAL").outputs[0], "Next Vertex Index": x.outputs[0]})
t.store("onway", sel.outputs[0], "BOOLEAN")
t.store("tangent", t.n("GeometryNodeUVTangent", {"UV": t.attr("uv", V)}).outputs[0], V, "CORNER")
out.update(fin(t, ["next", "total", "onway", "tangent"])[1])

t = T(new("p", P, []))
t.geo = t.n("GeometryNodeConvexHull", {0: t.geo}).outputs[0]
m = fin(t, [])[0]
out["hull_volume"] = sum(np.dot(m.vertices[a].co, np.cross(m.vertices[b].co, m.vertices[c].co)) for a, b, c in ([tr.vertices for tr in (m.calc_loop_triangles(), m.loop_triangles)[1]])) / 6
out["hull_points"] = len(m.vertices)

t = T(new("m", np.concatenate([P, P + 0.004]), []))
t.geo = t.n("GeometryNodeMergeByDistance", {"Geometry": t.geo, "Distance": 0.35}).outputs[0]
out["joined"] = get(fin(t, [])[0], "position")

t = T(new("g2", G, Q))
t.geo = t.n("GeometryNodeMergeByDistance", {"Geometry": t.geo, "Distance": 0.3}).outputs[0]
m = fin(t, [])[0]
out["joined_mesh"] = get(m, "position"); out["joined_faces"] = np.array(sorted(len(f.vertices) for f in m.polygons))


def curve(fill=None, loop=False, **k):
    """The line as a curve with a change made to it; its points, tangents and normals."""
    p = line[:5] if loop else line
    t = T(new("l", p, [], edges=[(i, i + 1) for i in range(len(p) - 1)] + ([(len(p) - 1, 0)] if loop else [])))
    t.geo = t.n("GeometryNodeMeshToCurve", {0: t.geo}).outputs[0]
    if fill:
        fill(t)
    t.store("T", t.n("GeometryNodeInputTangent").outputs[0], V); t.store("N", t.n("GeometryNodeInputNormal").outputs[0], V)
    c, got = fin(t, ["T", "N", "position"], "curves")
    return got["position"], got["T"], got["N"]


def normal(mode, tilt=0.0):
    def f(t):
        x = t.n("GeometryNodeSetCurveNormal", {"Curve": t.geo}); x.inputs["Mode"].default_value = mode; t.geo = x.outputs[0]
        if tilt: t.geo = t.n("GeometryNodeSetCurveTilt", {0: t.geo, "Tilt": tilt}).outputs[0]
    return f


def fil(limit, r):
    def f(t):
        x = t.n("GeometryNodeFilletCurve", {"Curve": t.geo, "Radius": r, "Limit Radius": limit}); x.inputs["Mode"].default_value = "Poly"
        x.inputs["Count"].default_value = 4; t.geo = x.outputs[0]
    return f


for name, loop in (("open", False), ("loop", True)):
    for mode in ("Minimum Twist", "Z Up"):
        out[f"n_{name}_{mode[0]}_P"], out[f"n_{name}_{mode[0]}_T"], out[f"n_{name}_{mode[0]}_N"] = curve(normal(mode, 0.3 if mode[0] == "M" else 0), loop)
    out[f"fillet_{name}"] = curve(fil(False, 0.15), loop)[0]
    out[f"fillet_{name}_limit"] = curve(fil(True, 5.0), loop)[0]

src = new("l", line, [], edges=[(i, i + 1) for i in range(5)])
t = T(new("s", np.column_stack([np.linspace(0, 1, 13), np.zeros(13), np.zeros(13)]), []))
c = t.n("GeometryNodeMeshToCurve", {0: t.obj_geo(src)}).outputs[0]
x = t.n("ShaderNodeSeparateXYZ", {0: t.n("GeometryNodeInputPosition").outputs[0]})
s = t.n("GeometryNodeSampleCurve", {"Curves": c, "Factor": x.outputs[0]})
for k in ("Position", "Tangent", "Normal"): t.store("curve_" + k, t.out(s, k), V)
out.update(fin(t, ["curve_Position", "curve_Tangent", "curve_Normal"])[1])
np.savez_compressed(sys.argv[1], **out)
print({k: np.shape(v) for k, v in out.items()})
