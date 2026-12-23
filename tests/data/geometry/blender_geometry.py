# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa
"""Blender geometry nodes on known geometry, headless: run(build, meshes) -> attributes of the result."""
import bpy, numpy as np

def mesh(name, P, polys, edges=(), uv=None, **at):
    m = bpy.data.meshes.new(name); m.from_pydata([tuple(p) for p in P], [tuple(int(i) for i in e) for e in edges], [tuple(int(i) for i in q) for q in polys]); m.update()
    if uv is not None:
        l = m.uv_layers.new(name="uv"); l.data.foreach_set("uv", np.asarray(uv, np.float32)[:, :2].ravel())
    for k, (dom, a) in at.items():
        a = np.asarray(a); t = "INT" if a.dtype.kind == "i" else "FLOAT" if a.ndim == 1 else "FLOAT_VECTOR"
        x = m.attributes.new(k, t, dom); x.data.foreach_set("vector" if t == "FLOAT_VECTOR" else "value", a.ravel())
    o = bpy.data.objects.new(name, m); bpy.context.scene.collection.objects.link(o); return o

class T:
    def __init__(s, obj):
        s.t = bpy.data.node_groups.new("t", "GeometryNodeTree"); s.obj = obj
        s.t.interface.new_socket("G", in_out="INPUT", socket_type="NodeSocketGeometry"); s.t.interface.new_socket("G", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        s.i = s.t.nodes.new("NodeGroupInput"); s.o = s.t.nodes.new("NodeGroupOutput"); s.geo = s.i.outputs[0]
    def n(s, k, _in=None, **props):
        x = s.t.nodes.new(k)
        for a, v in props.items(): setattr(x, a, v)
        for a, v in (_in or {}).items():
            sock = next(q for q in x.inputs if q.enabled and q.name == a) if isinstance(a, str) else x.inputs[a]
            if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
            else: sock.default_value = v
        return x
    def out(s, x, name): return next(q for q in x.outputs if q.enabled and q.name == name)
    def attr(s, name, t="FLOAT"): x = s.n("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=t); return s.out(x, "Attribute")
    def obj_geo(s, o): return s.out(s.n("GeometryNodeObjectInfo", {"Object": o}), "Geometry")
    def store(s, name, v, t="FLOAT", dom="POINT"): s.geo = s.n("GeometryNodeStoreNamedAttribute", {"Geometry": s.geo, "Name": name, "Value": v}, data_type=t, domain=dom).outputs[0]
    def run(s):
        s.t.links.new(s.geo, s.o.inputs[0]); md = s.obj.modifiers.new("n", "NODES"); md.node_group = s.t
        dg = bpy.context.evaluated_depsgraph_get(); dg.update(); g = s.obj.evaluated_get(dg).evaluated_geometry(); s.keep = g; return g
def get(d, name, k=None):
    a = d.attributes[name]; n = len(a.data)
    f = {"FLOAT": ("value", 1, np.float32), "INT": ("value", 1, np.int32), "BOOLEAN": ("value", 1, bool), "FLOAT_VECTOR": ("vector", 3, np.float32), "FLOAT4X4": ("value", 16, np.float32), "QUATERNION": ("value", 4, np.float32), "FLOAT_COLOR": ("color", 4, np.float32), "FLOAT2": ("vector", 2, np.float32)}[a.data_type]
    x = np.empty(n * f[1], f[2]); a.data.foreach_get(f[0], x); return x.reshape(n, -1) if f[1] > 1 else x
