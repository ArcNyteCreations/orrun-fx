# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa
"""Makes volume.npz and blender_ball.vdb with Blender 5.3.1 (pip install bpy): python make_volume.py <folder>"""
import sys
from blender_geometry import *
import os
d=sys.argv[1]
rng=np.random.default_rng(2)
# a closed bumpy cube-ball
import bmesh
bm=bmesh.new(); bmesh.ops.create_icosphere(bm,subdivisions=3,radius=0.8); P=np.array([v.co[:] for v in bm.verts]); F=np.array([[v.index for v in f.verts] for f in bm.faces]); bm.free()
P=P*(1+0.2*np.sin(4*P[:,:1])*np.cos(3*P[:,1:2])); P=P.astype(np.float32)
Q=rng.uniform(-1.1,1.1,(200,3)).astype(np.float32)
ball=mesh("ball",P,F); pts=mesh("pts",Q,[])
out=dict(P=P,F=F,Q=Q); V="FLOAT_VECTOR"
def f(t,k,name,_in,ty="FLOAT",o=0,**kw):
    x=t.n(k,_in,**kw); t.store(name,x.outputs[o],ty); return x
t=T(pts); g=t.obj_geo(ball)
sdf=t.n("GeometryNodeMeshToSDFGrid",{0:g,"Voxel Size":0.1,"Band Width":4}).outputs[0]
den=t.n("GeometryNodeMeshToDensityGrid",{0:g,"Density":2.0,"Voxel Size":0.1,"Gradient Width":0.25}).outputs[0]
for nm,s in (("sdf",sdf),("den",den)):
    f(t,"GeometryNodeSampleGrid",nm+"_at",{"Grid":s})
    gr=t.n("GeometryNodeGridGradient",{0:s}).outputs[0]
    x=t.n("GeometryNodeSampleGrid",{"Grid":gr},data_type="VECTOR"); t.store(nm+"_grad",x.outputs[0],V)
    la=t.n("GeometryNodeGridLaplacian",{0:s}).outputs[0]; f(t,"GeometryNodeSampleGrid",nm+"_lap",{"Grid":la})
r=t.run().mesh
for a in r.attributes:
    if a.name not in ("position",".select_vert"): out[a.name]=get(r,a.name)
np.savez_compressed(d+"/volume.npz",**out)
# files: blosc fog and sdf, vector
o=mesh("host",P,F); t=T(o)
v=t.n("GeometryNodeMeshToVolume",{"Mesh":t.geo,"Density":2.0,"Interior Band Width":0.25})
v.inputs["Resolution Mode"].default_value="Size"; next(s for s in v.inputs if s.name=="Voxel Size").default_value=0.1
t.geo=v.outputs[0]
e=t.run(); vol=e.volume; print(vol, [ (g.name,g.data_type) for g in vol.grids]); print(vol.grids.save(filepath=d+"/blender_ball.vdb"))
print({k:v.shape for k,v in out.items()})
