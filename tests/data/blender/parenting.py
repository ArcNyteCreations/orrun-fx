# SPDX-License-Identifier: GPL-3.0-or-later
# Blender's own answers: parent chains with keep transform, uneven scale, bone, no inverse
import bpy, json, sys, math
from mathutils import Matrix
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
def ob(n,l,r,s):
    o=bpy.data.objects.new(n,None); sc.collection.objects.link(o)
    o.rotation_mode='XYZ'; o.location=l; o.rotation_euler=[math.radians(a) for a in r]; o.scale=s
    return o
a=ob('a',(1,2,3),(20,-35,50),(1,1,1)); b=ob('b',(-1,.5,2),(10,70,-20),(2,2,2)); c=ob('c',(.3,.2,.1),(5,15,25),(1,1,1)); d=ob('d',(2,0,0),(0,0,40),(1,1,1))
def upd(): bpy.context.view_layer.update()
upd()
def par(ch,p,keep=True):
    ch.parent=p; ch.matrix_parent_inverse=p.matrix_world.inverted() if keep else Matrix(); upd()
par(b,a); par(c,b); par(d,b,False)
out={}
def snap(t): out[t]={o.name:[list(r) for r in o.matrix_world] for o in (a,b,c,d)}
snap('attached')
a.location=(4,-1,0); a.rotation_euler=[math.radians(x) for x in (0,30,110)]; upd(); snap('parent moved')
b.scale=(1,3,.5); upd(); snap('uneven')
json.dump(out,open(sys.argv[-1],'w'))
