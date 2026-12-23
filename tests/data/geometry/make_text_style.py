# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa
"""Blender's answers for the text settings of its text object: python make_text_style.py <rajdhani-latin-500-normal.woff> > text_style.json"""
import json, os, sys
import bpy
font=bpy.data.fonts.load(os.path.abspath(sys.argv[1]))
def run(body, fmt=None, **kw):
    c=bpy.data.curves.new("t","FONT"); c.font=font; c.body=body
    for k,v in kw.items(): setattr(c,k,v)
    for i,d in (fmt or {}).items():
        for k,v in d.items(): setattr(c.body_format[i],k,v)
    o=bpy.data.objects.new("t",c); bpy.context.collection.objects.link(o)
    dg=bpy.context.evaluated_depsgraph_get(); m=o.evaluated_get(dg).to_mesh()
    P=[tuple(v.co) for v in m.vertices]; a=sum(p.area for p in m.polygons)
    lo=[min(p[i] for p in P) for i in range(3)]; hi=[max(p[i] for p in P) for i in range(3)]
    return dict(lo=[round(x,5) for x in lo],hi=[round(x,5) for x in hi],area=round(a,5))
u=lambda n,k:{i:{k:True} for i in range(n)}
out={
"plain":run("Rag"),"shear":run("Rag",shear=0.3),"thicker":run("Rag",offset=0.02),"thinner":run("Rag",offset=-0.01),
"size2 thicker":run("Rag",offset=0.02,size=2.0),
"caps":run("Rag",u(3,"use_small_caps"),small_caps_scale=0.6),
"under":run("Rag",u(3,"use_underline")),"under2":run("Rag",u(3,"use_underline"),underline_position=0.2,underline_height=0.1,size=2.0),
"solid":run("Rag",extrude=0.1),"edge":run("Rag",extrude=0.1,bevel_depth=0.03,bevel_resolution=4),"kern":run("Rag",{0:{"kerning":100.0}}),
}
print(json.dumps(out,indent=0))
