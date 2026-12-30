"""A corner of a scene for the test: a private file with the field nodes, which shapes to draw and where they stand."""
import json, numpy as np
from orrunfx.core.commands import Engine
from orrunfx.unified import sdf_native as SN
class Corner:
    def __init__(s,path):
        s.D=D=json.load(open(path)); s.e=e=Engine(); e.new_scene(); g=e.scene.graph; g['nodes'].update({n:{'type':t,'params':p,'pos':[0,0]} for n,t,p in D['nodes']}); g['links'].extend({'from':a,'out':b,'to':c,'in':d} for a,b,c,d in D['links'])
        s.names=[n for n,_ in D['shapes']]; s.fine=[f for _,f in D['shapes']]; s.which=[w for w,_ in D['places']]; s.mats=[np.asarray(m,float) for _,m in D['places']]
        s.fields=[e.field(n,frame=0.) for n in s.names]; s.progs=[(SN.compile_model(f),tuple(np.asarray(b,float) for b in f.bounds())) for f in s.fields]
        s.dist=[SN.compiled(f) for f in s.fields]
    def true(s,p,near=.6):
        """The scene's true distance at points (the app's own recipe code), instance by instance."""
        out=np.full(len(p),9.)
        for w,M in zip(s.which,s.mats):
            q=(p-M[:,3])@M[:,:3]; lo,hi=s.progs[w][1]; k=np.linalg.norm(np.maximum(np.maximum(lo-q,q-hi),0),axis=1)
            j=np.flatnonzero(k<out); 
            if len(j): out[j]=np.minimum(out[j],s.dist[w](q[j]))
        return out
