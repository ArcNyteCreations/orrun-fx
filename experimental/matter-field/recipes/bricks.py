"""The same corner as today's bricks, two ways: ``App`` is the film renderer's own ray query (sharp-edge records and all), ``Tuned`` is
race.slang's brick walk with a tight box round each brick's surface and a quicker last step."""
import numpy as np, slangpy as spy
from orrunrender.slang import renderer as RR
from recipes import HERE, BUF
UP=HERE.parent
def tight(st):
    """Boxes round the cells that hold surface, and every brick's 9x9x9 corners."""
    L=st.levels[0]; h=float(st.cell); ap=np.asarray(st.apron(0)).reshape(-1,729); lo=np.asarray(st.origin)+L.coord*8.*h; q=ap.reshape(-1,9,9,9)<127.5; al=q[:,:8,:8,:8].copy(); an=al.copy()
    for k in(0,1):
        for j in(0,1):
            for i in(0,1): c=q[:,k:8+k,j:8+j,i:8+i]; al&=c; an|=c
    on=an&~al; keep=on.any((1,2,3)); A=lo.copy(); B=lo+8*h
    for ax,o in((0,(1,2)),(1,(1,3)),(2,(2,3))): m=on.any(o); a=m.argmax(1); b=8-m[:,::-1].argmax(1); A[:,ax]=lo[:,ax]+a*h-1e-6; B[:,ax]=lo[:,ax]+b*h+1e-6
    return ap[keep],lo[keep],A[keep],B[keep],h
class Tuned:
    def __init__(s,dev,stores,which,mats):
        s.dev=dev; s.blas=[];s.keep=[]; T=[tight(st) for st in stores]; n=np.cumsum([0]+[len(t[1]) for t in T]); s.n=int(n[-1])
        for t in T: a,k=RR._aabb_blas(dev,t[2],t[3]); s.blas.append(a); s.keep.append(k)
        s.tlas,s.k2=RR._tlas(dev,[s.blas[w] for w in which],mats); sh=np.zeros((len(T),4),np.uint32); sh[:,0]=n[:-1]; sh[:,3]=np.array([1/t[4] for t in T],np.float32).view(np.uint32); ap=np.concatenate([t[0].reshape(-1) for t in T]); lo=np.concatenate([t[1] for t in T])
        f=lambda a:dev.create_buffer(usage=BUF,data=np.ascontiguousarray(a).reshape(-1).view(np.uint8)); s.b=dict(shapes=f(sh),inst_shape=f(np.asarray(which,np.uint32)),boxes=f(np.concatenate([np.c_[t[2],t[3]] for t in T]).astype(np.float32)),apron=f(np.concatenate([ap,np.zeros(8-len(ap)%4,np.uint8)])),blo=f(np.c_[lo,0*lo[:,:1]].astype(np.float32)))
        s.bytes=len(ap)+16*len(lo); o=spy.SlangCompilerOptions(); o.include_paths=[UP]; o.defines={'SIDE':'0','FAST':'1','COUNT':'0'}; s.kernel=dev.create_compute_kernel(dev.create_slang_session(o).load_program(str(UP/'race.slang'),['main']))
    def bind(s,cur,o,d,hit,n,shadow):
        cur['par']=dict(nrays=n,shadow=shadow,loops=1,offset=0); cur['tlas']=s.tlas; cur['ro']=o; cur['rd']=d; cur['hit']=hit
        for k,v in s.b.items():
            if cur.find_field(k).is_valid(): cur[k]=v
    wide=1024; tile=1024
class App:
    def __init__(s,dev,stores,which,mats):
        from orrunrender.scene import FieldInstance; from orrunrender.slang.probe import Probe; from orrunfx.render.orrun import brickset_from_store
        B=[brickset_from_store(t) for t in stores]; s.p=Probe([FieldInstance(f'f{i}',B[w],np.asarray(m)[:3]) for i,(w,m) in enumerate(zip(which,mats))]); s.dev=s.p.r.dev; s.kernel=s.p.kernel; s.bytes=0; s.inst=None
    def bind(s,cur,o,d,hit,n,shadow):
        if s.inst is None or s.nn!=n: s.nn=n; s.inst=s.dev.create_buffer(usage=RR.BUF,data=np.zeros((n,2),np.int32).view(np.uint8))
        cur['R']=s.p.r.res; cur['g_probe']=dict(n=n,tmin=0.,tmax=1e30,shadow=shadow)
        for k,v in dict(o=o,d=d,hit=hit,inst=s.inst).items(): cur['P'][k]=v
    wide=4096; tile=64
