"""Bent and twisted shapes: the cells and their words stay, only their boxes are bent and the tree is made again."""
import time, numpy as np, slangpy as spy
from orrunrender.slang import renderer as RR
from recipes import Recipes, HERE
def pack(o,u,v,L,bend,twist): return np.array([*o,L,*u,bend,*v,twist,0,0,0,0],np.float32)
def unwarp(k,x):
    """numpy, 64 bit: bent to rest, and the most a step is stretched there."""
    k=np.asarray(k,float); o,L,U,A,V,T=k[:3],k[3],k[4:7],k[7],k[8:11],k[11]; W=np.cross(U,V); r=x-o; l0,l1,z=r@U,r@V,r@W; s,y=l0.copy(),l1.copy(); most=np.ones(len(x))
    if abs(A)>1e-6:
        R=L/A; sg=np.sign(A); f=np.arctan2(sg*l0,sg*(R-l1)); c=np.clip(f*R,0,L); g=c/R; C,S=np.cos(g),np.sin(g); m=(f*R>0)&(f*R<L); d=np.hypot(l0,R-l1); hx,hy=l0-R*S,l1-R+R*C; s=np.where(m,c,c+hx*C+hy*S); y=np.where(m,R-sg*d,-hx*S+hy*C); most=np.where(m,np.maximum(1,abs(R)/np.maximum(d,1e-9)),1)
    a=T/L*np.clip(s,0,L); C,S=np.cos(a),np.sin(a); y,z=C*y+S*z,-S*y+C*z; most=most*np.where((s>0)&(s<L),1+abs(T/L)*np.hypot(y,z),1)
    return o+s[:,None]*U+y[:,None]*V+z[:,None]*W,most
class Bent(Recipes):
    def setup(s,which,warps):
        """Each shape once, every one with its own bend."""
        for n,f,d in(('bend','bend',{}),('btrace','trace',{'BEND':'1'}),('bcount','trace',{'BEND':'1','COUNT':'1'})):
            o=spy.SlangCompilerOptions(); o.include_paths=[HERE]; o.defines=d; s.K[n]=s.dev.create_compute_kernel(s.dev.create_slang_session(o).load_program(str(HERE/f'{f}.slang'),['main']))
        s.which=which; n=[s.size[w][0] for w in which]; s.bf=np.cumsum([0]+n); s.bboxes=s.buf(None,int(s.bf[-1])*24); s.bfirst=s.buf(s.bf[:-1].astype(np.uint32)); s.cell0=s.buf(np.asarray([s.first[w] for w in which],np.uint32)); s.pose(warps)
    def pose(s,warps):
        """New bends for every shape. Times in ms: boxes, trees."""
        dev=s.dev; t0=time.perf_counter(); s.warps=s.buf(np.stack(warps)); enc=dev.create_command_encoder(); tmp=[]
        for j,(w,k) in enumerate(zip(s.which,warps)):
            nc=s.size[w][0]; curve=abs(k[7])/k[3]*2+(k[11]/k[3])**2*1.5+abs(k[11]/k[3])*2; b=s.buf(None,nc*24); tmp.append(b)
            with enc.begin_compute_pass() as pe:
                cur=spy.ShaderCursor(pe.bind_pipeline(s.K['bend'].pipeline)); cur['arg']=dict(cells=nc,first=s.first[w],curve=float(curve),pad=0); cur['boxes']=s.boxes; cur['outb']=b
                cur['w']=dict(o=k[:4].tolist(),u=k[4:8].tolist(),v=k[8:12].tolist(),k=k[12:].tolist()); pe.dispatch([min(nc,65536)] +[(nc+65535)//65536,1])
            enc.copy_buffer(s.bboxes,int(s.bf[j])*24,b,0,nc*24)
        dev.submit_command_buffer(enc.finish()); dev.wait(); t1=time.perf_counter(); s.bb=[]
        for j,b in enumerate(tmp):
            g=spy.AccelerationStructureBuildInputProceduralPrimitives(); g.aabb_buffers=[spy.BufferOffsetPair(b)]; g.aabb_stride=24; g.primitive_count=int(s.bf[j+1]-s.bf[j]); g.flags=spy.AccelerationStructureGeometryFlags.opaque; d=spy.AccelerationStructureBuildDesc(); d.inputs=[g]; d.flags=spy.AccelerationStructureBuildFlags.prefer_fast_trace; s.bb.append(RR._build(dev,d,spy.AccelerationStructureKind.bottom_level))
        s.tlas,s.k2=RR._tlas(dev,s.bb,[np.eye(4)[:3]]*len(tmp)); dev.wait(); s.tmp=tmp; return [(t1-t0)*1e3,(time.perf_counter()-t1)*1e3]
    def res(s): return {**super().res(),**(dict(bboxes=s.bboxes,bfirst=s.bfirst,warps=s.warps) if hasattr(s,'warps') else {})}
    def trace(s,o,d,shadow=0,count=False):
        if hasattr(s,'warps'): keep=s.K['trace'],s.K['count']; s.K['trace'],s.K['count']=s.K['btrace'],s.K['bcount']
        try: return super().trace(o,d,shadow,count)
        finally:
            if hasattr(s,'warps'): s.K['trace'],s.K['count']=keep
    @property
    def kernel(s): return s.K['btrace' if hasattr(s,'warps') else 'trace']
