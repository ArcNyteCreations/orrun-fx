"""python koa.py OUT WIDTH HEIGHT SAMPLES FRAMES LOOK [raw]: a koa board by a window, one end lifted and let down again.
LOOK 0: light goes into the fibers. 1: the same wood as a painted picture, for comparison. FRAMES: 96, or a list such as 0,24."""
import sys,time,os,pathlib,numpy as np,slangpy as spy; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE.parent/'recipes')]
from orrunrender.slang import renderer as RR; from png import save
U=spy.BufferUsage; BUF=U.shader_resource|U.unordered_access|U.copy_source|U.copy_destination; TOTAL=96
def tone(c,ex=2.2): c=c*ex; m=c.max(-1,keepdims=True); c=c*(1-.12*np.clip(m-1,0,1))+m*.12*np.clip(m-1,0,1); c=c*(1+c/9)/(1+c*.85); return (np.clip(c,0,1)**(1/2.2)*255+.5).astype(np.uint8)
def pose(k):
    """The board's axes and middle: one end is lifted, set down, then the other."""
    t=2*np.pi*k/TOTAL; a=np.radians(2-17*np.cos(t)); b=np.radians(3*np.sin(t)); c=np.radians(8); R=lambda ax,g:(lambda K:np.eye(3)+np.sin(g)*K+(1-np.cos(g))*K@K)(np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]))
    M=R((0,0,1),c)@R((0,1,0),a)@R((1,0,0),b); C=M@np.array([[x,y,z] for x in(-.186,.186) for y in(-.11,.11) for z in(-.0115,.0115)]).T; o=np.zeros(3); o[2]=.0004-C[2].min(); return M,o
class Koa:
    def __init__(s): s.dev=RR.make_device('vulkan'); o=spy.SlangCompilerOptions(); o.include_paths=[HERE]; s.k=s.dev.create_compute_kernel(s.dev.create_slang_session(o).load_program(str(HERE/'koa.slang'),['koa']))
    def draw(s,k,W,H,n,look=0,raw=0.,eye=(.25,-.68,.56),at=(-.01,.0,.052),fov=35.5,**kw):
        M,o=pose(k); e=np.asarray(eye,float); f=np.asarray(at,float)-e; dist=np.linalg.norm(f); f/=dist; r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f); a=np.tan(np.radians(fov)/2); q=lambda v:[*map(float,v),0.]
        v=dict(eye=q(e),fwd=q(f),right=q(r*a),up=q(u*a*H/W),bx=q(M[:,0]),by=q(M[:,1]),bz=q(M[:,2]),bo=q(o),win=q((-1.28,.94,.35)),wu=q((.66,.36,0)),wv=q((0,0,1.25)),w=W,h=H,frame=0,look=look,beta=.15,rough=.36,raw=float(raw),lens=.0035,focus=float(dist),curl=.27,room=.55,pad=0.); v.update(kw)
        film=s.dev.create_buffer(usage=BUF,data=np.zeros(W*H*4,np.float32).view(np.uint8))
        for j in range(n):
            v['frame']=j+k*4096; enc=s.dev.create_command_encoder()
            with enc.begin_compute_pass() as pe: cur=spy.ShaderCursor(pe.bind_pipeline(s.k.pipeline)); cur['view']=v; cur['film']=film; pe.dispatch([(W+7)//8*8,(H+7)//8*8,1])
            s.dev.submit_command_buffer(enc.finish()); s.dev.wait() if j%8==7 or j==n-1 else None
        a=film.to_numpy().view(np.float32).reshape(H,W,4); return a[...,:3]/a[...,3:]
if __name__=='__main__':
    out,W,H,n,fr,look=sys.argv[1],*map(int,sys.argv[2:5]),sys.argv[5],int(sys.argv[6]); raw=float(sys.argv[7]) if len(sys.argv)>7 else 0.; os.makedirs(out,exist_ok=True); K=Koa(); t=time.time()
    for k in(map(int,fr.split(',')) if ',' in fr else range(int(fr))): save(f'{out}/koa{look}{"r" if raw else ""}_{k:03d}.png',tone(K.draw(k,W,H,n,look,raw))); print('KOA',k,round(time.time()-t,1),'s',flush=True)
    os._exit(0)
