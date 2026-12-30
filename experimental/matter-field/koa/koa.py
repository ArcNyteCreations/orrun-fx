"""python koa.py OUT WIDTH HEIGHT SAMPLES FRAMES LOOK [raw]: a koa board by a window, one end lifted and let down again.
LOOK 0: light goes into the fibers. 1: the same wood as a painted picture, for comparison. 2: the fibers on cards. FRAMES: 96, or a list such as 0,24."""
import sys,time,os,pathlib,numpy as np,slangpy as spy; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE.parent/'recipes')]
from orrunrender.slang import renderer as RR; from png import save
U=spy.BufferUsage; BUF=U.shader_resource|U.unordered_access|U.copy_source|U.copy_destination; TOTAL=96
def tone(c,ex=2.2): c=c*ex; m=c.max(-1,keepdims=True); c=c*(1-.12*np.clip(m-1,0,1))+m*.12*np.clip(m-1,0,1); c=c*(1+c/9)/(1+c*.85); return (np.clip(c,0,1)**(1/2.2)*255+.5).astype(np.uint8)
def pose(k):
    """The board's axes and middle: one end is lifted, set down, then the other."""
    t=2*np.pi*k/TOTAL; a=np.radians(2-17*np.cos(t)); b=np.radians(3*np.sin(t)); c=np.radians(8); R=lambda ax,g:(lambda K:np.eye(3)+np.sin(g)*K+(1-np.cos(g))*K@K)(np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]))
    M=R((0,0,1),c)@R((0,1,0),a)@R((1,0,0),b); C=M@np.array([[x,y,z] for x in(-.186,.186) for y in(-.11,.11) for z in(-.0115,.0115)]).T; o=np.zeros(3); o[2]=.0004-C[2].min(); return M,o
class Koa:
    def __init__(s,cards=False,slots=1<<23):
        s.dev=RR.make_device('vulkan'); o=spy.SlangCompilerOptions(); o.include_paths=[HERE]; ses=s.dev.create_slang_session(o); mod=str(HERE/('koa_cards.slang' if cards else 'koa.slang')); s.k=s.dev.create_compute_kernel(ses.load_program(mod,['koa'])); s.cards=cards; s.made=0; s.fill_s=0.; s.missed=0
        if cards:
            s.f=s.dev.create_compute_kernel(ses.load_program(mod,['fill'])); s.cap=1<<21; s.slots=slots; s.b={n:s.dev.create_buffer(usage=BUF,struct_size=z,size=z*c) for n,z,c in(('keys',4,slots),('cards',32,slots),('asks',32,s.cap),('tally',4,4))}
            e=s.dev.create_command_encoder(); [e.clear_buffer(s.b[n]) for n in('keys','cards','tally')]; s.dev.submit_command_buffer(e.finish())
    def run(s,k,size,**kw):
        enc=s.dev.create_command_encoder()
        with enc.begin_compute_pass() as pe:
            cur=spy.ShaderCursor(pe.bind_pipeline(k.pipeline))
            for n,x in kw.items(): cur[n]=x
            pe.dispatch(size)
        s.dev.submit_command_buffer(enc.finish())
    def table(s,n=0): return dict(mask=s.slots-1,cap=s.cap,count=n,seed=s.made)
    def fill(s,v):
        """Fills the cards asked for since the last time; how many."""
        s.dev.wait(); t=time.perf_counter(); a=s.b['tally'].to_numpy().view(np.uint32); n=min(int(a[0]),s.cap); s.missed+=int(a[2]); s.b['tally'].copy_from_numpy(np.zeros(4,np.uint32).view(np.uint8))
        if n: s.run(s.f,[(n+63)//64*64,1,1],view=v,table=s.table(n),asks=s.b['asks'],cards=s.b['cards']); s.dev.wait(); s.made+=n
        s.fill_s+=time.perf_counter()-t; return n
    def draw(s,k,W,H,n,look=0,raw=0.,eye=(.25,-.68,.56),at=(-.01,.0,.052),fov=35.5,seed=0,**kw):
        M,o=pose(k); e=np.asarray(eye,float); f=np.asarray(at,float)-e; dist=np.linalg.norm(f); f/=dist; r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f); a=np.tan(np.radians(fov)/2); q=lambda v:[*map(float,v),0.]
        v=dict(eye=q(e),fwd=q(f),right=q(r*a),up=q(u*a*H/W),bx=q(M[:,0]),by=q(M[:,1]),bz=q(M[:,2]),bo=q(o),win=q((-1.28,.94,.35)),wu=q((.66,.36,0)),wv=q((0,0,1.25)),w=W,h=H,frame=0,look=look,beta=.15,rough=.36,raw=float(raw),lens=.0035,focus=float(dist),curl=.27,room=.55,pad=0.); v.update(kw)
        film=s.dev.create_buffer(usage=BUF,data=np.zeros(W*H*4,np.float32).view(np.uint8))
        size=[(W+7)//8*8,(H+7)//8*8,1]; kw=dict(film=film) | (dict(table=s.table(),**s.b) if s.cards else {}); s.missed=0
        if s.cards:                                   # a few rounds to fill what this pose shows; they don't count for the picture
            for j in range(12):
                v['frame']=j+(k+500)*4096; s.run(s.k,size,view=v,**kw)
                if s.fill(v)<W*H//400 and j>1: break
            e=s.dev.create_command_encoder(); e.clear_buffer(film); s.dev.submit_command_buffer(e.finish()); s.missed=0
        for j in range(n):
            v['frame']=j+k*4096+seed*1000000; s.run(s.k,size,view=v,**kw)
            if j%8==7 or j==n-1: s.fill(v) if s.cards else s.dev.wait()
        a=film.to_numpy().view(np.float32).reshape(H,W,4); return a[...,:3]/a[...,3:]
if __name__=='__main__':
    out,W,H,n,fr,look=sys.argv[1],*map(int,sys.argv[2:5]),sys.argv[5],int(sys.argv[6]); raw=float(sys.argv[7]) if len(sys.argv)>7 else 0.; os.makedirs(out,exist_ok=True); K=Koa(look==2); t=time.time()
    for k in(map(int,fr.split(',')) if ',' in fr else range(int(fr))): save(f'{out}/koa{look}{"r" if raw else ""}_{k:03d}.png',tone(K.draw(k,W,H,n,look,raw))); print('KOA',k,round(time.time()-t,1),'s',f'| cards {K.made}, filling {K.fill_s:.1f} s, reads without one {K.missed}' if look==2 else '',flush=True)
    os._exit(0)
