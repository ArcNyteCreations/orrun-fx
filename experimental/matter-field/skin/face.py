"""python face.py OUT WIDTH HEIGHT SAMPLES FRAMES LOOK SCAN: a face by one soft light, turning slowly from side to side.
LOOK 0: light goes into the skin and comes back out. 1: the same face as a painted picture, for comparison. FRAMES: 97 (one sweep; the clip plays it forth and back), or a list such as 0,24.
SCAN: the folder of 3D Scan Store's free head (its own licence; not in this repo)."""
import sys,time,os,pathlib,numpy as np,slangpy as spy; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE.parent/'recipes'),str(HERE.parents[1]/'orrun-render'/'tools'/'slang')]
from orrunrender.slang import renderer as RR,film as FM; from png import save; from PIL import Image; from head_check import _read_obj,loop_subdivide,vertex_normals
Image.MAX_IMAGE_PIXELS=None; U=spy.BufferUsage; BUF=U.shader_resource|U.unordered_access|U.copy_source|U.copy_destination; TOTAL=97
def tone(c,ex=1.): c=np.maximum(c*ex,0); x=c/(1+np.maximum(c.max(-1,keepdims=True)-.6,0)*.55); x=np.clip(x,0,1); return (np.where(x<.0031308,x*12.92,1.055*x**(1/2.4)-.055)*255+.5).astype(np.uint8)
def part(p,levels):
    P,UV,F=_read_obj(p); c=F.reshape(-1,2)
    if c[0,1]<0: T=F[:,:,0]; uv=np.zeros((len(P),2))
    else: key,inv=np.unique(c,axis=0,return_inverse=True); P=P[key[:,0]]; uv=UV[key[:,1]]*[1,-1]+[0,1]; T=inv.reshape(-1,3)
    for _ in range(levels): P,T,uv=loop_subdivide(P,T,uv)
    return np.c_[P,uv[:,0],vertex_normals(P,T),uv[:,1]].astype(np.float32),T.astype(np.uint32)
def turn(k): return -np.radians(42)*np.cos(np.pi*k/(TOTAL-1))      # one sweep, slow at both ends
class Face:
    def __init__(s,scan,tex=4096,etex=2048):
        scan=pathlib.Path(scan); O=scan/'OBJ'; J=scan/'Textures'/'JPG'; s.dev=RR.make_device('vulkan'); o=spy.SlangCompilerOptions(); o.include_paths=[HERE]; s.k=s.dev.create_compute_kernel(s.dev.create_slang_session(o).load_program(str(HERE/'skin.slang'),['skin']))
        groups=[(['Head.obj'],2),(['Realtime Eyeball Left.obj','Realtime Eyeball Right.obj'],1),(['Brows.obj','Lashes.obj'],0),(['Lens Left.obj','Lens Right.obj','Eye Wet.obj'],1)]; V,T,s.first,nv,nt,B=[],[],[],0,0,[]; s.keep=[]
        for names,lv in groups:
            v,t,n=[],[],0
            for x in names: a,b=part(O/x,lv); v.append(a); t.append(b+n); n+=len(a)
            v,t=np.concatenate(v),np.concatenate(t); b,keep=FM._tri_blas(s.dev,v[:,:3],t); B.append(b); s.keep.append(keep); s.first.append(nt); V.append(v); T.append(t.ravel()+nv); nv+=len(v); nt+=t.size
        s.B=B; s.tlas,s.il=RR._tlas(s.dev,B,[np.eye(4)[:3]]*4,[1,2,4,8]); buf=lambda a,z:s.dev.create_buffer(usage=BUF,struct_size=z,data=np.ascontiguousarray(a).reshape(-1).view(np.uint8))
        im=lambda p,n,m:np.asarray(Image.open(p).convert(m).resize((n,n),Image.BOX)); four=lambda a,b:np.ascontiguousarray(np.dstack([a,b]).astype(np.uint8))
        c=four(im(J/'Face'/'Face_Albedo.jpg',tex,'RGB'),im(J/'Face'/'Face_Roughness.jpg',tex,'L')); r=im(J/'Face'/'Face_Normal.jpg',tex,'RGB'); e=im(J/'Eyes'/'Eyes_Balls_Diffuse.jpg',etex,'RGB')
        s.b=dict(verts=buf(np.concatenate(V),32),tris=buf(np.concatenate(T).astype(np.uint32),4),colour=buf(c,4),relief=buf(four(r,r[...,:1]),4),eyes=buf(four(e,e[...,:1]),4)); s.tex,s.etex=tex,etex
    def draw(s,k,W,H,n,look=0,seed=0,at=(0,.283,.055),far=1.5,tall=.25,side=0.,lamp=(-42,27,1.25),half=(.42,.55),power=13.,amb=.05,reach=(1.6,.62,.32),oil=.88,bump=1.,angle=None):
        a=turn(k) if angle is None else np.radians(angle); R=np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]]); pv=np.array([0,.27,.0]); I=lambda v:R@np.asarray(v,float); P=lambda v:I(np.asarray(v,float)-pv)+pv; q=lambda v,w=0.:[*map(float,v),float(w)]      # the turn undone
        at=np.asarray(at,float); sd=np.radians(side); e=at+far*np.array([np.sin(sd),.03,np.cos(sd)]); f=at-e; d=np.linalg.norm(f); f/=d; r=np.cross(f,[0,1.,0]); r/=np.linalg.norm(r); u=np.cross(r,f); h=tall/2/far
        az,el,ld=np.radians(lamp[0]),np.radians(lamp[1]),lamp[2]; ln=np.array([np.sin(az)*np.cos(el),np.sin(el),np.cos(az)*np.cos(el)]); lc=at+ln*ld; lu=np.cross([0,1.,0],ln); lu/=np.linalg.norm(lu); lv=np.cross(ln,lu)
        v=dict(eye=q(P(e)),fwd=q(I(f)),right=q(I(r*h*W/H)),up=q(I(u*h)),lc=q(P(lc)),lu=q(I(lu*half[0])),lv=q(I(lv*half[1])),lum=q(np.array([1.,.93,.84])*power),amb=q(np.array([.8,.9,1.1])*amb),reach=q(np.asarray(reach)*1e-3,.012),w=W,h=H,frame=0,look=look,tex=s.tex,etex=s.etex,lens=.004,focus=float(d-.05),first=[int(x) for x in s.first],oil=oil,bump=bump,pad0=0.,pad1=0.)
        film=s.dev.create_buffer(usage=BUF,struct_size=16,data=np.zeros(W*H*4,np.float32).view(np.uint8))
        for j in range(n):
            v['frame']=j+k*4096+seed*1000000; enc=s.dev.create_command_encoder()
            with enc.begin_compute_pass() as pe:
                c=spy.ShaderCursor(pe.bind_pipeline(s.k.pipeline)); c.view=v; c.film=film; c.tlas=s.tlas
                for m,x in s.b.items(): c[m]=x
                pe.dispatch([(W+7)//8*8,(H+7)//8*8,1])
            s.dev.submit_command_buffer(enc.finish())
            if j%4==3 or j==n-1: s.dev.wait()
        a=film.to_numpy().view(np.float32).reshape(H,W,4); return a[...,:3]/np.maximum(a[...,3:],1)
if __name__=='__main__':
    out,W,H,n,fr,look,scan=sys.argv[1],*map(int,sys.argv[2:5]),sys.argv[5],int(sys.argv[6]),sys.argv[7]; os.makedirs(out,exist_ok=True); t=time.time(); K=Face(scan); print('SKIN ready',round(time.time()-t,1),'s',flush=True)
    for k in(map(int,fr.split(',')) if ',' in fr else range(int(fr))): t=time.time(); save(f'{out}/skin{look}_{k:03d}.png',tone(K.draw(k,W,H,n,look))); print('SKIN',k,round(time.time()-t,1),'s',flush=True)
    os._exit(0)
