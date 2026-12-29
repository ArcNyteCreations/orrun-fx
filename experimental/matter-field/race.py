# The race itself: python race.py [check|time] DATA_DIR.  See build.py (makes the data) and race.slang.
import sys, os, json, time, pathlib, numpy as np, slangpy as spy
HERE=pathlib.Path(__file__).resolve().parent; sys.path.insert(0,str(HERE.parents[1]/'src')) if (HERE.parents[1]/'src'/'orrunrender').exists() else None
if not any((pathlib.Path(p)/'orrunrender').exists() for p in sys.path if p): sys.path.insert(0,'/home/user/orrun-fx/experimental/orrun-render/src')
from orrunrender.slang import renderer as RR
mode=sys.argv[1] if len(sys.argv)>1 else 'both'; data=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'data'
B=spy.BufferUsage; BUF=B.shader_resource|B.unordered_access|B.copy_source|B.copy_destination
dev=RR.make_device('vulkan'); print('card:',dev.info.adapter_name,flush=True)
S={p.stem:dict(np.load(p)) for p in sorted(data.glob('*.npz'))}
def buf(a): a=np.ascontiguousarray(a); return dev.create_buffer(usage=BUF,data=a.reshape(-1).view(np.uint8))
def boxes_a(z,tight):
    lo=z['origin']+z['coord']*8.*z['cell']; hi=lo+8*z['cell']
    if tight:   # only the cells of the brick that hold surface
        q=z['apron'].reshape(-1,9,9,9)<float(LEVEL); c=np.stack([q[:,k:8+k,j:8+j,i:8+i] for k in(0,1) for j in(0,1) for i in(0,1)]); on=c.any(0)&~c.all(0); keep=on.any((1,2,3)); L=lo.copy(); H=hi.copy()
        for ax,other in((0,(1,2)),(1,(1,3)),(2,(2,3))):
            m=on.any(other); a=m.argmax(1); b=8-m[:,::-1].argmax(1); L[:,ax]=lo[:,ax]+a*z['cell']-1e-6; H[:,ax]=lo[:,ax]+b*z['cell']+1e-6
        L[~keep]=lo[~keep]; H[~keep]=lo[~keep]+1e-6; return L,H
    return lo,hi
def boxes_b(z,tight):
    if tight: return z['lohi'][:,:3],z['lohi'][:,3:]
    c,s=z['leaf'][:,:3],z['leaf'][:,3:]*.52; return c-s,c+s
z0=next(iter(S.values())); LEVEL=float(z0.get('level',127.5))
class Side:
    """One contestant with everything uploaded: ``names`` are the shapes (repeats are separate copies in memory)."""
    def __init__(s,side,tight,fast,names,mats=None,which=None,count=False):
        zs=[S[n] for n in names]; mats=[np.eye(4)[:3]]*len(names) if mats is None else mats; which=list(range(len(names))) if which is None else which
        P=[(boxes_a if side==0 else boxes_b)(z,tight) for z in zs]; s.bytes=0; blas=[]; keep=[]
        for lo,hi in P:
            a,k=RR._aabb_blas(dev,np.asarray(lo),np.asarray(hi)); blas.append(a); keep.append(k); s.bytes+=a.desc.size if hasattr(a,'desc') else 0
        s.blas_bytes=s.bytes; s.tlas,s.k2=RR._tlas(dev,[blas[w] for w in which],mats); s.keep=(blas,keep)
        nA=np.cumsum([0]+[len(z['coord']) for z in zs]); nL=np.cumsum([0]+[len(z['leaf']) for z in zs]); nP=np.cumsum([0]+[len(z['oct']) for z in zs])
        sh=np.zeros((len(zs),4),np.uint32); sh[:,0]=nA[:-1]; sh[:,1]=nL[:-1]; sh[:,2]=nP[:-1]; sh[:,3]=np.array([1/z['cell'] for z in zs],np.float32).view(np.uint32)
        z4=np.zeros(4,np.float32); s.b=dict(shapes=buf(sh),inst_shape=buf(np.asarray(which,np.uint32)),boxes=buf(np.concatenate([np.concatenate([lo,hi],1) for lo,hi in P]).astype(np.float32)))
        if side==0:
            ap=np.concatenate([z['apron'].reshape(-1) for z in zs]); s.data=len(ap); ap=np.concatenate([ap,np.zeros(8-len(ap)%4,np.uint8)])
            lo=np.concatenate([z['origin']+z['coord']*8.*z['cell'] for z in zs]); s.b.update(apron=buf(ap),blo=buf(np.concatenate([lo,0*lo[:,:1]],1).astype(np.float32))); s.data+=16*len(lo)
        else:
            L=[]
            for z in zs:
                l=np.zeros((len(z['leaf']),8),np.uint32); l[:,:4]=z['leaf'].view(np.uint32); l[:,4]=z['first']; l[:,5]=z['count']|(z['table'].astype(np.uint32)<<16); L.append(l)
            L=np.concatenate(L); pt=np.concatenate([np.concatenate([z['oct'],z['coef']],1) for z in zs]).astype(np.int16); s.b.update(leaves=buf(L),patches=buf(pt)); s.data=len(L)*24+pt.nbytes
        o=spy.SlangCompilerOptions(); o.include_paths=[HERE]; o.defines={'SIDE':str(side),'FAST':str(int(fast)),'COUNT':str(int(count))}
        ses=dev.create_slang_session(o); s.ker=dev.create_compute_kernel(ses.load_program(str(HERE/'race.slang'),['main']))
    def run(s,rays,shadow=0,reps=1,read=True,many=1):
        o,d,out,n=rays; q=dev.create_query_pool(type=spy.QueryType.timestamp,count=2); T=[]
        for r in range(reps):
            enc=dev.create_command_encoder(); enc.write_timestamp(q,0)
            with enc.begin_compute_pass() as pe:
                cur=spy.ShaderCursor(pe.bind_pipeline(s.ker.pipeline)); cur['par']={'nrays':n,'shadow':shadow,'loops':1,'offset':0}
                cur['tlas']=s.tlas; cur['ro']=o; cur['rd']=d; cur['hit']=out
                for k,v in s.b.items():
                    f=cur.find_field(k) if hasattr(cur,'find_field') else cur[k]
                    if f.is_valid(): cur[k]=v
                for _ in range(many): pe.dispatch([1024,(n+1023)//1024,1])
            enc.write_timestamp(q,1); dev.submit_command_buffer(enc.finish()); dev.wait(); a=q.get_timestamp_results(0,2); T.append((a[1]-a[0])/many)
        return T,(out.to_numpy().view(np.float32).reshape(-1,4)[:n].copy() if read else None)
def rays(o,d):
    f=lambda a:buf(np.concatenate([a,0*a[:,:1]],1).astype(np.float32)); return f(o),f(d),buf(np.zeros((len(o),4),np.float32)),len(o)
SIDES={'bricks, as today':(0,0,0),'bricks, tight box':(0,1,0),'bricks, tuned':(0,1,1),'pieces, plain':(1,0,0),'pieces, tuned':(1,1,1)}
if mode=='check' and len(sys.argv)>3: SIDES={'pieces, plain':(1,0,0),'pieces tight only':(1,1,0),'pieces fast only':(1,0,1),'bricks, as today':(0,0,0)}
if mode in('check','both'):
    for n,z in S.items():
        for sn,(a,t,f) in SIDES.items():
            s=Side(a,t,f,[n]); c=Side(a,t,f,[n],count=True)
            for lab,o,d,tt in(('camera',z['o1'],z['d1'],z['t1']),('bounce',z['o2'],z['d2'],z['t2'])):
                R=rays(o,d); _,h=s.run(R); _,k=c.run(R); hit=h[:,3]>=0; tr=np.isfinite(tt); both=hit&tr; e=np.abs(h[both,3]-tt[both]); near=e<20*z['tol']; T=float(z['tol'])
                print(f'{n:9s} {sn:17s} {lab}: true hits {tr.sum()}, missed {(tr&~hit).sum()}, extra {(hit&~tr).sum()}, through (>20 tol) {(~near).sum()}, |t| err um mean {e[near].mean()*1e6:.0f} p99 {np.quantile(e[near],.99)*1e6:.0f}, boxes tested a ray {k[hit,0].mean():.2f}',flush=True)

def camera(e,look,N,fov):
    e=np.asarray(e,float); f=np.asarray(look,float)-e; f/=np.linalg.norm(f); rt=np.cross(f,[0,0,1.]); rt/=np.linalg.norm(rt); up=np.cross(rt,f)
    y,x=np.meshgrid(*[((np.arange(N)+.5)/N*2-1).astype(np.float32)]*2,indexing='ij'); d=f+fov*(x.reshape(-1,1)*rt-y.reshape(-1,1)*up); d/=np.linalg.norm(d,axis=1)[:,None]
    return np.broadcast_to(e,(N*N,3)).astype(np.float32),d.astype(np.float32)
def contest(title,names,mats,which,eye,look,N,fov,off,reps):
    rng=np.random.default_rng(1); sd={k:Side(*v,names,mats,which) for k,v in SIDES.items()}
    o,d=camera(eye,look,N,fov)
    if N>1024:   # a dispatch is 1024 wide: lay the picture out as 1024-wide strips so neighbours stay together
        i=np.arange(N*N).reshape(N,N); i=np.concatenate([i[:,k:k+1024] for k in range(0,N,1024)]).ravel(); o,d=o[i],d[i]
    R1=rays(o,d); _,h=sd['pieces, tuned'].run(R1); m=h[:,3]>=0; p=o[m]+d[m]*h[m,3:]; n=h[m,:3]; q=rng.normal(size=n.shape).astype(np.float32); q=n+q/np.linalg.norm(q,axis=1)[:,None]; q/=np.linalg.norm(q,axis=1)[:,None]+1e-9
    sh=rng.permutation(len(p)); R2=rays(p+n*off,q); R3=rays((p+n*off)[sh],q[sh])
    print(f'== {title}: {len(names)} shapes in memory, {len(which) if which is not None else len(names)} placed, {N}x{N} camera rays ({m.mean()*100:.0f}% hit), {m.sum()} bounce rays',flush=True)
    res={k:{} for k in sd}
    for lab,R,shd in(('camera',R1,0),('bounce, in order',R2,0),('bounce, shuffled',R3,0),('shadow, shuffled',R3,1)):
        T={k:[] for k in sd}
        for r in range(reps+2):
            for k in (list(sd) if r%2 else list(sd)[::-1]):
                t,_=sd[k].run(R,shd,read=False,many=MANY); T[k]+=t if r>1 else []
        for k in sd: res[k][lab]=[R[3]/np.median(T[k])/1e6,(np.percentile(T[k],75)-np.percentile(T[k],25))/np.median(T[k]),float((sd[k].run(R,shd)[1][:,3]>=0).mean())]
    for k in sd: print(f'   {k:17s} '+' | '.join(f'{l}: {v[0]:7.1f} Mrays/s (spread {v[1]*100:.0f}%, hits {v[2]*100:.2f}%)' for l,v in res[k].items())+f' | shape data {sd[k].data/1e6:.2f} MB, boxes {sd[k].bytes/1e6:.2f} MB',flush=True)
    return {'title':title,'res':res,'data':{k:sd[k].data for k in sd},'boxes':{k:sd[k].bytes for k in sd}}
if mode in('time','both'):
    MANY=int(os.environ.get('RACE_MANY','8')); N=int(os.environ.get('RACE_N','2048')); reps=int(os.environ.get('RACE_REPS','9')); out=[]
    for n,z in S.items():
        B_=float(z['B']); e=np.array([1.3,-2.4,1.0]); e*=2.2*B_/np.linalg.norm(e); out.append(contest(n,[n],None,None,e,(0,0,0),N,.45,max(.25*float(z['cell']),3*float(z['tol'])),reps))
    C=int(os.environ.get('RACE_COPIES','24')); I=int(os.environ.get('RACE_PLACED','1500')); names=[n for n in S for _ in range(C)]; rng=np.random.default_rng(3); mats=[]; which=[]
    for i in range(I):
        w=int(rng.integers(len(names))); q,_=np.linalg.qr(rng.normal(size=(3,3))); q*=np.sign(np.linalg.det(q)); mats.append(np.concatenate([q,(rng.random(3)*[12,12,4]-[6,6,0])[:,None]],1)); which.append(w)
    out.append(contest('crowded room',names,mats,which,(-7.5,-7.5,3.5),(0,0,1.5),N,.6,.005,reps))
    (HERE/'result.json').write_text(json.dumps(out,default=float)); print('done')
