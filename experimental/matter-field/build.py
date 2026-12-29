# Builds both sides of the race for one shape: today's bricks and the curved pieces, at the same error.  build.py NAME RES
import sys, time, itertools, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/user/orrun-fx/src')
name,res=sys.argv[1],int(sys.argv[2]); W_=int(sys.argv[3]) if len(sys.argv)>3 else 4
from orrunfx.unified import baseline
from orrunfx.unified.bricks import BrickStore
rng=np.random.default_rng(0); model=None
if name in('hard','smooth'):
    model=baseline.reference_field(name); raw=model.distance if hasattr(model,'distance') else model
    D=lambda p: np.asarray(raw(np.asarray(p,float)),float); B=0.62 if name=='smooth' else 0.68
elif name=='rock':
    K=[]
    for f,a in((6,.03),(18,.010),(55,.0033),(160,.0011)):
        v=rng.normal(size=(14,3)); v/=np.linalg.norm(v,axis=1)[:,None]; K+=[(f*2*x,a/3.7,rng.uniform(0,6.28)) for x in v]
    W=np.array([k[0] for k in K]);A=np.array([k[1] for k in K]);PH=np.array([k[2] for k in K])
    W4,A4,P4=W.astype(np.float32),A.astype(np.float32),PH.astype(np.float32)
    def both(p):
        p=np.asarray(p,float).reshape(-1,3); out=np.empty(len(p)); G=np.empty((len(p),3))
        for i in range(0,len(p),4096):
            q=p[i:i+4096]; w=q.astype(np.float32)@W4.T+P4; r=np.linalg.norm(q,axis=1); g=q/np.maximum(r,1e-9)[:,None]+(np.cos(w)*A4)@W4; l=np.linalg.norm(g,axis=1)
            out[i:i+4096]=(r-.4+np.sin(w)@A4)/np.maximum(l,.5); G[i:i+4096]=g/np.maximum(l,1e-9)[:,None]
        return out,G
    D=lambda p: both(p)[0]
    B=0.5
else:   # real scans from Poly Haven (CC0): namaqualand_boulder_05 and marble_bust_01
    SCAN={'scan':'b','bust':'marble_bust_01'}[name]
    from orrunfx.unified import meshsdf
    g=json.load(open(f'/home/user/meas/dl/{SCAN}.gltf')); bb=open(f'/home/user/meas/dl/{SCAN}.bin','rb').read(); Vs=[];Ts=[];n0=0
    def acc(i):
        a=g['accessors'][i]; bv=g['bufferViews'][a['bufferView']]; dt={5126:np.float32,5123:np.uint16,5125:np.uint32}[a['componentType']]; k=3 if a['type']=='VEC3' else 1
        return np.frombuffer(bb,dt,a['count']*k,bv.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,k)
    for m in g['meshes']:
        for p in m['primitives']:
            v=acc(p['attributes']['POSITION']); Vs.append(v); Ts.append(acc(p['indices']).reshape(-1,3).astype(int)+n0); n0+=len(v)
    V=np.concatenate(Vs).astype(float); V-=(V.min(0)+V.max(0))/2; D,_,_=meshsdf.distance(V,np.concatenate(Ts)); B=float(np.abs(V).max())+.03
    print('scan',len(V),'points',V.max(0)-V.min(0),flush=True)
h=2*B/res
def grad(p,e=1e-5):
    if name=='rock': return both(p)[1]
    q=np.concatenate([p+e*s*np.eye(3)[a] for a in range(3) for s in(1,-1)]); d=D(q).reshape(6,-1)
    g=np.stack([d[0]-d[1],d[2]-d[3],d[4]-d[5]],1); return g/np.maximum(np.linalg.norm(g,axis=1),1e-12)[:,None]
def project(p,n=4):
    for _ in range(n):
        if name=='rock': d,g=both(p); p=p-g*d[:,None]
        else: p=p-grad(p)*D(p)[:,None]
    return p
def oct_i(n,b=32767):
    m=n/np.abs(n).sum()
    if m[2]<0: m=np.array([*((1-np.abs(m[1::-1]))*np.where(m[:2]>=0,1,-1)),m[2]])
    return np.round(m[:2]*b).astype(int)
def oct_d(i,b=32767):
    q=i/b; v=np.array([q[0],q[1],1-abs(q[0])-abs(q[1])])
    if v[2]<0: v[:2]=(1-np.abs(v[1::-1]))*np.where(v[:2]>=0,1,-1)
    return v/np.linalg.norm(v)
def frame(n):   # smallest component's axis, x first on ties
    a=np.eye(3)[np.argmin(np.abs(n))]; u=np.cross(n,a); u/=np.linalg.norm(u); return u,np.cross(n,u)
def basis(u,v): return np.stack([np.ones_like(u),u,v,u*u,u*v,v*v,u**3,u*u*v,u*v*v,v**3],1)
def ev(pa,x): n,u,v,c=pa[:4]; return x@n-basis(x@u,x@v)@c
QC=16383
ALLOW=0 if name in('hard','smooth') else .01   # bricks are held to their 99th percentile, so the pieces get the same 1% on rough shapes
def fit(x,nr,tol):
    left=np.ones(len(x),bool); P=[]
    for _ in range(4):
        if left.sum()<max(4,.004*len(x)): break
        idx=np.flatnonzero(left); best=None
        for t in range(5):
            s=idx[rng.integers(len(idx))]; m=left&((nr@nr[s])>.93)
            for it in range(4):
                if m.sum()<4: break
                oi=oct_i(nr[m].mean(0)); n=oct_d(oi); u,v=frame(n); M=basis(x[m]@u,x[m]@v)
                c=np.linalg.solve(M.T@M+1e-7*np.eye(10)*m.sum(),M.T@(x[m]@n)); c=np.round(np.clip(c,-2,2)*QC)/QC
                pa=(n,u,v,c,oi); r=np.abs(ev(pa,x)); m=left&(r<tol*(3 if it<2 else 1))&(nr@n>.3)
            if m.sum()>=4 and (best is None or m.sum()>best[1].sum()): best=(pa,m)
            if best is not None and best[1].sum()==left.sum(): break
        if best is None: break
        P.append(best[0]); left&=~best[1]
    return P,left.mean()<max(.004,ALLOW) and len(P)>0
def tables(k):  # every min/max order of k patches as a truth table over "inside patch i"
    bits=np.array([[(m>>i)&1 for i in range(k)] for m in range(1<<k)],bool); out={}
    for p in itertools.permutations(range(k)):
        for ops in itertools.product((0,1),repeat=k-1):
            r=bits[:,p[0]]
            for i,op in enumerate(ops): r=(r&bits[:,p[i+1]]) if op else (r|bits[:,p[i+1]])
            out[int((r<<np.arange(1<<k)).sum())]=r
    return list(out.items())
TB={k:tables(k) for k in(1,2,3,4)}
PAD=.02   # a piece's box reaches 2% of the cell past it on each side, so neighbours overlap and leave no gap
def cell(a):
    global rng
    c,S,tol,seed,last=a; rng=np.random.default_rng(seed); half=S*(.5+PAD)
    q=c+(rng.random((900,3))-.5)*S*1.12
    q=np.concatenate([q,c+np.array(list(itertools.product((-.5,0,.5),repeat=3)))*S]); d=D(q)
    if np.abs(d).min()>S*.4: return('empty',)
    near=q[np.abs(d)<S*.5]
    s=project(near,2); good=lambda s,e:s[(np.abs(s-c)<S*e).all(1)&(np.abs(D(s))<tol*.2)]
    s=good(s,.56); ins=(np.abs(s-c)<half).all(1)
    if not ins.any(): return('empty',)
    if ins.sum()<150:   # a sliver of surface in a corner: look closer there
        b=s[ins]; s=np.concatenate([s,good(project(b[rng.integers(len(b),size=600)]+rng.normal(size=(600,3))*S*.06),.56)])
    nr=grad(s); x=(s-c)/S; P,ok=fit(x,nr,tol/S)
    if not ok and not last: return('split',)
    if not P: return('hole',)
    t=np.concatenate([c+(rng.random((900,3))-.5)*S*1.04,s+rng.normal(size=s.shape)*tol*3,s+nr*tol*1.5,s-nr*tol*1.5]); t=t[(np.abs(t-c)<=half).all(1)]
    dt=D(t); I=np.stack([ev(p,(t-c)/S)<0 for p in P]); key=(I<<np.arange(len(P))[:,None]).sum(0); far=np.abs(dt)>tol
    bad=[((T[key]!=(dt<0))&far).sum() for _,T in TB[len(P)]]; j=int(np.argmin(bad))
    if bad[j]>ALLOW*len(t) and not last: return('split',)
    si=s[(np.abs(s-c)<half).all(1)]; m=S*.03; lo=np.maximum(si.min(0)-m,c-half); hi=np.minimum(si.max(0)+m,c+half)
    return('leaf',c,S,P,TB[len(P)][j][0],lo,hi,bad[j]>0 or not ok)
def make(tol):
    S=(8 if name in('rock','scan','bust') else 16)*h; n=int(np.ceil(2*B/S)); g=-B+S*(np.arange(n)+.5); todo=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3); todo=todo[np.abs(D(todo))<S*1.3]; L=[]; nodes=len(todo)
    with Pool(W_) as po:
        for lv in range(6):
            R=po.map(cell,[(c,S,tol,i+lv*10**6,lv==5) for i,c in enumerate(todo)],chunksize=16)
            L+=[r[1:] for r in R if r[0]=='leaf']; sp=np.array([c for c,r in zip(todo,R) if r[0]=='split']).reshape(-1,3)
            print(f'   level {lv} cell {S*1e3:.1f}mm: {len(todo)} tried, {sum(r[0]=="leaf" for r in R)} kept, {len(sp)} split, {sum(r[0]=="hole" for r in R)} holes',flush=True)
            if not len(sp): break
            S/=2; todo=(sp[:,None]+np.array(list(itertools.product((-.5,.5),repeat=3)))*S).reshape(-1,3); nodes+=len(todo)
    return L,nodes
t0=time.time(); st=BrickStore.from_distance(D,(np.full(3,-B),np.full(3,B)),h); st0=st
if name=='hard': st=BrickStore.from_field(model,h)      # with today's sharp-edge records: the error to match
q=(rng.random((150000 if name in('rock','scan','bust') else 400000,3))-.5)*2*B; d=D(q); q=q[np.abs(d)<2*h][:20000]; s=project(q); s=s[np.abs(D(s))<h*1e-3]; ns=grad(s)
lo=np.full(len(s),-2*h); hi=-lo
for _ in range(18):
    m=(lo+hi)/2; r=st.sample_sdf(s+ns*m[:,None]); o=np.asarray(r[0] if isinstance(r,tuple) else r)>0; hi=np.where(o,m,hi); lo=np.where(o,lo,m)
eA=np.abs(lo+hi)/2; tol=float(np.quantile(eA,.99))*(.4 if name=='scan' else 1); L0=st0.levels[0]
print(f'{name} {res}: cell {h*1e3:.2f}mm bricks {len(L0)} err um mean {eA.mean()*1e6:.1f} p99 {tol*1e6:.1f}, {time.time()-t0:.0f}s',flush=True)
t0=time.time(); L,nodes=make(tol); n=np.array([len(l[2]) for l in L]); first=np.concatenate([[0],np.cumsum(n)[:-1]]); PP=[p for l in L for p in l[2]]
by=int(n.sum()*24+8*len(L)+2*nodes)
print(f'  pieces: cells {len(L)}, patches/cell {n.mean():.2f}, not in tolerance {sum(l[6] for l in L)}, bytes {by}, fit {time.time()-t0:.0f}s',flush=True)
ap=np.asarray(st0.apron(0)).reshape(-1,729)
# rays: a camera that fills its picture with the shape, and bounces off the true surface; true hits by stepping along the real distance
def march(o,d,tm):
    t=np.zeros(len(o)); last=t.copy(); hit=np.zeros(len(o),bool); act=np.arange(len(o)); k=.5 if name in('rock','hard') else .98
    for _ in range(600):
        if not len(act): break
        r=D(o[act]+d[act]*t[act,None]); on=r<2e-6; hit[act[on]]=True; b=act[r<-1e-6]
        if len(b):   # stepped past it (the distance is not a strict bound): halve back to the crossing
            lo,hi=last[b].copy(),t[b].copy()
            for _ in range(24): m=(lo+hi)/2; w=D(o[b]+d[b]*m[:,None])<0; hi=np.where(w,m,hi); lo=np.where(w,lo,m)
            t[b]=hi
        last[act[~on]]=t[act[~on]]; t[act]+=np.where(on,0,r*k); act=act[~on&(t[act]<tm)]
    return np.where(hit,t,np.inf)
def cam(N):
    e=np.array([1.3,-2.4,1.0]); e*=2.2*B/np.linalg.norm(e); f=-e/np.linalg.norm(e); rt=np.cross(f,[0,0,1.]); rt/=np.linalg.norm(rt); up=np.cross(rt,f)
    y,x=np.meshgrid(*[(np.arange(N)+.5)/N*2-1]*2,indexing='ij'); d=f+.45*(x.reshape(-1,1)*rt-y.reshape(-1,1)*up); return np.tile(e,(N*N,1)),d/np.linalg.norm(d,axis=1)[:,None]
o1,d1=cam(192); t1=march(o1,d1,6*B)
k=rng.integers(len(s),size=30000); o2=s[k]+ns[k]*max(h*.25,3*tol); d2=ns[k]+(lambda v:v/np.linalg.norm(v,axis=1)[:,None])(rng.normal(size=(30000,3))); d2/=np.linalg.norm(d2,axis=1)[:,None]; t2=march(o2,d2,6*B)
np.savez_compressed(f'/home/user/meas/race/{name}{res}.npz',cell=h,B=B,tol=tol,band=float(st0.band),apron=ap,coord=L0.coord,origin=st0.origin,
  brick_bytes=len(L0)*(512+16+8),piece_bytes=by,
  leaf=np.array([[*l[0],l[1]] for l in L],np.float32),lohi=np.array([[*l[4],*l[5]] for l in L],np.float32),first=first.astype(np.uint32),count=n.astype(np.uint32),table=np.array([l[3] for l in L],np.uint32),
  oct=np.array([p[4] for p in PP],np.int16),coef=np.round(np.array([p[3] for p in PP])*QC).astype(np.int16),
  o1=o1.astype(np.float32),d1=d1.astype(np.float32),t1=t1.astype(np.float32),o2=o2.astype(np.float32),d2=d2.astype(np.float32),t2=t2.astype(np.float32),surf=s.astype(np.float32),nsurf=ns.astype(np.float32))
print('saved, true hits',np.isfinite(t1).mean(),np.isfinite(t2).mean())
