"""A field's compiled program (orrunfx.unified.sdf_native) as a flat list of words for recipe.slang: leaves then ops, children first."""
import json, numpy as np
PSET,POLY,BOX,CYL,SEGS,OP=1,2,3,4,5,8
BL={'sharp':0,'chamfer':1,'round':2,'smooth':3}
class Flat:
    """Collects the static numbers of all shapes: ``par`` (words), ``edge`` (outline sides), ``seg`` (pipe pieces)."""
    def __init__(s): s.par=[]; s.edge=[]; s.seg=[]
    def f(s,*v): return [int(x) for x in np.asarray(v,np.float32).view(np.uint32)]
    def add(s,v): a=len(s.par); s.par+=v; return a
    def shape(s,prog):
        P=json.loads(prog); N=P['nodes']; out=[]
        def join(xf,R,t):   # x_local = R @ x_shape + t (rows are the local axes)
            if not xf: return R,t
            assert xf['s']==1.; m=np.eye(3) if xf['r'] is None else np.asarray(xf['r']); return m.T@R, m.T@(t-np.asarray(xf['t']))
        def planes(L): out.append((PSET<<28)|len(L)); [out.extend(s.f(*n,d)) for n,d in L]
        def op(blend,mx,neg,r=0.): out.extend([(OP<<28)|blend|(8 if mx else 0)|(16 if neg else 0),*s.f(r)])
        def go(i,R,t):
            n=N[i]; k=n['kind']; R,t=join(n.get('xf'),R,t); ax=lambda q:[*R[q],t[q]]
            if k in('union','intersect','subtract'):
                b=BL[n['blend']]; r=n['radius']; b=0 if r<=0 else b; ch=n['children']; go(ch[0],R,t)
                for c in ch[1:]: go(c,R,t); op(b,k!='union',k=='subtract',r)
            elif k=='halfspace': a=np.asarray(n['n']); planes([(a@R,a@t-n['offset'])])
            elif k=='extrude':
                assert n['r']==0; v=np.asarray(n['points'],float); v=v[np.linalg.norm(v-np.roll(v,1,0),axis=1)>1e-9]; w=np.roll(v,-1,0)
                if (v[:,0]*w[:,1]-v[:,1]*w[:,0]).sum()<0: v=v[::-1]; w=np.roll(v,-1,0)
                a=len(s.edge); s.edge+=np.concatenate([v,w],1).tolist(); p=s.add(s.f(*ax(0),*ax(1))+[a,len(v)]); out.extend([(POLY<<28)|p,len(v),*range(len(v))])
                h=.5*n['depth']; planes([(R[2],t[2]-h),(-R[2],-t[2]-h)]); op(4,True,False)
            elif k=='box':
                h=np.asarray(n['half']); r=n['r']
                if n['flat'] and r>0:
                    L=[(q*R[a],q*t[a]-h[a]) for a in range(3) for q in(1,-1)]; c=np.sqrt(.5)
                    L+=[(c*(p*R[a]+q*R[b]),c*(p*t[a]+q*t[b]-h[a]-h[b]+r)) for a,b in((0,1),(1,2),(0,2)) for p in(1,-1) for q in(1,-1)]; planes(L)
                else: out.append((BOX<<28)|s.add(s.f(*ax(0),*ax(1),*ax(2),*h,r)))
            elif k=='cylinder': out.append((CYL<<28)|s.add(s.f(*ax(0),*ax(1),*ax(2),n['radius'],.5*n['height'],n['r'],float(n['flat'] and n['r']>0))))
            elif k in('sweep','capsule'):
                if k=='sweep': assert n['profile']=='circle' and not n['flat']; q=np.asarray(n['p']).reshape(-1,3); r=n['radius']*np.asarray(n['r']); lip=n['lip']
                else: q=np.asarray([n['a'],n['b']],float); r=np.full(2,n['radius']); lip=1.
                q=(q-t)@R; a=len(s.seg); q=np.c_[q,r]; s.seg+=np.c_[q[:-1],q[1:]].tolist(); p=s.add([a,len(q)-1,*s.f(lip)]); out.extend([(SEGS<<28)|p,len(q)-1,*range(len(q)-1)])
            else: raise ValueError(k)
        go(P['root'],np.eye(3),np.zeros(3)); return out
    def arrays(s): return np.asarray(s.par or [0],np.uint32),np.asarray(s.edge or [[0]*4],np.float32),np.asarray(s.seg or [[0]*8],np.float32)
def nodes(w):
    n=i=0
    while i<len(w): i+=step(w,i); n+=1
    return n
def step(w,i): t=w[i]>>28; return 1+4*(w[i]&255) if t==PSET else 2+w[i+1] if t in(POLY,SEGS) else 2 if t==OP else 1
