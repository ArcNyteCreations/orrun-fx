"""python run.py CORNER.json [quick]: the corner from its recipes against the same corner as bricks. Prints numbers only."""
import sys,time,copy,json,os,numpy as np,slangpy as spy; from concurrent.futures import ThreadPoolExecutor as TP
import corner; from recipes import Recipes; from bricks import Tuned,App; from orrunrender.slang import renderer as RR; from orrunfx.core.field_nodes import view_bricks
from orrunfx.unified import sdf_native as SN
quick='quick' in sys.argv; W,H=(1024,144) if quick else (2048,1080); REPS=3 if quick else 9; MANY=1 if quick else 6; say=lambda *a:print(*a,flush=True)
C=corner.Corner(sys.argv[1]); dev=RR.make_device('vulkan'); say('card',dev.info.adapter_name,len(C.names),'shapes',len(C.which),'placed')
def cam(e,look,fov):
    e=np.asarray(e,float); f=np.asarray(look,float)-e; f/=np.linalg.norm(f); r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f); a=np.tan(np.radians(fov)/2); y,x=np.meshgrid((np.arange(H)+.5)/H*2-1,(np.arange(W)+.5)/W*2-1,indexing='ij'); d=f+a*(x[...,None]*r-y[...,None]*u*H/W); return np.tile(e,(W*H,1)),(d/np.linalg.norm(d,axis=2)[...,None]).reshape(-1,3)
VIEWS={'room':((6.6,2.6,1.9),(.6,-.4,2.6),66),'wide':((9.5,-6.5,3.2),(.3,.3,3.6),70),'close':((2.6,1.9,1.35),(1.35,1.15,.95),40)}
def tiles(w):   # neighbours stay together on a card that works through the list w wide in 8 by 8 blocks (64 by 1 for the app's)
    i=np.arange(W*H).reshape(H,W)
    if w==1024: return np.concatenate([np.pad(i[:,k:k+1024],((0,-H%8),(0,1024-i[:,k:k+1024].shape[1])),mode='edge') for k in range(0,W,1024)]).ravel()
    h=i[:H//8*8,:W//8*8].reshape(H//8,8,W//8,8).transpose(0,2,1,3).reshape(-1); return h
class Rays:
    def __init__(s,dv,o,d): f=lambda a:dv.create_buffer(usage=RR.BUF,data=np.ascontiguousarray(np.c_[a,0*a[:,:1]],np.float32).view(np.uint8)); s.o,s.d,s.n=f(o),f(d),len(o); s.hit=dv.create_buffer(usage=RR.BUF,data=np.zeros((s.n,4),np.float32).view(np.uint8))
def go(side,R,shadow=0,many=1,q=None):
    dv=side.dev; q=q or dv.create_query_pool(type=spy.QueryType.timestamp,count=2); enc=dv.create_command_encoder(); enc.write_timestamp(q,0)
    with enc.begin_compute_pass() as pe:
        cur=spy.ShaderCursor(pe.bind_pipeline(side.kernel.pipeline)); side.bind(cur,R.o,R.d,R.hit,R.n,shadow); w=side.wide
        for _ in range(many): pe.dispatch([w,(R.n+w-1)//w,1])
    enc.write_timestamp(q,1); dv.submit_command_buffer(enc.finish()); dv.wait(); a=q.get_timestamp_results(0,2); return (a[1]-a[0])/many
get=lambda R:R.hit.to_numpy().view(np.float32).reshape(-1,4)[:R.n].copy()
sets=[('fine',dict(smin=.0125,smax=.05,most=4)),('finer',dict(smin=.00625,smax=.05,most=4)),('coarse',dict(smin=.025,smax=.1,most=6)),('small pure',dict(smin=.00625,smax=.025,most=3)),('few parts',dict(smin=.0125,smax=.05,most=2))]
sides={}
for n,k in(sets[:1] if quick else sets):
    R=Recipes(dev,C.progs,caps=(1<<24,1<<21),**k); R.all(); t=time.perf_counter(); R.all(); t=time.perf_counter()-t; R.place(C.which,C.mats); sides['recipes, '+n]=R; say(n,k,'cells',len(R.np['head']),'whole corner from nothing',round(t*1e3),'ms; MB',{a:round(b/1e6,1) for a,b in R.bytes.items()})
R0=sides['recipes, fine']; stores=None
if 'nobricks' not in sys.argv:
    t=time.perf_counter(); cache=os.environ.get('BRICKS')
    if cache: import pickle; import glob; b={}; [b.update(pickle.load(open(f,'rb'))) for f in glob.glob(cache+'/part*.pkl')]; stores=[b[n] for n in C.names]
    else:
        with TP(4) as p: stores=list(p.map(lambda i:view_bricks(C.fields[i],C.fine[i],True),range(len(C.names))))
    say('bricks: whole corner from nothing',round(time.perf_counter()-t,1),'s, bricks',sum(len(s.levels[0]) for s in stores)); sides['bricks, tuned']=T=Tuned(dev,stores,C.which,C.mats); say('bricks MB',round(T.bytes/1e6,1))
    sides['bricks, as the app']=App(dev,stores,C.which,C.mats)
rng=np.random.default_rng(1); out={}
for v,cm in ({} if 'edits' in sys.argv else VIEWS).items():
    o,d=cam(*cm); A=Rays(dev,o,d); go(R0,A); h=get(A); hit=h[:,3]>=0; res={}
    ref=(o+d*h[:,3:],h[:,:3])
    for lab in('camera','bounce','bounce shuffled','shadow'):
        for n,s in sides.items():
            k=tiles(s.wide); k=k if lab=='camera' else k[hit[k]]
            if lab=='camera': O,D=o[k],d[k]
            else: rg=np.random.default_rng(5); g=rg.normal(size=(W*H,3)); g/=np.linalg.norm(g,axis=1)[:,None]; D=ref[1]+.999*g; D/=np.linalg.norm(D,axis=1)[:,None]; k=k if lab=='bounce' else rg.permutation(k); O=(ref[0]+.004*ref[1])[k]; D=D[k]
            r=Rays(s.dev,O,D); sh=int(lab=='shadow'); q=s.dev.create_query_pool(type=spy.QueryType.timestamp,count=2); T_=[go(s,r,sh,MANY,q) for _ in range(REPS+2)][2:]; g=get(r)[:,3]; res[lab,n]=(r.n/np.median(T_)/1e6,np.ptp(np.percentile(T_,[25,75]))/np.median(T_),((g>=0)&(g<1e29)).mean())
        say(v,lab,f'({hit.mean()*100:.0f}% of the picture)',' | '.join(f'{n}: {res[lab,n][0]:.0f} Mrays/s +-{res[lab,n][1]*50:.0f}% hits {res[lab,n][2]*100:.2f}%' for n in sides))
    out[v]={f'{a}/{b}':x for (a,b),x in res.items()}
# a change, from the new number to the finished picture
def changed(name,f=1.3):
    """The same shape with one part of it bigger, as a slider would do."""
    g=C.e.scene.graph; up=[name]; seen=[]
    while up:
        n=up.pop(0); seen.append(n); up+=[l['from'] for l in g['links'] if l['to']==n]
    for n in seen:
        p=g['nodes'][n]['params']
        for k in('radius','depth','cap'):
            if g['nodes'][n]['type']!='field_boolean' and p.get(k): C.e.set_node_param(n,k,p[k]*f); return f'{k} of {n}'
o,d=cam(*VIEWS['room']); K=tiles(1024); A=Rays(dev,o[K],d[K]); R0.room(); big=max(range(len(C.names)),key=lambda i:R0.size[i][0]); pick=[C.names.index(n) for n in C.D.get('edits',[])] or [big]
for i in pick+[pick[0]]:
    was=changed(C.names[i]); T_=[]
    for r in range(3 if quick else 7):
        t=time.perf_counter(); F=C.e.field(C.names[i],frame=0.); pr,bd=SN.compile_model(F),tuple(np.asarray(b,float) for b in F.bounds()); a=(time.perf_counter()-t)*1e3; b=R0.edit(i,pr,bd); t1=time.perf_counter(); go(R0,A); T_.append([a,*b,(time.perf_counter()-t1)*1e3,(time.perf_counter()-t)*1e3])
    m=np.median(T_[1:],0); say(f'change {was}: recipes, {R0.last} cells: app reads the graph {m[0]:.1f}, words {m[1]:.1f}, cells {m[2]:.1f}, tree {m[3]:.1f}, picture {m[4]:.1f}, all {m[5]:.1f} ms (first {T_[0][5]:.1f})')
    if stores:
        t=time.perf_counter(); st=view_bricks(F,C.fine[i],True); t1=time.perf_counter(); x=Tuned(dev,[st],[0],[np.eye(4)[:3]]); dev.wait(); say(f'    bricks: baking {(t1-t)*1e3:.0f} ms, sending and tree {(time.perf_counter()-t1)*1e3:.0f} ms')
say('RESULT',json.dumps(out,default=float))
