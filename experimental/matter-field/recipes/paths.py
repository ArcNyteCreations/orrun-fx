"""Light paths through the corner with its real metals and glass, on three sides: recipes, race.slang's bricks, the app's bricks.
``Paths(side, corner)`` draws; the corner's private file holds finishes, lamps, strips and panes."""
import numpy as np, slangpy as spy, time; from orrunrender.slang import renderer as RR; from recipes import HERE, BUF
class Paths:
    def __init__(s,who,side,D,which,look=1,slots=1<<24):
        s.who,s.side,s.dev=who,side,side.dev; f=lambda a:s.dev.create_buffer(usage=BUF,data=np.ascontiguousarray(a,np.float32).reshape(-1).view(np.uint8)); s.D=D
        s.b=dict(looks=f(D['looks']),look_of=s.dev.create_buffer(usage=BUF,data=np.asarray([D['look_of'][w] for w in which],np.uint32).view(np.uint8)),lamps=f(D['lamps']),strips=f(D['strips']),panes=f(D['panes'] or [[0]*4]*2)); o=dict(WHO=str(who),SIDE='0',FAST='1',COUNT='0',PATHS='1',LOOK=str(look)); t=time.perf_counter()
        c=spy.SlangCompilerOptions(); c.include_paths=[HERE,HERE.parent,RR.HERE,*RR.graph_libs()]; c.defines=o; ses=s.dev.create_slang_session(c); prog=ses.load_module(str(HERE/'paths.slang')); link=lambda e:s.dev.create_compute_kernel(ses.link_program([prog],[prog.entry_point(e)]))
        s.k=link('paths'); s.cards=look==2
        if s.cards: s.kf=link('fill'); s.forget(slots)
        s.compile=time.perf_counter()-t
    def forget(s,slots=1<<24,cap=1<<21):
        """An empty table of cards."""
        n=lambda b:s.dev.create_buffer(usage=BUF,size=b); s.t=dict(mask=slots-1,cap=cap,**{'from':0},count=0); s.b.update(keys=n(4*slots),cards=n(32*slots),asks=n(32*cap),ask_look=n(4*cap),tally=n(16)); s.made=0; s.fills=[]; enc=s.dev.create_command_encoder(); [enc.clear_buffer(s.b[k]) for k in('keys','cards','tally')]; s.dev.submit_command_buffer(enc.finish()); s.dev.wait()
    def _run(s,k,size,q):
        enc=s.dev.create_command_encoder(); enc.write_timestamp(q,0)
        with enc.begin_compute_pass() as pe:
            cur=spy.ShaderCursor(pe.bind_pipeline(k.pipeline))
            if cur.find_field('view').is_valid(): cur['view']=s.v
            if cur.find_field('film').is_valid(): cur['film']=s.film
            if s.cards: cur['table']=s.t
            res={**s.b,**({**s.side.st,**s.side.res()} if s.who==0 else {**s.side.b,'tlas':s.side.tlas} if s.who==1 else {'R':s.side.p.r.res})}
            for a,b in res.items():
                if cur.find_field(a).is_valid(): cur[a]=b
            pe.dispatch(size)
        enc.write_timestamp(q,1); s.dev.submit_command_buffer(enc.finish()); s.dev.wait(); a=q.get_timestamp_results(0,2); return (a[1]-a[0])*1e3
    def fill(s,q,part=1<<17):
        """Fill the cards the last round asked for, in parts short enough for the card. Gives ms and how many reads found nothing."""
        w=s.b['tally'].to_numpy().view(np.uint32); n=min(int(w[0]),s.t['cap']); ms=0
        for k in range(0,n,part): s.t.update({'from':k},count=min(part,n-k)); ms+=s._run(s.kf,[(s.t['count']+63)//64*64,1,1],q)
        s.made+=n; s.b['tally'].copy_from_numpy(np.zeros(4,np.uint32).view(np.uint8)); s.fills.append((ms,n,int(w[2]),int(w[1])))
    def view(s,e,look,fov,W,H,bounces=8):
        e=np.asarray(e,float); f=np.asarray(look,float)-e; f/=np.linalg.norm(f); r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f); a=np.tan(np.radians(fov)/2); q=lambda v:[*map(float,v),0.]
        s.v=dict(eye=q(e),fwd=q(f),right=q(r*a),up=[*map(float,u*a*H/W),float(2*a/W)],sky=q(s.D['sky']),w=W,h=H,frame=0,bounces=bounces,nlamp=len(s.D['lamps']),nstrip=len(s.D['strips']),npane=len(s.D['panes'])//2,mode=0); s.film=s.dev.create_buffer(usage=BUF,data=np.zeros(W*H*4,np.float32).view(np.uint8)); s.n=0; return s
    def go(s,n,seed=0):
        """``n`` more light paths a pixel; the card's own time for each round in ms."""
        T=[]; q=s.dev.create_query_pool(type=spy.QueryType.timestamp,count=2)
        for k in range(n):
            s.v['frame']=seed+s.n; T.append(s._run(s.k,[(s.v['w']+7)//8*8,(s.v['h']+7)//8*8,1],q)); s.n+=1
            if s.cards: s.fill(q)
        return T
    def picture(s): a=s.film.to_numpy().view(np.float32).reshape(s.v['h'],s.v['w'],4)/max(s.n,1); return a[...,:3].copy(),float(a[...,3].mean())
def tone(c,ex=1.): c=c*ex; c=c*(1+c/6)/(1+c); return (np.clip(c,0,1)**(1/2.2)*255+.5).astype(np.uint8)
