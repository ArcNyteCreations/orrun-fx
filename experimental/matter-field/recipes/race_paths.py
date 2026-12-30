"""python race_paths.py FOLDER [quick]: light paths with real metals and glass, recipes against bricks. The scene is private: numbers are printed, pictures go to that
folder only. One side a process, so that nothing else sits on the card."""
import sys,os,json,glob,pickle,time,subprocess,threading,numpy as np; from pathlib import Path
say=lambda *a:print('RP',*a,flush=True); NAMES=('recipes','bricks, tuned','bricks, as the app')
VIEWS={'room':((6.6,2.6,1.9),(.6,-.4,2.6),66),'pane':((2.7,-.75,1.75),(.35,.02,1.55),44),'metal':((2.6,1.9,1.35),(1.35,1.15,.95),40)}
def one(folder,who,look,quick):
    from corner import Corner; from recipes import Recipes; from bricks import Tuned,App; from paths import Paths; from orrunrender.slang import renderer as RR
    C=Corner(folder+'/corner_glass.json'); t=time.perf_counter()
    if who==0: side=Recipes(RR.make_device('vulkan'),C.progs,smin=.00625,smax=.05,most=4,caps=(1<<24,1<<21)); side.all(); side.place(C.which,C.mats)
    else:
        b={}; [b.update(pickle.load(open(f,'rb'))) for f in glob.glob(folder+'/parts/part*.pkl')+glob.glob(folder+'/parts/gl_*.pkl')]; st=[b[x] for x in C.names]; side=Tuned(RR.make_device('vulkan'),st,C.which,C.mats) if who==1 else App(None,st,C.which,C.mats)
    say(NAMES[who],'full recipe' if look else 'fixed numbers','| card',side.dev.info.adapter_name,'| shapes ready after',round(time.perf_counter()-t,1),'s')
    P=Paths(who,side,C.D,C.which,look); W,H,n=(240,136,3) if quick else (1920,1080,32); t=time.perf_counter(); P.view(*VIEWS['room'],64,64).go(1); say('program ready after',round(time.perf_counter()-t+P.compile,1),'s'); out={}
    for v,c in VIEWS.items():
        P.view(*c,W,H); P.go(1 if quick else 12,9000); P.view(*c,W,H); clock=[]; stop=threading.Event()     # a warm-up first, so the card is at its working speed
        def watch():
            while not stop.is_set():
                try: clock.append([float(x) for x in subprocess.run(['nvidia-smi','--query-gpu=clocks.sm,utilization.gpu','--format=csv,noheader,nounits','-i','0'],capture_output=True,text=True,timeout=5).stdout.split(',')])
                except Exception: return
                stop.wait(.3)
        th=threading.Thread(target=watch); th.start(); T=np.array(P.go(n)); stop.set(); th.join(); c_,rays=P.picture(); q=np.percentile(T,[25,50,75]); px=W*H
        say(v,f'{q[1]:.2f} ms a sample (quarter to quarter {q[0]:.2f} to {q[2]:.2f})',f'{rays*px/q[1]/1e3:.0f} Mrays/s, {rays:.2f} rays a path','mean light',c_.mean().round(4),'clock and use',np.median(clock,0) if clock else 'not read'); out[v]=[q[1],rays,float(c_.mean())]
        if look and T.mean()<400: P.go(4 if quick else 224); c_,_=P.picture()       # a cleaner picture, not timed
        if look: np.save(f'{folder}/out_{who}_{v}.npy',c_.astype(np.float16))
    say('RESULT',json.dumps({'who':who,'look':look,**out}))
if __name__=='__main__':
    if len(sys.argv)>4: one(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=='1'); os._exit(0)
    quick='quick' in sys.argv
    for who in(0,1,2):
        for look in(1,0):
            try: r=subprocess.run([sys.executable,__file__,sys.argv[1],str(who),str(look),str(int(quick))],capture_output=True,text=True,timeout=300); ok='RESULT' in r.stdout; print('\n'.join(l for l in r.stdout.splitlines() if l.startswith('RP')),'' if ok else 'failed: '+r.stderr[-600:],flush=True)
            except subprocess.TimeoutExpired: ok=False; say(NAMES[who],'took more than 5 minutes, stopped')
            if not ok: break
