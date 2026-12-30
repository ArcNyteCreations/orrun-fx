"""The koa board's clips for the workflow's cmd (a script without arguments), into recipe-test/koa on the PC: 96 frames of the full wood and
96 of the same wood on cards. First the drawing times, and how steady both are from frame to frame."""
import glob,os,pathlib,sys,time; H=pathlib.Path(__file__).resolve().parent; T=H.parents[2]
sys.path[:0]=[str(T/'experimental/orrun-render/src'),str(T/'src'),str(H)]
import numpy as np; from scipy.ndimage import gaussian_filter as G; from koa import Koa,tone,save
small='KOA_SMALL' in os.environ; W,HH,N,F=(480,270,16,range(0,96,32)) if small else (1920,1080,384,range(96)); say=lambda *a:print('KOA',*a,flush=True)
out=os.environ.get('KOA_OUT') or os.path.join(glob.glob('C:/Users/*/Cgen/*/recipe-test')[0],'koa'); os.makedirs(out,exist_ok=True); t0=time.time(); full,card=Koa(),Koa(True,1<<(20 if small else 24)); say('card',full.dev.info.adapter_name)
def timed(K,k,look,n): t=time.perf_counter(); a=K.draw(k,W,HH,n,look); return a,(time.perf_counter()-t)*1e3
timed(full,0,0,N//4); _,t=timed(card,0,2,N//4); say(f'first picture with cards, all filling and warm-up in it: {t:.0f} ms for {N//4} samples; {card.made} cards, {card.fill_s*1e3:.0f} ms of it filling')
for k in(0,24,48):
    r={0:[],2:[]}; made=card.made
    for _ in range(3): r[0].append(timed(full,k,0,N)[1]); r[2].append(timed(card,k,2,N)[1])
    say(f'pose {k}: {N} samples, full {min(r[0]):.0f} to {max(r[0]):.0f} ms, cards {min(r[2]):.0f} to {max(r[2]):.0f} ms, new cards {card.made-made}, reads without one {card.missed}')
L=lambda a:G(np.log(a.mean(-1)+.01),1.0)                                # flicker: what is left of a frame after the middle of its two neighbours
for k in(12,40,70):
    f,g=([[L(K.draw(k+j,W,HH,N,look,seed=s)) for j in range(3)] for K,look,s in((full,0,0),(full,0,1))]); c=[L(card.draw(k+j,W,HH,N,2,seed=2)) for j in range(3)]; q=lambda a:a[1]-(a[0]+a[2])/2; a,b,d=q(f),q(g),q(c)
    say(f'frames {k} to {k+2}: change against full, full again {np.std(a-b):.5f}, cards {np.std(a-d):.5f}; still picture, full again {np.std(f[1]-g[1]):.5f}, cards {np.std(f[1]-c[1]):.5f}')
for K,look in((full,0),(card,2)):
    t=time.time(); made=card.made
    for k in F: save(f'{out}/koa{look}_{k:03d}.png',tone(K.draw(k,W,HH,N,look)))
    say('clip',look,round(time.time()-t,1),'s with saving, new cards',card.made-made)
say('done',round(time.time()-t0,1),'s'); os._exit(0)
