"""The koa board's clip for the workflow's cmd (a script without arguments): 96 frames of the full wood into recipe-test/koa on the PC,
then a few of the same wood as a painted picture."""
import glob,os,pathlib,sys,time; H=pathlib.Path(__file__).resolve().parent; T=H.parents[2]
sys.path[:0]=[str(T/'experimental/orrun-render/src'),str(T/'src'),str(H)]
from koa import Koa,tone,save
out=os.path.join(glob.glob('C:/Users/*/Cgen/*/recipe-test')[0],'koa'); os.makedirs(out,exist_ok=True); K=Koa(); t=time.time()
for look,n,cap in((0,384,480),(1,128,660)):
    for k in range(96):
        if time.time()-t>cap: print('KOA stopped at the time cap',look,k,flush=True); break
        save(f'{out}/koa{look}_{k:03d}.png',tone(K.draw(k,1920,1080,n,look)))
        if k%12==0: print('KOA',look,k,round(time.time()-t,1),'s',flush=True)
print('KOA done',round(time.time()-t,1),'s',flush=True); os._exit(0)
