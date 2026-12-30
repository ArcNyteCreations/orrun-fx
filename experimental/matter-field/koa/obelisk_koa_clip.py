"""One clip of the koa board on cards, for the workflow's cmd (a script without arguments), into recipe-test/koa on the PC."""
import glob,os,pathlib,sys,time; H=pathlib.Path(__file__).resolve().parent; T=H.parents[2]
sys.path[:0]=[str(T/'experimental/orrun-render/src'),str(T/'src'),str(H)]
from koa import Koa,tone,save
out=os.path.join(glob.glob('C:/Users/*/Cgen/*/recipe-test')[0],'koa'); K=Koa(True,1<<24); t=time.time()
for k in range(96): save(f'{out}/soft_{k:03d}.png',tone(K.draw(k,1920,1080,384,2)))
print('KOA clip',round(time.time()-t,1),'s',K.made,'cards',flush=True); os._exit(0)
