"""Another thread compiles / waits on the GPU: how long does this thread stand still? (what a window's thread would feel)"""
import threading, time, sys, os
import slangpy as spy
print(spy.__file__)
def work(i, n=14):  # a compute program heavy enough to take the driver a while
    b = "\n".join(f"  for(int j{k}=0;j{k}<(t.x%7)+3;j{k}++){{ x = sin(x*{k}.{i}+j{k})*cos(x+{k}); if(x>{k}.1) x=sqrt(abs(x))+pow(abs(x),1.{k}); }}" for k in range(n * 12))
    return "RWStructuredBuffer<float> o; [shader(\"compute\")][numthreads(8,8,1)] void main(uint3 t: SV_DispatchThreadID){ float x=t.x*0.1;\n" + b + "\n o[t.x%64]=x; }"
dev = spy.create_device(type=spy.DeviceType.vulkan, include_paths=[])
gaps = {}
def run(name, fn):
    done = []; err = []
    def job():
        try: fn()
        except Exception as e: err.append(repr(e)[:200])
        done.append(1)
    t0 = last = time.perf_counter(); worst = 0
    th = threading.Thread(target=job); th.start()
    while not done:
        time.sleep(.002); now = time.perf_counter(); worst = max(worst, now - last); last = now
    th.join(); print(f"{name}: job {time.perf_counter()-t0:.2f} s, this thread's longest stop {worst*1000:.0f} ms", *err, flush=True)
S = {}
run("translate and link", lambda: S.__setitem__("p", dev.link_program([(m := dev.load_module_from_source("m1", work(1)))], [m.entry_point("main")])))
run("make pipeline", lambda: S.__setitem__("pipe", dev.create_compute_pipeline(S["p"])))
buf = dev.create_buffer(size=256, usage=spy.BufferUsage.unordered_access | spy.BufferUsage.copy_source, struct_size=4)
def go():
    enc = dev.create_command_encoder()
    with enc.begin_compute_pass() as c:
        o = c.bind_pipeline(S["pipe"]); spy.ShaderCursor(o)["o"] = buf; c.dispatch([1600, 900, 1])
    dev.submit_command_buffer(enc.finish()); dev.wait()
run("draw and wait", go)
