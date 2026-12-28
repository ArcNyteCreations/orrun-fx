"""Watches another process from outside: argv = pid, mmap file, out jsonl. Heartbeat = perf ns (time.time) at 0, label at 64."""
import json, mmap, struct, subprocess, sys, time, shutil, os
pid, mm, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
THR = float(os.environ.get("FZ_THR", ".1"))
spy = shutil.which("py-spy", path=os.path.dirname(sys.executable)) or shutil.which("py-spy") or "py-spy"
f = open(mm, "r+b"); m = mmap.mmap(f.fileno(), 512)
o = open(out, "a", buffering=1, encoding="utf-8")
def rd(): return struct.unpack("d", m[:8])[0], m[64:320].split(b"\0")[0].decode("utf-8", "replace")
seen = None; stacks = []
while True:
    b, lab = rd()
    if b < 0: break
    now = time.time(); late = now - b
    if late > THR:
        if seen is None or seen[0] != b: seen = (b, lab); stacks = []
        gap = .02 if late < 1 else (.15 if late < 10 else 1.0)
        try:
            r = subprocess.run([spy, "dump", "--json", "--nonblocking", "--pid", str(pid)], capture_output=True, text=True, timeout=20)
            th = json.loads(r.stdout)
            rows = []
            for t in th:
                fr = [f"{os.path.basename(x['filename'])}:{x['line']}:{x['name']}" for x in t["frames"]]
                main = t["thread_name"] == "MainThread"
                if main or t.get("owns_gil") or t.get("active"):
                    rows.append([t["thread_name"] or "?", bool(t.get("owns_gil")), bool(t.get("active")), fr[:14]])
            stacks.append((round(time.time() - b, 2), rows))
        except Exception as e:
            stacks.append((round(time.time() - b, 2), [["err", 0, 0, [repr(e)[:200], ""]]]))
        time.sleep(gap)
    else:
        if seen is not None and stacks is not None:
            pass
        time.sleep(.01)
    nb, _ = rd()
    nb = nb if nb >= 0 else time.time()  # the run ended during this stop
    if seen is not None and nb != seen[0]:
        o.write(json.dumps({"label": seen[1], "s": round(m_next(seen[0], nb), 3) if False else round(nb - seen[0], 3), "stacks": stacks}) + "\n")
        seen = None; stacks = []
    if not (os.path.exists(f"/proc/{pid}") if os.name == "posix" else True): break
