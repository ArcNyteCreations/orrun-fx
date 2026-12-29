import json, sys, collections
own=("orrunfx","orrunrender")
for l in open(sys.argv[1]):
    d=json.loads(l)
    if d["s"]<float(sys.argv[2]): continue
    print(f"\n{d['label']}: {d['s']} s, {len(d['stacks'])} samples")
    c=collections.Counter()
    for _,rows in d["stacks"]:
        m=next((r for r in rows if r[0]=="MainThread"),None); g=next((r for r in rows if r[1]),None)
        def s(r,k=7): return " < ".join(x for x in r[3] if not x.startswith(("fz.py","scen.py","threading")))[:330] if r else "-"
        c[("MAIN gil" if m and m[1] else "MAIN nogil", s(m), "" if g is None or g[0]=="MainThread" else "GIL: "+g[0]+": "+s(g))]+=1
    for k,n in c.most_common(int(sys.argv[3]) if len(sys.argv)>3 else 3): print("  ",n,*k,sep=" | ")
