import json,sys,collections,statistics as st
def load(p): 
    for l in open(p):
        try: yield json.loads(l)
        except Exception: pass
P=sys.argv[1]
for c in (2560,4096,8192):
    for a in "SO":
        d=collections.defaultdict(collections.Counter); names=[]
        for r in load(f"{P}/{a}-{c}-d1.ndjson"):
            if r.get("k")=="d": d[r.get("s")][r.get("kn") if isinstance(r.get("kn"),str) else (r.get("name") or r.get("kernel"))]+=1
        subs=sorted(d)[-20:]; tot=[sum(d[s].values()) for s in subs]
        sd={k:v for k,v in d[subs[len(subs)//2]].items() if k and ('Sdpa' in str(k) or 'Rope' in str(k))}
        g=[r["dur"]/1e6 for r in load(f"{P}/{a}-{c}-d0.ndjson") if r.get("k")=="s"][-24:]
        print(c,a,"disp/token",st.median(tot),(min(tot),max(tot)),"GPU ms/token med %.2f"%st.median(g),sd)
