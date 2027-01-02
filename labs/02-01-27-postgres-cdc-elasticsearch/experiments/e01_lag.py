"""E1: end-to-end lag (commit -> searchable in ES) under steady write load, and the throughput ceiling."""
import sys, threading, statistics, json
from lab import *
OUT="results/e01_lag.log"
def fresh():
    reset(20000); import lab; put_connector(lab.SINK,sink_cfg()); put_connector(lab.SRC,source_cfg())
    wait_running(lab.SRC); wait_running(lab.SINK); r=wait_converged(180); log(OUT,f"initial sync {r}")
def probe(n_probes, stop, res):
    for i in range(n_probes):
        if stop.is_set(): break
        name=f"probe-{time.time_ns()}"
        pid=1+(i*7919)%20000
        psql(f"update products set name='{name}', v=v+1 where id={pid}")
        t0=time.time()
        while time.time()-t0<120:
            s,b=http("POST",f"{ES}/shop.public.products/_search",{"size":0,"query":{"term":{"name.keyword":name}}})
            if s==200 and b["hits"]["total"]["value"]>0: res.append(time.time()-t0); break
            time.sleep(0.01)
        else: res.append(None)
        time.sleep(0.5)
def pgbench(rate,secs,clients=8):
    open("/tmp/upd.sql","w").write("\\set id random(1,20000)\nupdate products set v=v+1, updated_at=clock_timestamp() where id=:id;\n")
    sh("docker cp /tmp/upd.sql cdclab-pg-1:/tmp/upd.sql")
    r=f"-R {rate}" if rate else ""
    return sh(f"docker exec cdclab-pg-1 pgbench -U postgres -n -f /tmp/upd.sql -c {clients} -j 4 -T {secs} {r} shop 2>&1 | grep -E 'tps|latency average|number of transactions actually'",check=False)
def pct(a,p): a=sorted(a); return a[min(len(a)-1,int(len(a)*p))]
for rate in [int(x) for x in (sys.argv[1:] or ["0","100","1000","5000","0"])]:
    fresh()
    res=[]; stop=threading.Event()
    th=threading.Thread(target=probe,args=(25,stop,res)); th.start()
    t0=time.time(); out=pgbench(rate,30); 
    stop.set(); th.join()
    drain,d=wait_converged(300)
    ok=[x for x in res if x is not None]
    log(OUT,f"RATE {'unlimited' if not rate else rate}/s pgbench: {out.strip().replace(chr(10),' | ')}")
    log(OUT,f"  probes={len(res)} lost={len(res)-len(ok)} lag p50={pct(ok,.5)*1000:.0f}ms p95={pct(ok,.95)*1000:.0f}ms max={max(ok)*1000:.0f}ms" if ok else "  no probe hit")
    log(OUT,f"  after load stop: time to zero diff = {drain}s diff={d}")
