"""E2 (explain E1's constant ~1.44 s): time each hop of one change: commit -> Kafka -> ES get-by-id -> ES search.
Then sweep the suspects: ES refresh_interval, Debezium poll.interval.ms, sink linger.ms."""
import random, os, subprocess, threading, queue, json, statistics
import lab
from lab import *
JIT=os.environ.get("JIT")=="1"
OUT="results/e02b_lag_jittered.log" if JIT else "results/e02_lag_decompose.log"
def run_config(label, refresh="1s", poll=None, linger=None, n=20):
    reset(20000)
    sc=sink_cfg(); rc=source_cfg()
    if linger is not None: sc["linger.ms"]=str(linger)
    if poll is not None: rc["poll.interval.ms"]=str(poll)
    put_connector(lab.SINK,sc); put_connector(lab.SRC,rc); wait_running(lab.SRC); wait_running(lab.SINK); wait_converged(120)
    http("PUT",f"{ES}/shop.public.products/_settings",{"index":{"refresh_interval":refresh}})
    time.sleep(2)
    # tail the topic with wall-clock receipt times
    p=subprocess.Popen(["docker","exec","cdclab-kafka-1","/opt/kafka/bin/kafka-console-consumer.sh","--bootstrap-server","localhost:9092","--topic","shop.public.products","--property","print.value=true"],stdout=subprocess.PIPE,text=True,bufsize=1)
    seen={}
    def rd():
        for line in p.stdout:
            try:
                nm=json.loads(line)["name"]
                if nm.startswith("probe-") and nm not in seen: seen[nm]=time.time()
            except Exception: pass
    threading.Thread(target=rd,daemon=True).start(); time.sleep(3)
    rows=[]
    for i in range(n):
        name=f"probe-{time.time_ns()}"; pid=1+(i*7919)%20000
        psql(f"update products set name='{name}', v=v+1 where id={pid}"); t0=time.time()
        t_get=t_search=None
        while time.time()-t0<30 and (t_get is None or t_search is None):
            if t_get is None:
                s,b=http("GET",f"{ES}/shop.public.products/_doc/{pid}")
                if s==200 and b["_source"]["name"]==name: t_get=time.time()-t0
            if t_get is not None and t_search is None:
                s,b=http("POST",f"{ES}/shop.public.products/_search",{"size":0,"query":{"term":{"name.keyword":name}}})
                if s==200 and b["hits"]["total"]["value"]>0: t_search=time.time()-t0
            time.sleep(0.005)
        time.sleep(0.05)
        rows.append((seen.get(name,0)-t0 if name in seen else None,t_get,t_search)); time.sleep(random.uniform(0.3,1.7) if JIT else 0.4)
    p.kill()
    def med(k): 
        v=[r[k] for r in rows if r[k] is not None]; return f"{statistics.median(v)*1000:.0f}" if v else "n/a"
    def mx(k):
        v=[r[k] for r in rows if r[k] is not None]; return f"{max(v)*1000:.0f}" if v else "n/a"
    log(OUT,f"{label:38s} kafka p50={med(0)}ms | ES get-by-id p50={med(1)}ms max={mx(1)} | ES search p50={med(2)}ms max={mx(2)}")
if JIT:
    CONF=[("default, jittered probes",{"n":60}),("poll.interval.ms=50, jittered",{"poll":50,"n":60}),("refresh 100ms, jittered",{"refresh":"100ms","n":60}),("all three tuned, jittered",{"refresh":"100ms","poll":50,"linger":0,"n":60})]
else: CONF=[("default (refresh 1s, poll 500, linger100)",{}),
                 ("refresh_interval=100ms",{"refresh":"100ms"}),
                 ("poll.interval.ms=50",{"poll":50}),
                 ("linger.ms=0",{"linger":0}),
                 ("all three tuned",{"refresh":"100ms","poll":50,"linger":0}),
                 ("default again (noise check)",{})]
for label,kw in CONF:
    run_config(label,**kw)
