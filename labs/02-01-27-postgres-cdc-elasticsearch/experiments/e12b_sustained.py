"""E12b: sustained offered load above what one sink task can apply. Backlog growth = offered - capacity."""
import lab, threading
from lab import *
OUT="results/e12b_sustained.log"
log(OUT,f"setup: {setup()}")
open("/tmp/multi.sql","w").write("\\set s random(1,19950)\nupdate products set v=v+1 where id between :s and :s+49;\n"); sh("docker cp /tmp/multi.sql cdclab-pg-1:/tmp/multi.sql")
def es_sum():
    s,b=http("POST",f"{ES}/shop.public.products/_search",{"size":0,"aggs":{"s":{"sum":{"field":"v"}}}}); return int(b["aggregations"]["s"]["value"])
def pg_sum(): return int(psql("select sum(v) from products"))
ld=subprocess.Popen("docker exec cdclab-pg-1 pgbench -U postgres -n -f /tmp/multi.sql -c 8 -j 4 -T 60 shop",shell=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
t0=time.time(); base=pg_sum(); prev=(t0,base,es_sum())
while ld.poll() is None:
    time.sleep(10); es_refresh(); t=time.time(); p=pg_sum(); e=es_sum()
    log(OUT,f"  t+{t-t0:3.0f}s offered {(p-prev[1])/(t-prev[0]):7.0f} rows/s, applied in ES {(e-prev[2])/(t-prev[0]):7.0f} rows/s, backlog {p-e:8d} events")
    prev=(t,p,e)
out,_=ld.communicate(); log(OUT,"pgbench: "+" ".join(l for l in out.splitlines() if "tps" in l))
t1=time.time()
while True:
    es_refresh(); p=pg_sum(); e=es_sum()
    if p==e: break
    time.sleep(5)
    if time.time()-t1>600: break
log(OUT,f"backlog drained {time.time()-t1:.0f}s after the load stopped; diff={diff()}")
