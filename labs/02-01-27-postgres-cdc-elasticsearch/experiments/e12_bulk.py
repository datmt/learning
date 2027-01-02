"""E12: throughput limits. 1M-row snapshot, then one transaction that updates all 1M rows. Watch CPU/memory and Postgres spill."""
import threading, lab
from lab import *
OUT="results/e12_bulk.log"
stop=False; peak={}
def stats():
    while not stop:
        for l in sh("docker stats --no-stream --format '{{.Name}} {{.CPUPerc}} {{.MemUsage}}' cdclab-connect-1 cdclab-es-1 cdclab-pg-1 cdclab-kafka-1",check=False).splitlines():
            n,c,m=l.split()[0],float(l.split()[1].strip('%')),l.split()[2]
            mb=float(m.replace('GiB','')) *1024 if 'GiB' in m else float(m.replace('MiB',''))
            p=peak.setdefault(n,[0,0]); p[0]=max(p[0],c); p[1]=max(p[1],mb)
        time.sleep(2)
reset(1)   # clean state, 1 row
http("DELETE",f"{ES}/shop.public.products")
psql("truncate products"); psql("insert into products(id,name,description,price) select g,'product '||g,repeat('lorem ipsum dolor sit amet ',10)||g,(g%1000)+0.99 from generate_series(1,1000000) g")
log(OUT,f"1M rows in PG: table size {psql(chr(115)+'elect pg_size_pretty(pg_total_relation_size($$products$$::regclass))'.replace('$$',chr(39)))}")
th=threading.Thread(target=stats,daemon=True); th.start()
t0=time.time(); put_connector(lab.SINK,sink_cfg()); put_connector(lab.SRC,source_cfg()); wait_running(lab.SRC)
while True:
    c=es_count() or 0
    if c>=1000000: break
    if int(time.time()-t0)%20==0: log(OUT,f"  snapshot progress: {c} docs after {time.time()-t0:.0f}s")
    time.sleep(1)
r,d=wait_converged(600); log(OUT,f"snapshot of 1M rows: {time.time()-t0:.0f}s total ({1000000/(time.time()-t0):.0f} docs/s); diff={d}")
log(OUT,f"peak so far (cpu%, MiB): {peak}")
peak.clear()
t1=time.time(); psql("update products set v=v+1, updated_at=clock_timestamp()"); t_commit=time.time()-t1
log(OUT,f"single transaction updating all 1M rows committed in {t_commit:.0f}s")
last=0; 
while True:
    time.sleep(5); dd=diff()
    if int(time.time()-t1)%30<5: log(OUT,f"  +{time.time()-t1:.0f}s stale={dd['stale']}")
    if dd["stale"]==0: break
    if time.time()-t1>900: break
log(OUT,f"bulk update reached ES after {time.time()-t1:.0f}s from start of the transaction ({time.time()-t1-t_commit:.0f}s after commit); ~{1000000/(time.time()-t1-t_commit):.0f} docs/s through the pipe")
log(OUT,f"peak during bulk update (cpu%, MiB): {peak}")
log(OUT,"postgres slot spill stats: "+psql("select slot_name,spill_txns,spill_count,pg_size_pretty(spill_bytes) from pg_stat_replication_slots"))
stop=True
