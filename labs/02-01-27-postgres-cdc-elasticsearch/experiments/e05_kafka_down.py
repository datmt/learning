"""E5: stop Kafka under write load. Does Postgres notice? Does the slot pile up WAL? Recovery?"""
import lab
from lab import *
OUT="results/e05_kafka_down.log"
def snap(t0,tag):
    s,k=states()
    log(OUT,f"  t+{time.time()-t0:4.0f}s {tag:10s} src={s} sink={k} slot retained={psql('select pg_wal_lsn_diff(pg_current_wal_lsn(),restart_lsn) from pg_replication_slots')}B active={psql('select active from pg_replication_slots')}")
log(OUT,f"setup: {setup()}")
load=start_load(500,200); t0=time.time(); time.sleep(10); snap(t0,"steady")
sh("docker stop cdclab-kafka-1"); log(OUT,">>> kafka stopped"); ts=time.time()
while time.time()-ts<60:
    time.sleep(10); snap(t0,"kafka down")
sh("docker start cdclab-kafka-1"); log(OUT,">>> kafka started"); tu=time.time()
for _ in range(20):
    time.sleep(6); snap(t0,"kafka up")
    if load.poll() is not None and time.time()-tu>60: break
out,_=load.communicate(); log(OUT,"pgbench: "+" | ".join(l for l in out.splitlines() if "tps" in l or "actually" in l or "latency" in l))
r,d=wait_converged(300); log(OUT,f"converged: {r}s diff={d}")
