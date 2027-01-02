"""E5b: Kafka down for 5 minutes (longer than the producer delivery timeout of 120 s)."""
import lab
from lab import *
OUT="results/e05b_kafka_long.log"
log(OUT,f"setup: {setup()}")
ld=start_load(300,420); t0=time.time(); time.sleep(10)
sh("docker stop cdclab-kafka-1"); log(OUT,">>> kafka stopped"); ts=time.time()
while time.time()-ts<300:
    time.sleep(20); s,k=states()
    log(OUT,f"  t+{time.time()-t0:4.0f}s kafka down: src={s} slot retained={psql('select pg_wal_lsn_diff(pg_current_wal_lsn(),restart_lsn) from pg_replication_slots')}B")
sh("docker start cdclab-kafka-1"); log(OUT,">>> kafka started")
for i in range(12):
    time.sleep(10); s,k=states(); log(OUT,f"  t+{time.time()-t0:4.0f}s kafka up: src={s} sink={k} diff={diff()}")
ld.communicate(); r,d=wait_converged(240); log(OUT,f"final: converged {r}s diff={d}")
st=status(lab.SRC)
for t in st["tasks"]:
    if t.get("trace"): log(OUT,"src trace: "+" | ".join(x.strip() for x in t["trace"].split("\n") if "Caused" in x or "Exception" in x)[:500])
