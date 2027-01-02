"""E4: SIGKILL the Connect worker (both connectors) mid-stream. Duplicates in Kafka? Gaps in ES?
Exact accounting: updates applied in Postgres = sum(v-1); update records in the topic (op=u) minus that = duplicates."""
import collections, sys
import lab
from lab import *
OUT="results/e04_kill_connect.log"
def topic_stats():
    out=sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic shop.public.products --from-beginning --timeout-ms 15000 --property print.value=true 2>/dev/null",check=False)
    ops=collections.Counter(); keys=collections.Counter()
    for l in out.splitlines():
        try: d=json.loads(l)
        except Exception: continue
        ops[d.get("__op")]+=1; keys[(d.get("__source_lsn"),d["id"],d.get("__op"))]+=1
    return ops, sum(c-1 for c in keys.values() if c>1)
def run(label,kill_after):
    log(OUT,f"=== {label}: kill at load t+{kill_after}s (offset.flush.interval.ms is 60000)")
    rc=source_cfg(**{"transforms.unwrap.add.fields":"source.lsn,op"})
    log(OUT,f"  setup: {setup(rc=rc)}")
    load=start_load(500,kill_after+45); time.sleep(kill_after)
    sh("docker kill cdclab-connect-1"); t=time.time(); log(OUT,"  >>> docker kill cdclab-connect-1")
    time.sleep(10); sh("docker start cdclab-connect-1",check=False); log(OUT,"  >>> connect restarted")
    for _ in range(40):
        time.sleep(3)
        try:
            s,k=states()
            if s.startswith("R/RUN") and k.startswith("R/RUN"): break
        except Exception: pass
    log(OUT,f"  both connectors RUNNING again {time.time()-t:.0f}s after the kill")
    load.wait(); r,d=wait_converged(180); log(OUT,f"  converged: {r}s diff={d}")
    applied=int(psql("select sum(v-1) from products")); ops,dup=topic_stats()
    log(OUT,f"  updates applied in PG={applied}; topic ops={dict(ops)}; update records beyond PG count={ops.get('u',0)-applied}; duplicate (lsn,id) pairs={dup}")
for k in (20,90): run("SIGKILL connect",k)
