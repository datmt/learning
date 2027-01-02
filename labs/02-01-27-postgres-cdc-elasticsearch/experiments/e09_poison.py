"""E9: one bad record. A value ES cannot index (string into a numeric-mapped field)."""
import lab
from lab import *
OUT="results/e09_poison.log"
def run(label,sc):
    log(OUT,f"=== {label}")
    log(OUT,f"  setup: {setup(sc=sc)}")
    psql("alter table products add column meta int; update products set meta=1, v=v+1 where id<=100"); time.sleep(5)  # dynamic mapping: meta -> long
    psql("alter table products alter column meta type text using meta::text"); 
    psql("update products set meta='not-a-number', v=v+1 where id=50"); t=time.time()  # the poison row
    psql("update products set v=v+1 where id between 1000 and 1999")                     # 1000 good rows behind it
    for i in range(8):
        time.sleep(5); s,k=states(); log(OUT,f"  +{(i+1)*5:2d}s src={s} sink={k} diff={diff()}")
    st=status(lab.SINK)
    for t_ in st["tasks"]:
        if t_.get("trace"): log(OUT,"  trace: "+" | ".join(x.strip() for x in t_["trace"].split("\n") if "Caused by" in x)[:500])
    psql("update products set v=v+1 where id between 2000 and 2099"); time.sleep(8)
    log(OUT,f"  a later good update (ids 2000-2099) reached ES? diff={diff()}")
run("A. defaults (behavior.on.malformed.documents=fail)",sink_cfg())
run("B. behavior.on.malformed.documents=warn (skip + log)",sink_cfg(**{"behavior.on.malformed.documents":"warn"}))
run("C. errors.tolerance=all + dead letter queue",sink_cfg(**{"errors.tolerance":"all","errors.deadletterqueue.topic.name":"dlq.products","errors.deadletterqueue.context.headers.enable":"true","errors.deadletterqueue.topic.replication.factor":"1","behavior.on.malformed.documents":"fail"}))
out=sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic dlq.products --from-beginning --timeout-ms 8000 --property print.headers=true 2>/dev/null | head -c 900",check=False)
log(OUT,"  DLQ content (head): "+out.replace("\n"," ")[:900])
