"""E10: (A) does the sink version docs? recreate the topic and see whether new events are silently rejected;
(B) ordering with 3 partitions + 3 sink tasks; (C) replay the whole topic into a current index."""
import lab
from lab import *
OUT="results/e10_versions.log"
def ver(i): 
    s,b=http("GET",f"{ES}/shop.public.products/_doc/{i}"); return b.get("_version"),b["_source"].get("v"),b["_source"].get("name")
log(OUT,"=== A. topic recreated: Kafka offsets restart at 0 while ES docs carry a higher _version")
log(OUT,f"  setup: {setup()}")
ld=start_load(1000,40); ld.wait(); wait_converged(60)
log(OUT,f"  after 40k updates: doc 7 (_version, v, name) = {ver(7)}; topic end offset={lag_total() is None and 'n/a'}")
end=sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server localhost:9092 --topic shop.public.products 2>&1 | tail -1").strip(); log(OUT,f"  topic end offset: {end}")
# tear down connectors + topic + slot, keep the ES index
for n in (lab.SRC,lab.SINK): http("DELETE",f"{CONNECT}/connectors/{n}")
time.sleep(3); psql("select pg_drop_replication_slot(slot_name) from pg_replication_slots")
sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic shop.public.products"); time.sleep(3)
lab.new_run(); put_connector(lab.SINK,sink_cfg()); put_connector(lab.SRC,source_cfg()); wait_running(lab.SRC); wait_running(lab.SINK); time.sleep(10)
psql("update products set name='renamed '||id, v=v+1000 where id<=2000"); time.sleep(10)
d=diff(); log(OUT,f"  after recreating topic (ES index kept) and renaming 2000 rows in Postgres: diff={d}")
log(OUT,f"  doc 7 now (_version, v, name) = {ver(7)}   (Postgres has v={psql('select v from products where id=7')})")
log(OUT,"=== B. 3 partitions, 3 sink tasks: per-row ordering")
reset(20000)
sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --topic shop.public.products --partitions 3 --replication-factor 1")
put_connector(lab.SINK,sink_cfg(**{"tasks.max":"3"})); put_connector(lab.SRC,source_cfg()); wait_running(lab.SRC); wait_running(lab.SINK)
log(OUT,f"  snapshot: {wait_converged(120)}")
open("/tmp/hot.sql","w").write("\\set id random(1,50)\nupdate products set v=v+1 where id=:id;\n"); sh("docker cp /tmp/hot.sql cdclab-pg-1:/tmp/hot.sql")
sh("docker exec cdclab-pg-1 pgbench -U postgres -n -f /tmp/hot.sql -c 8 -j 4 -T 30 shop | grep -E 'tps'")
r,d=wait_converged(120); log(OUT,f"  30 s of updates on only 50 hot rows from 8 clients: converged {r}s diff={d}")
per=sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server localhost:9092 --topic shop.public.products").split()
log(OUT,f"  records per partition: {per}")
log(OUT,"=== C. replay the whole topic into an index that is already current")
http("PUT",f"{CONNECT}/connectors/{lab.SINK}/stop"); time.sleep(8)
ld=start_load(300,25); ld.wait(); 
http("PUT",f"{CONNECT}/connectors/{lab.SINK}/resume"); wait_converged(60); 
http("PUT",f"{CONNECT}/connectors/{lab.SINK}/stop"); time.sleep(8)
sh(f"docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server localhost:9092 --group connect-{lab.SINK} --topic shop.public.products --reset-offsets --to-earliest --execute 2>&1 | tail -1")
http("PUT",f"{CONNECT}/connectors/{lab.SINK}/resume"); t0=time.time(); worst=0; n=0
while time.time()-t0<40:
    d=diff(); worst=max(worst,d["stale"]); n+=1
    time.sleep(1)
log(OUT,f"  replayed from offset 0 (samples={n}): worst stale count seen during replay={worst}; final diff={diff()}")
