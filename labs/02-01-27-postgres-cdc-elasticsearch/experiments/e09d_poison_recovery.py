"""E9d: the sink task died on a poison record. Does a plain restart help? How do you get past it exactly?"""
import lab
from lab import *
OUT="results/e09d_poison_recovery.log"
def committed():
    for l in consumer_lag(lab.SINK).splitlines():
        p=l.split()
        if len(p)>=6 and p[1]=="shop.public.products": return int(p[2]),int(p[3])
log(OUT,f"setup: {setup()}")
psql("alter table products add column meta int; update products set meta=1, v=v+1 where id<=100"); time.sleep(5)
psql("alter table products alter column meta type text using meta::text")
psql("update products set meta='not-a-number', v=v+1 where id=50")
psql("update products set v=v+1 where id between 1000 and 1099"); time.sleep(5)
psql("update products set v=v+1 where id between 2000 and 2099")
time.sleep(10); s,k=states(); log(OUT,f"1. task after the poison + later updates: sink={k} diff={diff()} committed/end={committed()}")
http("POST",f"{CONNECT}/connectors/{lab.SINK}/tasks/0/restart"); time.sleep(5)
psql("update products set v=v+1 where id between 3000 and 3099"); time.sleep(15)
s,k=states(); log(OUT,f"2. plain task restart + 100 more updates: sink={k} diff={diff()}")
scan=sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server localhost:9092 --topic shop.public.products --partition 0 --offset 20000 --timeout-ms 8000 --property print.offset=true --property print.value=true 2>/dev/null",check=False)
poff=[int(l.split("\t")[0].split(":")[1]) for l in scan.splitlines() if "not-a-number" in l][0]
log(OUT,f"3. found the poison record in the topic at offset {poff} (scan of the topic)")
http("PUT",f"{CONNECT}/connectors/{lab.SINK}/stop"); time.sleep(10)
sh(f"docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server localhost:9092 --group connect-{lab.SINK} --topic shop.public.products:0 --reset-offsets --to-offset {poff+1} --execute 2>&1 | tail -2")
http("PUT",f"{CONNECT}/connectors/{lab.SINK}/resume"); time.sleep(20)
s,k=states(); log(OUT,f"4. after moving the committed offset to {poff+1} and resuming: sink={k} diff={diff()} (row 50 is the one the sink never got)")
psql("update products set v=v+1 where id between 4000 and 4099"); time.sleep(15)
s,k=states(); log(OUT,f"5. another 100 updates: sink={k} diff={diff()}")
psql("update products set meta='7', v=v+1 where id=50"); time.sleep(8)
s,k=states(); log(OUT,f"6. repair row 50 in Postgres (valid value, new event): sink={k} diff={diff()}")
