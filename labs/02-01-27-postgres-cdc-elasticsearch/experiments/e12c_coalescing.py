"""E12c: does the sink apply every event, or fewer documents than events? Compare ES indexing counters with Debezium events."""
import lab
from lab import *
OUT="results/e12c_coalescing.log"
log(OUT,f"setup: {setup()}")
def itotal(): return http("GET",f"{ES}/shop.public.products/_stats/indexing")[1]["_all"]["primaries"]["indexing"]["index_total"]
def end_offset(): return int(sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server localhost:9092 --topic shop.public.products").strip().split(":")[-1])
i0,o0=itotal(),end_offset()
open("/tmp/multi.sql","w").write("\\set s random(1,19950)\nupdate products set v=v+1 where id between :s and :s+49;\n"); sh("docker cp /tmp/multi.sql cdclab-pg-1:/tmp/multi.sql")
sh("docker exec cdclab-pg-1 pgbench -U postgres -n -f /tmp/multi.sql -c 8 -j 4 -T 20 shop | grep tps")
wait_converged(120); i1,o1=itotal(),end_offset()
log(OUT,f"events written to the Kafka topic: {o1-o0}; documents the sink indexed into ES (index_total delta): {i1-i0}; diff={diff()}")
