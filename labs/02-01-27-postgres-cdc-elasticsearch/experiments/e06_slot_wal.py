"""E6: Debezium stops consuming (connect down) while writes continue. How fast does the slot retain WAL?
Then cap it with max_slot_wal_keep_size and see the slot go 'lost'. What does resume do, and how do you recover (incl. deletes made during the gap)?"""
import lab
from lab import *
OUT="results/e06_slot_wal.log"
def slotinfo():
    r=psql("select wal_status,coalesce(pg_wal_lsn_diff(pg_current_wal_lsn(),restart_lsn),-1),active,coalesce(safe_wal_size,-1) from pg_replication_slots where slot_name='%s'"%lab.SLOT)
    return r or "slot gone"
def wal_dir_mb(): return psql("select round(sum(size)/1048576) from pg_ls_waldir()")
open("/tmp/wide.sql","w").write("\\set id random(1,19500)\nupdate products set description=repeat(md5(random()::text),30), v=v+1, updated_at=clock_timestamp() where id=:id;\n")
log(OUT,f"setup: {setup()}")
sh("docker cp /tmp/wide.sql cdclab-pg-1:/tmp/wide.sql")
sh("docker stop cdclab-connect-1"); log(OUT,">>> connect (Debezium + sink) stopped; slot now has no consumer")
t0=time.time()
psql("delete from products where id>19500"); log(OUT,"  deleted 500 rows (ids 19501-20000) while the consumer is away")
ld=subprocess.Popen("docker exec cdclab-pg-1 pgbench -U postgres -n -f /tmp/wide.sql -c 4 -j 2 -T 150 -R 1500 shop",shell=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
samples=[]
while ld.poll() is None:
    time.sleep(15); ws,ret,act,safe=slotinfo().split("|")
    samples.append((time.time()-t0,float(ret))); log(OUT,f"  t+{time.time()-t0:4.0f}s slot wal_status={ws} retained={float(ret)/1048576:7.1f}MB active={act} wal_dir={wal_dir_mb()}MB")
out,_=ld.communicate(); (a,b)=samples[1],samples[-1]
log(OUT,f"  retention rate over run: {(b[1]-a[1])/1048576/((b[0]-a[0])/60):.0f} MB/min at ~1500 wide updates/s; pgbench: "+" ".join(l for l in out.splitlines() if "tps" in l))
log(OUT,"--- now cap the slot: max_slot_wal_keep_size=64MB and keep writing")
psql("alter system set max_slot_wal_keep_size='64MB'; select pg_reload_conf();")
ld=subprocess.Popen("docker exec cdclab-pg-1 pgbench -U postgres -n -f /tmp/wide.sql -c 4 -j 2 -T 60 -R 1500 shop",shell=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for i in range(6):
    time.sleep(10); psql("checkpoint"); log(OUT,f"  after checkpoint: slot {slotinfo()}")
ld.communicate(); psql("checkpoint"); log(OUT,f"  load over: slot {slotinfo()}")
log(OUT,"postgres log lines about the slot:\n"+sh("docker logs cdclab-pg-1 2>&1 | grep -iE 'slot|invalidat|removed' | tail -4",check=False))
sh("docker start cdclab-connect-1"); log(OUT,">>> connect restarted, waiting 60 s")
time.sleep(60)
s,k=states(); log(OUT,f"  src={s} sink={k}")
st=status(lab.SRC); 
if st and st["tasks"] and st["tasks"][0]["state"]=="FAILED": log(OUT,"  src trace: "+" | ".join(x.strip() for x in st["tasks"][0]["trace"].split("\n") if "Caused" in x or "Exception" in x)[:700])
log(OUT,f"  ES vs PG now: {diff()}")
# recovery R1: new connector name (fresh offsets) + new slot, snapshot into the EXISTING index
old=lab.SRC; http("DELETE",f"{CONNECT}/connectors/{old}"); time.sleep(3)
psql(f"select pg_drop_replication_slot(slot_name) from pg_replication_slots")
lab.SRC="src_r1"; lab.SLOT="slot_r1"; put_connector(lab.SRC,source_cfg()); wait_running(lab.SRC)
r,d=wait_converged(120); log(OUT,f"R1 re-snapshot into existing index (new connector, new slot): converged={r}s diff={d}")
# recovery R2: drop the index, snapshot again
http("DELETE",f"{CONNECT}/connectors/{lab.SRC}"); time.sleep(3); psql("select pg_drop_replication_slot(slot_name) from pg_replication_slots")
http("DELETE",f"{CONNECT}/connectors/{lab.SINK}"); time.sleep(2); http("DELETE",f"{ES}/shop.public.products")
sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic shop.public.products",check=False); time.sleep(3)
lab.SRC,lab.SINK,lab.SLOT="src_r2","sink_r2","slot_r2"; put_connector(lab.SINK,sink_cfg()); put_connector(lab.SRC,source_cfg()); wait_running(lab.SRC); wait_running(lab.SINK)
r,d=wait_converged(180); log(OUT,f"R2 fresh index + fresh topic + new connectors: converged={r}s diff={d}")
