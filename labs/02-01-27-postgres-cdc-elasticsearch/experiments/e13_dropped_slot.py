"""E13: the slot disappears (failover to a standby / restore from backup) while the connector's stored offset remains."""
import lab
from lab import *
OUT="results/e13_dropped_slot.log"
def run(label,rc_over):
    log(OUT,f"=== {label}")
    log(OUT,f"  setup: {setup(rc_over=rc_over)}")
    sh("docker stop cdclab-connect-1")
    psql("update products set v=v+1, name='while-away '||id where id<=1000")
    psql(f"select pg_drop_replication_slot('{lab.SLOT}')"); log(OUT,"  1000 rows updated while connect is down, then the slot is dropped (what a failover or restore looks like)")
    sh("docker start cdclab-connect-1"); time.sleep(60)
    s,k=states(); log(OUT,f"  60 s after restart: src={s} sink={k}; slots in PG: {psql('select slot_name||$$ $$||active from pg_replication_slots') or 'none'}; diff={diff()}")
    psql("update products set v=v+1, name='after '||id where id between 5001 and 5100"); time.sleep(10)
    log(OUT,f"  100 new updates after restart: diff={diff()}")
    st=status(lab.SRC)
    if st["tasks"] and st["tasks"][0].get("trace"): log(OUT,"  trace: "+st["tasks"][0]["trace"].split("\n")[0][:300])
run("A. snapshot.mode=initial (default)",{})
run("B. snapshot.mode=when_needed",{"snapshot.mode":"when_needed"})
