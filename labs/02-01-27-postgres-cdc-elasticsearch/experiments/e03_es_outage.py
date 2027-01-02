"""E3: stop Elasticsearch while writes continue. What does the sink do, what is lost, how long to recover?"""
import sys
import lab
from lab import *
OUT="results/e03_es_outage.log"
def timeline(t0,label):
    s,k=states(); lag=lag_total()
    log(OUT,f"  t+{time.time()-t0:5.0f}s  {label:9s} src={s} sink={k} consumer_lag={lag} slot_lag={psql('select pg_wal_lsn_diff(pg_current_wal_lsn(),confirmed_flush_lsn) from pg_replication_slots limit 1')}B")
def run(outage, cfgname, sc=None, restart_on_fail=False, tps=200):
    log(OUT,f"=== outage {outage}s, sink cfg: {cfgname}, load {tps} updates/s")
    log(OUT,f"  setup: {setup(sc=sc)}")
    total=outage+150
    load=start_load(tps,total); t0=time.time(); time.sleep(10); timeline(t0,"steady")
    sh("docker stop cdclab-es-1"); log(OUT,"  >>> ES stopped"); t_stop=time.time()
    while time.time()-t_stop<outage: time.sleep(5); timeline(t0,"ES down")
    sh("docker start cdclab-es-1"); log(OUT,"  >>> ES started"); t_up=time.time()
    failed_at=None
    for _ in range(60):
        time.sleep(5); timeline(t0,"ES back")
        k=status(lab.SINK)
        if k and any(t["state"]=="FAILED" for t in k["tasks"]) and restart_on_fail and not failed_at:
            failed_at=time.time(); log(OUT,"  >>> task FAILED, issuing restart (what an operator/alert would do)")
            http("POST",f"{CONNECT}/connectors/{lab.SINK}/tasks/0/restart")
        if time.time()-t_up>40 and load.poll() is not None: break
    load.wait(); 
    r,d=wait_converged(300); log(OUT,f"  converged after load stop: {r}s diff={d}")
    k=status(lab.SINK); log(OUT,"  final sink state: "+json.dumps({"c":k["connector"]["state"],"tasks":[t["state"] for t in k["tasks"]]}))
    if any(t["state"]=="FAILED" for t in k["tasks"]): log(OUT,"  FAILED trace head: "+k["tasks"][0]["trace"].split("\n")[0][:300])
    return d
if __name__=="__main__":
    run(30,"max.retries=5,backoff 1s (my default)")
    run(30,"max.retries=5 + operator restart",restart_on_fail=True)
    run(180,"max.retries=5 + operator restart",restart_on_fail=True)
    run(180,"max.retries=100, backoff 5s, read.timeout 30s",sc=sink_cfg(**{"max.retries":"100","retry.backoff.ms":"5000","read.timeout.ms":"30000"}))
