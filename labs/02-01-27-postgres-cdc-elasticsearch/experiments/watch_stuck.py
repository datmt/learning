"""E3d: sink RUNNING but not consuming after a 180 s ES outage with max.retries=100, retry.backoff.ms=5000. Does it ever unstick by itself?"""
import sys, lab
from lab import *
lab.SINK=sys.argv[1]; end=time.time()+int(sys.argv[2]); OUT="results/e03d_stuck_sink.log"
while time.time()<end:
    log(OUT,f"sink={states()[1] if lab.SRC else ''} consumer_lag={lag_total()} diff={diff()}"); time.sleep(30)
