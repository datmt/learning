"""E3b: recovery time after an ES outage when max.retries is large. Scales with retry.backoff.ms?"""
import lab
from lab import *
OUT="results/e03b_retry_backoff.log"
def run(outage,backoff):
    log(OUT,f"=== outage {outage}s, max.retries=100, retry.backoff.ms={backoff}")
    setup(sc_over={"max.retries":"100","retry.backoff.ms":str(backoff),"read.timeout.ms":"10000"})
    sh("docker stop cdclab-es-1"); ts=time.time()
    psql("update products set v=v+1 where id<=3000")
    time.sleep(outage); sh("docker start cdclab-es-1"); tu=time.time()
    while time.time()-tu<900:
        time.sleep(5)
        try:
            if diff()["stale"]==0: break
        except Exception: pass
    log(OUT,f"  ES back at +{tu-ts:.0f}s; fully in sync {time.time()-tu:.0f}s after ES came back; sink={states()[1]} diff={diff() if time.time()-tu<900 else 'timeout'}")
for o,b in [(60,1000),(60,5000),(180,1000),(180,5000)]: run(o,b)
