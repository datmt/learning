"""E3c: show the sink's own retry waits (DEBUG on RetryUtil) during a 120 s ES outage, retry.backoff.ms=1000."""
import lab
from lab import *
OUT="results/e03c_retry_waits.log"
setup(sc_over={"max.retries":"100","retry.backoff.ms":"1000","read.timeout.ms":"10000"})
print(http("PUT",f"{CONNECT}/admin/loggers/io.confluent.connect.elasticsearch.RetryUtil",{"level":"TRACE"}))
t_start=time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime())
sh("docker stop cdclab-es-1"); psql("update products set v=v+1 where id<=3000"); time.sleep(120)
sh("docker start cdclab-es-1"); tu=time.time()
while time.time()-tu<600:
    time.sleep(5)
    try:
        if diff()["stale"]==0: break
    except Exception: pass
log(OUT,f"in sync {time.time()-tu:.0f}s after ES came back")
lines=sh(f"docker logs --since '{t_start.replace(' ','T')}Z' cdclab-connect-1 2>&1 | grep -E 'RetryUtil' | cut -c1-260",check=False)
open(OUT,"a").write(lines)
print(lines[-3000:])
