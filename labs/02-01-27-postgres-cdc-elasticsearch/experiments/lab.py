"""Shared helpers for the CDC lab. Runs on the lab host next to the compose stack."""
import json, subprocess, time, urllib.request, urllib.error
SRC="src"; SINK="sink"; SLOT="cdc_slot"
CONNECT="http://localhost:28083"; ES="http://localhost:29200"
def sh(cmd, check=True):
    r=subprocess.run(cmd,shell=True,capture_output=True,text=True)
    if check and r.returncode: raise RuntimeError(f"{cmd}\n{r.stderr}")
    return r.stdout
def psql(sql, db="shop"):
    r=subprocess.run(["docker","exec","-i","cdclab-pg-1","psql","-U","postgres","-d",db,"-X","-A","-t","-v","ON_ERROR_STOP=1"],input=sql,capture_output=True,text=True)
    if r.returncode: raise RuntimeError(r.stderr)
    return r.stdout.strip()
def http(method,url,body=None):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(url,data=data,method=method,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=60) as r:
            t=r.read().decode(); return r.status,(json.loads(t) if t else None)
    except urllib.error.HTTPError as e:
        t=e.read().decode()
        try: return e.code,json.loads(t)
        except Exception: return e.code,t
def source_cfg(**over):
    c={"connector.class":"io.debezium.connector.postgresql.PostgresConnector",
     "database.hostname":"pg","database.port":"5432","database.user":"postgres","database.password":"lab","database.dbname":"shop",
     "topic.prefix":"shop","table.include.list":"public.products","plugin.name":"pgoutput","slot.name":SLOT,
     "publication.name":"cdc_pub","publication.autocreate.mode":"disabled","snapshot.mode":"initial",
     "key.converter":"org.apache.kafka.connect.json.JsonConverter","key.converter.schemas.enable":"false",
     "value.converter":"org.apache.kafka.connect.json.JsonConverter","value.converter.schemas.enable":"false",
     "transforms":"unwrap","transforms.unwrap.type":"io.debezium.transforms.ExtractNewRecordState",
     "transforms.unwrap.delete.tombstone.handling.mode":"tombstone",
     "decimal.handling.mode":"double","heartbeat.interval.ms":"10000"}
    c.update(over); return c
def sink_cfg(**over):
    c={"connector.class":"io.confluent.connect.elasticsearch.ElasticsearchSinkConnector","tasks.max":"1",
     "topics":"shop.public.products","connection.url":"http://es:9200","type.name":"_doc",
     "key.ignore":"false","schema.ignore":"true","behavior.on.null.values":"delete",
     "key.converter":"org.apache.kafka.connect.json.JsonConverter","key.converter.schemas.enable":"false",
     "value.converter":"org.apache.kafka.connect.json.JsonConverter","value.converter.schemas.enable":"false",
     "transforms":"k","transforms.k.type":"org.apache.kafka.connect.transforms.ExtractField$Key","transforms.k.field":"id",
     "flush.timeout.ms":"10000","max.retries":"5","retry.backoff.ms":"1000","read.timeout.ms":"10000","linger.ms":"100","batch.size":"2000"}
    c.update(over); return c
def put_connector(name,cfg):
    s,b=http("PUT",f"{CONNECT}/connectors/{name}/config",cfg)
    if s>=300: raise RuntimeError(f"{name}: {s} {b}")
def status(name):
    s,b=http("GET",f"{CONNECT}/connectors/{name}/status")
    return b if s==200 else None
def wait_running(name,t=90):
    end=time.time()+t
    while time.time()<end:
        st=status(name)
        if st and st["connector"]["state"]=="RUNNING" and st["tasks"] and all(x["state"]=="RUNNING" for x in st["tasks"]): return True
        time.sleep(1)
    return False
def es_count(index="shop.public.products"):
    s,b=http("GET",f"{ES}/{index}/_count")
    return b.get("count") if s==200 else None
def es_refresh(index="shop.public.products"): http("POST",f"{ES}/{index}/_refresh")
def es_docs(index="shop.public.products"):
    """return {id: v} for every doc in ES (scroll)."""
    es_refresh(index); out={}
    s,b=http("POST",f"{ES}/{index}/_search?scroll=1m",{"size":5000,"_source":["v"],"sort":["_doc"]})
    if s!=200: return None
    sid=b["_scroll_id"]
    while b["hits"]["hits"]:
        for h in b["hits"]["hits"]: out[int(h["_id"])]=h["_source"].get("v")
        s,b=http("POST",f"{ES}/_search/scroll",{"scroll":"1m","scroll_id":sid})
    http("DELETE",f"{ES}/_search/scroll",{"scroll_id":sid}); return out
def pg_docs():
    out={}
    for l in psql("select id,v from products").splitlines():
        a,b=l.split("|"); out[int(a)]=int(b)
    return out
def diff():
    p=pg_docs(); e=es_docs() or {}
    missing=[i for i in p if i not in e]; orphan=[i for i in e if i not in p]
    stale=[i for i in p if i in e and e[i]!=p[i]]
    return {"pg":len(p),"es":len(e),"missing":len(missing),"stale":len(stale),"orphans":len(orphan)}
def wait_converged(t=120,poll=1):
    t0=time.time(); d=None
    while time.time()-t0<t:
        d=diff()
        if d["missing"]==d["stale"]==d["orphans"]==0: return round(time.time()-t0,1),d
        time.sleep(poll)
    return None,d
def consumer_lag(group="connect-sink"):
    out=sh(f"docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server localhost:9092 --describe --group connect-{group} 2>&1",check=False)
    return out
def slot():
    return psql("select slot_name,active,wal_status,pg_size_pretty(pg_wal_lsn_diff(pg_current_wal_lsn(),restart_lsn)),pg_wal_lsn_diff(pg_current_wal_lsn(),restart_lsn) from pg_replication_slots")
def new_run():
    """fresh connector names + slot per run: Connect keeps source offsets after a connector is deleted."""
    global SRC,SINK,SLOT
    r=time.strftime("%H%M%S"); SRC,SINK,SLOT="src"+r,"sink"+r,"slot"+r
    return r
def reset(rows=20000):
    s,names=http("GET",f"{CONNECT}/connectors")
    for n in names or []: http("DELETE",f"{CONNECT}/connectors/{n}")
    time.sleep(3)
    for sl in psql("select slot_name from pg_replication_slots").splitlines():
        try: psql(f"select pg_drop_replication_slot('{sl}')")
        except Exception: time.sleep(5); psql(f"select pg_drop_replication_slot('{sl}')")
    new_run()
    http("DELETE",f"{ES}/shop.public.products")
    sh("docker exec cdclab-kafka-1 /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --delete --topic shop.public.products",check=False)
    psql("alter system set max_slot_wal_keep_size=-1; select pg_reload_conf();")
    psql("""drop publication if exists cdc_pub; drop table if exists products;
    create table products (id bigint primary key, name text not null, description text, price numeric(10,2), v int not null default 1, updated_at timestamptz not null default clock_timestamp());
    create publication cdc_pub for table products;""")
    psql(f"insert into products(id,name,description,price) select g,'product '||g,repeat('lorem ipsum dolor sit amet ',10)||g,(g%1000)+0.99 from generate_series(1,{rows}) g")
def T(): return time.strftime("%H:%M:%S")
def log(f,msg):
    line=f"{T()} {msg}"; print(line,flush=True); open(f,"a").write(line+"\n")
def lag_total(sink=None):
    """total consumer lag (records) of the sink connector group"""
    out=consumer_lag(sink or SINK); tot=0; n=0
    for l in out.splitlines():
        p=l.split()
        if len(p)>=6 and p[1]=="shop.public.products" and p[5].isdigit(): tot+=int(p[5]); n+=1
    return tot if n else None
def states():
    a=status(SRC); b=status(SINK)
    f=lambda s: "-" if not s else s["connector"]["state"][0]+"/"+",".join(t["state"][:3] for t in s["tasks"])
    return f(a),f(b)
def start_load(tps,secs,clients=4):
    open("/tmp/upd.sql","w").write("\\set id random(1,20000)\nupdate products set v=v+1, updated_at=clock_timestamp() where id=:id;\n")
    sh("docker cp /tmp/upd.sql cdclab-pg-1:/tmp/upd.sql")
    return subprocess.Popen(f"docker exec cdclab-pg-1 pgbench -U postgres -n -f /tmp/upd.sql -c {clients} -j 2 -T {secs} -R {tps} shop",shell=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
def setup(rows=20000,sc=None,rc=None,sc_over=None,rc_over=None):
    """rc/sc: full configs (built before reset: slot name may be stale); rc_over/sc_over: overrides applied after reset (preferred)."""
    reset(rows)
    put_connector(SINK,sc or sink_cfg(**(sc_over or {}))); put_connector(SRC,rc or source_cfg(**(rc_over or {})))
    wait_running(SRC); wait_running(SINK); return wait_converged(180)
