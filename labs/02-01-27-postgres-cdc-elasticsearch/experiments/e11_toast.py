"""E11: TOASTed (large, out-of-line) columns that an UPDATE does not touch."""
import lab
from lab import *
OUT="results/e11_toast.log"
def run(label,rc_over=None,identity=None):
    log(OUT,f"=== {label}")
    reset(5000)
    psql("alter table products add column big text; update products set big=(select string_agg(md5(random()::text||g),'') from generate_series(1,300) g) where id<=5000")
    if identity: psql(f"alter table products replica identity {identity}")
    q_avg=psql("select avg(length(big))::int from products"); q_st=psql("select avg(pg_column_size(big))::int from products")
    q_toast=psql("select count(*) from pg_toast.pg_toast_"+psql("select oid from pg_class where relname='products'"))
    log(OUT,f"  avg size of big in PG: {q_avg} chars; stored (pg_column_size) avg {q_st} bytes; rows in the toast table: {q_toast}")
    put_connector(lab.SINK,sink_cfg()); put_connector(lab.SRC,source_cfg(**(rc_over or {}))); wait_running(lab.SRC); wait_running(lab.SINK); wait_converged(120)
    http("POST",f"{ES}/shop.public.products/_refresh")
    def bigs():
        s,b=http("POST",f"{ES}/shop.public.products/_search",{"size":0,"track_total_hits":True,"query":{"term":{"big.keyword":{"value":"__debezium_unavailable_value"}}}}); 
        return b["hits"]["total"]["value"] if s==200 else "n/a"
    before=bigs()
    psql("update products set name='renamed '||id, v=v+1 where id<=1000"); time.sleep(6); http("POST",f"{ES}/shop.public.products/_refresh")
    s,d1=http("GET",f"{ES}/shop.public.products/_doc/1"); s,d2000=http("GET",f"{ES}/shop.public.products/_doc/2000")
    src=d1["_source"]; 
    log(OUT,f"  after renaming 1000 rows (big untouched): doc 1 big = {str(src.get('big'))[:40]!r} (len {len(str(src.get('big')))}); doc 2000 (not updated) big len {len(str(d2000['_source'].get('big')))}; docs whose big is the placeholder: before={before}, after={bigs()}")
run("A. default REPLICA IDENTITY (pk only), pgoutput")
run("B. REPLICA IDENTITY FULL",identity="FULL")
run("C. exclude the big column from capture (column.exclude.list)",rc_over={"column.exclude.list":"public.products.big"})
