"""E7: what Debezium + ES sink do with DELETE, TRUNCATE, primary-key UPDATE, and soft-delete mode."""
import lab
from lab import *
OUT="results/e07_deletes.log"
def ids_in_es(ids): 
    es_refresh(); return sum(1 for i in ids if http("GET",f"{ES}/shop.public.products/_doc/{i}")[0]==200)
def case(label,sc=None,rc=None):
    log(OUT,f"=== {label}"); log(OUT,f"  setup: {setup(sc=sc,rc=rc)}"); return
case("A. default: tombstone + behavior.on.null.values=delete")
psql("delete from products where id between 1 and 100"); time.sleep(4)
log(OUT,f"  DELETE 100 rows -> still in ES: {ids_in_es(range(1,101))}/100 ; diff={diff()}")
psql("update products set id=id+1000000 where id between 101 and 200"); time.sleep(4)
log(OUT,f"  UPDATE primary key on 100 rows -> old ids still in ES: {ids_in_es(range(101,201))}/100, new ids in ES: {ids_in_es(range(1000101,1000201))}/100 ; diff={diff()}")
psql("truncate products"); time.sleep(6)
log(OUT,f"  TRUNCATE -> PG rows={psql('select count(*) from products')}, ES docs={es_count()} ; diff={diff()}")
psql("insert into products(id,name,description,price) select g,'re '||g,'x',1 from generate_series(1,100) g"); time.sleep(4)
log(OUT,f"  insert 100 afterwards -> diff={diff()} (ES keeps everything from before the TRUNCATE)")
case("B. sink ignores null values (behavior.on.null.values=ignore)",sc=sink_cfg(**{"behavior.on.null.values":"ignore"}))
psql("delete from products where id between 1 and 100"); time.sleep(4)
log(OUT,f"  DELETE 100 rows -> still in ES: {ids_in_es(range(1,101))}/100 ; diff={diff()}")
case("C. soft delete: Debezium rewrite mode (adds __deleted), sink upserts",rc=source_cfg(**{"transforms.unwrap.delete.tombstone.handling.mode":"rewrite"}))
psql("delete from products where id between 1 and 100"); time.sleep(4)
s,b=http("POST",f"{ES}/shop.public.products/_search",{"size":0,"query":{"term":{"__deleted":"true"}}})
log(OUT,f"  DELETE 100 rows -> docs flagged __deleted=true: {b['hits']['total']['value']}; total ES docs={es_count()}; diff={diff()}")
q=lambda extra: http("POST",f"{ES}/shop.public.products/_search",{"size":0,"track_total_hits":True,"query":{"bool":{"filter":[{"range":{"id":{"lte":100}}}]+extra}}})[1]["hits"]["total"]["value"]
log(OUT,f"  search for ids 1-100 (all deleted in PG): {q([])} hits; with a must_not __deleted filter: "+str(http("POST",f"{ES}/shop.public.products/_search",{"size":0,"track_total_hits":True,"query":{"bool":{"filter":[{"range":{"id":{"lte":100}}}],"must_not":[{"term":{"__deleted":"true"}}]}}})[1]["hits"]["total"]["value"]))
