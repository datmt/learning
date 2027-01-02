"""E8: schema changes under a running pipeline."""
import lab
from lab import *
OUT="results/e08_schema.log"
def ES_map(): 
    s,b=http("GET",f"{ES}/shop.public.products/_mapping"); return {k:v.get('type') for k,v in b["shop.public.products"]["mappings"]["properties"].items()}
def doc(i): return http("GET",f"{ES}/shop.public.products/_doc/{i}")[1].get("_source")
def step(label,sql,probe_id):
    psql(sql); time.sleep(5)
    s,k=states(); d=doc(probe_id); log(OUT,f"  {label}: src={s} sink={k}"); log(OUT,f"     doc {probe_id} in ES: {json.dumps(d)[:230]}")
log(OUT,f"setup: {setup()}")
step("ADD COLUMN color text (then update row 1)","alter table products add column color text; update products set color='red', v=v+1 where id=1",1)
step("ADD COLUMN stock int NOT NULL DEFAULT 5 (existing row 2, not updated)","alter table products add column stock int not null default 5",2)
step("update row 2 after that","update products set v=v+1 where id=2",2)
step("RENAME COLUMN color -> colour, update row 3","alter table products rename column color to colour; update products set colour='blue', v=v+1 where id=3",3)
log(OUT,f"     doc 1 (updated before rename) still has old field name: {json.dumps(doc(1))[:200]}")
step("DROP COLUMN description, update row 4","alter table products drop column description; update products set v=v+1 where id=4",4)
log(OUT,f"     doc 5 (never updated) still has description in ES: {'description' in (doc(5) or {})}")
step("ALTER price TYPE numeric(10,2) -> text, update row 6","alter table products alter column price type text using price::text; update products set price='ask us', v=v+1 where id=6",6)
log(OUT,f"  ES mapping: {ES_map()}")
log(OUT,f"  final diff={diff()}")
