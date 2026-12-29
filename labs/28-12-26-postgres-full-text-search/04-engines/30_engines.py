#!/usr/bin/env python3
"""Runs on the lab machine. Same 187k-article subset (id % 5 = 0 of the lab-1 Wikipedia table) in PostgreSQL FTS, Elasticsearch and Meilisearch.
Everything in throwaway containers (fts01-pg, fts04-es, fts04-meili), removed by name at the end."""
import subprocess, json, re, os, time, statistics
from http.client import HTTPConnection
W = '/data/lab/fts04'; os.makedirs(W, exist_ok=True); os.makedirs('results', exist_ok=True)
ES_IMG = 'docker.elastic.co/elasticsearch/elasticsearch:9.6.0'; MEILI_IMG = 'getmeili/meilisearch:v1.60.2'
S = {'images': {'elasticsearch': ES_IMG, 'meilisearch': MEILI_IMG, 'postgres': 'postgres:18'}}
def sh(c, **k): return subprocess.run(c, shell=True, capture_output=True, text=True, **k)
def psql(sql, flags=('-At',)):
    r = subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-v','ON_ERROR_STOP=1',*flags], input=sql, capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stderr)
    return r.stdout
def call(port, method, path, body=None, ctype='application/json', timeout=3600):
    c = HTTPConnection('127.0.0.1', port, timeout=timeout)
    t = time.perf_counter(); c.request(method, path, body=body, headers={'Content-Type': ctype}); r = c.getresponse(); data = r.read(); ms = (time.perf_counter()-t)*1000; c.close()
    try: j = json.loads(data)
    except Exception: j = {'raw': data[:200].decode('utf8', 'replace')}
    return r.status, j, ms
def mem(name):
    out = sh(f"docker stats --no-stream --format '{{{{.MemUsage}}}}' {name}").stdout.strip(); return out.split('/')[0].strip()
def log(*a): print(*a, flush=True)

# ---- 0. Postgres: subset table + export
sh("docker rm -f fts01-pg fts04-es fts04-meili >/dev/null 2>&1")
sh("docker run -d --name fts01-pg -p 127.0.0.1:5455:5432 -e POSTGRES_PASSWORD=lab -v /data/lab/fts01/pgdata:/var/lib/postgresql --shm-size=2g postgres:18 -c shared_buffers=4GB -c maintenance_work_mem=2GB >/dev/null")
for _ in range(90):
    if sh("docker exec fts01-pg pg_isready -U postgres").returncode == 0: break
    time.sleep(1)
time.sleep(2)
psql("DROP TABLE IF EXISTS articles_sub; CREATE TABLE articles_sub AS SELECT id, title, body FROM articles WHERE id % 5 = 0; ALTER TABLE articles_sub ADD PRIMARY KEY (id);")
S['subset_rows'] = int(psql("SELECT count(*) FROM articles_sub")); S['subset_body_chars'] = int(psql("SELECT sum(length(body)) FROM articles_sub")); log('subset', S['subset_rows'], S['subset_body_chars'])
t = time.time(); psql("ALTER TABLE articles_sub ADD COLUMN tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED;"); S['pg_add_tsv_s'] = round(time.time()-t, 1)
t = time.time(); psql("CREATE INDEX idx_sub_tsv ON articles_sub USING GIN (tsv); VACUUM ANALYZE articles_sub;"); S['pg_gin_s'] = round(time.time()-t, 1)
S['pg_total_bytes'] = int(psql("SELECT pg_total_relation_size('articles_sub')")); S['pg_gin_bytes'] = int(psql("SELECT pg_relation_size('idx_sub_tsv')"))
log('pg built', S['pg_add_tsv_s'], S['pg_gin_s'])
nd = f'{W}/articles.ndjson'
sh("docker exec fts01-pg psql -U postgres -At -c \"SELECT json_build_object('id', id, 'title', title, 'body', body) FROM articles_sub ORDER BY id\" > " + nd)
S['ndjson_bytes'] = os.path.getsize(nd); log('ndjson', S['ndjson_bytes'])
S['pg_idle_mem'] = mem('fts01-pg')

def batches(path, max_bytes, as_lines=True):
    buf, size = [], 0
    with open(path, 'rb') as f:
        for line in f:
            buf.append(line); size += len(line)
            if size >= max_bytes: yield buf; buf, size = [], 0
    if buf: yield buf

# ---- 1. Elasticsearch
sh(f"docker run -d --name fts04-es -p 127.0.0.1:19200:9200 -e discovery.type=single-node -e xpack.security.enabled=false -e ES_JAVA_OPTS='-Xms4g -Xmx4g' {ES_IMG} >/dev/null")
for _ in range(180):
    try:
        if call(19200, 'GET', '/_cluster/health')[0] == 200: break
    except Exception: pass
    time.sleep(1)
S['es_version'] = call(19200, 'GET', '/')[1]['version']['number']
mapping = {'settings': {'number_of_shards': 1, 'number_of_replicas': 0},
           'mappings': {'properties': {'id': {'type': 'long'}, 'title': {'type': 'text', 'analyzer': 'english'}, 'body': {'type': 'text', 'analyzer': 'english'}}}}
call(19200, 'PUT', '/articles', json.dumps(mapping))
t = time.time(); n = 0
for b in batches(nd, 8_000_000):
    out = []
    for line in b:
        d = json.loads(line); out.append(json.dumps({'index': {'_id': d['id']}}).encode()); out.append(line.strip())
    st, j, _ = call(19200, 'POST', '/articles/_bulk', b'\n'.join(out) + b'\n', 'application/x-ndjson')
    if st != 200 or j.get('errors'): raise SystemExit(str(j)[:300])
    n += len(b)
call(19200, 'POST', '/articles/_refresh'); S['es_index_s'] = round(time.time()-t, 1); log('es indexed', n, S['es_index_s'])
S['es_docs'] = call(19200, 'GET', '/articles/_count')[1]['count']
S['es_store_bytes_before_merge'] = call(19200, 'GET', '/_cat/indices/articles?format=json&bytes=b')[1][0]['store.size']
t = time.time(); call(19200, 'POST', '/articles/_forcemerge?max_num_segments=1'); S['es_forcemerge_s'] = round(time.time()-t, 1)
S['es_store_bytes'] = call(19200, 'GET', '/_cat/indices/articles?format=json&bytes=b')[1][0]['store.size']; S['es_mem'] = mem('fts04-es'); log('es', S['es_store_bytes'], S['es_mem'])

# ---- 2. Meilisearch
sh(f"docker run -d --name fts04-meili -p 127.0.0.1:17700:7700 -e MEILI_NO_ANALYTICS=true -e MEILI_ENV=development {MEILI_IMG} >/dev/null")
for _ in range(90):
    try:
        if call(17700, 'GET', '/health')[0] == 200: break
    except Exception: pass
    time.sleep(1)
S['meili_version'] = call(17700, 'GET', '/version')[1].get('pkgVersion')
call(17700, 'POST', '/indexes', json.dumps({'uid': 'articles', 'primaryKey': 'id'}))
time.sleep(1)
st, j, _ = call(17700, 'PATCH', '/indexes/articles/settings', json.dumps({'searchableAttributes': ['body'], 'displayedAttributes': ['id', 'title'], 'pagination': {'maxTotalHits': 100000}}))
def wait_task(uid):
    while True:
        st, j, _ = call(17700, 'GET', f'/tasks/{uid}')
        if j.get('status') in ('succeeded', 'failed', 'canceled'): return j
        time.sleep(2)
assert 'taskUid' in j, ('meili settings failed', st, j)
wait_task(j['taskUid'])
t = time.time(); tasks = []
for b in batches(nd, 20_000_000):
    st, j, _ = call(17700, 'POST', '/indexes/articles/documents', b''.join(b), 'application/x-ndjson')
    if st not in (200, 202): raise SystemExit(str(j)[:300])
    tasks.append(j['taskUid'])
failed = [u for u in tasks if wait_task(u).get('status') != 'succeeded']
S['meili_index_s'] = round(time.time()-t, 1); S['meili_failed_batches'] = len(failed); log('meili indexed', S['meili_index_s'], 'failed', len(failed))
st, j, _ = call(17700, 'GET', '/indexes/articles/stats'); S['meili_docs'] = j['numberOfDocuments']
S['meili_db_bytes'] = call(17700, 'GET', '/stats')[1]['databaseSize']; S['meili_used_bytes'] = call(17700, 'GET', '/stats')[1].get('usedDatabaseSize'); S['meili_mem'] = mem('fts04-meili'); log('meili', S['meili_db_bytes'], S['meili_mem'])

# ---- 3. queries
WORDS = ['sourdough', 'volcano', 'river']
def med(xs): return round(statistics.median(xs), 2)
Q = {}
def pg_top(word_expr, q, limit=10):
    return psql(f"SELECT id FROM articles_sub, {word_expr}('english', '{q}') query WHERE tsv @@ query ORDER BY ts_rank(tsv, query) DESC, id LIMIT {limit}").split()
def pg_ms(q, fn='plainto_tsquery'):
    xs = []
    for _ in range(5):
        p = psql(f"EXPLAIN (ANALYZE) SELECT id FROM articles_sub, {fn}('english', '{q}') query WHERE tsv @@ query ORDER BY ts_rank(tsv, query) DESC, id LIMIT 10")
        xs.append(float(re.search(r'Execution Time: ([\d.]+) ms', p).group(1)))
    return med(xs)
def es_q(q, op='and', fuzz=False, size=10):
    m = {'query': q, 'operator': op}
    if fuzz: m['fuzziness'] = 'AUTO'
    return json.dumps({'size': size, 'track_total_hits': True, '_source': ['title'], 'query': {'match': {'body': m}}})
def meili_q(q, size=10): return json.dumps({'q': q, 'limit': size, 'attributesToRetrieve': ['id', 'title']})
for q in WORDS + ['volcano eruption']:
    row = {}
    # postgres
    row['pg_ms'] = pg_ms(q, 'websearch_to_tsquery'); row['pg_total'] = int(psql(f"SELECT count(*) FROM articles_sub WHERE tsv @@ websearch_to_tsquery('english', '{q}')")); pg_ids = pg_top('websearch_to_tsquery', q)
    # elasticsearch
    call(19200, 'POST', '/articles/_search', es_q(q)); xs, took = [], []
    for _ in range(30):
        st, j, ms = call(19200, 'POST', '/articles/_search', es_q(q)); xs.append(ms); took.append(j['took'])
    row['es_client_ms'] = med(xs); row['es_took_ms'] = med(took); row['es_total'] = j['hits']['total']['value']; es_ids = [int(h['_id']) for h in j['hits']['hits']]
    # meilisearch
    call(17700, 'POST', '/indexes/articles/search', meili_q(q)); xs, took = [], []
    for _ in range(30):
        st, j, ms = call(17700, 'POST', '/indexes/articles/search', meili_q(q)); xs.append(ms); took.append(j['processingTimeMs'])
    row['meili_client_ms'] = med(xs); row['meili_processing_ms'] = med(took); row['meili_total'] = j.get('estimatedTotalHits'); meili_ids = [h['id'] for h in j['hits']]
    ov = lambda a, b: len(set(map(int, a)) & set(map(int, b)))
    row['top10_overlap'] = {'pg_es': ov(pg_ids, es_ids), 'pg_meili': ov(pg_ids, meili_ids), 'es_meili': ov(es_ids, meili_ids)}
    row['top3'] = {'pg': psql(f"SELECT title FROM articles_sub WHERE id IN ({','.join(pg_ids[:3])}) ORDER BY array_position(ARRAY[{','.join(pg_ids[:3])}], id)").splitlines()}
    st, j, _ = call(19200, 'POST', '/articles/_search', es_q(q, size=3)); row['top3']['es'] = [h['_source']['title'] for h in j['hits']['hits']]
    st, j, _ = call(17700, 'POST', '/indexes/articles/search', meili_q(q, 3)); row['top3']['meili'] = [h['title'] for h in j['hits']]
    Q[q] = row; log(q, row)
S['queries'] = Q

# ---- 4. typos
T = {}
for q in ['volcnao', 'sourdogh', 'rivr', 'volcano erruption']:
    row = {'pg_total': int(psql(f"SELECT count(*) FROM articles_sub WHERE tsv @@ websearch_to_tsquery('english', '{q}')"))}
    st, j, _ = call(19200, 'POST', '/articles/_search', es_q(q, fuzz=True, size=3)); row['es_fuzzy_total'] = j['hits']['total']['value']; row['es_top3'] = [h['_source']['title'] for h in j['hits']['hits']]
    st, j, _ = call(19200, 'POST', '/articles/_search', es_q(q, size=3)); row['es_exact_total'] = j['hits']['total']['value']
    st, j, _ = call(17700, 'POST', '/indexes/articles/search', meili_q(q, 3)); row['meili_total'] = j.get('estimatedTotalHits'); row['meili_top3'] = [h['title'] for h in j['hits']]
    T[q] = row; log(q, row)
S['typos'] = T
# 5. default operator trap: Elasticsearch match defaults to OR
st, j, _ = call(19200, 'POST', '/articles/_search', json.dumps({'size': 0, 'track_total_hits': True, 'query': {'match': {'body': 'volcano eruption'}}})); S['es_or_total_volcano_eruption'] = j['hits']['total']['value']
S['pg_or_total_volcano_eruption'] = int(psql("SELECT count(*) FROM articles_sub WHERE tsv @@ websearch_to_tsquery('english', 'volcano OR eruption')"))
json.dump(S, open('results/summary.json', 'w'), indent=1)
