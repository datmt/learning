#!/usr/bin/env python3
"""Runs on the lab machine (venv python with psycopg + requests). Keeps an Elasticsearch index in sync with a Postgres table
in five ways and measures lag, write cost and what is left diverged after an Elasticsearch outage.
Throwaway containers: fts01-pg (lab data dir, logical WAL on) and fts05-es. Both removed by name at the end by run_all.sh."""
import subprocess, json, re, os, time, random, statistics, threading, requests, psycopg
os.makedirs('results', exist_ok=True)
PGP, ESP = 5455, 19205
ES = f'http://127.0.0.1:{ESP}'
DSN = f'host=127.0.0.1 port={PGP} user=postgres password=lab dbname=postgres'
N_DOCS, N_PROBES, N_WRITES, OUT_UPD, OUT_DEL, OUT_INS = 20000, 60, 300, 300, 100, 100
random.seed(5)
import sys
S = json.load(open('results/summary.json')) if len(sys.argv) > 1 and os.path.exists('results/summary.json') else {'n_docs': N_DOCS, 'n_probes': N_PROBES, 'n_write_timing': N_WRITES, 'outage_updates': OUT_UPD, 'outage_deletes': OUT_DEL, 'outage_inserts': OUT_INS, 'strategies': {}}
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
def log(*a): print(*a, flush=True)
_tl = threading.local()
def sess():
    if not hasattr(_tl, 's'): _tl.s = requests.Session()
    return _tl.s
def es(method, path, body=None, ctype='application/json', timeout=120):
    r = sess().request(method, ES + path, data=body, headers={'Content-Type': ctype}, timeout=timeout)
    try: return r.status_code, r.json()
    except Exception: return r.status_code, {}
def conn(): return psycopg.connect(DSN)

# ---------- containers
sh("docker rm -f fts01-pg fts05-es >/dev/null 2>&1")
sh("docker run -d --name fts01-pg -p 127.0.0.1:5455:5432 -e POSTGRES_PASSWORD=lab -v /data/lab/fts01/pgdata:/var/lib/postgresql --shm-size=1g postgres:18 -c wal_level=logical -c max_replication_slots=4 -c max_wal_senders=4 -c shared_buffers=2GB >/dev/null")
sh("docker run -d --name fts05-es -p 127.0.0.1:19205:9200 -e discovery.type=single-node -e xpack.security.enabled=false -e ES_JAVA_OPTS='-Xms2g -Xmx2g' docker.elastic.co/elasticsearch/elasticsearch:9.6.0 >/dev/null")
for _ in range(120):
    try:
        with conn() as c: c.execute('select 1'); break
    except Exception: time.sleep(1)
def es_wait():
    for _ in range(180):
        try:
            if es('GET', '/_cluster/health?wait_for_status=green&timeout=1s')[0] == 200: return
        except Exception: pass
        time.sleep(1)
    raise SystemExit('ES not up')
es_wait()
S['es_version'] = es('GET', '/')[1]['version']['number']
with conn() as c:
    S['pg_version'] = c.execute('show server_version').fetchone()[0]
    S['wal_level'] = c.execute('show wal_level').fetchone()[0]
log('pg', S['pg_version'], 'es', S['es_version'], S['wal_level'])

# ---------- fixture: 20,000 articles, bodies cut to 2,000 chars, with a version counter
with conn() as c:
    c.execute('DROP TABLE IF EXISTS sync_orig, sync_docs, outbox CASCADE')
    c.execute("CREATE TABLE sync_orig AS SELECT id, title, left(body, 2000) AS body FROM articles_sub ORDER BY id LIMIT %s", (N_DOCS,))
    c.execute("""CREATE TABLE sync_docs (id int PRIMARY KEY, title text, body text, v int NOT NULL DEFAULT 0, updated_at timestamptz NOT NULL DEFAULT now(),
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(title,'') || ' ' || coalesce(body,''))) STORED)""")
    c.execute("CREATE INDEX sync_docs_tsv ON sync_docs USING GIN (tsv)")
    c.execute("CREATE INDEX sync_docs_upd ON sync_docs (updated_at)")
    c.execute("CREATE TABLE outbox (id bigserial PRIMARY KEY, doc_id int NOT NULL, op text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), processed_at timestamptz)")
    c.execute("CREATE INDEX outbox_pending ON outbox (id) WHERE processed_at IS NULL")
    c.execute("""CREATE OR REPLACE FUNCTION trg_touch() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN NEW.updated_at := clock_timestamp(); RETURN NEW; END $$""")
    c.execute("""CREATE OR REPLACE FUNCTION trg_outbox() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN INSERT INTO outbox(doc_id, op) VALUES (COALESCE(NEW.id, OLD.id), TG_OP); RETURN NULL; END $$""")
    S['sample_body_chars_avg'] = int(c.execute('select avg(length(body)) from sync_orig').fetchone()[0])

def reset_pg(trigger=None, slot=False):
    with conn() as c:
        c.execute("SELECT pg_drop_replication_slot(slot_name) FROM pg_replication_slots WHERE slot_name='fts05'")
        c.execute('DROP TRIGGER IF EXISTS t_touch ON sync_docs'); c.execute('DROP TRIGGER IF EXISTS t_outbox ON sync_docs')
        c.execute('TRUNCATE sync_docs; TRUNCATE outbox RESTART IDENTITY')
        c.execute("INSERT INTO sync_docs (id, title, body) SELECT id, title, body FROM sync_orig")
        if trigger == 'touch': c.execute("CREATE TRIGGER t_touch BEFORE UPDATE ON sync_docs FOR EACH ROW EXECUTE FUNCTION trg_touch()")
        if trigger == 'outbox': c.execute("CREATE TRIGGER t_outbox AFTER INSERT OR UPDATE OR DELETE ON sync_docs FOR EACH ROW EXECUTE FUNCTION trg_outbox()")
    if slot:   # a slot cannot be created inside a transaction that has written, so use its own autocommit connection
        with psycopg.connect(DSN, autocommit=True) as c: c.execute("SELECT pg_create_logical_replication_slot('fts05', 'test_decoding')")

def reset_es():
    es('DELETE', '/articles')
    st, j = es('PUT', '/articles', json.dumps({'settings': {'number_of_shards': 1, 'number_of_replicas': 0},
        'mappings': {'properties': {'id': {'type': 'long'}, 'v': {'type': 'integer'}, 'title': {'type': 'text', 'analyzer': 'english'}, 'body': {'type': 'text', 'analyzer': 'english'}}}}))
    assert st == 200, j

def bulk(actions):
    """actions: list of ('index', id, doc) or ('delete', id, None). Raises if any item failed (a 404 on delete is fine)."""
    if not actions: return
    out = []
    for op, i, d in actions:
        out.append(json.dumps({op: {'_id': i}}))
        if op == 'index': out.append(json.dumps(d))
    st, j = es('POST', '/articles/_bulk', '\n'.join(out) + '\n', 'application/x-ndjson')
    if st != 200: raise RuntimeError(f'bulk http {st}')
    for it in j['items']:
        (op, r), = it.items()
        if r['status'] >= 300 and not (op == 'delete' and r['status'] == 404): raise RuntimeError(str(r)[:200])

def rows_to_actions(c, ids):
    ids = sorted(set(ids)); got = {}
    if ids:
        for i, t, b, v in c.execute('SELECT id, title, body, v FROM sync_docs WHERE id = ANY(%s)', (ids,)).fetchall(): got[i] = {'id': i, 'title': t, 'body': b, 'v': v}
    return [('index', i, got[i]) if i in got else ('delete', i, None) for i in ids]

def backfill():
    t = time.perf_counter()
    with conn() as c:
        rows = c.execute('SELECT id, title, body, v FROM sync_docs ORDER BY id').fetchall()
    for k in range(0, len(rows), 1000):
        bulk([('index', i, {'id': i, 'title': ti, 'body': b, 'v': v}) for i, ti, b, v in rows[k:k+1000]])
    es('POST', '/articles/_refresh'); return round(time.perf_counter() - t, 2)

# ---------- workers (each retries forever on error, which is what a real worker has to do)
class Worker(threading.Thread):
    def __init__(self, kind):
        super().__init__(daemon=True); self.kind = kind; self.stop = threading.Event(); self.errors = 0; self.processed = 0
    def run(self):
        c = conn(); c.autocommit = False
        if self.kind.startswith('polling'):
            interval = 5.0 if self.kind == 'polling_5s' else 1.0
            wm = c.execute('SELECT max(updated_at) FROM sync_docs').fetchone()[0]; c.commit()
        while not self.stop.is_set():
            try:
                if self.kind.startswith('polling'):
                    time.sleep(interval)
                    rows = c.execute('SELECT id, title, body, v, updated_at FROM sync_docs WHERE updated_at > %s ORDER BY updated_at', (wm,)).fetchall()
                    if rows:
                        bulk([('index', i, {'id': i, 'title': t, 'body': b, 'v': v}) for i, t, b, v, _ in rows]); wm = rows[-1][4]; self.processed += len(rows)
                    c.commit()
                elif self.kind == 'outbox':
                    ids = [r[0] for r in c.execute("""WITH b AS (SELECT id FROM outbox WHERE processed_at IS NULL ORDER BY id LIMIT 500 FOR UPDATE SKIP LOCKED)
                        UPDATE outbox o SET processed_at = now() FROM b WHERE o.id = b.id RETURNING o.doc_id""").fetchall()]
                    if ids:
                        bulk(rows_to_actions(c, ids)); self.processed += len(ids)   # commit only after Elasticsearch accepted it
                    c.commit()
                    if not ids: time.sleep(0.1)
                elif self.kind == 'cdc':
                    rows = c.execute("SELECT lsn, data FROM pg_logical_slot_peek_changes('fts05', NULL, NULL)").fetchall()
                    ids = [int(m.group(1)) for _, d in rows if (m := re.match(r'table public\.sync_docs: (?:INSERT|UPDATE|DELETE): id\[integer\]:(\d+)', d))]
                    if ids:
                        bulk(rows_to_actions(c, ids)); self.processed += len(ids)
                    if rows: c.execute('SELECT pg_replication_slot_advance(%s, %s)', ('fts05', rows[-1][0]))   # advance only after Elasticsearch accepted it
                    c.commit()
                    if not rows: time.sleep(0.1)
            except Exception as e:
                self.errors += 1; c.rollback(); time.sleep(0.5)
        c.close()

# ---------- application writes (what the web app does)
def app_update(c, strategy, i, marker=None):
    if marker: row = c.execute("UPDATE sync_docs SET v = v + 1, body = %s || ' ' || body WHERE id = %s RETURNING title, body, v", (marker, i)).fetchone()
    else: row = c.execute("UPDATE sync_docs SET v = v + 1 WHERE id = %s RETURNING title, body, v", (i,)).fetchone()
    c.commit()
    if strategy == 'dual_write':
        try: bulk([('index', i, {'id': i, 'title': row[0], 'body': row[1], 'v': row[2]})])
        except Exception: S['strategies'][strategy]['dual_es_errors'] += 1
def app_delete(c, strategy, i):
    c.execute('DELETE FROM sync_docs WHERE id = %s', (i,)); c.commit()
    if strategy == 'dual_write':
        try: bulk([('delete', i, None)])
        except Exception: S['strategies'][strategy]['dual_es_errors'] += 1
def app_insert(c, strategy, i, body):
    c.execute("INSERT INTO sync_docs (id, title, body) VALUES (%s, %s, %s)", (i, f'New doc {i}', body)); c.commit()
    if strategy == 'dual_write':
        try: bulk([('index', i, {'id': i, 'title': f'New doc {i}', 'body': body, 'v': 0})])
        except Exception: S['strategies'][strategy]['dual_es_errors'] += 1

def visible(strategy, marker, c):
    if strategy == 'pg_only': return c.execute("SELECT 1 FROM sync_docs WHERE tsv @@ plainto_tsquery('english', %s) LIMIT 1", (marker,)).fetchone() is not None; 
    st, j = es('POST', '/articles/_search', json.dumps({'size': 0, 'query': {'match': {'body': marker}}}))
    return st == 200 and j['hits']['total']['value'] > 0

def probe(strategy, k, ids, out):
    c = conn(); marker = f'zzmark{k:05d}'
    app_update(c, strategy, ids[k], marker); t0 = time.perf_counter()
    c.rollback() if False else None
    while time.perf_counter() - t0 < 40:
        if visible(strategy, marker, c): out[k] = (time.perf_counter() - t0) * 1000; break
        c.commit(); time.sleep(0.01)
    else: out[k] = None
    c.close()

def diverge():
    es('POST', '/articles/_refresh')
    with conn() as c: pgv = dict(c.execute('SELECT id, v FROM sync_docs').fetchall())
    esv = {}
    st, j = es('POST', '/articles/_search?scroll=1m', json.dumps({'size': 5000, '_source': ['v'], 'query': {'match_all': {}}}))
    sid = j['_scroll_id']
    while j['hits']['hits']:
        for h in j['hits']['hits']: esv[int(h['_id'])] = h['_source']['v']
        st, j = es('POST', '/_search/scroll', json.dumps({'scroll': '1m', 'scroll_id': sid}))
    es('DELETE', '/_search/scroll', json.dumps({'scroll_id': sid}))
    missing = sum(1 for i in pgv if i not in esv); orphan = sum(1 for i in esv if i not in pgv); stale = sum(1 for i in pgv if i in esv and esv[i] != pgv[i])
    return {'missing_in_es': missing, 'orphans_in_es': orphan, 'stale_in_es': stale, 'pg_rows': len(pgv), 'es_docs': len(esv)}

def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(len(xs) * p))]

def run(strategy):
    log('==== ', strategy)
    R = S['strategies'][strategy] = {'dual_es_errors': 0}
    trigger = {'polling_5s': 'touch', 'polling_1s': 'touch', 'outbox': 'outbox'}.get(strategy)
    reset_pg(trigger, slot=(strategy == 'cdc')); reset_es()
    if strategy != 'pg_only': R['backfill_s'] = backfill()
    w = None
    if strategy in ('polling_5s', 'polling_1s', 'outbox', 'cdc'): w = Worker(strategy); w.start()
    ids = random.sample(range(1, 10 ** 9), 0) or [r for r in random.sample(sorted(i for (i,) in conn().execute('SELECT id FROM sync_docs').fetchall()), N_PROBES + N_WRITES + OUT_UPD + OUT_DEL)]
    # --- phase 1: lag. 60 updates, one every 0.4 s, each followed by a prober that asks "can I search for it yet?"
    out = {}; th = []
    for k in range(N_PROBES):
        t = threading.Thread(target=probe, args=(strategy, k, ids, out)); t.start(); th.append(t); time.sleep(0.4)
    for t in th: t.join()
    lag = [v for v in out.values() if v is not None]
    R['lag_ms'] = {'n': len(lag), 'never_visible': sum(1 for v in out.values() if v is None), 'p50': round(statistics.median(lag), 1), 'p95': round(pct(lag, 0.95), 1), 'max': round(max(lag), 1), 'min': round(min(lag), 1)}
    log(' lag', R['lag_ms'])
    # --- phase 2: write cost, 300 sequential single-row updates measured on the client
    time.sleep(7); c = conn(); tm = []
    for i in ids[N_PROBES:N_PROBES + N_WRITES]:
        t = time.perf_counter(); app_update(c, strategy, i); tm.append((time.perf_counter() - t) * 1000)
    c.close()
    R['write_ms'] = {'n': len(tm), 'p50': round(statistics.median(tm), 2), 'p95': round(pct(tm, 0.95), 2), 'mean': round(statistics.mean(tm), 2)}
    log(' write', R['write_ms'])
    if strategy == 'pg_only': return
    # --- phase 3: outage. Wait until in sync, then stop Elasticsearch and keep writing
    for _ in range(40):
        d = diverge()
        if d['missing_in_es'] + d['orphans_in_es'] + d['stale_in_es'] == 0: break
        time.sleep(1)
    R['before_outage'] = d; log(' before outage', d)
    sh('docker stop fts05-es'); time.sleep(1)
    c = conn(); base = 2_000_000
    for i in ids[N_PROBES + N_WRITES:N_PROBES + N_WRITES + OUT_UPD]: app_update(c, strategy, i)
    for i in ids[N_PROBES + N_WRITES + OUT_UPD:N_PROBES + N_WRITES + OUT_UPD + OUT_DEL]: app_delete(c, strategy, i)
    for k in range(OUT_INS): app_insert(c, strategy, base + k, f'zzoutage new document number {k} about rivers and volcanoes')
    time.sleep(3)
    with conn() as c2:
        R['backlog_outbox_rows'] = c2.execute('SELECT count(*) FROM outbox WHERE processed_at IS NULL').fetchone()[0]
        r = c2.execute("SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), restart_lsn) FROM pg_replication_slots WHERE slot_name='fts05'").fetchone()
        R['slot_retained_wal_bytes'] = int(r[0]) if r else None
    c.close(); log(' backlog', R['backlog_outbox_rows'], R['slot_retained_wal_bytes'])
    sh('docker start fts05-es'); es_wait(); t0 = time.perf_counter(); R['diverged_at_es_return'] = None
    while True:
        d = diverge()
        if R['diverged_at_es_return'] is None: R['diverged_at_es_return'] = d
        if d['missing_in_es'] + d['orphans_in_es'] + d['stale_in_es'] == 0: R['converged_after_s'] = round(time.perf_counter() - t0, 1); break
        if time.perf_counter() - t0 > 60: R['converged_after_s'] = None; break
        time.sleep(0.5)
    R['final'] = d; R['worker_errors'] = w.errors if w else None
    log(' final', d, 'converged', R['converged_after_s'])
    if w: w.stop.set(); w.join(timeout=10)
    # --- phase 4 (full rebuild): how long to repair everything by reindexing from scratch
    t = time.perf_counter(); reset_es(); backfill(); R['full_rebuild_s'] = round(time.perf_counter() - t, 2); R['after_rebuild'] = diverge()

for s in (sys.argv[1:] or ['pg_only', 'dual_write', 'polling_5s', 'polling_1s', 'outbox', 'cdc']):
    run(s)
    json.dump(S, open('results/summary.json', 'w'), indent=1)
reset_pg(None, slot=False)
json.dump(S, open('results/summary.json', 'w'), indent=1); log('done')
