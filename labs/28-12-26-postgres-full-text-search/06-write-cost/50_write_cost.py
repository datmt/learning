#!/usr/bin/env python3
"""Runs on the lab machine (venv python). What does full-text search cost on the WRITE side of PostgreSQL?
Four table variants on the same 20,000 articles (bodies cut to 2,000 chars, from the earlier labs):
 plain | + stored tsvector column | + tsvector and GIN index | + GIN with fastupdate off.
Measures: bulk load, 300 single-row INSERTs, 300 UPDATEs that change the body, 300 UPDATEs that change only a counter, sizes."""
import subprocess, json, time, statistics, os, random, psycopg
os.makedirs('results', exist_ok=True); random.seed(6)
DSN = 'host=127.0.0.1 port=5455 user=postgres password=lab dbname=postgres'
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True)
sh("docker rm -f fts01-pg >/dev/null 2>&1")
sh("docker run -d --name fts01-pg -p 127.0.0.1:5455:5432 -e POSTGRES_PASSWORD=lab -v /data/lab/fts01/pgdata:/var/lib/postgresql --shm-size=1g postgres:18 -c shared_buffers=2GB >/dev/null")
for _ in range(120):
    try:
        with psycopg.connect(DSN) as c: c.execute('select 1'); break
    except Exception: time.sleep(1)
S = {'variants': {}, 'n_docs': 20000, 'n_single_ops': 300, 'bulk_reps': 3}
with psycopg.connect(DSN) as c:
    S['pg_version'] = c.execute('show server_version').fetchone()[0]
    S['n_source_rows'] = c.execute('select count(*) from sync_orig').fetchone()[0]
    S['avg_body_chars'] = int(c.execute('select avg(length(body)) from sync_orig').fetchone()[0])
DDL = {
 'plain': "CREATE TABLE wc (id int PRIMARY KEY, title text, body text, v int NOT NULL DEFAULT 0)",
 'tsvector_column': "CREATE TABLE wc (id int PRIMARY KEY, title text, body text, v int NOT NULL DEFAULT 0, tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(title,'') || ' ' || coalesce(body,''))) STORED)",
 'tsvector_gin': None, 'tsvector_gin_nofast': None}
def pct(xs, p): xs = sorted(xs); return xs[min(len(xs)-1, int(len(xs)*p))]
def build(name, c):
    c.execute('DROP TABLE IF EXISTS wc')
    c.execute(DDL['plain'] if name == 'plain' else DDL['tsvector_column'])
    if name == 'tsvector_gin': c.execute('CREATE INDEX wc_gin ON wc USING GIN (tsv)')
    if name == 'tsvector_gin_nofast': c.execute('CREATE INDEX wc_gin ON wc USING GIN (tsv) WITH (fastupdate = off)')
    c.commit()
for name in ['plain', 'tsvector_column', 'tsvector_gin', 'tsvector_gin_nofast']:
    R = S['variants'][name] = {}
    c = psycopg.connect(DSN)
    loads = []
    for _ in range(S['bulk_reps']):
        build(name, c); t = time.perf_counter()
        c.execute('INSERT INTO wc (id, title, body) SELECT id, title, body FROM sync_orig'); c.commit(); loads.append(time.perf_counter() - t)
    R['bulk_load_s'] = [round(x, 2) for x in loads]; R['bulk_load_median_s'] = round(statistics.median(loads), 2)
    c.autocommit = True; c.execute('VACUUM ANALYZE wc'); c.autocommit = False
    ids = random.sample([r[0] for r in c.execute('SELECT id FROM wc').fetchall()], 600)
    body = c.execute('SELECT body FROM sync_orig LIMIT 1').fetchone()[0]
    def timed(fn, items):
        out = []
        for i in items:
            t = time.perf_counter(); fn(i); c.commit(); out.append((time.perf_counter() - t) * 1000)
        return {'p50': round(statistics.median(out), 2), 'p95': round(pct(out, 0.95), 2), 'mean': round(statistics.mean(out), 2)}
    n = S['n_single_ops']
    R['update_body_ms'] = timed(lambda i: c.execute("UPDATE wc SET body = %s WHERE id = %s", (f'edited {i} ' + body, i)), ids[:n])
    R['update_counter_only_ms'] = timed(lambda i: c.execute("UPDATE wc SET v = v + 1 WHERE id = %s", (i,)), ids[n:2*n])
    R['insert_one_ms'] = timed(lambda i: c.execute("INSERT INTO wc (id, title, body) VALUES (%s, %s, %s)", (5_000_000 + i, f'New {i}', body)), range(n))
    R['table_bytes'] = c.execute("SELECT pg_table_size('wc')").fetchone()[0]; R['index_bytes'] = c.execute("SELECT pg_indexes_size('wc')").fetchone()[0]
    c.close(); print(name, json.dumps(R), flush=True)
    json.dump(S, open('results/summary.json', 'w'), indent=1)
with psycopg.connect(DSN, autocommit=True) as c: c.execute('DROP TABLE IF EXISTS wc')
json.dump(S, open('results/summary.json', 'w'), indent=1); print('done')
