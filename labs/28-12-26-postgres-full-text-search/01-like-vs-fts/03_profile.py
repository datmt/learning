#!/usr/bin/env python3
"""Runs on the lab machine. Restarts the throwaway container on the SAME data dir (no reload) and
separates where the time of the on-the-fly to_tsvector query goes. Writes results/profile.json + plans."""
import subprocess, json, re, os, statistics, time
os.makedirs('results', exist_ok=True)
subprocess.run('docker rm -f fts01-pg >/dev/null 2>&1; docker run -d --name fts01-pg -p 127.0.0.1:5455:5432 -e POSTGRES_PASSWORD=lab '
  '-v /data/lab/fts01/pgdata:/var/lib/postgresql --shm-size=2g postgres:18 -c shared_buffers=4GB -c work_mem=64MB -c maintenance_work_mem=2GB >/dev/null', shell=True, check=True)
def psql(sql):
    r = subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-v','ON_ERROR_STOP=1','-At'], input=sql, capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stderr)
    return r.stdout
for _ in range(60):
    try: psql('select 1'); break
    except SystemExit: time.sleep(1)
P = {}
def ex(name, q, runs=2, pre=''):
    ts, plan = [], ''
    for _ in range(runs):
        plan = psql(pre + 'EXPLAIN (ANALYZE, BUFFERS) ' + q)
        ts.append(float(re.search(r'Execution Time: ([\d.]+) ms', plan).group(1)))
    open(f'results/prof_{name}.plan.txt','w').write(q + '\n\n' + plan)
    P[name] = {'query': q, 'pre': pre, 'ms_runs': ts, 'ms_median': statistics.median(ts)}; print(name, ts, flush=True)
psql('SELECT count(*) FROM articles')  # warm
# 1. only read + decompress the text (length() forces the full body to be loaded)
ex('read_body_only', "SELECT sum(length(body)) FROM articles")
# 2. read + parse into words, no stemming, no stop words
ex('tsvector_simple', "SELECT sum(length(to_tsvector('simple', body))) FROM articles")
# 3. read + parse + stem + drop stop words (what the slow query does, minus the match)
ex('tsvector_english', "SELECT sum(length(to_tsvector('english', body))) FROM articles")
# 4. the stored tsvector scanned with NO index (match cost without building it)
ex('stored_tsv_seqscan', "SELECT count(*) FROM articles WHERE tsv @@ plainto_tsquery('english','volcano')",
   pre="SET enable_bitmapscan=off; SET enable_indexscan=off; ")
# 5. single process on a sample, then predict the full table
SAMPLE = "(SELECT body FROM articles WHERE id <= 20000) s"
ex('sample_read', f"SELECT sum(length(body)) FROM {SAMPLE}", runs=3, pre="SET max_parallel_workers_per_gather=0; ")
ex('sample_english', f"SELECT sum(length(to_tsvector('english', body))) FROM {SAMPLE}", runs=3, pre="SET max_parallel_workers_per_gather=0; ")
ex('sample_simple', f"SELECT sum(length(to_tsvector('simple', body))) FROM {SAMPLE}", runs=3, pre="SET max_parallel_workers_per_gather=0; ")
P['sample_rows'] = int(psql("SELECT count(*) FROM articles WHERE id <= 20000"))
P['rows'] = int(psql("SELECT count(*) FROM articles"))
P['workers_planned'] = re.findall(r'Workers (?:Planned|Launched): (\d+)', open('results/prof_tsvector_english.plan.txt').read())
json.dump(P, open('results/profile.json','w'), indent=1)
