#!/usr/bin/env python3
"""Runs on the lab machine. Follow-up to 03_profile.py: was the first 20,000 rows an unrepresentative sample?"""
import subprocess, json, re, statistics, time
subprocess.run('docker rm -f fts01-pg >/dev/null 2>&1; docker run -d --name fts01-pg -p 127.0.0.1:5455:5432 -e POSTGRES_PASSWORD=lab '
  '-v /data/lab/fts01/pgdata:/var/lib/postgresql --shm-size=2g postgres:18 -c shared_buffers=4GB >/dev/null', shell=True, check=True)
def psql(sql):
    r = subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-v','ON_ERROR_STOP=1','-At'], input=sql, capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stderr)
    return r.stdout
for _ in range(60):
    try: psql('select 1'); break
    except SystemExit: time.sleep(1)
R = {}
for name, where in [('first_20000', 'id <= 20000'), ('every_47th', 'id % 47 = 0')]:
    n, avg = psql(f"SELECT count(*), round(avg(length(body))) FROM articles WHERE {where}").strip().split('|')
    runs = []
    for _ in range(3):
        p = psql(f"SET max_parallel_workers_per_gather=0; EXPLAIN (ANALYZE) SELECT sum(length(to_tsvector('english', body))) FROM (SELECT body FROM articles WHERE {where}) s")
        runs.append(float(re.search(r'Execution Time: ([\d.]+) ms', p).group(1)))
    R[name] = {'rows': int(n), 'avg_chars': int(avg), 'ms_runs': runs, 'ms_median': statistics.median(runs)}
    print(name, R[name], flush=True)
R['table_avg_chars'] = int(psql("SELECT round(avg(length(body))) FROM articles"))
json.dump(R, open('results/sample_check.json', 'w'), indent=1)
