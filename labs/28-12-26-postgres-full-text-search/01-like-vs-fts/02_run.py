#!/usr/bin/env python3
"""Runs on the lab machine against the throwaway container fts01-pg. Writes raw plans to results/ and summary.json."""
import subprocess, json, re, time, os, statistics
os.makedirs('results', exist_ok=True)
def psql(sql, flags=('-At',)):
    r = subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-v','ON_ERROR_STOP=1',*flags],
                       input=sql, capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stderr)
    return r.stdout
S = {}
def explain(name, q, runs=3):
    times, plan = [], ''
    for _ in range(runs):
        plan = psql('EXPLAIN (ANALYZE, BUFFERS) ' + q, ('-A','-t'))
        times.append(float(re.search(r'Execution Time: ([\d.]+) ms', plan).group(1)))
    open(f'results/{name}.plan.txt','w').write(q + '\n\n' + plan)
    top = [l for l in plan.splitlines() if re.search(r'Scan|Index', l)]
    S[name] = {'query': q, 'ms_runs': times, 'ms_median': statistics.median(times),
               'scan_nodes': [t.strip().split('  (')[0].lstrip('->  ') for t in top][:3]}
    print(name, S[name]['ms_median'], 'ms', S[name]['scan_nodes'][:1], flush=True)
def count(name, q):
    S[name] = {'query': q, 'count': int(psql(q).strip())}; print(name, S[name]['count'], flush=True)
def timed(name, sql):
    t = time.time(); psql(sql); S[name] = {'sql': sql, 'seconds': round(time.time()-t, 1)}; print(name, S[name]['seconds'], 's', flush=True)

WORDS = ['sourdough', 'volcano', 'river']
psql("SET max_parallel_workers_per_gather=2;")  # default; recorded for the post
S['rows'] = int(psql('SELECT count(*) FROM articles'))
S['table_size_bytes'] = int(psql("SELECT pg_total_relation_size('articles')"))
S['heap_size_bytes'] = int(psql("SELECT pg_relation_size('articles')"))

# E1 before any search index
for w in WORDS:
    count(f'like_count_{w}', f"SELECT count(*) FROM articles WHERE body ILIKE '%{w}%'")
    explain(f'like_{w}', f"SELECT count(*) FROM articles WHERE body ILIKE '%{w}%'")
    explain(f'tsv_onthefly_{w}', f"SELECT count(*) FROM articles WHERE to_tsvector('english', body) @@ plainto_tsquery('english', '{w}')")

# E2 correctness: substring vs word-aware
count('like_car_substring', "SELECT count(*) FROM articles WHERE body ILIKE '%car%'")
count('like_car_spaced', "SELECT count(*) FROM articles WHERE body ILIKE '% car %'")
count('like_running', "SELECT count(*) FROM articles WHERE body ILIKE '%running%'")
count('like_run_spaced', "SELECT count(*) FROM articles WHERE body ILIKE '% run %'")
count('like_ran_spaced', "SELECT count(*) FROM articles WHERE body ILIKE '% ran %'")
count('fts_car', "SELECT count(*) FROM articles WHERE to_tsvector('english', body) @@ plainto_tsquery('english','car')")
count('fts_run', "SELECT count(*) FROM articles WHERE to_tsvector('english', body) @@ plainto_tsquery('english','run')")
S['stem_demo'] = psql("SELECT to_tsvector('english','The runners were running and ran quickly'), plainto_tsquery('english','running'), to_tsvector('simple','The runners were running and ran quickly')").strip()

# E3 B-tree on a short column
timed('build_btree_title', "CREATE INDEX idx_title ON articles(title text_pattern_ops); ANALYZE articles;")
explain('btree_prefix_title', "SELECT count(*) FROM articles WHERE title LIKE 'Volcan%'")
explain('btree_infix_title', "SELECT count(*) FROM articles WHERE title LIKE '%olcan%'")
S['btree_on_body'] = subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-At'], input="CREATE INDEX t ON articles(body);", capture_output=True, text=True).stderr.strip()

# E4 build the real search index
timed('add_tsv_generated_column', "ALTER TABLE articles ADD COLUMN tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED;")
timed('build_gin', "CREATE INDEX idx_tsv ON articles USING GIN (tsv);")
timed('vacuum_analyze', "VACUUM ANALYZE articles;")
S['sizes'] = {k: int(psql(q)) for k, q in {
  'table_total_bytes': "SELECT pg_total_relation_size('articles')",
  'heap_bytes': "SELECT pg_relation_size('articles')",
  'gin_bytes': "SELECT pg_relation_size('idx_tsv')",
  'btree_title_bytes': "SELECT pg_relation_size('idx_title')"}.items()}

for w in WORDS:
    count(f'fts_count_{w}', f"SELECT count(*) FROM articles WHERE tsv @@ plainto_tsquery('english','{w}')")
    explain(f'gin_{w}', f"SELECT count(*) FROM articles WHERE tsv @@ plainto_tsquery('english','{w}')")
    explain(f'gin_top10_ranked_{w}', f"SELECT id, title, ts_rank(tsv, q) r FROM articles, plainto_tsquery('english','{w}') q WHERE tsv @@ q ORDER BY r DESC LIMIT 10")
    S[f'top10_{w}'] = psql(f"SELECT title FROM articles, plainto_tsquery('english','{w}') q WHERE tsv @@ q ORDER BY ts_rank(tsv, q) DESC LIMIT 10").split('\n')[:10]
# two-word query
explain('gin_two_words', "SELECT count(*) FROM articles WHERE tsv @@ websearch_to_tsquery('english','volcano eruption')")
explain('like_two_words', "SELECT count(*) FROM articles WHERE body ILIKE '%volcano%' AND body ILIKE '%eruption%'")
json.dump(S, open('results/summary.json','w'), indent=1)
