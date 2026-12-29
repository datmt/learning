#!/usr/bin/env python3
"""Runs on the lab machine against the lab-1 data (same Postgres data dir, no reload). pg_trgm on article TITLES:
infix search, typo tolerance (recall@5 on seeded one-edit typos), index cost, and the short-string limit."""
import subprocess, json, re, os, random, statistics, time
os.makedirs('results', exist_ok=True)
subprocess.run('docker rm -f fts01-pg >/dev/null 2>&1; docker run -d --name fts01-pg -p 127.0.0.1:5455:5432 -e POSTGRES_PASSWORD=lab '
  '-v /data/lab/fts01/pgdata:/var/lib/postgresql --shm-size=2g postgres:18 -c shared_buffers=4GB -c maintenance_work_mem=2GB >/dev/null', shell=True, check=True)
def psql(sql, flags=('-At',)):
    r = subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-v','ON_ERROR_STOP=1',*flags], input=sql, capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stderr)
    return r.stdout
for _ in range(60):
    try: psql('select 1'); break
    except SystemExit: time.sleep(1)
S = {}
def timed(name, sql):
    t = time.time(); psql(sql); S[name] = {'sql': sql, 'seconds': round(time.time() - t, 1)}; print(name, S[name]['seconds'], 's', flush=True)
def ex(name, q, runs=3, pre=''):
    ts, plan = [], ''
    for _ in range(runs):
        plan = psql(pre + 'EXPLAIN (ANALYZE, BUFFERS) ' + q)
        ts.append(float(re.search(r'Execution Time: ([\d.]+) ms', plan).group(1)))
    open(f'results/{name}.plan.txt', 'w').write(pre + '\n' + q + '\n\n' + plan)
    S[name] = {'query': q, 'ms_runs': ts, 'ms_median': statistics.median(ts), 'node': [n.strip() for n in re.findall(r'(?:Seq Scan|Bitmap Index Scan|Index Scan|Index Only Scan)[^\(]*', plan)][:2]}
    print(name, S[name]['ms_median'], 'ms', S[name]['node'], flush=True)

psql("DROP INDEX IF EXISTS idx_title_trgm, idx_title_gist, idx_ttsv; ALTER TABLE articles DROP COLUMN IF EXISTS ttsv;")
psql("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
S['extversion'] = psql("SELECT extversion FROM pg_extension WHERE extname='pg_trgm'").strip()
S['show_trgm'] = {w: psql(f"SELECT show_trgm('{w}')").strip() for w in ('volcano', 'ab', 'a')}
S['similarity_examples'] = {p: float(psql(f"SELECT similarity('{p[0]}','{p[1]}')")) for p in [('volcano','volcnao'),('volcano','volcano'),('volcano','vulcano'),('mississippi','mississipi')] for p in [p] } if False else {}
S['similarity_examples'] = {f'{a}|{b}': float(psql(f"SELECT round(similarity('{a}','{b}')::numeric, 3)")) for a, b in [('volcano','volcnao'),('volcano','vulcano'),('mississippi','mississipi'),('einstein','einstien'),('volcano','river')]}
S['threshold'] = psql("SELECT similarity('a','a') > 0; SHOW pg_trgm.similarity_threshold").split()[-1]

# 1. infix search on titles, before and after a trigram index (post 1: 107 ms with the B-tree, scanning the whole index)
psql("DROP INDEX IF EXISTS idx_title;")   # lab-1 B-tree on title: drop so the planner has no other choice than a seq scan
ex('infix_before', "SELECT count(*) FROM articles WHERE title ILIKE '%olcan%'")
timed('build_gin_trgm_title', "CREATE INDEX idx_title_trgm ON articles USING GIN (title gin_trgm_ops);")
psql("ANALYZE articles;")
S['gin_trgm_bytes'] = int(psql("SELECT pg_relation_size('idx_title_trgm')")); S['title_heap_note'] = int(psql("SELECT sum(length(title)) FROM articles"))
ex('infix_after', "SELECT count(*) FROM articles WHERE title ILIKE '%olcan%'")
ex('infix_after_rare', "SELECT count(*) FROM articles WHERE title ILIKE '%mississippi delta%'")
ex('infix_two_chars', "SELECT count(*) FROM articles WHERE title ILIKE '%vo%'")
ex('infix_one_char', "SELECT count(*) FROM articles WHERE title ILIKE '%z%'")

# 2. typo test set: 200 seeded random titles with 8 to 40 chars; one random edit each
ids = [int(x) for x in psql("SELECT id FROM articles WHERE length(title) BETWEEN 8 AND 40 AND title !~ '[^A-Za-z ]' ORDER BY md5(id::text) LIMIT 200").split()]
titles = dict(r.split('|', 1) for r in psql(f"SELECT id||'|'||title FROM articles WHERE id IN ({','.join(map(str, ids))})").splitlines())
rnd = random.Random(2026); letters = 'abcdefghijklmnopqrstuvwxyz'
def typo(s):
    i = rnd.randrange(1, len(s) - 1); kind = rnd.choice(['delete', 'swap', 'substitute', 'insert'])
    if kind == 'delete': return s[:i] + s[i+1:], kind
    if kind == 'swap' and s[i] != s[i+1]: return s[:i] + s[i+1] + s[i] + s[i+2:], kind
    if kind == 'insert': return s[:i] + rnd.choice(letters) + s[i:], kind
    return s[:i] + rnd.choice(letters) + s[i+1:], 'substitute'
rows = []
for i in ids:
    q, kind = typo(titles[str(i)].lower())
    rows.append((i, q, kind))
psql("DROP TABLE IF EXISTS typos; CREATE TABLE typos(original_id int, q text, kind text);")
open('results/typos.tsv', 'w').write('\n'.join(f'{a}\t{b}\t{c}' for a, b, c in rows))
subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-c',"COPY typos FROM STDIN WITH (FORMAT text)"], input=open('results/typos.tsv').read(), text=True, check=True, capture_output=True)
S['typo_kinds'] = {k: sum(1 for r in rows if r[2] == k) for k in ('delete', 'swap', 'substitute', 'insert')}
S['typo_examples'] = [{'original': titles[str(a)], 'typo': b, 'kind': c} for a, b, c in rows[:8]]

# a title-only search vector for the full-text baseline
timed('add_title_tsv', "ALTER TABLE articles ADD COLUMN IF NOT EXISTS ttsv tsvector GENERATED ALWAYS AS (to_tsvector('english', title)) STORED; CREATE INDEX IF NOT EXISTS idx_ttsv ON articles USING GIN (ttsv); VACUUM ANALYZE articles;")
psql("ANALYZE articles;")

def recall(name, per_query_sql, pre=''):
    """per_query_sql uses t.q; returns recall@5 and mean ms per query for the whole 200-query batch"""
    sql = f"""{pre}
      SELECT count(*) FILTER (WHERE found), count(*) FROM typos t,
      LATERAL (SELECT coalesce(bool_or(a.id = t.original_id), false) AS found FROM ({per_query_sql}) a) x"""
    runs = []
    for _ in range(2):
        t = time.time(); out = psql(sql).strip(); runs.append((time.time() - t) * 1000)
    hit, n = map(int, out.splitlines()[-1].split('|'))
    S[name] = {'hits_in_top5': hit, 'queries': n, 'recall_pct': round(100 * hit / n, 1), 'batch_ms_runs': [round(r) for r in runs], 'ms_per_query': round(min(runs) / n, 1)}
    print(name, S[name], flush=True)
recall('recall_ilike_infix', "SELECT id FROM articles WHERE title ILIKE '%' || t.q || '%' LIMIT 5")
recall('recall_fts_title', "SELECT id FROM articles WHERE ttsv @@ plainto_tsquery('english', t.q) ORDER BY ts_rank(ttsv, plainto_tsquery('english', t.q)) DESC LIMIT 5")
recall('recall_trgm_gin', "SELECT id FROM articles WHERE title % t.q ORDER BY similarity(title, t.q) DESC LIMIT 5")
# recall by edit kind for the trigram GIN method, and what the control (no typo) gives
for kind in ('delete', 'swap', 'substitute', 'insert'):
    sql = f"""SELECT count(*) FILTER (WHERE found), count(*) FROM typos t, LATERAL (SELECT coalesce(bool_or(a.id = t.original_id), false) AS found FROM (SELECT id FROM articles WHERE title % t.q ORDER BY similarity(title, t.q) DESC LIMIT 5) a) x WHERE t.kind = '{kind}'"""
    h, n = map(int, psql(sql).strip().splitlines()[-1].split('|')); S[f'recall_trgm_gin_{kind}'] = {'hits': h, 'queries': n}; print(kind, h, n, flush=True)
# threshold sweep
for th in (0.2, 0.3, 0.4, 0.5):
    recall(f'recall_trgm_gin_threshold_{th}', "SELECT id FROM articles WHERE title % t.q ORDER BY similarity(title, t.q) DESC LIMIT 5", pre=f"SET pg_trgm.similarity_threshold = {th};")
# control: queries that are exact titles
psql("DROP TABLE IF EXISTS exact; CREATE TABLE exact AS SELECT original_id, lower((SELECT title FROM articles WHERE id = original_id)) AS q FROM typos;")
sql = """SELECT count(*) FILTER (WHERE found), count(*) FROM exact t, LATERAL (SELECT coalesce(bool_or(a.id = t.original_id), false) AS found FROM (SELECT id FROM articles WHERE title % t.q ORDER BY similarity(title, t.q) DESC LIMIT 5) a) x"""
h, n = map(int, psql(sql).strip().split('|')); S['control_exact_trgm_gin'] = {'hits': h, 'queries': n}; print('control', h, n, flush=True)


# 2b. harder: two edits per query
rows2 = []
for i in ids:
    q1, _ = typo(titles[str(i)].lower()); q2, _ = typo(q1); rows2.append((i, q2))
psql("DROP TABLE IF EXISTS typos2; CREATE TABLE typos2(original_id int, q text);")
subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-c',"COPY typos2 FROM STDIN WITH (FORMAT text)"], input='\n'.join(f'{a}\t{b}' for a, b in rows2), text=True, check=True, capture_output=True)
S['typo2_examples'] = [{'original': titles[str(a)], 'typo': b} for a, b in rows2[:5]]
def recall_tbl(name, tbl, per_query_sql, ok_expr='a.id = t.original_id', extra_cols=''):
    sql = f"""SELECT count(*) FILTER (WHERE found), count(*) FROM {tbl} t,
      LATERAL (SELECT coalesce(bool_or({ok_expr}), false) AS found FROM ({per_query_sql}) a) x"""
    runs = []
    for _ in range(2):
        t = time.time(); out = psql(sql).strip(); runs.append((time.time() - t) * 1000)
    hit, n = map(int, out.splitlines()[-1].split('|'))
    S[name] = {'hits_in_top5': hit, 'queries': n, 'recall_pct': round(100 * hit / n, 1), 'ms_per_query': round(min(runs) / n, 1)}; print(name, S[name], flush=True)
recall_tbl('recall2_trgm_gin', 'typos2', "SELECT id FROM articles WHERE title % t.q ORDER BY similarity(title, t.q) DESC LIMIT 5")
recall_tbl('recall2_fts_title', 'typos2', "SELECT id FROM articles WHERE ttsv @@ plainto_tsquery('english', t.q) ORDER BY ts_rank(ttsv, plainto_tsquery('english', t.q)) DESC LIMIT 5")

# 2c. a single misspelled word searched inside multi-word titles (what a search box mostly gets)
wrows = []
for i in ids:
    words = [w for w in titles[str(i)].lower().split() if len(w) >= 6]
    if len(titles[str(i)].split()) >= 2 and words:
        w = max(words, key=len); q, _ = typo(w); wrows.append((i, q, w))
psql("DROP TABLE IF EXISTS wtypos; CREATE TABLE wtypos(original_id int, q text, word text);")
subprocess.run(['docker','exec','-i','fts01-pg','psql','-U','postgres','-c',"COPY wtypos FROM STDIN WITH (FORMAT text)"], input='\n'.join(f'{a}\t{b}\t{c}' for a, b, c in wrows), text=True, check=True, capture_output=True)
S['word_examples'] = [{'title': titles[str(a)], 'typo': b, 'word': c} for a, b, c in wrows[:6]]
ok = "lower(a.title) LIKE '%' || t.word || '%'"
recall_tbl('word_ilike_infix', 'wtypos', "SELECT id, title FROM articles WHERE title ILIKE '%' || t.q || '%' LIMIT 5", ok)
recall_tbl('word_fts_title', 'wtypos', "SELECT id, title FROM articles WHERE ttsv @@ plainto_tsquery('english', t.q) LIMIT 5", ok)
recall_tbl('word_similarity_whole_title', 'wtypos', "SELECT id, title FROM articles WHERE title % t.q ORDER BY similarity(title, t.q) DESC LIMIT 5", ok)
recall_tbl('word_similarity_word', 'wtypos', "SELECT id, title FROM articles WHERE t.q <% title ORDER BY t.q <<-> title LIMIT 5", ok)

# 3. single query plan with the GIN index only
ex('typo_gin', "SELECT id, title, similarity(title, 'volcnao') s FROM articles WHERE title % 'volcnao' ORDER BY s DESC LIMIT 5")
S['typo_volcnao_gin'] = psql("SELECT title||' '||round(similarity(title,'volcnao')::numeric,3) FROM articles WHERE title % 'volcnao' ORDER BY similarity(title,'volcnao') DESC LIMIT 5").splitlines()
S['typo_fts_volcnao'] = int(psql("SELECT count(*) FROM articles WHERE ttsv @@ plainto_tsquery('english','volcnao')"))
S['sizes_gin_phase'] = {'gin_trgm': int(psql("SELECT pg_relation_size('idx_title_trgm')")), 'ttsv_gin': int(psql("SELECT pg_relation_size('idx_ttsv')")), 'titles_chars': int(psql("SELECT sum(length(title)) FROM articles"))}

# ---- phase B: GiST only (drop the GIN trigram index so the planner cannot pick it)
psql("DROP INDEX idx_title_trgm;")
timed('build_gist_trgm_title', "CREATE INDEX idx_title_gist ON articles USING GIST (title gist_trgm_ops);")
psql("ANALYZE articles;")
S['gist_trgm_bytes'] = int(psql("SELECT pg_relation_size('idx_title_gist')"))
recall('recall_trgm_gist_knn', "SELECT id FROM articles ORDER BY title <-> t.q LIMIT 5")
recall('recall_trgm_gist_percent', "SELECT id FROM articles WHERE title % t.q ORDER BY similarity(title, t.q) DESC LIMIT 5")
ex('typo_gist_percent', "SELECT id, title, similarity(title, 'volcnao') s FROM articles WHERE title % 'volcnao' ORDER BY s DESC LIMIT 5")
ex('typo_gist_knn', "SELECT id, title, title <-> 'volcnao' d FROM articles ORDER BY d LIMIT 5")
ex('infix_gist', "SELECT count(*) FROM articles WHERE title ILIKE '%olcan%'")

json.dump(S, open('results/summary.json', 'w'), indent=1)
