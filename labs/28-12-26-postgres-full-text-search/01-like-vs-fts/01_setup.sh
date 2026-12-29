#!/usr/bin/env bash
# Runs on the lab machine. Downloads 6 shards of English Wikipedia (HF wikimedia/wikipedia 20231101.en),
# starts a throwaway Postgres 18 on port 5455 and loads the articles.
set -euo pipefail
W=/data/lab/fts01; mkdir -p $W/shards; cd $W
for i in 0 1 2 3 4 5; do
  f=$(printf "train-%05d-of-00041.parquet" $i)
  [ -s shards/$f ] || curl -fsSL -o shards/$f "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/$f"
done
docker rm -f fts01-pg >/dev/null 2>&1 || true
docker run -d --name fts01-pg -p 127.0.0.1:5455:5432 -e POSTGRES_PASSWORD=lab \
  -v $W/pgdata:/var/lib/postgresql --shm-size=2g postgres:18 \
  -c shared_buffers=4GB -c work_mem=64MB -c maintenance_work_mem=2GB >/dev/null
until docker exec fts01-pg pg_isready -U postgres >/dev/null 2>&1; do sleep 1; done
sleep 3
P="docker exec -i fts01-pg psql -U postgres -v ON_ERROR_STOP=1"
$P -c "DROP TABLE IF EXISTS articles; CREATE TABLE articles(id int GENERATED ALWAYS AS IDENTITY PRIMARY KEY, title text, body text);"
python3 - <<'PY' | $P -c "COPY articles(title, body) FROM STDIN WITH (FORMAT csv)"
import pyarrow.parquet as pq, csv, sys, glob
w = csv.writer(sys.stdout)
for f in sorted(glob.glob('/data/lab/fts01/shards/*.parquet')):
    t = pq.read_table(f, columns=['title','text']).to_pylist()
    for r in t: w.writerow([r['title'], r['text'].replace('\x00','')])
PY
$P -c "VACUUM ANALYZE articles;" -c "SELECT count(*) AS rows, pg_size_pretty(pg_total_relation_size('articles')) AS total_size, round(avg(length(body))) AS avg_chars FROM articles;" -c "SELECT version();"
