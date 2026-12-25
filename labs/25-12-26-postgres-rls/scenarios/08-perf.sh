source "$(dirname "$0")/../lib.sh"; CUR=08-perf-setup.txt
RES=$OUT/08-perf-results.csv; echo "phase,query,index,mode,run,tps,lat_ms" > $RES
p postgres $CUR <<'SQL'
DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='app_user') THEN CREATE ROLE app_user LOGIN; END IF; END $$;
CREATE TABLE big (id bigserial PRIMARY KEY, tenant_id int NOT NULL, created_at timestamptz NOT NULL, amount numeric(10,2) NOT NULL, note text);
INSERT INTO big (tenant_id, created_at, amount, note)
 SELECT 1 + (g % 1000), now() - (random()*365)*interval '1 day', round((random()*1000)::numeric,2), md5(g::text) FROM generate_series(1,2000000) g;
CREATE TABLE memberships (user_id int PRIMARY KEY, tenant_id int NOT NULL);
INSERT INTO memberships SELECT g, g FROM generate_series(1,1000) g;
GRANT SELECT ON big, memberships TO app_user;
GRANT USAGE ON SEQUENCE big_id_seq TO app_user;
CREATE FUNCTION app_tenant() RETURNS int LANGUAGE sql STABLE AS $$ SELECT NULLIF(current_setting('app.tenant_id', true), '')::int $$;
GRANT EXECUTE ON FUNCTION app_tenant() TO app_user;
VACUUM ANALYZE big; VACUUM ANALYZE memberships;
SELECT count(*) AS rows, count(DISTINCT tenant_id) AS tenants, pg_size_pretty(pg_total_relation_size('big')) AS size FROM big;
SQL
# pgbench scripts: same preamble for every mode so only the policy differs
PRE='\set tid random(1,1000)
BEGIN;
SELECT set_config('"'"'app.tenant_id'"'"', :tid::text, true), set_config('"'"'app.user_id'"'"', :tid::text, true), set_config('"'"'app.tenant_ids'"'"', :tid::text, true);'
mk() { printf '%s\n%s\nCOMMIT;\n' "$PRE" "$2" > /tmp/$1.sql; docker cp /tmp/$1.sql "$NAME:/tmp/$1.sql"; }
mk q1_plain "SELECT id, amount FROM big WHERE tenant_id = :tid ORDER BY id DESC LIMIT 20;"
mk q1_rls   "SELECT id, amount FROM big ORDER BY id DESC LIMIT 20;"
mk q2_plain "SELECT count(*), sum(amount) FROM big WHERE tenant_id = :tid;"
mk q2_rls   "SELECT count(*), sum(amount) FROM big;"
setpol() { # mode
  case $1 in
   plain) echo "ALTER TABLE big DISABLE ROW LEVEL SECURITY; DROP POLICY IF EXISTS p ON big;";;
   B) echo "ALTER TABLE big ENABLE ROW LEVEL SECURITY; DROP POLICY IF EXISTS p ON big; CREATE POLICY p ON big USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int);";;
   C) echo "ALTER TABLE big ENABLE ROW LEVEL SECURITY; DROP POLICY IF EXISTS p ON big; CREATE POLICY p ON big USING (tenant_id = (SELECT NULLIF(current_setting('app.tenant_id', true), '')::int));";;
   D) echo "ALTER TABLE big ENABLE ROW LEVEL SECURITY; DROP POLICY IF EXISTS p ON big; CREATE POLICY p ON big USING (tenant_id IN (SELECT m.tenant_id FROM memberships m WHERE m.user_id = NULLIF(current_setting('app.user_id', true), '')::int));";;
   E) echo "ALTER TABLE big ENABLE ROW LEVEL SECURITY; DROP POLICY IF EXISTS p ON big; CREATE POLICY p ON big USING (tenant_id = ANY (string_to_array(current_setting('app.tenant_ids', true), ',')::int[]));";;
   F) echo "ALTER TABLE big ENABLE ROW LEVEL SECURITY; DROP POLICY IF EXISTS p ON big; CREATE POLICY p ON big USING (tenant_id = app_tenant());";;
  esac; }
bench() { # phase query index mode
  local ph=$1 q=$2 ix=$3 mode=$4 scr; [ "$mode" = plain ] && scr=${q}_plain || scr=${q}_rls
  echo "$(setpol $mode)" | docker exec -i "$NAME" psql -X -q -U postgres -d lab >/dev/null
  for run in 1 2 3; do
    o=$(docker exec "$NAME" pgbench -n -U app_user -d lab -f /tmp/$scr.sql -T 6 -c 4 -j 2 2>&1)
    echo "$ph $q $ix $mode run$run" >> $OUT/08-pgbench-raw.txt; echo "$o" >> $OUT/08-pgbench-raw.txt
    tps=$(echo "$o" | sed -n 's/^tps = \([0-9.]*\).*/\1/p'); lat=$(echo "$o" | sed -n 's/^latency average = \([0-9.]*\) ms/\1/p')
    echo "$ph,$q,$ix,$mode,$run,$tps,$lat" >> $RES
  done; }
PHASES=${PHASES:-"1 2"}
for ph in $PHASES; do
 if [ $ph = 1 ]; then MODES="plain B C"; else MODES="D E F"; fi
 for ix in noindex tenant_idx; do
  if [ $ix = tenant_idx ]; then echo "CREATE INDEX big_tenant_id ON big (tenant_id, id); ANALYZE big;" | docker exec -i $NAME psql -X -q -U postgres -d lab >/dev/null
  else echo "DROP INDEX IF EXISTS big_tenant_id;" | docker exec -i $NAME psql -X -q -U postgres -d lab >/dev/null; fi
  for q in q1 q2; do for m in $MODES; do bench $ph $q $ix $m; done; done
 done
done
# plans without the index: policy B (per-row?) vs C (InitPlan)
echo "DROP INDEX IF EXISTS big_tenant_id;" | docker exec -i $NAME psql -X -q -U postgres -d lab >/dev/null
for m in B C D E F; do
 echo "$(setpol $m)" | docker exec -i "$NAME" psql -X -q -U postgres -d lab >/dev/null
 CUR=08-plans-noindex.txt; echo "-- mode $m" >> $OUT/$CUR
 p app_user $CUR <<'SQL'
BEGIN; SELECT set_config('app.tenant_id','77',true), set_config('app.user_id','77',true), set_config('app.tenant_ids','77',true);
EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF) SELECT count(*), sum(amount) FROM big;
ROLLBACK;
SQL
done
# plans as seen by the app role (index present)
echo "CREATE INDEX IF NOT EXISTS big_tenant_id ON big (tenant_id, id); ANALYZE big;" | docker exec -i $NAME psql -X -q -U postgres -d lab >/dev/null
for m in plain B D; do
 echo "$(setpol $m)" | docker exec -i "$NAME" psql -X -q -U postgres -d lab >/dev/null
 CUR=08-plans.txt; echo "-- mode $m" >> $OUT/$CUR
 p app_user $CUR <<'SQL'
BEGIN; SELECT set_config('app.tenant_id','77',true), set_config('app.user_id','77',true);
EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING OFF) SELECT id, amount FROM big WHERE tenant_id = 77 ORDER BY id DESC LIMIT 20;
EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING OFF) SELECT id, amount FROM big ORDER BY id DESC LIMIT 20;
ROLLBACK;
SQL
done
