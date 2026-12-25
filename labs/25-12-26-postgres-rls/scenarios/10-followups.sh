source "$(dirname "$0")/../lib.sh"; CUR=10-setup.txt
RES=$OUT/10-followup-results.csv; echo "phase,query,index,mode,run,tps,lat_ms" > $RES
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
CREATE FUNCTION app_tenant_ps() RETURNS int LANGUAGE sql STABLE PARALLEL SAFE AS $$ SELECT NULLIF(current_setting('app.tenant_id', true), '')::int $$;
GRANT EXECUTE ON FUNCTION app_tenant_ps() TO app_user;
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
   G) echo "ALTER TABLE big ENABLE ROW LEVEL SECURITY; DROP POLICY IF EXISTS p ON big; CREATE POLICY p ON big USING (tenant_id = app_tenant_ps());";;
   F) echo "ALTER TABLE big ENABLE ROW LEVEL SECURITY; DROP POLICY IF EXISTS p ON big; CREATE POLICY p ON big USING (tenant_id = app_tenant());";;
  esac; }
bench() { # phase query index mode
  local ph=$1 q=$2 ix=$3 mode=$4 scr; [ "$mode" = plain ] && scr=${q}_plain || scr=${q}_rls
  echo "$(setpol $mode)" | docker exec -i "$NAME" psql -X -q -U postgres -d lab >/dev/null
  for run in 1 2 3; do
    o=$(docker exec "$NAME" pgbench -n -U app_user -d lab -f /tmp/$scr.sql -T 6 -c 4 -j 2 2>&1)
    echo "$ph $q $ix $mode run$run" >> $OUT/10-pgbench-raw.txt; echo "$o" >> $OUT/10-pgbench-raw.txt
    tps=$(echo "$o" | sed -n 's/^tps = \([0-9.]*\).*/\1/p'); lat=$(echo "$o" | sed -n 's/^latency average = \([0-9.]*\) ms/\1/p')
    echo "$ph,$q,$ix,$mode,$run,$tps,$lat" >> $RES
  done; }
# follow-ups chosen AFTER seeing misses in run 1 (not predictions)
echo "DROP INDEX IF EXISTS big_tenant_id;" | docker exec -i $NAME psql -X -q -U postgres -d lab >/dev/null
bench 3 q2 noindex F
bench 3 q2 noindex G
echo "CREATE INDEX big_tenant_id ON big (tenant_id, id); ANALYZE big;" | docker exec -i $NAME psql -X -q -U postgres -d lab >/dev/null
# policy D / E with the app ALSO writing WHERE tenant_id = :tid (script *_plain applied under an RLS policy)
runplain() { local ph=$1 q=$2 mode=$3
  echo "$(setpol $mode)" | docker exec -i "$NAME" psql -X -q -U postgres -d lab >/dev/null
  for run in 1 2 3; do
    o=$(docker exec "$NAME" pgbench -n -U app_user -d lab -f /tmp/${q}_plain.sql -T 6 -c 4 -j 2 2>&1)
    echo "$ph $q tenant_idx ${mode}+explicit_where run$run" >> $OUT/10-pgbench-raw.txt; echo "$o" >> $OUT/10-pgbench-raw.txt
    tps=$(echo "$o" | sed -n 's/^tps = \([0-9.]*\).*/\1/p'); lat=$(echo "$o" | sed -n 's/^latency average = \([0-9.]*\) ms/\1/p')
    echo "$ph,$q,tenant_idx,${mode}+explicit_where,$run,$tps,$lat" >> $RES
  done; }
for q in q1 q2; do for m in D E; do runplain 3 $q $m; done; done
