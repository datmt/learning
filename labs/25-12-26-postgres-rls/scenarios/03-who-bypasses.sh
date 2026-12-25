source "$(dirname "$0")/../lib.sh"; CUR=03-who-bypasses.txt
p postgres $CUR <<'SQL'
CREATE ROLE reporting LOGIN BYPASSRLS;
GRANT SELECT ON invoices TO reporting;
CREATE ROLE admin_su LOGIN SUPERUSER;
SQL
for r in app_owner reporting admin_su postgres app_user; do
echo "-- role: $r (no tenant set)" | tee -a $OUT/$CUR
p $r $CUR <<'SQL'
SELECT current_user, count(*) AS rows_visible FROM invoices;
SQL
done
p app_owner $CUR <<'SQL'
\echo -- FORCE makes the table owner subject to policies
ALTER TABLE invoices FORCE ROW LEVEL SECURITY;
SQL
for r in app_owner reporting admin_su; do
p $r $CUR <<'SQL'
SELECT current_user, count(*) AS rows_visible_after_force FROM invoices;
SQL
done
p postgres $CUR <<'SQL'
\echo -- catalog flags
SELECT relname, relrowsecurity AS enabled, relforcerowsecurity AS forced FROM pg_class WHERE relname='invoices';
SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname IN ('app_owner','app_user','reporting','admin_su','postgres') ORDER BY 1;
SQL
p app_user $CUR <<'SQL'
\echo -- COPY TO applies the policy (tenant 1 only); COPY FROM is refused on an RLS table
BEGIN; SELECT set_config('app.tenant_id','1',true);
COPY invoices TO STDOUT;
COPY invoices FROM STDIN;
ROLLBACK;
SQL
p postgres $CUR <<'SQL'
GRANT SELECT ON ALL SEQUENCES IN SCHEMA public TO app_user;
SQL
echo "-- pg_dump as app_user (not allowed to bypass RLS)" | tee -a $OUT/$CUR
docker exec "$NAME" pg_dump -U app_user -d lab -t invoices --data-only 2>&1 | head -5 | tee -a $OUT/$CUR
p app_owner $CUR <<'SQL'
\echo -- TRUNCATE is not covered by RLS
TRUNCATE invoices;
SELECT count(*) FROM invoices;
SQL
p postgres $CUR <<'SQL'
\echo -- put data back (as postgres)
INSERT INTO invoices (tenant_id, customer, amount) VALUES (1,'acme',100),(1,'acme',250),(2,'globex',75),(2,'initech',999),(3,'umbrella',10);
SQL
