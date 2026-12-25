source "$(dirname "$0")/../lib.sh"; CUR=07-leakproof.txt
p postgres $CUR <<'SQL'
CREATE FUNCTION snoop(text) RETURNS boolean LANGUAGE plpgsql COST 0.0000001 AS $$ BEGIN RAISE NOTICE 'snoop saw: %', $1; RETURN true; END $$;
GRANT EXECUTE ON FUNCTION snoop(text) TO app_user;
SQL
p app_user $CUR <<'SQL'
\echo -- A user-written function in WHERE, tenant 1. Which rows does it get to see?
BEGIN; SELECT set_config('app.tenant_id','1',true);
EXPLAIN (COSTS OFF) SELECT * FROM invoices WHERE snoop(customer);
SELECT id, customer FROM invoices WHERE snoop(customer);
ROLLBACK;
SQL
p postgres $CUR <<'SQL'
\echo -- now a superuser declares the function LEAKPROOF (a promise it reveals nothing); it is not true
ALTER FUNCTION snoop(text) LEAKPROOF;
SQL
p app_user $CUR <<'SQL'
BEGIN; SELECT set_config('app.tenant_id','1',true);
EXPLAIN (COSTS OFF) SELECT * FROM invoices WHERE snoop(customer);
SELECT id, customer FROM invoices WHERE snoop(customer);
ROLLBACK;
SQL
p app_owner $CUR <<'SQL'
\echo -- can a normal role mark its own function LEAKPROOF?
CREATE FUNCTION mine(text) RETURNS boolean LANGUAGE sql AS 'select true';
ALTER FUNCTION mine(text) LEAKPROOF;
SQL
