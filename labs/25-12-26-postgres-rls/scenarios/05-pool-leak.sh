source "$(dirname "$0")/../lib.sh"; CUR=05-pool-leak.txt
# One psql session = one pooled connection reused by two requests (tenant 1, then a request that forgot to set a tenant).
p app_user $CUR <<'SQL'
\echo -- A: session-level SET (what "SET app.tenant_id = 1" does). Request 1 (tenant 1) finishes and the connection goes back to the pool.
SET app.tenant_id = '1';
SELECT count(*) AS request1_rows FROM invoices;
\echo -- request 2 borrows the same connection and never sets a tenant
SELECT customer, amount FROM invoices ORDER BY id;
\echo -- B: set_config(..., true) / SET LOCAL, scoped to the transaction
RESET app.tenant_id;
BEGIN; SELECT set_config('app.tenant_id','1',true); SELECT count(*) AS request1_rows FROM invoices; COMMIT;
\echo -- request 2 on the same connection
SELECT count(*) AS request2_rows FROM invoices;
\echo -- C: pooler DISCARD ALL clears session state
SET app.tenant_id = '1';
DISCARD ALL;
SELECT count(*) AS after_discard_all FROM invoices;
\echo -- D: SET LOCAL outside a transaction does nothing useful
SET LOCAL app.tenant_id = '2';
SELECT count(*) AS after_set_local_no_txn FROM invoices;
SQL
