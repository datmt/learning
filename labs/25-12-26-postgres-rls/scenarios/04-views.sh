source "$(dirname "$0")/../lib.sh"; CUR=04-views.txt
p app_owner $CUR <<'SQL'
CREATE VIEW invoice_totals AS SELECT tenant_id, sum(amount) AS total FROM invoices GROUP BY tenant_id;
CREATE VIEW invoice_totals_invoker WITH (security_invoker = true) AS SELECT tenant_id, sum(amount) AS total FROM invoices GROUP BY tenant_id;
GRANT SELECT ON invoice_totals, invoice_totals_invoker TO app_user;
SQL
p app_owner $CUR <<'SQL'
\echo -- scenario 03 left FORCE on; switch it off to see the plain owner behaviour first
ALTER TABLE invoices NO FORCE ROW LEVEL SECURITY;
SQL
p app_user $CUR <<'SQL'
\echo -- FORCE off: view owner is the table owner
BEGIN;
SELECT set_config('app.tenant_id','1',true);
\echo -- table directly (tenant 1)
SELECT tenant_id, sum(amount) FROM invoices GROUP BY 1;
\echo -- default view: runs as its owner, which is the table owner
SELECT * FROM invoice_totals ORDER BY 1;
\echo -- security_invoker view
SELECT * FROM invoice_totals_invoker ORDER BY 1;
COMMIT;
SQL
p app_owner $CUR <<'SQL'
\echo -- FORCE back on
ALTER TABLE invoices FORCE ROW LEVEL SECURITY;
SQL
p app_user $CUR <<'SQL'
\echo -- FORCE on: the default view is now filtered too
BEGIN;
SELECT set_config('app.tenant_id','1',true);
SELECT * FROM invoice_totals ORDER BY 1;
COMMIT;
SQL
