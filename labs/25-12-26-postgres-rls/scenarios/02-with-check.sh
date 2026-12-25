source "$(dirname "$0")/../lib.sh"; CUR=02-with-check.txt
p app_user $CUR <<'SQL'
\echo -- policy has USING and WITH CHECK is absent. Try writes that cross tenants while acting as tenant 1
BEGIN;
SELECT set_config('app.tenant_id','1',true);
UPDATE invoices SET tenant_id = 2 WHERE id = 1;
ROLLBACK;
BEGIN;
SELECT set_config('app.tenant_id','1',true);
INSERT INTO invoices (tenant_id, customer, amount) VALUES (2,'planted',1);
ROLLBACK;
\echo -- update and delete of another tenant rows: silently 0 rows, no error
BEGIN;
SELECT set_config('app.tenant_id','1',true);
UPDATE invoices SET amount = 0 WHERE tenant_id = 2;
DELETE FROM invoices WHERE tenant_id = 2;
ROLLBACK;
SQL
p app_owner $CUR <<'SQL'
\echo -- now split the policy by command, with WITH CHECK (true) on INSERT and UPDATE
DROP POLICY tenant_isolation ON invoices;
CREATE POLICY sel ON invoices FOR SELECT USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int);
CREATE POLICY upd ON invoices FOR UPDATE USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int) WITH CHECK (true);
CREATE POLICY ins ON invoices FOR INSERT WITH CHECK (true);
SQL
p app_user $CUR <<'SQL'
\echo -- A: INSERT of a row for another tenant, no RETURNING
BEGIN;
SELECT set_config('app.tenant_id','1',true);
INSERT INTO invoices (tenant_id, customer, amount) VALUES (2,'planted',1);
ROLLBACK;
\echo -- B: same INSERT with RETURNING
BEGIN;
SELECT set_config('app.tenant_id','1',true);
INSERT INTO invoices (tenant_id, customer, amount) VALUES (2,'planted2',1) RETURNING id;
ROLLBACK;
\echo -- C: UPDATE that moves a visible row to tenant 2
BEGIN;
SELECT set_config('app.tenant_id','1',true);
UPDATE invoices SET tenant_id = 2 WHERE id = (SELECT min(id) FROM invoices);
ROLLBACK;
SQL
p postgres $CUR <<'SQL'
\echo -- what actually landed from test A (it was rolled back, so check the table is unchanged)
SELECT tenant_id, count(*) FROM invoices GROUP BY 1 ORDER BY 1;
SQL
p app_owner $CUR <<'SQL'
\echo -- restore the single safe policy for later scenarios
DROP POLICY sel ON invoices; DROP POLICY upd ON invoices; DROP POLICY ins ON invoices;
CREATE POLICY tenant_isolation ON invoices
  USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int)
  WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int);
SQL
