source "$(dirname "$0")/../lib.sh"; CUR=01-basics.txt
p postgres $CUR <<'SQL'
\echo -- setup: an owner role, an app role with no special attributes
CREATE ROLE app_owner LOGIN;
CREATE ROLE app_user LOGIN;
GRANT ALL ON SCHEMA public TO app_owner;
SET ROLE app_owner;
CREATE TABLE invoices (id serial PRIMARY KEY, tenant_id int NOT NULL, customer text, amount numeric(10,2));
INSERT INTO invoices (tenant_id, customer, amount) VALUES
 (1,'acme',100),(1,'acme',250),(2,'globex',75),(2,'initech',999),(3,'umbrella',10);
RESET ROLE;
GRANT SELECT, INSERT, UPDATE, DELETE ON invoices TO app_user;
GRANT USAGE ON SEQUENCE invoices_id_seq TO app_user;
SQL
p app_user $CUR <<'SQL'
\echo -- 1. before enabling RLS: app_user sees every tenant
SELECT tenant_id, count(*) FROM invoices GROUP BY 1 ORDER BY 1;
SQL
p app_owner $CUR <<'SQL'
ALTER TABLE invoices ENABLE ROW LEVEL SECURITY;
SQL
p app_user $CUR <<'SQL'
\echo -- 2. RLS on, no policy: default deny
SELECT count(*) FROM invoices;
INSERT INTO invoices (tenant_id, customer, amount) VALUES (1,'x',1);
SQL
p app_owner $CUR <<'SQL'
CREATE POLICY tenant_isolation ON invoices
  USING (tenant_id = current_setting('app.tenant_id')::int);
SQL
p app_user $CUR <<'SQL'
\echo -- 3. policy reads a per-request setting; tenant 1
BEGIN;
SELECT set_config('app.tenant_id','1',true);
SELECT * FROM invoices ORDER BY id;
COMMIT;
\echo -- tenant 2
BEGIN;
SELECT set_config('app.tenant_id','2',true);
SELECT * FROM invoices ORDER BY id;
COMMIT;
\echo -- 4. setting never set in this session: error, not an empty result
SELECT count(*) FROM invoices;
\echo -- 5. after a transaction-local set has ended, the setting is an empty string, not NULL
SHOW app.tenant_id;
SELECT count(*) FROM invoices;
SQL
p app_owner $CUR <<'SQL'
\echo -- 6. safer policy: missing_ok + NULLIF, so no tenant means no rows, never an error
DROP POLICY tenant_isolation ON invoices;
CREATE POLICY tenant_isolation ON invoices
  USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int);
SQL
p app_user $CUR <<'SQL'
SELECT count(*) FROM invoices;
BEGIN; SELECT set_config('app.tenant_id','3',true); SELECT * FROM invoices; COMMIT;
\echo -- 7. what the catalog says
\d+ invoices
SQL
