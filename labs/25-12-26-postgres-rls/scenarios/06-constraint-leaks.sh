source "$(dirname "$0")/../lib.sh"; CUR=06-constraint-leaks.txt
p app_owner $CUR <<'SQL'
CREATE TABLE users (id serial PRIMARY KEY, tenant_id int NOT NULL, email text NOT NULL UNIQUE);
ALTER TABLE users ENABLE ROW LEVEL SECURITY;
CREATE POLICY t ON users USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int) WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int);
GRANT SELECT, INSERT ON users TO app_user; GRANT USAGE ON SEQUENCE users_id_seq TO app_user;
CREATE TABLE secrets_ref (id int PRIMARY KEY, tenant_id int NOT NULL);
ALTER TABLE secrets_ref ENABLE ROW LEVEL SECURITY;
CREATE POLICY t ON secrets_ref USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::int);
GRANT SELECT, INSERT ON secrets_ref TO app_user;
CREATE TABLE notes (id serial PRIMARY KEY, secret_id int REFERENCES secrets_ref(id));
GRANT SELECT, INSERT ON notes TO app_user; GRANT USAGE ON SEQUENCE notes_id_seq TO app_user;
SQL
p postgres $CUR <<'SQL'
INSERT INTO users (tenant_id, email) VALUES (1,'ceo@acme.test');
INSERT INTO secrets_ref VALUES (42, 1);
SQL
p app_user $CUR <<'SQL'
\echo -- tenant 2 cannot SELECT the tenant 1 user...
BEGIN; SELECT set_config('app.tenant_id','2',true);
SELECT * FROM users WHERE email = 'ceo@acme.test';
\echo -- ...but a global UNIQUE constraint answers the question anyway
INSERT INTO users (tenant_id, email) VALUES (2,'ceo@acme.test');
ROLLBACK;
BEGIN; SELECT set_config('app.tenant_id','2',true);
\echo -- same with a foreign key: id 42 exists (hidden) vs id 43 does not
INSERT INTO notes (secret_id) VALUES (42);
INSERT INTO notes (secret_id) VALUES (43);
ROLLBACK;
SQL
p app_owner $CUR <<'SQL'
\echo -- fix for the unique leak: scope uniqueness to the tenant
ALTER TABLE users DROP CONSTRAINT users_email_key;
ALTER TABLE users ADD CONSTRAINT users_tenant_email UNIQUE (tenant_id, email);
SQL
p app_user $CUR <<'SQL'
BEGIN; SELECT set_config('app.tenant_id','2',true);
INSERT INTO users (tenant_id, email) VALUES (2,'ceo@acme.test');
ROLLBACK;
SQL
