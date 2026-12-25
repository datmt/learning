# PostgreSQL row level security: policies, pools, views, plans

Scripts behind the post [PostgreSQL Row Level Security: a practical guide, and the ways it quietly fails](https://datmt.com/databases/relational-databases/postgresql-row-level-security-guide/).

Everything runs against a throwaway `postgres:18` container that `run.sh` starts and always removes on exit (it is bound to `127.0.0.1:55432`, data on tmpfs).

## Run it

Needs Docker. Scenario 09 also needs `curl` and the `maven:3.9-eclipse-temurin-25` image (any JDK 21+ image with `java` works: edit `scenarios/09-hikari.sh`).

```bash
./run.sh                                   # all scenarios, output in ./out/
ONLY="scenarios/01-basics.sh" ./run.sh     # one scenario
OUT=$PWD/out2 ONLY="scenarios/01-basics.sh scenarios/09-hikari.sh" ./run.sh
```

Scenario 09 depends on the table and policy from scenario 01. `08-perf.sh` loads 2,000,000 rows and and `10-followups.sh` take several minutes each (pgbench runs of 6 seconds per cell). Perf numbers are from one shared machine and will differ on yours.

| Script | What it shows |
|---|---|
| `01-basics.sh` | default deny, policy on `current_setting`, the empty-string trap, the NULLIF policy |
| `02-with-check.sh` | `USING` vs `WITH CHECK`, `RETURNING`, split policies |
| `03-who-bypasses.sh` | owner, superuser, `BYPASSRLS`, `FORCE`, `COPY`, `pg_dump`, `TRUNCATE` |
| `04-views.sh` | views run as their owner; `security_invoker` |
| `05-pool-leak.sh` | session `SET` vs transaction-local `set_config` in plain psql |
| `06-constraint-leaks.sh` | `UNIQUE` and foreign key errors reveal hidden rows |
| `07-leakproof.sh` | a function in `WHERE` and the `LEAKPROOF` flag |
| `08-perf.sh` | pgbench: policy shapes B, C, D, E, F with and without an index |
| `09-hikari.sh` | the pool leak with a real HikariCP pool (`java/PoolLeak.java`) |
| `10-followups.sh` | follow-ups chosen after the misses: `PARALLEL SAFE` function, explicit `WHERE` |

`predictions.md` was written after phase 1 of the perf run and before phase 2; the post reports 3 hits and 6 misses.

Not tested: Spring `@Transactional`, pgBouncer, JWT/Supabase-style `auth.uid()`. The lab password in the scripts belongs to a throwaway container.
