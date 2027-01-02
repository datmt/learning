# PostgreSQL CDC into Elasticsearch: the lab behind the failure-modes post

Lab code for the datmt.com post "PostgreSQL CDC with Debezium, Kafka and Elasticsearch: what breaks and how to recover"
(https://datmt.com/databases/postgresql-cdc-debezium-kafka-elasticsearch-failure-modes/).

Pipeline: PostgreSQL 18 -> Debezium PostgreSQL connector 3.1 on Kafka Connect -> Kafka 3.9 (KRaft, one node) -> Confluent Elasticsearch sink 15.0.0 -> Elasticsearch 8.19.

## Layout

- `stack/`: `docker-compose.yml`, `Dockerfile.connect` (Debezium Connect image plus the Elasticsearch sink) and `init.sql` (the `products` table, 20,000 rows).
- `configs/`: the source and sink connector configs shown in the post.
- `experiments/`: `lab.py` (shared helpers: connector setup, the Postgres-vs-Elasticsearch diff) and one script per experiment (`e00` smoke test to `e13` dropped slot).

## Run

The stack was run with compose project name `cdclab` (the helpers call `docker exec cdclab-pg-1`), on ports 25432 (Postgres), 29092 (Kafka), 29200 (Elasticsearch) and 28083 (Connect):

```
cd stack
docker compose -p cdclab up -d --build
python3 ../experiments/e00_smoke.py
```

Each experiment starts from `reset()` in `lab.py`, which recreates the table, publication and slot and uses new connector names, so scripts can be re-run in any order. Scripts print their results; the numbers in the post come from one run of each.

## Notes

- The sink 15.0.0 rejects Elasticsearch 9.x (HTTP 400), so the stack uses 8.19.
- Do not pass `-c max_slot_wal_keep_size` on the Postgres command line if you want `ALTER SYSTEM` to change it: the command-line flag wins. `e06_slot_wal.py` sets it through `ALTER SYSTEM`.
- Results come from one machine (aarch64, 20 cores) and a single-node Kafka.
- The passwords in the files are throwaway lab values.

Tear down with `docker compose -p cdclab down -v`.
