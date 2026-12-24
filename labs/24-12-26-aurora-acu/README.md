# Aurora Serverless v2: what is an ACU?

The script behind the post [What is an Aurora Capacity Unit (ACU), and what does it do to my database and my bill?](https://datmt.com/databases/aurora-capacity-unit-acu-explained/).
It creates one Aurora Serverless v2 PostgreSQL cluster, measures it, and deletes everything.

## What it does

`run.sh` is a set of stages. Run them in order; `down` always last.

| Stage | What it does |
| --- | --- |
| `up` | Builds a small VPC (internet gateway, two public subnets, route table), a security group that allows port 5432 from your current public IP only, then an Aurora PostgreSQL cluster (`MinCapacity=0.5`, `MaxCapacity=8`) with one `db.serverless` writer, publicly accessible. |
| `config` | Pins min = max to 1, 2, 4 and 8 ACU for 150 seconds each and polls `shared_buffers`, `max_connections` and `effective_cache_size`. |
| `load` | First load attempt: default `pgbench` TPC-B from your machine. It is latency-bound over the internet; kept because the post tells why it was wrong. |
| `load2` | CPU-bound `pgbench` (`cpu.sql`, runs on the server) with 4 then 16 clients, then idle cooldown. |
| `pause` | Sets min capacity 0 and `SecondsUntilAutoPause=300`, polls until capacity is 0, then times the first reconnect. |
| `metrics` | Saves per-minute CloudWatch metrics (capacity, ACU utilization, CPU, freeable memory, connections). |
| `down` | Deletes instance, cluster, subnet group, security group and the VPC pieces, then lists leftovers by tag and by service. |
| `redact` | Replaces the account id and your IP in the files it wrote. |

Everything it creates is tagged `lab-run=aurora-acu`.

## Run it

You need the AWS CLI with credentials for a **test account** (us-east-1), Docker (the `postgres:17` image provides `psql` and `pgbench`), `openssl`, `curl`, `bc` and Python 3.

```bash
./run.sh up
./run.sh config
./run.sh load2
./run.sh pause
./run.sh metrics
./run.sh down
```

The database password is generated into `$PWFILE` (default `$XDG_RUNTIME_DIR/aurora-acu.pw`, or `/tmp/aurora-acu.pw`) and deleted by `down`. Output files are written next to the script.

## Cost

A real cluster bills while it exists. The run behind the post used 3.63 ACU-hours of compute (from CloudWatch). Storage, I/O and anything else are extra, and I did not read the bill. Run `down` when you are done, and check the console for leftovers.

## Notes

- I ran this once, on 2026-12-24, with Aurora PostgreSQL 17.9 in us-east-1. Nothing here was tested on other versions or regions.
- The sandbox account's default VPC had no internet gateway, which is why `up` creates its own VPC instead of using the default one.
- The instance is publicly accessible, restricted by the security group to one IP. Do not widen that.
