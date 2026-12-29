# PostgreSQL full-text search lab (6 posts)

Code behind the datmt.com series "Full-text search in a backend system":
https://datmt.com/series/full-text-search-in-backend-systems/

Every script here was run for real on one Linux (aarch64) machine with Docker, using throwaway containers. The numbers in the posts come from these runs. The scripts are the lab code only: the raw results are not in this repo.

| Folder | Post | What it does |
|---|---|---|
| `01-like-vs-fts` | [PostgreSQL full-text search vs LIKE](https://datmt.com/databases/relational-databases/postgresql-full-text-search-vs-like/) | Loads 937,734 English Wikipedia articles into Postgres 18, compares `ILIKE` with `tsvector` + GIN, profiles the slow on-the-fly query |
| `02-spring-boot` | [Full-text search in a Spring Boot app](https://datmt.com/databases/relational-databases/postgresql-full-text-search-spring-boot/) | The Spring Boot 4.2.1 / Java 21 search endpoint (`fts-demo`) and the HTTP experiments run against it |
| `03-trigram` | [pg_trgm typos and partial words](https://datmt.com/databases/relational-databases/postgresql-pg-trgm-typos-fuzzy-search/) | Trigram indexes (GIN vs GiST) on article titles and a seeded typo test set |
| `04-engines` | [Postgres vs Elasticsearch vs Meilisearch](https://datmt.com/databases/postgres-vs-elasticsearch-vs-meilisearch-site-search/) | The same 187,546 articles in Postgres, Elasticsearch 9.6.0 and Meilisearch 1.60.2 |
| `05-index-sync` | [Keeping Elasticsearch in sync with PostgreSQL](https://datmt.com/databases/sync-postgres-to-elasticsearch-outbox-polling-cdc/) | Dual write, polling, outbox and logical decoding, with lag, write cost and an outage test |
| `06-write-cost` | [How to choose](https://datmt.com/databases/choose-postgres-full-text-search-or-elasticsearch/) | What a stored `tsvector` and a GIN index cost on bulk load, insert, update and disk |

## Running it

The scripts expect Docker and a throwaway Postgres 18 container named `fts01-pg` on port 5455 whose data directory is reused by every lab (`01-like-vs-fts/01_setup.sh` creates it and loads the data). Never run two containers on that data directory at once. Paths such as `/data/lab/...` are the ones I used; change them for your machine. Labs 05 and 06 need Python 3 with `psycopg` and `requests`. Lab 05 creates the table `sync_orig` that lab 06 reads. Labs 04 and 05 start their own Elasticsearch (and Meilisearch) containers and need roughly 12 GB of free disk for lab 04.

The Spring Boot app builds with Maven from `02-spring-boot/fts-demo` (`pom.xml`) and reads the database password from the `DB_PASSWORD` environment variable. The experiments script expects it on port 18095.

## What is not verified

The wrapper scripts I used to copy these files to the lab machine are not included, so the order above is from my notes, not from a one-command run of this folder. Each script was run in its original place, not from a fresh clone of this repo.
