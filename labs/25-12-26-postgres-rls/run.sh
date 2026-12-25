#!/usr/bin/env bash
# Postgres RLS lab. Starts a throwaway container, runs every scenario, ALWAYS removes the container on exit.
set -u
cd "$(dirname "$0")"
source ./lib.sh
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1; docker volume ls -q --filter "name=$NAME" | xargs -r docker volume rm >/dev/null 2>&1; echo "teardown done"; }
trap cleanup EXIT
mkdir -p "$OUT"
docker run -d --name "$NAME" --label lab-run=postgres-rls -p 127.0.0.1:$PORT:5432 \
  -e POSTGRES_PASSWORD=lab -e POSTGRES_DB=lab --tmpfs /var/lib/postgresql:rw,size=2g "$IMG" \
  -c shared_buffers=512MB -c max_connections=100 >/dev/null
for i in $(seq 60); do docker exec "$NAME" pg_isready -U postgres -d lab >/dev/null 2>&1 && break; sleep 1; done
sleep 2
docker exec "$NAME" psql -X -U postgres -d lab -Atc "select version()" > "$OUT/00-version.txt"
for s in ${ONLY:-scenarios/*.sh}; do echo "=== $s"; bash "$s"; done
