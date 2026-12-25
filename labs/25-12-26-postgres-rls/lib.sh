# shared helpers; sourced by run.sh. Runs on the lab host (needs docker).
NAME=${NAME:-lab-rls-pg}
PORT=${PORT:-55432}
IMG=${IMG:-postgres:18}
OUT=${OUT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/out}; export OUT
mkdir -p "$OUT"
# p <role> <outfile> : psql as role, SQL on stdin, echo all statements
p() { local role=$1 f=$2; docker exec -i "$NAME" sh -c "stdbuf -oL psql -X -a -q -U $role -d lab -v ON_ERROR_STOP=0 2>&1" | tee -a "$OUT/$f"; }
hdr() { echo "-- $*" | tee -a "$OUT/$CUR"; }
