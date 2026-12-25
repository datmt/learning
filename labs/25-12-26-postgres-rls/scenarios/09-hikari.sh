source "$(dirname "$0")/../lib.sh"; CUR=09-hikari.txt
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HERE/java/lib"
for u in org/postgresql/postgresql/42.7.7/postgresql-42.7.7.jar com/zaxxer/HikariCP/6.3.0/HikariCP-6.3.0.jar org/slf4j/slf4j-api/2.0.17/slf4j-api-2.0.17.jar org/slf4j/slf4j-simple/2.0.17/slf4j-simple-2.0.17.jar; do
  f="$HERE/java/lib/$(basename $u)"; [ -s "$f" ] || curl -fsSL -o "$f" "https://repo1.maven.org/maven2/$u"
done
ls "$HERE/java/lib" | tee -a $OUT/$CUR
# invoices/policy/FORCE state comes from scenarios 01-07; make sure data is present for a standalone run
p postgres $CUR <<'SQL'
ALTER ROLE app_user PASSWORD 'lab';
SQL
docker run --rm --network host -v "$HERE/java":/j -w /j maven:3.9-eclipse-temurin-25 \
  java -Dorg.slf4j.simpleLogger.defaultLogLevel=warn -cp "/j/lib/*" PoolLeak.java $PORT 2>&1 | tee -a $OUT/$CUR
