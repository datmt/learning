# PostgreSQL isolation levels with Spring Data JPA

Code behind the post https://datmt.com/postgres-transaction-isolation-spring-data/ (path may differ once published).

Verified on PostgreSQL 18.7 (Docker), Spring Boot 3.5.16, Java 21, one machine. Not tested on other versions or databases.

## Run it
```bash
docker run -d --name lab-pg -e POSTGRES_PASSWORD=lab -e POSTGRES_DB=lab -p 127.0.0.1:55432:5432 postgres:18

# 1. Raw SQL scenarios: two sessions, each anomaly at all four levels (needs: pip install "psycopg[binary]")
cd sql-scenarios && python3 anomalies.py   # writes anomalies-transcript.txt and anomalies-results.json
cd ..

# 2. Spring Data lab: JUnit tests drive concurrent threads and print RESULT lines (JDK 21)
cd app && ./mvnw test | grep RESULT

docker rm -f lab-pg
```
The tests recreate their own tables (`spring.jpa.hibernate.ddl-auto=create`) in database `lab`.
