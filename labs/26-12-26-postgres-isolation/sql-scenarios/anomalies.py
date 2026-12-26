"""Drive two (or more) Postgres sessions step by step and record what each sees.
Usage: python3 anomalies.py   (needs psycopg; DB at 127.0.0.1:55432)"""
import json, threading, queue, time, sys, psycopg

DSN = "host=127.0.0.1 port=55432 dbname=lab user=postgres password=lab"
LEVELS = ["READ UNCOMMITTED", "READ COMMITTED", "REPEATABLE READ", "SERIALIZABLE"]
WAIT = 1.5  # seconds before a step is declared "blocked"

class Session:
    def __init__(self, name):
        self.name = name
        self.conn = psycopg.connect(DSN, autocommit=True)
        self.q = queue.Queue()
        self.res = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()
    def _loop(self):
        while True:
            sql = self.q.get()
            if sql is None: return
            try:
                cur = self.conn.execute(sql)
                rows = cur.fetchall() if cur.description else None
                self.res.put(("ok", rows, cur.statusmessage))
            except psycopg.Error as e:
                self.res.put(("error", f"{type(e).__name__} SQLSTATE {e.sqlstate}: {str(e).splitlines()[0]}", None))
    def close(self): self.q.put(None); self.conn.close()

def run(scenario, level, log):
    sql_setup = open("sql/setup.sql").read()
    with psycopg.connect(DSN, autocommit=True) as c: c.execute(sql_setup)
    S = {n: Session(n) for n in "AB"}
    pending = {}
    outcome = {"errors": []}
    log.write(f"\n=== {scenario['name']} @ {level} ===\n")
    for i, (who, sql) in enumerate(scenario["steps"], 1):
        sql = sql.replace("{LEVEL}", level)
        s = S[who]
        s.q.put(sql)
        try:
            r = s.res.get(timeout=WAIT)
            pending_note = ""
        except queue.Empty:
            pending[who] = i; log.write(f"{i:>2} {who}: {sql}\n      -> BLOCKED (no answer after {WAIT}s)\n"); continue
        log.write(f"{i:>2} {who}: {sql}\n      -> {fmt(r)}\n")
        if r[0] == "error": outcome["errors"].append((i, r[1]))
        # collect any blocked sessions that were released by this step
        for w, j in list(pending.items()):
            try:
                r2 = S[w].res.get(timeout=0.3)
                log.write(f"      (step {j} by {w} unblocked) -> {fmt(r2)}\n")
                if r2[0] == "error": outcome["errors"].append((j, r2[1]))
                del pending[w]
            except queue.Empty: pass
    for w, j in list(pending.items()):
        try:
            r2 = S[w].res.get(timeout=3); log.write(f"      (step {j} by {w} finished late) -> {fmt(r2)}\n")
            if r2[0] == "error": outcome["errors"].append((j, r2[1]))
        except queue.Empty: log.write(f"      (step {j} by {w} still blocked at end)\n")
    for s in S.values():
        try: s.conn.execute("ROLLBACK")
        except Exception: pass
    with psycopg.connect(DSN, autocommit=True) as c:
        outcome["final"] = {t: c.execute(q).fetchall() for t, q in scenario["final"].items()}
    log.write(f"FINAL {json.dumps(outcome['final'])}\n")
    for s in S.values(): s.close()
    return outcome

def fmt(r): return f"ERROR {r[1]}" if r[0] == "error" else (f"{r[1]}" if r[1] is not None else r[2])

TX = "BEGIN ISOLATION LEVEL {LEVEL}"
SCEN = [
 dict(name="dirty_read", steps=[("A","BEGIN"),("A","UPDATE accounts SET balance = 0 WHERE id = 1"),
   ("B",TX),("B","SELECT balance FROM accounts WHERE id = 1"),("B","COMMIT"),("A","ROLLBACK")],
   final={"balance":"SELECT balance FROM accounts"}),
 dict(name="non_repeatable_read", steps=[("B",TX),("B","SELECT balance FROM accounts WHERE id = 1"),
   ("A","UPDATE accounts SET balance = 50 WHERE id = 1"),("B","SELECT balance FROM accounts WHERE id = 1"),("B","COMMIT")],
   final={"balance":"SELECT balance FROM accounts"}),
 dict(name="phantom_read", steps=[("B",TX),("B","SELECT count(*) FROM tasks WHERE project = 'p1'"),
   ("A","INSERT INTO tasks (project) VALUES ('p1')"),("B","SELECT count(*) FROM tasks WHERE project = 'p1'"),("B","COMMIT")],
   final={"tasks":"SELECT count(*) FROM tasks"}),
 dict(name="lost_update", steps=[("A",TX),("B",TX),("A","SELECT n FROM counters WHERE id = 1"),("B","SELECT n FROM counters WHERE id = 1"),
   ("A","UPDATE counters SET n = 1 WHERE id = 1"),("A","COMMIT"),("B","UPDATE counters SET n = 1 WHERE id = 1"),("B","COMMIT")],
   final={"n":"SELECT n FROM counters"}),
 dict(name="lost_update_atomic_sql", steps=[("A",TX),("B",TX),
   ("A","UPDATE counters SET n = n + 1 WHERE id = 1"),("B","UPDATE counters SET n = n + 1 WHERE id = 1"),("A","COMMIT"),("B","COMMIT")],
   final={"n":"SELECT n FROM counters"}),
 dict(name="lost_update_for_update", steps=[("A",TX),("B",TX),("A","SELECT n FROM counters WHERE id = 1 FOR UPDATE"),
   ("B","SELECT n FROM counters WHERE id = 1 FOR UPDATE"),("A","UPDATE counters SET n = 1 WHERE id = 1"),("A","COMMIT"),
   ("B","UPDATE counters SET n = 2 WHERE id = 1"),("B","COMMIT")],
   final={"n":"SELECT n FROM counters"}),
 dict(name="write_skew", steps=[("A",TX),("B",TX),
   ("A","SELECT count(*) FROM doctors WHERE on_call"),("B","SELECT count(*) FROM doctors WHERE on_call"),
   ("A","UPDATE doctors SET on_call = false WHERE name = 'alice'"),("B","UPDATE doctors SET on_call = false WHERE name = 'bob'"),
   ("A","COMMIT"),("B","COMMIT")],
   final={"on_call":"SELECT count(*) FROM doctors WHERE on_call"}),
 dict(name="write_skew_for_update", steps=[("A",TX),("B",TX),
   ("A","SELECT count(*) FROM (SELECT 1 FROM doctors WHERE on_call FOR UPDATE) s"),("B","SELECT count(*) FROM (SELECT 1 FROM doctors WHERE on_call FOR UPDATE) s"),
   ("A","UPDATE doctors SET on_call = false WHERE name = 'alice'"),("A","COMMIT"),
   ("B","UPDATE doctors SET on_call = false WHERE name = 'bob' AND (SELECT count(*) FROM doctors WHERE on_call) >= 2"),("B","COMMIT")],
   final={"on_call":"SELECT count(*) FROM doctors WHERE on_call"}),
 dict(name="write_skew_insert_booking", steps=[("A",TX),("B",TX),
   ("A","SELECT count(*) FROM bookings WHERE room = 1"),("B","SELECT count(*) FROM bookings WHERE room = 1"),
   ("A","INSERT INTO bookings (room, who) VALUES (1, 'alice')"),("B","INSERT INTO bookings (room, who) VALUES (1, 'bob')"),
   ("A","COMMIT"),("B","COMMIT")],
   final={"bookings":"SELECT count(*) FROM bookings WHERE room = 1"}),
]
if __name__ == "__main__":
    out = {}
    with open("anomalies-transcript.txt", "w") as log:
        for sc in SCEN:
            for lv in LEVELS:
                out[f"{sc['name']}|{lv}"] = run(sc, lv, log)
    json.dump(out, open("anomalies-results.json", "w"), indent=1, default=str)
    print("done")
