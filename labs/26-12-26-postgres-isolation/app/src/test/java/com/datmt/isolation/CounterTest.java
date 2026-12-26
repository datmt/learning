package com.datmt.isolation;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Map;
import org.junit.jupiter.api.*;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;

/** 8 threads x 25 increments = 200 expected. Compare how many of them survive in the table. */
@SpringBootTest
class CounterTest {
    static final int THREADS = 8, PER = 25, EXPECTED = THREADS * PER;
    @Autowired CounterService svc;
    @Autowired RetryFacade retry;
    @Autowired CounterRepository repo;
    @Autowired VersionedCounterRepository vrepo;

    @BeforeEach void reset() {
        repo.deleteAll(); repo.save(new Counter(1L, 0));
        vrepo.deleteAll(); vrepo.save(new VersionedCounter(1L, 0));
        svc.attempts().set(0);
    }

    private void run(String name, Runnable job, boolean versioned) throws Exception {
        Map<String, Object> m = Lab.hammer(THREADS, PER, job);
        long fin = versioned ? vrepo.findById(1L).orElseThrow().getN() : repo.findById(1L).orElseThrow().getN();
        Lab.result("counter variant=" + name + " expected=" + EXPECTED + " success=" + m.get("success")
            + " failed=" + m.get("failed") + " final=" + fin + " attempts=" + svc.attempts().get()
            + " errors=" + m.get("errors") + " ms=" + m.get("ms"));
        // The invariant we care about: the table equals the number of calls that reported success.
        if (!name.equals("1_read_committed_naive")) assertThat(fin).isEqualTo(((Number) m.get("success")).longValue());
    }

    @Test void v1() throws Exception { run("1_read_committed_naive", svc::readModifyWrite, false); }
    @Test void v2() throws Exception { run("2_repeatable_read_no_retry", svc::readModifyWriteRepeatableRead, false); }
    @Test void v3() throws Exception { run("3_serializable_no_retry", svc::readModifyWriteSerializable, false); }
    @Test void v4() throws Exception { run("4_for_update", svc::readModifyWriteLocked, false); }
    @Test void v5() throws Exception { run("5_atomic_update", svc::atomicUpdate, false); }
    @Test void v6() throws Exception { run("6_version_no_retry", svc::versioned, true); }
    @Test void v7() throws Exception { run("7_repeatable_read_retry", retry::repeatableRead, false); }
    @Test void v8() throws Exception { run("8_serializable_retry", retry::serializable, false); }
    @Test void p1() throws Exception { run("P1_for_update_repeatable_read", svc::readModifyWriteLockedRepeatableRead, false); }
    @Test void p2() throws Exception { run("P2_atomic_update_repeatable_read", svc::atomicUpdateRepeatableRead, false); }
    @Test void v9() throws Exception { run("9_version_retry", retry::versioned, true); }
}
