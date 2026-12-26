package com.datmt.isolation;

import java.util.*;
import java.util.concurrent.CyclicBarrier;
import java.util.function.BiFunction;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.dao.ConcurrencyFailureException;

/** Alice and Bob are both on call. Each asks "is someone else on call?" and then goes off call. */
@SpringBootTest
class WriteSkewTest {
    @Autowired DoctorService svc;
    @Autowired DoctorRepository repo;

    interface Call { boolean go(String name, Runnable hook); }

    private void run(String variant, Call call, boolean retryOnce) throws Exception {
        repo.deleteAll(); repo.save(new Doctor("alice", true)); repo.save(new Doctor("bob", true));
        CyclicBarrier b = new CyclicBarrier(2);
        List<Object> outcomes = Lab.twoThreads(i -> {
            String me = i == 0 ? "alice" : "bob";
            try { return call.go(me, Lab.barrier(b)) ? me + ":went_off_call" : me + ":refused"; }
            catch (ConcurrencyFailureException e) {
                if (!retryOnce) return me + ":" + e.getClass().getSimpleName();
                // retry OUTSIDE the failed transaction: a brand new transaction, no barrier this time
                boolean ok = call.go(me, () -> {});
                return me + ":" + e.getClass().getSimpleName() + "->retry->" + (ok ? "went_off_call" : "refused");
            }
        });
        Lab.result("writeskew variant=" + variant + " outcomes=" + outcomes + " on_call_at_end=" + repo.countByOnCallTrue());
    }

    @Test void readCommitted() throws Exception { run("1_read_committed", svc::goOffCall, false); }
    @Test void repeatableRead() throws Exception { run("2_repeatable_read", svc::goOffCallRepeatableRead, false); }
    @Test void serializable() throws Exception { run("3_serializable", svc::goOffCallSerializable, false); }
    @Test void serializableRetry() throws Exception { run("4_serializable_with_retry", svc::goOffCallSerializable, true); }
    @Test void locked() throws Exception { run("5_for_update_read_committed", svc::goOffCallLocked, false); }
}
