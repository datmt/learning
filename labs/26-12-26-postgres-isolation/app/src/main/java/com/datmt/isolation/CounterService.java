package com.datmt.isolation;

import java.util.concurrent.atomic.AtomicInteger;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Isolation;
import org.springframework.transaction.annotation.Transactional;

/** The same "add one to the counter" job, written six ways. */
@Service
public class CounterService {
    private final CounterRepository repo;
    private final VersionedCounterRepository vrepo;
    /** Counts every time a transaction body starts, so retries show up as extra attempts. */
    private final AtomicInteger attempts = new AtomicInteger();
    public AtomicInteger attempts() { return attempts; }

    public CounterService(CounterRepository repo, VersionedCounterRepository vrepo) {
        this.repo = repo; this.vrepo = vrepo;
    }

    /** 1. Read in Java, add one, let Hibernate write it back. Default isolation (READ COMMITTED). */
    @Transactional
    public void readModifyWrite() { rmw(); }

    /** 2. Same code, REPEATABLE READ. */
    @Transactional(isolation = Isolation.REPEATABLE_READ)
    public void readModifyWriteRepeatableRead() { rmw(); }

    /** 3. Same code, SERIALIZABLE. */
    @Transactional(isolation = Isolation.SERIALIZABLE)
    public void readModifyWriteSerializable() { rmw(); }

    /** 4. Same code, READ COMMITTED, but the read is SELECT ... FOR UPDATE. */
    @Transactional
    public void readModifyWriteLocked() {
        attempts.incrementAndGet();
        Counter c = repo.findForUpdate(1L).orElseThrow();
        c.setN(c.getN() + 1);
    }

    /** Held-out case P1: FOR UPDATE read-modify-write, but at REPEATABLE READ. */
    @Transactional(isolation = Isolation.REPEATABLE_READ)
    public void readModifyWriteLockedRepeatableRead() { readModifyWriteLocked(); }

    /** Held-out case P2: the atomic UPDATE at REPEATABLE READ. */
    @Transactional(isolation = Isolation.REPEATABLE_READ)
    public void atomicUpdateRepeatableRead() { atomicUpdate(); }

    /** 5. One atomic UPDATE statement. */
    @Transactional
    public void atomicUpdate() {
        attempts.incrementAndGet();
        repo.increment(1L);
    }

    /** 6. Optimistic locking with @Version, READ COMMITTED. */
    @Transactional
    public void versioned() {
        attempts.incrementAndGet();
        VersionedCounter c = vrepo.findById(1L).orElseThrow();
        c.setN(c.getN() + 1);
    }

    private void rmw() {
        attempts.incrementAndGet();
        Counter c = repo.findById(1L).orElseThrow();
        c.setN(c.getN() + 1);
    }
}
