package com.datmt.isolation;

import jakarta.persistence.EntityManager;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Isolation;
import org.springframework.transaction.annotation.Transactional;

/** Asks Postgres which isolation level the current transaction really has. */
@Service
public class WhatIsolationService {
    private final EntityManager em;
    public WhatIsolationService(EntityManager em) { this.em = em; }

    public String level() {
        return (String) em.createNativeQuery("show transaction_isolation").getSingleResult();
    }
    public String readOnly() {
        return (String) em.createNativeQuery("show transaction_read_only").getSingleResult();
    }

    @Transactional(isolation = Isolation.SERIALIZABLE)
    public String serializable() { return level(); }

    @Transactional(isolation = Isolation.REPEATABLE_READ)
    public String repeatableRead() { return level(); }

    @Transactional(isolation = Isolation.READ_UNCOMMITTED)
    public String readUncommitted() { return level(); }

    @Transactional(readOnly = true)
    public String readOnlyTx() { return level() + " / read_only=" + readOnly(); }

    @Transactional(readOnly = true, isolation = Isolation.SERIALIZABLE)
    public String readOnlySerializable() { return level() + " / read_only=" + readOnly(); }

    /** Outer method: default isolation, calls a SERIALIZABLE method on ANOTHER bean. */
    @Transactional
    public String outerCallsInnerOtherBean(Inner inner) { return inner.serializable(); }

    /** Calls a SERIALIZABLE method on THIS object (self-invocation, the proxy is bypassed). */
    public String selfInvocation() { return serializable2(); }

    @Transactional(isolation = Isolation.SERIALIZABLE)
    public String serializable2() { return level(); }

    @Service
    public static class Inner {
        private final WhatIsolationService w;
        public Inner(WhatIsolationService w) { this.w = w; }
        @Transactional(isolation = Isolation.SERIALIZABLE)
        public String serializable() { return w.level(); }
    }
}
