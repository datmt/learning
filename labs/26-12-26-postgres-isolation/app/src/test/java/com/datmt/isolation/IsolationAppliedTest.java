package com.datmt.isolation;

import java.util.*;
import java.util.concurrent.CyclicBarrier;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;

/** What does Postgres actually say the level is, inside each Spring transaction? */
@SpringBootTest
class IsolationAppliedTest {
    @Autowired WhatIsolationService w;
    @Autowired WhatIsolationService.Inner inner;
    @Autowired RetryInsideService wrong;
    @Autowired CounterRepository repo;

    @Test void levels() {
        Lab.result("applied annotation=default(no @Transactional) postgres_says=" + w.level());
        Lab.result("applied annotation=READ_UNCOMMITTED postgres_says=" + w.readUncommitted());
        Lab.result("applied annotation=REPEATABLE_READ postgres_says=" + w.repeatableRead());
        Lab.result("applied annotation=SERIALIZABLE postgres_says=" + w.serializable());
        Lab.result("applied annotation=readOnly=true postgres_says=" + w.readOnlyTx());
        Lab.result("applied annotation=readOnly=true+SERIALIZABLE postgres_says=" + w.readOnlySerializable());
        Lab.result("applied annotation=outer(default) calls inner bean @SERIALIZABLE postgres_says=" + w.outerCallsInnerOtherBean(inner));
        Lab.result("applied annotation=self-invocation of @SERIALIZABLE method postgres_says=" + w.selfInvocation());
    }

    @Test void retryInsideSameTransaction() throws Exception {
        repo.deleteAll(); repo.save(new Counter(1L, 0));
        CyclicBarrier b = new CyclicBarrier(2);
        Lab.twoThreads(i -> {
            wrong.incrementWithRetryInside(i == 0 ? "A" : "B", () -> {
                Lab.barrier(b).run();
                if (i == 1) try { Thread.sleep(300); } catch (InterruptedException ignored) {}   // let A commit first
            });
            return null;
        });
        synchronized (wrong.log()) { wrong.log().forEach(l -> Lab.result("retry_inside " + l)); }
        Lab.result("retry_inside final_n=" + repo.findById(1L).orElseThrow().getN());
    }
}
