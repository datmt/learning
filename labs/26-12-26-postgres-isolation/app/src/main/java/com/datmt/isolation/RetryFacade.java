package com.datmt.isolation;

import org.springframework.dao.ConcurrencyFailureException;
import org.springframework.retry.annotation.Backoff;
import org.springframework.retry.annotation.Retryable;
import org.springframework.stereotype.Service;

/**
 * Retry lives in a different bean than the transactional code, so the retry advice wraps the whole
 * transaction: every attempt gets a brand new transaction.
 */
@Service
public class RetryFacade {
    private final CounterService svc;
    public RetryFacade(CounterService svc) { this.svc = svc; }

    @Retryable(retryFor = ConcurrencyFailureException.class, maxAttempts = 200,
               backoff = @Backoff(delay = 1, maxDelay = 8, random = true))
    public void repeatableRead() { svc.readModifyWriteRepeatableRead(); }

    @Retryable(retryFor = ConcurrencyFailureException.class, maxAttempts = 200,
               backoff = @Backoff(delay = 1, maxDelay = 8, random = true))
    public void serializable() { svc.readModifyWriteSerializable(); }

    @Retryable(retryFor = ConcurrencyFailureException.class, maxAttempts = 200,
               backoff = @Backoff(delay = 1, maxDelay = 8, random = true))
    public void versioned() { svc.versioned(); }
}
