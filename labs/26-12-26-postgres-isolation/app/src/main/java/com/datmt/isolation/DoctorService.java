package com.datmt.isolation;

import java.util.List;
import java.util.concurrent.*;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Isolation;
import org.springframework.transaction.annotation.Transactional;

/** Rule: at least one doctor must stay on call. Each method checks the rule, then goes off call. */
@Service
public class DoctorService {
    private final DoctorRepository repo;
    public DoctorService(DoctorRepository repo) { this.repo = repo; }

    /** Default isolation (READ COMMITTED). */
    @Transactional
    public boolean goOffCall(String name, Runnable betweenCheckAndWrite) {
        return check(name, betweenCheckAndWrite);
    }

    @Transactional(isolation = Isolation.REPEATABLE_READ)
    public boolean goOffCallRepeatableRead(String name, Runnable betweenCheckAndWrite) {
        return check(name, betweenCheckAndWrite);
    }

    @Transactional(isolation = Isolation.SERIALIZABLE)
    public boolean goOffCallSerializable(String name, Runnable betweenCheckAndWrite) {
        return check(name, betweenCheckAndWrite);
    }

    /** READ COMMITTED, but the check locks the on-call rows (SELECT ... FOR UPDATE). */
    @Transactional
    public boolean goOffCallLocked(String name, Runnable betweenCheckAndWrite) {
        List<Doctor> onCall = repo.findOnCallForUpdate();
        betweenCheckAndWrite.run();
        return decide(name, onCall.size());
    }

    private boolean check(String name, Runnable betweenCheckAndWrite) {
        long onCall = repo.countByOnCallTrue();
        betweenCheckAndWrite.run();
        return decide(name, onCall);
    }

    private boolean decide(String name, long onCall) {
        if (onCall < 2) return false;                 // rule would break: refuse
        repo.findById(name).orElseThrow().setOnCall(false);
        return true;
    }
}
