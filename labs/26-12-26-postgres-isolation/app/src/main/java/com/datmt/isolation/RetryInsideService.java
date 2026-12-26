package com.datmt.isolation;

import org.springframework.dao.DataAccessException;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Isolation;
import org.springframework.transaction.annotation.Transactional;

/** The WRONG way to retry: catch the failure and try again inside the same transaction. */
@Service
public class RetryInsideService {
    private final JdbcTemplate jdbc;
    private final java.util.List<String> log = java.util.Collections.synchronizedList(new java.util.ArrayList<>());
    public java.util.List<String> log() { return log; }
    public RetryInsideService(JdbcTemplate jdbc) { this.jdbc = jdbc; }

    @Transactional(isolation = Isolation.REPEATABLE_READ)
    public void incrementWithRetryInside(String who, Runnable betweenReadAndWrite) {
        for (int attempt = 1; attempt <= 2; attempt++) {
            String stage = "select";
            try {
                Long n = jdbc.queryForObject("select n from counter where id = 1", Long.class);
                if (attempt == 1) betweenReadAndWrite.run();
                stage = "update";
                jdbc.update("update counter set n = ? where id = 1", n + 1);
                log.add(who + " attempt " + attempt + ": ok");
                return;
            } catch (DataAccessException e) {
                java.sql.SQLException sql = null;
                for (Throwable t = e; t != null && sql == null; t = t.getCause())
                    if (t instanceof java.sql.SQLException x) sql = x;
                log.add(who + " attempt " + attempt + ": " + e.getClass().getSimpleName() + " -> SQLSTATE "
                        + (sql == null ? "?" : sql.getSQLState() + " " + sql.getMessage().lines().findFirst().orElse(""))
                        + " [failed at " + stage + "]");
            }
        }
    }
}
