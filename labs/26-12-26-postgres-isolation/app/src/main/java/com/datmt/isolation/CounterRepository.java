package com.datmt.isolation;

import jakarta.persistence.LockModeType;
import java.util.Optional;
import org.springframework.data.jpa.repository.*;
import org.springframework.data.repository.query.Param;

public interface CounterRepository extends JpaRepository<Counter, Long> {

    /** SELECT ... FOR UPDATE: other transactions block here until we commit. */
    @Lock(LockModeType.PESSIMISTIC_WRITE)
    @Query("select c from Counter c where c.id = :id")
    Optional<Counter> findForUpdate(@Param("id") Long id);

    /** One atomic UPDATE ... SET n = n + 1 statement, no read in Java. */
    @Modifying
    @Query("update Counter c set c.n = c.n + 1 where c.id = :id")
    int increment(@Param("id") Long id);
}
