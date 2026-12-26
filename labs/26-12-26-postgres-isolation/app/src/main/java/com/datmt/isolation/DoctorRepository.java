package com.datmt.isolation;

import jakarta.persistence.LockModeType;
import java.util.List;
import org.springframework.data.jpa.repository.*;

public interface DoctorRepository extends JpaRepository<Doctor, String> {
    long countByOnCallTrue();

    @Lock(LockModeType.PESSIMISTIC_WRITE)
    @Query("select d from Doctor d where d.onCall = true")
    List<Doctor> findOnCallForUpdate();
}
