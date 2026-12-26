package com.datmt.isolation;

import org.springframework.data.jpa.repository.JpaRepository;

public interface VersionedCounterRepository extends JpaRepository<VersionedCounter, Long> {}
