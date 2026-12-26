package com.datmt.isolation;

import jakarta.persistence.*;

@Entity
public class Counter {
    @Id private Long id;
    private long n;
    protected Counter() {}
    public Counter(Long id, long n) { this.id = id; this.n = n; }
    public Long getId() { return id; }
    public long getN() { return n; }
    public void setN(long n) { this.n = n; }
}
