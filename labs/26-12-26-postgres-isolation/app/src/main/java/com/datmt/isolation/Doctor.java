package com.datmt.isolation;

import jakarta.persistence.*;

@Entity
public class Doctor {
    @Id private String name;
    private boolean onCall;
    protected Doctor() {}
    public Doctor(String name, boolean onCall) { this.name = name; this.onCall = onCall; }
    public String getName() { return name; }
    public boolean isOnCall() { return onCall; }
    public void setOnCall(boolean onCall) { this.onCall = onCall; }
}
