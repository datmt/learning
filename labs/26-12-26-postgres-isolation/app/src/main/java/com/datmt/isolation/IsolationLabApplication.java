package com.datmt.isolation;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.retry.annotation.EnableRetry;

@SpringBootApplication
@EnableRetry
public class IsolationLabApplication {
    public static void main(String[] args) { SpringApplication.run(IsolationLabApplication.class, args); }
}
