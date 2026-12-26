package com.datmt.isolation;

import java.util.*;
import java.util.concurrent.*;
import java.util.function.Function;

/** Small helpers shared by the tests. */
final class Lab {
    static void result(String line) { System.out.println("RESULT " + line); }

    /** Runs `job` perThread times on each of `threads` threads; reports successes and exception classes. */
    static Map<String, Object> hammer(int threads, int perThread, Runnable job) throws Exception {
        ExecutorService ex = Executors.newFixedThreadPool(threads);
        ConcurrentHashMap<String, Integer> errors = new ConcurrentHashMap<>();
        CountDownLatch go = new CountDownLatch(1);
        List<Future<Integer>> fs = new ArrayList<>();
        for (int t = 0; t < threads; t++) fs.add(ex.submit(() -> {
            go.await(); int ok = 0;
            for (int i = 0; i < perThread; i++) {
                try { job.run(); ok++; }
                catch (Exception e) { errors.merge(e.getClass().getSimpleName(), 1, Integer::sum); }
            }
            return ok;
        }));
        long t0 = System.nanoTime(); go.countDown();
        int ok = 0; for (Future<Integer> f : fs) ok += f.get();
        long ms = (System.nanoTime() - t0) / 1_000_000; ex.shutdown();
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("success", ok); m.put("failed", threads * perThread - ok); m.put("errors", new TreeMap<>(errors)); m.put("ms", ms);
        return m;
    }

    /** Both threads call `body` and meet at a barrier between their read and their write. */
    static Runnable barrier(CyclicBarrier b) {
        return () -> { try { b.await(2, TimeUnit.SECONDS); } catch (Exception ignored) { /* peer is blocked: carry on */ } };
    }

    static <T> List<Object> twoThreads(Function<Integer, T> body) throws Exception {
        ExecutorService ex = Executors.newFixedThreadPool(2);
        List<Future<Object>> fs = new ArrayList<>();
        for (int i = 0; i < 2; i++) { final int id = i;
            fs.add(ex.submit(() -> { try { return body.apply(id); } catch (Exception e) { return e.getClass().getSimpleName(); } })); }
        List<Object> out = new ArrayList<>(); for (Future<Object> f : fs) out.add(f.get());
        ex.shutdown(); return out;
    }
}
