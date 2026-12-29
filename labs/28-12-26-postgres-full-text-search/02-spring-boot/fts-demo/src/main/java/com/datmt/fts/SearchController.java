package com.datmt.fts;

import java.util.List;
import java.util.Map;

import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
public class SearchController {

    public record Hit(long id, String title, double rank, String snippet) {}

    public record Result(List<Hit> hits, Long total, long tookMs) {}

    private final JdbcClient jdbc;

    public SearchController(JdbcClient jdbc) {
        this.jdbc = jdbc;
    }

    /**
     * q         what the user typed
     * parser    websearch (default) | plain | raw   which Postgres function turns q into a tsquery
     * config    english (default) | simple          text search configuration used for the query
     * highlight none (default) | inline | after     ts_headline snippet: none, computed in the ranked select, or only for the page
     * count     true = also run a count(*) for the total
     */
    @GetMapping("/search")
    public Result search(@RequestParam String q,
                         @RequestParam(defaultValue = "websearch") String parser,
                         @RequestParam(defaultValue = "english") String config,
                         @RequestParam(defaultValue = "none") String highlight,
                         @RequestParam(defaultValue = "10") int size,
                         @RequestParam(defaultValue = "0") int page,
                         @RequestParam(defaultValue = "false") boolean count) {
        long t0 = System.nanoTime();
        String fn = switch (parser) {
            case "plain" -> "plainto_tsquery";
            case "raw" -> "to_tsquery";
            default -> "websearch_to_tsquery";   // whitelist: never concatenate user input into SQL
        };
        String query = fn + "(CAST(:config AS regconfig), :q)";
        String opts = "'MaxFragments=1, MaxWords=30, MinWords=15'";

        String sql = switch (highlight) {
            case "inline" -> """
                SELECT id, title, ts_rank(tsv, query) AS rank,
                       ts_headline(CAST(:config AS regconfig), body, query, %s) AS snippet
                FROM articles, %s AS query
                WHERE tsv @@ query
                ORDER BY rank DESC, id
                LIMIT :size OFFSET :offset
                """.formatted(opts, query);
            case "after" -> """
                SELECT p.id, p.title, p.rank,
                       ts_headline(CAST(:config AS regconfig), a.body, p.query, %s) AS snippet
                FROM (SELECT id, title, ts_rank(tsv, query) AS rank, query
                      FROM articles, %s AS query
                      WHERE tsv @@ query
                      ORDER BY rank DESC, id
                      LIMIT :size OFFSET :offset) p
                JOIN articles a ON a.id = p.id
                ORDER BY p.rank DESC, p.id
                """.formatted(opts, query);
            default -> """
                SELECT id, title, ts_rank(tsv, query) AS rank, NULL AS snippet
                FROM articles, %s AS query
                WHERE tsv @@ query
                ORDER BY rank DESC, id
                LIMIT :size OFFSET :offset
                """.formatted(query);
        };

        List<Hit> hits = jdbc.sql(sql)
                .param("config", config).param("q", q)
                .param("size", size).param("offset", (long) page * size)
                .query((rs, n) -> new Hit(rs.getLong("id"), rs.getString("title"),
                        rs.getDouble("rank"), rs.getString("snippet")))
                .list();

        Long total = null;
        if (count) {
            total = jdbc.sql("SELECT count(*) FROM articles WHERE tsv @@ " + query)
                    .param("config", config).param("q", q)
                    .query(Long.class).single();
        }
        return new Result(hits, total, (System.nanoTime() - t0) / 1_000_000);
    }

    @GetMapping("/db-info")
    public Map<String, String> info() {
        return Map.of("default_text_search_config",
                jdbc.sql("SHOW default_text_search_config").query(String.class).single(),
                "version", jdbc.sql("SHOW server_version").query(String.class).single());
    }
}
