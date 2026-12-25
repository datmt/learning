import com.zaxxer.hikari.HikariConfig;
import com.zaxxer.hikari.HikariDataSource;
import java.sql.*;

/** Two requests share one pooled connection (pool size 1). Request 2 forgets to set a tenant. */
public class PoolLeak {
    static final String COUNT = "SELECT current_setting('app.tenant_id', true) AS setting, pg_backend_pid() AS pid, count(*) AS rows FROM invoices";

    static void request(HikariDataSource ds, String label, String tenantOrNull, boolean transactionLocal) throws SQLException {
        try (Connection c = ds.getConnection()) {
            if (tenantOrNull != null) {
                if (transactionLocal) c.setAutoCommit(false);
                try (PreparedStatement ps = c.prepareStatement("SELECT set_config('app.tenant_id', ?, ?)")) {
                    ps.setString(1, tenantOrNull);
                    ps.setBoolean(2, transactionLocal);   // true = like SET LOCAL, false = like SET
                    ps.execute();
                }
            }
            try (Statement st = c.createStatement(); ResultSet rs = st.executeQuery(COUNT)) {
                rs.next();
                System.out.printf("%-34s backend pid=%d  app.tenant_id='%s'  rows visible=%d%n",
                        label, rs.getInt("pid"), rs.getString("setting"), rs.getInt("rows"));
            }
            if (tenantOrNull != null && transactionLocal) c.commit();
        }
    }

    static HikariDataSource pool(String port) {
        HikariConfig cfg = new HikariConfig();
        cfg.setJdbcUrl("jdbc:postgresql://127.0.0.1:" + port + "/lab");
        cfg.setUsername("app_user");
        cfg.setPassword("lab");
        cfg.setMaximumPoolSize(1);
        return new HikariDataSource(cfg);
    }

    public static void main(String[] a) throws Exception {
        // each section gets a fresh pool, so it starts on a fresh connection
        try (HikariDataSource ds = pool(a[0])) {
            System.out.println("== session-level set_config(..., false)");
            request(ds, "request 1 (tenant 1)", "1", false);
            request(ds, "request 2 (forgot tenant)", null, false);
        }
        try (HikariDataSource ds = pool(a[0])) {
            System.out.println("== transaction-level set_config(..., true)");
            request(ds, "request 3 (tenant 1)", "1", true);
            request(ds, "request 4 (forgot tenant)", null, true);
        }
    }
}
