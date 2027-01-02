CREATE TABLE products (
  id bigint PRIMARY KEY,
  name text NOT NULL,
  description text,
  price numeric(10,2),
  v int NOT NULL DEFAULT 1,
  updated_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
ALTER TABLE products REPLICA IDENTITY DEFAULT;
CREATE PUBLICATION cdc_pub FOR TABLE products;
