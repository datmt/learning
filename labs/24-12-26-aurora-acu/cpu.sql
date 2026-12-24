-- server-side CPU burn: ~no data transfer, so client latency does not limit it
select count(*), round(sum(sqrt(g::float8))::numeric,0) from generate_series(1,4000000) g;
