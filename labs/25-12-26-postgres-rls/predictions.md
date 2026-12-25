# Predictions for phase 2 (written 2026-12-25, after seeing phase 1 results, BEFORE running phase 2)

Phase 1 (policy shapes B and C, plain query as baseline), median transactions per second:

| query | index | plain WHERE | B raw current_setting | C (SELECT current_setting) |
|---|---|---|---|---|
| q2 aggregate | none | 144 | 53 | 138 |
| q2 aggregate | tenant_id | 3233 | 3185 | 3158 |

My model: without an index the filter runs on every row, so if the policy expression is evaluated per row it costs
~2.7x (B), while an InitPlan-wrapped expression (C) is evaluated once. With an index the setting is evaluated once
for the index condition, so the policy costs about nothing.

Held-out policy shapes (not seen when the model was formed). Prediction = median tps relative to plain, same query/index:

| shape | description | q2, no index | q2, tenant_idx | q1, tenant_idx |
|---|---|---|---|---|
| D | `tenant_id IN (SELECT tenant_id FROM memberships WHERE user_id = current_setting(...))` | 0.7x to 1.0x | 0.85x to 1.0x | 0.85x to 1.0x |
| E | `tenant_id = ANY (string_to_array(current_setting(..), ',')::int[])` | 0.2x to 0.5x (slower than B) | 0.9x to 1.0x | 0.9x to 1.0x |
| F | `tenant_id = app_tenant()`, a STABLE SQL function (inlined by the planner) | same as B: 0.3x to 0.45x | 0.9x to 1.0x | 0.9x to 1.0x |
