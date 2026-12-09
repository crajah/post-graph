---
layout: default
title: "Outcome Value Ledger & Credit Backpropagation in post-graph"
description: "Opt-in append-only outcome_events ledger, continuous-time EWMA realized value, hierarchical context smoothing, and attribution-weighted prediction-error credit backpropagation in PostgreSQL."
---

# Outcome Value Ledger & Credit Backpropagation (`v1.21.0`)

`post-graph>=1.21.0` adds a strictly opt-in, domain-agnostic **Outcome Value Ledger** over PostgreSQL with 100% parity across `AsyncPostGraph` and `SQLAlchemyPostGraph` (both shared-schema and `schema_per_realm=True`).

When `enable_value_learning=False` (the default), zero `outcome_events` tables are created and zero extra queries run.

**[Back to `post-graph` Overview](index.html)** · **[GitHub](https://github.com/crajah/post-graph)** · **[PyPI](https://pypi.org/project/post-graph/)**

---

## Core Concepts

1. **Append-only immutable ledger (`outcome_events`):** Every realized outcome records `(realm, space, target_table, target_id, context, predicted_value, actual_value, prediction_error, outcome_kind, weight, attribution, observed_at, metadata)` with composite indexes on `(realm, space, target_table, target_id, context, observed_at DESC)` and `(realm, space, context, observed_at DESC)`.
2. **Scale adapters (`scale=`):** Store normalized values in `[-1, 1]` while accepting caller-friendly scales:
   - `"signed"`: `[-1.0, 1.0]` (default)
   - `"unit"`: `[0.0, 1.0]` mapped to `[-1.0, 1.0]`
   - `"stars5"`: `[1.0, 5.0]` mapped to `[-1.0, 1.0]`
3. **Time-decayed EWMA realized value with hierarchical context smoothing:** `get_realized_value()` and `get_realized_values_batch()` evaluate exponentially decayed averages from the immutable ledger and shrink sparse context readings toward the target's baseline via `n_eff / (n_eff + prior_strength)`.
4. **Attribution-weighted prediction-error credit backpropagation:** Given a prediction error `delta = V_actual - V_predicted` and normalized `attribution` shares summing to `<= 1.0`, `record_outcome_event()` atomically updates each eligible contributor's `value_credit` Signal channel (`propagate=False`, deadlock-safe sorted locking by `(table, id)`, hub protection via `exclude_ids`, and configurable `baseline_spillover` from context-specific channels to baseline).

---

## Quick Start

```python
import asyncio
from post_graph import AsyncPostGraph, AttributionContributor

async def main():
    pg = AsyncPostGraph(
        dsn="postgresql://localhost:5432/postgres",
        schema_per_realm=True,
        enable_value_learning=True,
    )
    await pg.connect()

    realm = "recommendations"
    await pg.create_vertex_table("sources", realm=realm, enable_signals=True)
    await pg.create_vertex_table("items", realm=realm, enable_signals=True, vector_dim=4)
    await pg.create_outcome_events_table(realm=realm)

    alice = await pg.add_vertex("sources", realm=realm, payload={"name": "Alice"})
    ramen = await pg.add_vertex(
        "items", realm=realm, payload={"name": "Ramen Nagi"}, embedding=[0.9, 0.1, 0.0, 0.0]
    )

    # Record a 5-star outcome for a specific context and backpropagate credit to Alice
    receipt = await pg.record_outcome_event(
        realm,
        "items",
        ramen.id,
        actual_value=5.0,
        scale="stars5",
        predicted_value=0.2,
        context="quick_solo_lunch",
        attribution=[
            AttributionContributor(table="sources", id=alice.id, share=0.6, role="recommender")
        ],
    )
    print("Prediction error:", receipt.prediction_error)
    print("Updated realized value:", receipt.updated_realized_value.value)
    print("Credit updates:", receipt.credit_updates)

    # Query realized value, audit history, and chronological calibration metrics
    realized = await pg.get_realized_value(realm, "items", ramen.id, context="quick_solo_lunch")
    history = await pg.get_outcome_history(realm, "items", ramen.id, context="quick_solo_lunch")
    stats = await pg.get_value_calibration_stats(realm, context="quick_solo_lunch")
    print(realized, len(history), stats.mae, stats.early_mae, stats.late_mae)

    await pg.close()

asyncio.run(main())
```

---

## Public API Summary

All methods are mixed into `SharedLogic`, giving identical behavior on `AsyncPostGraph` and `SQLAlchemyPostGraph`:

| Method | Purpose |
| :--- | :--- |
| `create_outcome_events_table(realm=None, table_name="outcome_events")` | Provision the opt-in `outcome_events` ledger table and composite `(realm, space, ...)` indexes. |
| `record_outcome_event(realm, target_table, target_id, actual_value, ...)` | Atomically append an immutable outcome event, refresh target realized value Signals, and backpropagate attribution-weighted prediction-error credit (`propagate=False`, `exclude_ids`, `baseline_spillover`). |
| `get_realized_value(realm, target_table, target_id, ...)` | Compute exact time-decayed EWMA realized value with hierarchical context smoothing. |
| `get_realized_values_batch(realm, target_table, target_ids, ...)` | Batch-evaluate realized values for many targets in one database read. |
| `list_outcome_events(realm, ...)` / `get_outcome_history(realm, target_table, target_id, ...)` | Inspect immutable append-only outcome rows scoped by `(realm, space)` (newest first). |
| `get_value_calibration_stats(realm, ...)` | Compute `mae`, `rmse`, `mean_bias`, and chronological `early_mae` vs. `late_mae` learning curves. |
| `get_signal_neighborhood(table_name, realm, vertex_id, ...)` | Collect 1-to-N-hop active neighbors and attenuation weights with Signal maps in one read transaction. |
| `search_similar_with_realized_value(target_table, realm, query_vector, ...)` | Run `pgvector` kNN restricted via `EXISTS` to previously experienced items, returning `(record, distance, RealizedValue)` tuples. |

---

## Pure-Python Helpers & Dataclasses (`post_graph.value`)

`AttributionContributor`, `CreditUpdate`, `OutcomeEvent`, `RealizedValue`, `RealizedValueReading`, `OutcomeReceipt`, `CalibrationStats`, `normalize_actual_value`, `normalize_attribution`, `normalize_value_context`, `value_channel_name`, `value_credit_channel_name`, `evaluate_ewma`, `evaluate_realized_value`, and `compute_calibration_stats` are exported directly from `post_graph`.
