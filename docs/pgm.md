---
layout: default
title: "Discrete Factor Graphs & Belief Propagation in post-graph"
description: "Opt-in discrete probabilistic graphical models (PGM), pure-Python damped Loopy Belief Propagation, pluggable Factor protocol, and PostgreSQL belief persistence with zero NumPy dependency."
---

# Discrete Factor Graphs & Belief Propagation (`v1.22.0`)

`post-graph>=1.22.0` introduces a strictly opt-in **Probabilistic Graph Model (PGM)** substrate: discrete factor graphs, pure-Python log-domain damped Loopy Belief Propagation (zero NumPy required), pluggable factors, and PostgreSQL persistence with 100% parity across `AsyncPostGraph` and `SQLAlchemyPostGraph`.

When `enable_pgm=False` (the default), zero `_pg_pgm_*` tables are created and zero PGM queries execute.

**[Back to `post-graph` Overview](index.html)** · **[GitHub](https://github.com/crajah/post-graph)** · **[PyPI](https://pypi.org/project/post-graph/)**

---

## Built-In Factors & Extensibility

All factor potentials and message passing operate in numerically stable log-space (`log_normalize`, log-sum-exp, damped updates) with exact tree/chain inference and automatic connected-component decomposition:

| Factor Class | Semantics & Complexity |
| :--- | :--- |
| `UnaryPotentialFactor` | Prior or evidence log-potentials on a single discrete `FactorVariable` (`from_probability`, `from_log_odds`). |
| `PairwiseFactor` | Arbitrary 2-variable log-potential table, with helpers `soft_mutex(a, b, epsilon)` and `soft_implication(a, b, epsilon)`. |
| `AtMostOneMutexFactor` | N-ary mutual exclusion over `m` binary variables (at most one active, soft penalty `epsilon`) solved in **`O(m)`** linear time rather than `O(2^m)`. |
| `SourceReliabilityFactor` | Dawid-Skene latent source reliability coupling a discrete reliability bin variable `R_d` to an asserted binary fact, enabling automatic **explaining-away** when sources contradict. |
| `NoisyOrFactor` | Multi-cause independent corroboration (`cause_probs`, `leak_prob`) aggregating evidence from multiple sources onto one target fact. |
| Custom `Factor` protocol | Implement `var_ids`, `factor_type`, `compute_messages(...)`, `to_dict()`, `from_dict()`, and register via `register_factor_type(name, factory)` for round-trip persistence. |

Every solved variable returns a `BeliefResult` carrying calibrated `probs`, `expected_value`, Shannon **`entropy_bits`**, and **`conflict_score`** (separating active contradiction from unverified ignorance even when both sit near `p = 0.50`).

---

## Verified Performance & Exactness

Measured in pure Python (zero NumPy installed) on live PostgreSQL 16 and 18:

- **Exactness:** `< 1e-10` maximum probability error vs. brute-force enumeration across chains, trees, `AtMostOneMutexFactor`, `NoisyOrFactor`, `SourceReliabilityFactor`, and counterfactual evidence clamping.
- **Query-time subgraph BP (150 variables, 180 factors):** **11.67 ms** median (23 damped iterations, converged).
- **Large batch BP (20,000 variables, 20,000 factors across 4,000 loopy components):** **1.04 s** (19 iterations, converged).
- **Linear mutex scaling:** verified `O(m)` scaling across `m = 20..200`.

---

## Quick Start

```python
import asyncio
from post_graph import (
    AsyncPostGraph,
    AtMostOneMutexFactor,
    FactorGraph,
    FactorVariable,
    SourceReliabilityFactor,
)

async def main():
    pg = AsyncPostGraph(
        dsn="postgresql://localhost:5432/postgres",
        schema_per_realm=True,
        enable_pgm=True,
    )
    await pg.connect()

    fg = FactorGraph()
    bins = ("0.1", "0.3", "0.5", "0.7", "0.9")
    vals = (0.1, 0.3, 0.5, 0.7, 0.9)
    fg.add_variable(FactorVariable("src:filing", domain=bins, domain_values=vals, kind="source"))
    fg.add_variable(FactorVariable("src:rumor", domain=bins, domain_values=vals, kind="source"))
    fg.add_variable(FactorVariable("fact:cfo_priya", domain_values=(0.0, 1.0)))
    fg.add_variable(FactorVariable("fact:cfo_guido", domain_values=(0.0, 1.0)))

    fg.add_factor(SourceReliabilityFactor("src:filing", "fact:cfo_priya", confidence=0.9))
    fg.add_factor(SourceReliabilityFactor("src:rumor", "fact:cfo_guido", confidence=0.85))
    fg.add_factor(AtMostOneMutexFactor(["fact:cfo_priya", "fact:cfo_guido"], epsilon=0.01))

    # Solve via BP and persist variables, factors, and beliefs in PostgreSQL
    report = await pg.solve_and_persist_beliefs(
        realm="acme",
        factor_graph=fg,
        space="production",
        evidence={"fact:cfo_priya": "true"},
    )
    print("Converged:", report.converged, "in", f"{report.elapsed_ms:.2f} ms")
    print("Rumor source E[R]:", report.beliefs["src:rumor"].expected_value)

    # Query highest-uncertainty and highest-conflict beliefs directly in SQL
    uncertain = await pg.get_most_uncertain_variables("acme", space="production", limit=10)
    for b in uncertain:
        print(b.var_id, b.probs, b.entropy_bits, b.conflict_score)

    await pg.close()

asyncio.run(main())
```

---

## PostgreSQL Persistence API

All persistence calls are gated behind `enable_pgm=True` and strictly scoped by `(realm, space)` across three opt-in tables (`_pg_pgm_variables`, `_pg_pgm_factors`, `_pg_pgm_beliefs`):

| Method | Purpose |
| :--- | :--- |
| `create_pgm_tables(realm=None)` | Provision `_pg_pgm_variables`, `_pg_pgm_factors`, and `_pg_pgm_beliefs` with uncertainty and conflict indexes. |
| `upsert_pgm_variables` / `get_pgm_variables` / `delete_pgm_variables` | Batch upsert (`jsonb_to_recordset`), read, and delete `FactorVariable` definitions. |
| `upsert_pgm_factors` / `get_pgm_factors` / `delete_pgm_factors` | Batch upsert, deserialize, and delete `Factor` definitions (built-in or custom registered types). |
| `load_factor_graph(realm, space=None)` | Reconstruct a persisted `FactorGraph` for one `(realm, space)`. |
| `solve_and_persist_beliefs(realm, factor_graph=None, ...)` | Solve in-memory or persisted `FactorGraph` with optional `evidence` clamping and atomically persist converged `BeliefResult` rows. |
| `get_beliefs(realm, var_ids=None, ...)` | Fetch persisted `BeliefResult` marginals scoped by `(realm, space)`. |
| `get_most_uncertain_variables(realm, limit=20, min_conflict=None, ...)` | Rank persisted variables in PostgreSQL by `(entropy_bits + conflict_score)` descending. |
| `clear_beliefs(realm, space=None, clear_graph=False)` | Clear persisted beliefs (and optionally variable/factor definitions). |
| `get_edges_for_vertices(edge_table, realm, vertex_ids, direction="out", ...)` | Generic single-query batch fetch of incident edges for many vertices (available regardless of `enable_pgm`). |
