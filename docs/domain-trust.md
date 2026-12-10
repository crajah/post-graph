---
layout: default
title: "Domain-Scoped Transferable Trust in post-graph"
description: "Standalone pure-Python DomainTransferGraph and read-time orthogonal integrity vs. domain competence inference with hard disjoint_with barriers, multi-hop endorsement walks, and zero new database tables."
---

# Domain-Scoped Transferable Trust (`v1.23.0`)

`post-graph>=1.23.0` adds a standalone, zero-overhead **Domain-Scoped Transferable Trust** primitive on top of `post-graph` Signals (`v1.19.0`) and the Outcome Value Ledger (`v1.21.0`). It answers a fundamental question in recommendation and agent graphs: *if I trust a source on restaurants, how much should that trust carry over to movies (related taste domain), and why must it carry zero weight for medical advice (disjoint high-stakes domain)?*

Zero new database tables are created, zero write amplification is introduced, and both `AsyncPostGraph` and `SQLAlchemyPostGraph` expose identical read-time parity.

**[Back to `post-graph` Overview](index.html)** · **[GitHub](https://github.com/crajah/post-graph)** · **[PyPI](https://pypi.org/project/post-graph/)**

---

## Core Design Principles

1. **Orthogonal Integrity vs. Competence:** Baseline personal integrity (`signals["trust"]`) stays completely separate from domain-specific competence (`signals["value_credit:<domain>"]`). `record_outcome` defaults to `baseline_spillover=0.0`, so a bad movie recommendation never lowers personal integrity, and high personal integrity never impersonates verified competence in high-stakes domains (`high_stakes_unverified=True`).
2. **Layered Affinity Resolution with Hard Barriers:** `DomainTransferGraph.affinity(source, target)` evaluates four layers in strict order:
   - **Hard `disjoint_with` barriers** (with automatic descendant propagation along `is_a` / `part_of`), returning `0.0` unconditionally.
   - **Explicit overlaps** (`add_overlap(a, b, weight)`).
   - **Hierarchy similarity** (`add_parent(child, parent, relation_type="is_a"|"part_of")` via lowest common ancestor decay).
   - **Conservative embedding fallback** (`set_embedding(domain, vector)`, gated by `DEFAULT_EMBEDDING_THRESHOLD = 0.65`, never overriding a `disjoint_with` barrier).
3. **Read-Time Lazy Transfer & Asymmetric-Negative Multi-Hop Walks:** Cross-domain transfer runs lazily at query time using Gaussian conditional precision weighting. When direct domain evidence is sparse or absent, `infer_domain_trust(..., edge_tables=[...])` walks explicit interpersonal endorsement predicates (`trusts`, `endorsed`, `vouched_for`, `recommended_by`) up to `max_hops=2`, clamping intermediate forwarding trust to `max(0.0, ...)` so distrust never double-negates into positive trust.
4. **Empirical Damping on Miss:** `damp_empirical_affinity()` and `apply_empirical_damping_on_miss()` automatically shrink a transferred affinity edge when an outcome proves the transfer was over-optimistic.

---

## Quick Start

```python
import asyncio
from post_graph import (
    AsyncPostGraph,
    DomainTransferGraph,
    apply_empirical_damping_on_miss,
)

async def main():
    pg = AsyncPostGraph(
        dsn="postgresql://localhost:5432/postgres",
        schema_per_realm=True,
        enable_value_learning=True,
    )
    await pg.connect()

    # 1. Define domain transfer rules (standalone pure Python, zero NumPy)
    dtg = DomainTransferGraph()
    dtg.add_parent("restaurants", "dining")
    dtg.add_parent("dining", "lifestyle")
    dtg.add_parent("movies", "entertainment")
    dtg.add_parent("entertainment", "lifestyle")
    dtg.add_overlap("restaurants", "movies", weight=0.65)
    dtg.add_disjoint("lifestyle", "medical")
    dtg.add_parent("doctors", "medical")
    dtg.set_stakes("medical", "high")  # inherited by "doctors"

    # 2. Infer domain-scoped trust lazily at read time (zero new tables)
    movie_trust = await pg.infer_domain_trust(
        table_name="people",
        realm="acme",
        vertex_id=1,
        domain="movies",
        transfer_graph=dtg,
        edge_tables=["endorsements"],
        max_hops=2,
    )
    print("Movies competence:", movie_trust.competence_trust, "uncertainty:", movie_trust.uncertainty)

    doctor_trust = await pg.infer_domain_trust(
        table_name="people",
        realm="acme",
        vertex_id=1,
        domain="doctors",
        transfer_graph=dtg,
    )
    print("Doctors competence:", doctor_trust.competence_trust, "unverified:", doctor_trust.high_stakes_unverified)

    # 3. Damp over-optimistic cross-domain transfer after a surprising miss
    apply_empirical_damping_on_miss(
        dtg,
        target_domain="movies",
        source_domains=["restaurants"],
        predicted_value=0.80,
        actual_value=-0.40,
    )

    await pg.close()

asyncio.run(main())
```

---

## Public API Reference

| Symbol | Purpose |
| :--- | :--- |
| `DomainTransferGraph` | Pure-Python domain hierarchy, overlap, `disjoint_with` barrier, stakes inheritance, embedding fallback, and empirical damping graph. |
| `evaluate_domain_trust(...)` | Pure-Python evaluation of orthogonal `integrity_trust`, direct + transferred `competence_trust`, `effective_trust`, and `uncertainty` from a vertex's `signals` dict. |
| `pg.infer_domain_trust(...)` | Async client method (`AsyncPostGraph` + `SQLAlchemyPostGraph`) combining vertex signals with optional bounded read-time multi-hop endorsement BFS. |
| `DomainTrustReading` | Frozen dataclass returning `integrity_trust`, `competence_trust`, `effective_trust`, `uncertainty`, `high_stakes_unverified`, `direct_competence`, `transferred_competence`, `multihop_competence`, `attribution`, and `evidence_details`. |
| `DomainAffinityResult` | Explainable affinity breakdown (`affinity`, `mechanism`, `path`, `base_affinity`, `empirical_factor`, `blocked_by_disjoint`). |
| `apply_empirical_damping_on_miss(...)` | Shrinks empirical transfer factors on source domains that contributed to a high-error miss. |
