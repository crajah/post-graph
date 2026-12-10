---
layout: default
title: "post-graph (v1.24.0): A Graph Database That Is Just PostgreSQL"
description: "Multi-tenant realms, audit history, pgvector search, Continuous-Time Signals, Outcome Value Ledger, Discrete Factor Graphs with Belief Propagation, Domain-Scoped Transferable Trust, and Bayesian Decision / EVPI Layer in ordinary PostgreSQL tables."
---

# post-graph (`v1.24.0`): A Graph Database That Is Just PostgreSQL

### Multi-tenant realms, audit history, `pgvector` search, Continuous-Time Signals, Outcome Value Ledger, Discrete Factor Graphs (PGM), Domain-Scoped Transferable Trust, and Bayesian Decision / EVPI Layer in ordinary PostgreSQL tables

**[GitHub](https://github.com/crajah/post-graph)** · **[PyPI (`v1.24.0`)](https://pypi.org/project/post-graph/)** · **[Decision & EVPI](decision.html)** · **[Domain Trust](domain-trust.html)** · **[Outcome Value Ledger](value-learning.html)** · **[Factor Graphs & PGM](pgm.html)** · **[Cypher Subset](cypher.html)** · **[Paper 1 (arXiv:2608.24921)](https://arxiv.org/abs/2608.24921)** · **[Paper 2 (arXiv:2612.14093)](https://arxiv.org/abs/2612.14093)** · `pip install post-graph` · Apache 2.0

---

### Start here

```bash
pip install post-graph
createdb mydb && psql -d mydb -c "CREATE EXTENSION vector;"
```

That is the whole installation. No server to run, no extension to compile, no second datastore to back up: the graph is ordinary tables in the PostgreSQL you already have. Ten runnable examples live in [`examples/`](https://github.com/crajah/post-graph/tree/main/examples), none of which need an LLM or any service beyond your database.

**What's new in `v1.19` to `v1.24` (all strictly opt-in, zero overhead when disabled, full `AsyncPostGraph` + `SQLAlchemyPostGraph` parity):**
- **Bayesian Decision Layer & EVPI/VoI (`v1.24.0`):** Standalone pure-Python `post_graph.decision` (zero NumPy, zero new tables) for stakes-aware Expected Utility (`expected_utility_act()`), exact closed-form `compute_evpi()`, three-way `evaluate_decision()` (`ACT` / `VERIFY` / `ABSTAIN`), budget-constrained `plan_verifications()`, plus continuous-time empirical-Bayes `get_outcome_prior_mean()` / `prior_mean` shrinkage on the Outcome Value Ledger. See **[Bayesian Decision Layer Guide](decision.html)**.
- **Domain-Scoped Transferable Trust (`v1.23.0`):** Standalone pure-Python `DomainTransferGraph` and read-time `infer_domain_trust()` (zero new tables, zero write amplification): orthogonal integrity vs. domain competence, hard `disjoint_with` barriers with descendant inheritance, layered affinity resolution, 2-hop asymmetric-negative endorsement walks, `high_stakes_unverified` guards, and empirical damping on prediction misses. See **[Domain-Scoped Transferable Trust Guide](domain-trust.html)**.
- **Discrete Factor Graphs & Belief Propagation (`v1.22.0`):** Pure-Python log-domain damped Loopy BP (zero NumPy required; `< 1e-10` vs. brute-force exactness, `11.67 ms` median on 150 vars / 180 factors, `1.04 s` on 20k vars), linear `O(m)` `AtMostOneMutexFactor`, Dawid-Skene `SourceReliabilityFactor`, `NoisyOrFactor`, pluggable `Factor` registration, and PostgreSQL belief persistence (`enable_pgm=True`). See **[Factor Graphs & PGM Guide](pgm.html)**.
- **Outcome Value Ledger & Credit Backpropagation (`v1.21.0`):** Append-only `outcome_events` ledger scoped by `(realm, space)`, continuous-time EWMA realized value with hierarchical context smoothing, scale adapters (`signed`, `unit`, `stars5`), `search_similar_with_realized_value`, calibration stats (`MAE`, `RMSE`, early vs. late MAE), and attribution-weighted prediction-error credit backpropagation (`enable_value_learning=True`). See **[Outcome Value Ledger Guide](value-learning.html)**.
- **Continuous-Time Decaying Signals (`v1.19.0` to `v1.20.0`):** Bounded `[-1, 1]` exponentially decaying JSONB `signals`, persistent `SignalSpec` channels, bi-temporal/hub-safe ripple propagation, plus `order_by_numeric`, nested `#>>` JSONB paths, and atomic `unset_keys`.

**[Read the code](https://github.com/crajah/post-graph)** · **[Ten examples](https://github.com/crajah/post-graph/tree/main/examples)** · **[Decision & EVPI](decision.html)** · **[Domain Trust](domain-trust.html)** · **[Outcome Value Ledger](value-learning.html)** · **[Factor Graphs & PGM](pgm.html)** · **[Cypher subset](cypher.html)** · Apache 2.0

---

Most teams reach for a graph database at the moment they realise a join is really a walk. The usual next step is to stand up Neo4j, or install Apache AGE, or accept that the graph lives somewhere other than the data it describes.

There is a less obvious option: PostgreSQL is already a competent graph database, provided something takes care of the schema, the traversal SQL, the tenancy and the audit trail for you.

That is what `post-graph` is. Not a storage engine, not an extension — a Python library that builds the tables, writes the recursive CTEs, and leaves you with a graph made of ordinary PostgreSQL objects that you can index, constrain, back up and inspect with `psql`.

```bash
pip install post-graph
```

## The claim, stated plainly

A property graph is two tables. Vertices with a JSONB payload, edges with a from-id, a to-id and a type. Everything a graph database sells you on top of that — traversal, pattern matching, tenancy, indexing — is either SQL you can generate, or infrastructure PostgreSQL already has.

What you gain by staying in PostgreSQL is not philosophical. It is that **the graph and the rest of your data share one transaction, one backup and one consistency model.** You can write a vertex, its embedding and an application row in a single transaction and have all three commit or none.

What you give up is full openCypher (`post-graph` implements a documented subset, not the whole language) and a genuinely mature ecosystem of graph tooling. That trade is discussed honestly at the end.

## Where the alternatives sit

**Neo4j** is the reference implementation of the property-graph model, with Cypher, a mature query planner and a large ecosystem. It is also a separate system: separate operational surface, separate backup story, and no transaction that spans it and your relational data.

**Apache AGE** is the closest comparison, because it shares the premise — graphs belong in PostgreSQL — and reaches a different conclusion about how. AGE is a PostgreSQL extension providing openCypher. Each graph becomes a schema; labels become tables inheriting from `_ag_label_vertex` and `_ag_label_edge`; properties are stored as `agtype`, described in its own documentation as *"a superset of Json and a custom implementation of JsonB."*

The consequential difference is one sentence in the AGE manual:

> "It is recommended that no DML or DDL commands are executed in the namespace that is reserved for the graph."

That is a reasonable thing for an extension to say — it owns those tables and rewrites them across versions. But it forecloses most of what follows in this article. You cannot safely add a `vector` column with an HNSW index to an AGE vertex, nor your own foreign keys, nor audit triggers, nor a unique index on a property to enforce entity identity.

There is also a practical constraint worth checking before adopting. AGE is an extension, built separately for each PostgreSQL major version — its README currently lists 11 through 18 — so it has to be installable on your server. On a self-managed instance that is a package; on a managed service it depends on what the provider offers. post-graph asks for nothing of its own: it is tables, triggers and indexes, plus pgvector only if you want embeddings.

**pgvector alone** solves similarity search beautifully and models no relationships at all. The two are complementary rather than competing — post-graph uses pgvector.

|  | Neo4j | Apache AGE | post-graph |
| :--- | :---: | :---: | :---: |
| Runs inside your PostgreSQL | ❌ | ✅ | ✅ |
| openCypher | ✅ | ✅ | ⚠️ documented subset |
| Tables you may index and constrain | n/a | ❌ discouraged | ✅ |
| Vector search on vertices *and* edges | via plugin | ❌ | ✅ |
| Shadow audit log of every mutation | enterprise | ❌ | ✅ |
| Append-only history per element | ❌ | ❌ | ✅ |
| Schema-per-tenant isolation | enterprise | per graph | ✅ |
| Continuous-Time Decaying Signals & ripple (`v1.19`) | ❌ | ❌ | ✅ |
| Outcome Value Ledger & credit backprop (`v1.21`) | ❌ | ❌ | ✅ |
| Discrete Factor Graphs & Loopy BP (`v1.22`, zero NumPy) | ❌ | ❌ | ✅ |
| Domain-Scoped Transferable Trust (`v1.23`, zero new tables) | ❌ | ❌ | ✅ |
| Bayesian Decision Layer & EVPI/VoI (`v1.24`, zero NumPy) | ❌ | ❌ | ✅ |
| Works without installing an extension of its own | n/a | ❌ | ✅ |

## What the tables actually look like

Vertex and edge tables are created for you, with the constraints a graph needs and a relational database can enforce:

```python
from post_graph import AsyncPostGraph

pg = AsyncPostGraph(dsn="postgresql://localhost/mydb", schema_per_realm=True)
await pg.connect()

await pg.create_vertex_table("people",  realm="acme", vector_dim=1536)
await pg.create_vertex_table("companies", realm="acme", vector_dim=1536)
await pg.create_edge_table("works_at",
                           from_vertex_table="people",
                           to_vertex_table="companies",
                           realm="acme")
```

Inspect the result and there is no mystery layer:

```
Foreign-key constraints:
    "works_at_realm_from_id_fkey" FOREIGN KEY (realm, from_id)
        REFERENCES acme.people(realm, id) ON DELETE CASCADE
    "works_at_realm_to_id_fkey"   FOREIGN KEY (realm, to_id)
        REFERENCES acme.companies(realm, id) ON DELETE CASCADE
```

Two details in there matter more than they look.

**The endpoints are typed independently.** A `works_at` edge structurally cannot point its source at a company, because the foreign key references `people`. Cypher's label model expresses that as a convention; here PostgreSQL refuses the write.

**The keys are composite on `(realm, …)`.** Tenancy is not a filter applied by a query builder that might be forgotten — an edge in one realm cannot reference a vertex in another, because the database will not permit the row.

## Two levels of tenancy

`realm` is macro-isolation. With `schema_per_realm=True` each tenant gets its own PostgreSQL schema, so isolation is physical and dropping a tenant is dropping a schema. Without it, realms partition by column in shared tables.

`space` is micro-isolation *within* a realm — `production`, `staging`, `sandbox`, per-workspace — carried on both vertices and edges. The reserved space `__all__` queries across every space, and is rejected at write time so nothing can be created into it.

The distinction earns its keep the moment a traversal is involved, which is why every read path — including `traverse()` — takes a space. A walk that begins from a correctly scoped vertex and then leaves the first hop unfiltered is a cross-tenant leak that no single-hop test will catch.

## Vectors on vertices and on edges

Each vertex table can carry an `embedding` column with an HNSW index, so similarity search is a method rather than a second datastore:

```python
hits = await pg.vector_search("people", realm="acme", space="production",
                              query_vector=vec, top_k=10)
```

Edges may be embedded too — `vector_search_edges` — which is unusual and mostly optional. Relationships are normally reached by traversing from a matched vertex rather than by similarity. It exists for the cases where the *description* of a relationship is the thing worth searching.

The payoff for keeping this in PostgreSQL is the single transaction: a vertex and its embedding commit together, so there is no window in which the graph and the vector index disagree about what exists.

## Audit and history, because graphs are edited

Every table gets a **shadow audit table** and a trigger recording each insert, update and delete with old and new row images, alongside an **append-only `_data` history table** for element-level versions. Deleting a vertex cascades its edges away; the audit trail of what was there does not go with it.

This is the part that is genuinely awkward to bolt onto an engine that owns its own storage, and nearly free when the tables are yours: it is triggers and one extra table per element type.

## Traversal is generated SQL, not a query language

Recursive CTEs do the walking, exposed as three methods:

```python
await pg.get_neighbors(realm, "people", pid, edge_tables=["works_at"])
await pg.traverse(realm, "people", pid, edge_tables=["works_at"], max_depth=3)
await pg.shortest_path(realm, "people", a, "people", b, edge_tables=["knows"])
```

Since 0.6.0 the walk is filterable, and the filters apply to **every step** rather than to the final result:

```python
await pg.traverse(
    realm, "entities", start_id, edge_tables=["relations"],
    max_depth=3,
    direction="both",                     # 'out' (default), 'in', or 'both'
    relation_types=["generates_cash_flow", "consumes_cash"],
    as_of="2020",                       # only edges whose stated validity covers it
    payload_null_keys=["superseded_by"],  # skip edges the caller has closed
    space="production",
)
```

That distinction is the whole design. Filtering a result set still allows a path to travel *through* an excluded edge to reach something that then presents as reachable — the offending edge vanishes from the output while the conclusion it enabled survives. Constraining each step means the path is never walked.

`as_of` follows one rule worth stating: **an edge that states no period qualifies at every date.** Silence about when something held means it held throughout, not that it held nowhere. A graph that records no dates is therefore completely unaffected by temporal filtering.

`payload_null_keys` is deliberately generic. post-graph does not know what "superseded" means; it knows how to skip edges whose payload key is absent. The meaning stays in the layer that has it.

## Properties you filter on, as indexed columns

Properties live in `payload` JSONB, which is flexible and opaque to the planner. `payload->>'valid_from' <= '2024-01-01'` cannot use an index, so the `as_of` filter — running on every step of every walk — degraded to a sequential scan.

Since 1.0.0 the hot keys are promoted to generated columns that PostgreSQL maintains from `payload`. Nothing about writing changes:

```python
await pg.create_edge_table(
    "relations",
    from_vertex_table="entities", to_vertex_table="entities",
    realm=realm,
    promoted_keys=["superseded_by"],   # p_superseded_by, indexed
)

await pg.add_edge("relations", realm, a, b, "generates_cash_flow",
                  payload={"valid_from": "2024-06"})   # unchanged
```

`valid_from` and `valid_to` are promoted by default as `pt_valid_from` and `pt_valid_to`, holding the date normalised to `YYYY-MM-DD` so a partial date like `'2024'` orders correctly against a full one. On 65k rows the temporal filter moved from a 588-buffer sequential scan to a 27-buffer bitmap index scan — roughly 31ms to 2.5ms warm — and the margin grows with the table. The full technique — including the PostgreSQL 18 `VIRTUAL` generated-column default trap — is written up in [Indexing JSONB for temporal queries](indexing-jsonb-temporal-queries.html).

Two things this deliberately does not do. It does not change the model: `Vertex` and `Edge` carry no new fields, because a promoted column is derived, read-only, and present only on tables created since the feature existed. And it does not touch existing tables — a realm created earlier keeps working and returns the same rows through `payload->>`, without the index.

## Polling without fetching the table

*New in 1.2.0.*

The workload that motivated this appends events and never deletes them, so its
tables only grow. Its scheduler needs the few rows whose `due_at` has passed;
its work queue needs the undone rows. With only equality filters, every poll
fetched the entire table and filtered client-side — which worked until it
OOMed a worker.

`where` pushes the predicate into SQL over the payload:

```python
due = await pg.find_vertices("events", realm=world,
    where=[("done_at", "is_null", None), ("due_at", "<=", now_str)],
    order_by="due_at", limit=200)

purged = await pg.delete_vertices("events", realm=world,
    where=[("done_at", "not_null", None), ("done_at", "<", cutoff_str)])
```

Triples of `(key, op, value)` with `=  !=  <  <=  >  >=  is_null  not_null
in`, ANDed together and with the containment filters. Three rules carry the
design. **Values always bind as parameters and keys are validated** — nothing
interpolates. **int/float compare numerically, str compares as text**: a
caller storing fixed-width timestamps relies on text ordering, and a numeric
cast would wreck exactly the rows it was polling for. And **`is_null` matches
both an absent key and an explicit JSON null**, because `payload->>'k' IS
NULL` covers both — which is what "not done yet" means to a queue.

`count_vertices` answers "how deep is the queue" without transferring rows;
`delete_vertices` refuses an empty `where`, because a full-table delete must
be the explicit `delete_realm`; and `create_payload_index` puts an expression
index under the hot predicate — idempotent, so calling it at startup is the
whole deployment story.

## Filters that match by type, not by string luck

*New in 1.1.0.*

`find_vertices` and `find_edges` used to compare `str(value)` against `payload->>'key'` — text against text. That silently matched nothing for booleans, because Python renders `True` where JSONB text extraction renders `true`, and for `None`, which compares against SQL `NULL` where `=` is never true. Numbers worked only because their text forms happen to coincide.

Matching is now JSONB containment — `payload @> filters`, serialised once:

```python
await pg.find_vertices("things", realm, filters={"active": True})   # matches JSON true
await pg.find_vertices("things", realm, filters={"count": 42})      # 42, not "42"
```

Three properties fall out of the operator choice. It is **type-correct by construction**. It is **key-safe**: filter keys never enter the SQL text, so any legal JSON key works — spaces, hyphens, hostile input — and the previous path, which interpolated keys unvalidated, is gone. And it is **served by the GIN index** every payload column already carries, which per-key `->>` comparisons never were.

`None` is rejected rather than reinterpreted, because it could mean three different things. Each state gets a name instead:

```python
from post_graph import JSON_NULL, ABSENT

filters={"ended": JSON_NULL}   # key present, explicitly null
filters={"ended": ABSENT}      # key not present at all
```

One behaviour to know: containment, not equality, for nested values — `{"tags": ["a"]}` matches a payload whose `tags` is `["a", "b"]`. For scalar filters the two are identical.

## Production primitives (`1.6` – `1.18`)

Everything above covers the core graph model. Later releases added the operational primitives needed so an application never has to drop to raw SQL alongside `post-graph`:

- **Zero-I/O PGv3 wire-byte observer (`1.18`):** opt-in `on_wire_bytes` / `track_wire_bytes` on `AsyncPostGraph` and `SQLAlchemyPostGraph`, plus `WireBytesEvent`, `WireBytesCallback`, `connection_wire_bytes(conn)`, `instrument_connection(conn)`, and `wire_bytes_connect` for exact per-operation and per-transaction socket byte metering with zero overhead when disabled.

- **High-throughput reads & PostgreSQL 17/18 optimizations (`1.17`):** multi-space `spaces=` batching (`t.space = ANY($N::text[])`) and plain non-default `t.space = $N` predicates, `async with client.reading() as ro:` single-connection read-only sessions, single-query `UNION ALL` `table_watermarks()`, batch `get_vertices_by_ids()` / `get_edges_by_ids()`, keyset `after_cursor` / `before_cursor` pagination, `raw_payload=True` UTF-8 JSON `bytes` passthrough, B-tree-aligned `eq_filters=`, outgoing `idx_{table}_from (realm, from_id)` edge indexes, and lean table options (`temporal_keys=()`, `history=False`, `gin_opclass="jsonb_path_ops" | None`).
- **Server-side payload & vector projection:** every vertex, edge, search, and `_data` read accepts `payload_fields=[...]` (including nested dot-paths like `"identity.display_name"`, compiled to PostgreSQL 17+ `JSON_TABLE` or PG 16 direct `->`/`#>` with zero `jsonb_each`), `exclude_payload_fields=[...]`, `include_embedding=False`, and `raw_payload=True`, and vector-column presence is cached per `(realm, table)` via `pg_attribute` so non-vector and TOASTed tables never serialize full rows to JSONB.
- **O(1) monotonic sequence sync:** explicit-ID `add_vertex` / `add_edge` writes advance sequences monotonically via `pg_sequence_last_value` without scanning `MAX(id)` or rewinding under space-scoped RLS (`sync_sequence=False` skips it altogether).
- **Privilege-scoped writes:** `update_vertex` runs a bare `UPDATE` (never `INSERT ... ON CONFLICT`) for roles granted `SELECT, UPDATE`; `insert_vertex` runs untargeted `INSERT ... ON CONFLICT DO NOTHING` for `INSERT`-only append ledgers.
- **Optimistic concurrency & transactions:** `expected_updated_at` on `update_vertex` / `upsert_vertex` raises `ConcurrentModificationError` on lost races; `client.transaction(user_id=...)` groups multi-step writes atomically while preserving audit attribution (`CommitFailedError` / `NestedTransactionError`).
- **Duck-typed pools & fleet ops:** `AsyncPostGraph(connection_or_pool=...)` drives any wrapper exposing `acquire()` (the safe shape for per-tenant `SET LOCAL ROLE` behind PgBouncer in transaction mode); `ensure_database`, `reassign_owned_to`, `execute_outside_transaction`, `list_realms`, `drop_realm`, `purge_record_audit`, and `tables_containing_text` cover provisioning, ownership repair, maintenance, and erasure verification.
- **PostgreSQL 16 & 18 verified in CI:** every generated column explicitly specifies `STORED` (avoiding PostgreSQL 18's `VIRTUAL` default, which cannot be indexed) and is asserted against `pg_attribute`.

## Living graph primitives (`1.19` to `1.22`)

Three strictly opt-in primitives extend `post-graph` beyond static edges while preserving zero schema changes and zero query overhead when disabled, with full `AsyncPostGraph` and `SQLAlchemyPostGraph` parity:

- **Continuous-Time Signals (`1.19`):** Bounded (`[-1, 1]`) exponentially decaying `signals` JSONB channels with persistent `SignalSpec` definitions, atomic SQL updates, and bi-temporal, hub-safe ripple propagation.
- **Outcome Value Ledger & Credit Backpropagation (`1.21`):** Opt-in (`enable_value_learning=True`) append-only `outcome_events` ledger scoped by `(realm, space)`, time-decayed EWMA realized value with hierarchical context smoothing, scale adapters (`signed`, `unit`, `stars5`), `search_similar_with_realized_value`, chronological calibration stats (`MAE`, `RMSE`, early vs. late learning curves), and atomic prediction-error credit backpropagation over Signals (`propagate=False`, `exclude_ids`, `baseline_spillover`). See **[Outcome Value Ledger Guide](value-learning.html)**.
- **Discrete Factor Graphs & Belief Propagation (`1.22`):** Opt-in (`enable_pgm=True`) pure-Python log-domain damped Loopy Belief Propagation (zero NumPy required; `< 1e-10` exactness vs. brute force, 11.67 ms median for 150 variables / 180 factors, 1.04 s for 20,000 variables) featuring linear `O(m)` `AtMostOneMutexFactor`, Dawid-Skene `SourceReliabilityFactor`, `NoisyOrFactor`, `PairwiseFactor`, `UnaryPotentialFactor`, pluggable `Factor` registration, and PostgreSQL persistence (`_pg_pgm_variables`, `_pg_pgm_factors`, `_pg_pgm_beliefs`, `get_most_uncertain_variables`, and generic batch `get_edges_for_vertices`). See **[Factor Graphs & PGM Guide](pgm.html)**.

```python
from post_graph import (
    AsyncPostGraph, AtMostOneMutexFactor, AttributionContributor,
    FactorGraph, FactorVariable, SourceReliabilityFactor,
)

pg = AsyncPostGraph(
    dsn="postgresql://localhost/mydb",
    schema_per_realm=True,
    enable_value_learning=True,
    enable_pgm=True,
)
await pg.connect()

# 1. Record a realized outcome and backpropagate prediction-error credit (v1.21)
receipt = await pg.record_outcome_event(
    "acme", "items", item_id, actual_value=5.0, scale="stars5",
    predicted_value=0.2, context="quick_solo_lunch",
    attribution=[AttributionContributor(table="sources", id=src_id, share=0.6)],
)

# 2. Solve a discrete Factor Graph via pure-Python Loopy BP and persist beliefs (v1.22)
fg = FactorGraph()
bins, vals = ("0.1", "0.3", "0.5", "0.7", "0.9"), (0.1, 0.3, 0.5, 0.7, 0.9)
fg.add_variable(FactorVariable("src:a", domain=bins, domain_values=vals, kind="source"))
fg.add_variable(FactorVariable("fact:1", domain_values=(0.0, 1.0)))
fg.add_variable(FactorVariable("fact:2", domain_values=(0.0, 1.0)))
fg.add_factor(SourceReliabilityFactor("src:a", "fact:1", confidence=0.9))
fg.add_factor(AtMostOneMutexFactor(["fact:1", "fact:2"], epsilon=0.01))

report = await pg.solve_and_persist_beliefs("acme", fg, space="production")
uncertain = await pg.get_most_uncertain_variables("acme", space="production", limit=10)
```

## A Cypher subset, measured rather than claimed

```python
from post_graph import CypherSession

session = CypherSession(pg, realm="my_realm")
await session.run(
    "MATCH (p:Person)-[:KNOWS*1..3]->(f:Person) "
    "WHERE p.name = $name AND f.age > 30 "
    "RETURN DISTINCT f.name AS friend ORDER BY friend",
    {"name": "Alice"},
)
```

A label is a vertex table, a relationship type is a value in `relation_type`, a property is a payload key — read through a promoted column when one exists, so Cypher inherits the index work for free.

Reads compile to a single SQL statement. Writes do not: `CREATE`, `MERGE`, `SET` and `DELETE` run through the client's own methods so audit tables, triggers and realm rules behave as for any other caller, and the whole query runs in one transaction, so a `CREATE` whose relationship cannot be routed leaves nothing behind. `session.explain(query)` shows either — the SQL for a read, the operation sequence for a write — without running it.

The interesting part is what it refuses. `WITH`, `UNION`, `OPTIONAL MATCH`, path variables, multiple labels and `RETURN *` all raise, with a position or a reason. A query answered slightly differently from how it was written is worse than one that is rejected, because the caller cannot tell which happened.

Conformance is measured, not asserted. The openCypher TCK is 1,615 Cucumber scenarios; run against post-graph, 179 pass, 0 fail and 0 error, with 1,132 refused as outside the subset and 304 needing TCK machinery the harness does not model. That 179 is not a coverage score — most of the corpus assumes a schema-free graph where `CREATE (:Foo)` invents a label and `MATCH (n)` scans every node, which is not this model. The numbers that matter are the two held at zero, and the harness has already earned its place: it found unary minus missing entirely, and negative `SKIP`/`LIMIT` reaching PostgreSQL as a driver error naming a clause the caller never wrote.

## What this is not

**Cypher is a subset, not the whole language.** Since 1.0.0 there is a Cypher query surface (see above), but it is a documented subset and it refuses what it cannot express. If full Cypher is your primary interface, Neo4j or AGE remains the better tool. What post-graph offers is filtered traversal that composes with the tenancy, temporal and vector predicates the same query already needs — which a separate graph engine cannot do — with Cypher available on top of it.

**There is no query planner for graph patterns.** Recursive CTEs are executed by PostgreSQL's planner, which is excellent at set operations and knows nothing about graph cardinality. Deep unbounded traversal on a dense graph will find that out: three hops from one well-connected vertex in a real 3,000-vertex graph reached over 25,000 rows. Bound your depth and cap your fan-out.

**It is a library, not a server.** No graph browser, no visualisation, no Bloom. `psql` and your existing PostgreSQL tooling are the interface.

## Who it is for

Reach for post-graph when the graph is *part of* an application whose data already lives in PostgreSQL, when tenancy and audit are requirements rather than nice-to-haves, and when the queries are bounded traversals rather than open-ended pattern matching. Multi-tenant SaaS with per-customer graphs, knowledge graphs with embeddings, entity resolution over documents, anything where "which rows changed and who changed them" is a question someone will eventually ask.

Reach for Neo4j when graph querying *is* the product and Cypher is the interface your team wants. Reach for AGE when you want Cypher inside PostgreSQL, can install the extension where you run, and do not need to add your own columns, constraints or triggers to the graph tables.

## Try it

```bash
pip install post-graph
createdb mydb && psql -d mydb -c "CREATE EXTENSION vector;"
```

`post-graph` (`v1.22.0`) is Apache 2.0 licensed and on PyPI. It is also the storage layer beneath **[post-graph-rag](https://github.com/crajah/post-graph-rag)** (`v1.29.0`, [write-up](https://crajah.github.io/post-graph-rag/)) and its 28-tool MCP memory server **[post-graph-rag-mcp](https://crajah.github.io/post-graph-rag/mcp.html)** (`v0.3.0`, one-command setup for Claude Code, Claude Desktop, Gemini CLI, Cursor, Windsurf, VS Code, and Codex CLI): a Graph RAG stack that leans on every feature described here, including vector columns for retrieval, composite keys for tenancy, audit history for re-indexing, Continuous-Time Signals, the Outcome Value Ledger, and Discrete Factor Graphs with Loopy Belief Propagation.

The two companion papers covering the combined architecture and its PostgreSQL 18 evaluations are at [arXiv:2608.24921](https://arxiv.org/abs/2608.24921) (bi-temporal Graph RAG, v4) and [arXiv:2612.14093](https://arxiv.org/abs/2612.14093) (*Living, Governed Agent Memory in PostgreSQL*: Continuous-Time Signals, hub-safe retraction, Concept overlays, self-auditing ontologies, and zero-`DELETE` tombstoning).

**GitHub:** https://github.com/crajah/post-graph · **PyPI:** `pip install post-graph`

The broader point survives the library: before adopting a second datastore for graph-shaped data, it is worth checking what your existing one already does. A property graph is two tables, a traversal is a recursive CTE, and everything else is the part you were going to have to operate anyway.
