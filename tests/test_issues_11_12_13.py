"""Integration and unit tests for issues #11, #12, and #13 on real PostgreSQL.

Covers full parity across AsyncPostGraph and SQLAlchemyPostGraph:
- Issue #11: explicit ``order_by_numeric`` on ``find_vertices`` and ``find_edges``.
- Issue #12: nested JSONB paths (``#>> ARRAY[...]``) across ``create_payload_index``,
  ``where``, ``eq_filters``, and ``order_by``.
- Issue #13: atomic ``unset_keys`` on ``update_vertex``, ``upsert_vertex``,
  and ``upsert_edge``.
"""

import inspect
import uuid

import asyncpg
import pytest

from post_graph import ABSENT, JSON_NULL, AsyncPostGraph, SQLAlchemyPostGraph
from post_graph.errors import ConcurrentModificationError
from tests.conftest import DSN, RecordingConnection, requires_pg


@pytest.fixture(params=["asyncpg", "sqlalchemy"])
def any_client(request, pg_client, sa_client):
    return pg_client if request.param == "asyncpg" else sa_client


@pytest.fixture()
async def tracked_tables(pg_client):
    """Track tables created by a test and drop them afterward."""
    names = []
    yield names
    for tbl in reversed(names):
        try:
            await pg_client._execute(f'DROP TABLE IF EXISTS "{tbl}" CASCADE')
            await pg_client._execute(f'DROP TABLE IF EXISTS "{tbl}_data" CASCADE')
            await pg_client._execute(f'DROP TABLE IF EXISTS "{tbl}_audit" CASCADE')
        except Exception:
            pass


def test_public_signature_parity_for_issues_11_12_13():
    """Both clients expose identical parameter surfaces for all modified methods."""
    for name in (
        "find_vertices",
        "find_edges",
        "create_payload_index",
        "update_vertex",
        "upsert_vertex",
        "upsert_edge",
    ):
        sig_a = inspect.signature(getattr(AsyncPostGraph, name))
        sig_s = inspect.signature(getattr(SQLAlchemyPostGraph, name))
        assert list(sig_a.parameters) == list(sig_s.parameters), (name, sig_a, sig_s)
        for pname in sig_a.parameters:
            assert sig_a.parameters[pname].kind == sig_s.parameters[pname].kind
            assert sig_a.parameters[pname].default == sig_s.parameters[pname].default

    assert (
        inspect.signature(AsyncPostGraph.find_vertices).parameters["order_by_numeric"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )
    assert (
        inspect.signature(AsyncPostGraph.find_edges).parameters["order_by_numeric"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )
    for name in ("update_vertex", "upsert_vertex", "upsert_edge"):
        assert (
            inspect.signature(getattr(AsyncPostGraph, name)).parameters["unset_keys"].kind
            is inspect.Parameter.KEYWORD_ONLY
        )


# ------------------------------------------------------------------ Issue #11


@requires_pg
class TestIssue11OrderByNumeric:
    @pytest.mark.asyncio
    async def test_find_vertices_and_edges_numeric_order_without_where(
        self, any_client, clean_realm, tracked_tables
    ):
        realm = clean_realm
        vt = f"ordnum_v_{uuid.uuid4().hex[:8]}"
        et = f"ordnum_e_{uuid.uuid4().hex[:8]}"
        tracked_tables.extend([vt, et])
        await any_client.create_vertex_table(
            vt, realm=realm, temporal_keys=(), history=False, audited=False
        )
        await any_client.create_edge_table(
            et,
            from_vertex_table=vt,
            to_vertex_table=vt,
            realm=realm,
            temporal_keys=(),
            history=False,
            audited=False,
        )
        idx_v = await any_client.create_payload_index(vt, realm, "seq", numeric=True)
        assert idx_v == f"idx_{vt}_payload_seq_num"
        await any_client.create_payload_index(et, realm, "seq", numeric=True)

        # Insert out of order, including negative numbers and multi-digit values.
        raw_seqs = [10, 2, 11, 1, -5, 0]
        created = []
        for s in raw_seqs:
            v = await any_client.add_vertex(vt, realm=realm, payload={"seq": s})
            created.append(v)

        for i, s in enumerate([10, 2, 11, 1]):
            await any_client.add_edge(
                et,
                realm=realm,
                from_id=created[0].id,
                to_id=created[i % len(created)].id,
                relation_type="step",
                payload={"seq": s},
            )

        # Without order_by_numeric, text sort orders 1, 10, 11, 2 lexicographically.
        text_ordered = await any_client.find_vertices(
            vt, realm=realm, where=[("seq", "!=", -5), ("seq", "!=", 0)], order_by="seq"
        )
        # Note: where used numeric ints, so test text sort with NO where at all.
        # Filter to positive values for the lexicographic check because glibc
        # en_US.utf8 ignores '-' in primary collation weight while C collation
        # orders '-' before '0'.
        no_where_text = await any_client.find_vertices(vt, realm=realm, order_by="seq")
        assert [v.payload["seq"] for v in no_where_text if v.payload["seq"] > 0] == [1, 10, 11, 2]
        assert text_ordered  # sanity check

        # With order_by_numeric=True and NO where predicate: true numeric order.
        asc = await any_client.find_vertices(
            vt, realm=realm, order_by="seq", order_by_numeric=True
        )
        assert [v.payload["seq"] for v in asc] == [-5, 0, 1, 2, 10, 11]

        desc = await any_client.find_vertices(
            vt, realm=realm, order_by="seq", descending=True, order_by_numeric=True
        )
        assert [v.payload["seq"] for v in desc] == [11, 10, 2, 1, 0, -5]

        # Same for find_edges without any where predicate.
        e_text = await any_client.find_edges(et, realm=realm, order_by="seq")
        assert [e.payload["seq"] for e in e_text] == [1, 10, 11, 2]

        e_asc = await any_client.find_edges(
            et, realm=realm, order_by="seq", order_by_numeric=True
        )
        assert [e.payload["seq"] for e in e_asc] == [1, 2, 10, 11]

        e_desc = await any_client.find_edges(
            et, realm=realm, order_by="seq", descending=True, order_by_numeric=True
        )
        assert [e.payload["seq"] for e in e_desc] == [11, 10, 2, 1]

        # Keyset pagination with order_by_numeric=True.
        page1 = await any_client.find_vertices(
            vt, realm=realm, order_by="seq", order_by_numeric=True, limit=3
        )
        assert [v.payload["seq"] for v in page1] == [-5, 0, 1]
        page2 = await any_client.find_vertices(
            vt,
            realm=realm,
            order_by="seq",
            order_by_numeric=True,
            after_cursor=(page1[-1].payload["seq"], page1[-1].id),
            limit=3,
        )
        assert [v.payload["seq"] for v in page2] == [2, 10, 11]

        slice_mid = await any_client.find_vertices(
            vt,
            realm=realm,
            order_by="seq",
            order_by_numeric=True,
            after_cursor=(0, asc[1].id),
            before_cursor=(10, asc[4].id),
        )
        assert [v.payload["seq"] for v in slice_mid] == [1, 2]

        # Non-numeric cursor with order_by_numeric=True raises ValueError before SQL.
        with pytest.raises(ValueError, match="after_cursor.*numeric"):
            await any_client.find_vertices(
                vt,
                realm=realm,
                order_by="seq",
                order_by_numeric=True,
                after_cursor=("10", asc[0].id),
            )
        with pytest.raises(ValueError, match="before_cursor.*numeric"):
            await any_client.find_vertices(
                vt,
                realm=realm,
                order_by="seq",
                order_by_numeric=True,
                before_cursor=("10", asc[0].id),
            )
        with pytest.raises(ValueError, match="after_cursor.*numeric"):
            await any_client.find_edges(
                et,
                realm=realm,
                order_by="seq",
                order_by_numeric=True,
                after_cursor=(True, e_asc[0].id),
            )

    @pytest.mark.asyncio
    async def test_order_by_numeric_emits_exact_sql_and_uses_btree_index(
        self, pg_client, clean_realm, tracked_tables
    ):
        realm = clean_realm
        vt = f"ordnum_idx_{uuid.uuid4().hex[:8]}"
        tracked_tables.append(vt)
        await pg_client.create_vertex_table(
            vt, realm=realm, temporal_keys=(), history=False, audited=False, gin_opclass=None
        )
        idx_name = await pg_client.create_payload_index(vt, realm, "seq", numeric=True)
        for s in range(1, 30):
            await pg_client.add_vertex(vt, realm=realm, payload={"seq": s})

        # Verify exact ORDER BY clause emitted by AsyncPostGraph.find_vertices.
        raw_conn = await asyncpg.connect(DSN)
        try:
            rec = RecordingConnection(raw_conn)
            c_rec = AsyncPostGraph(rec)
            rows = await c_rec.find_vertices(
                vt, realm=realm, order_by="seq", order_by_numeric=True, limit=5
            )
            assert [r.payload["seq"] for r in rows] == [1, 2, 3, 4, 5]
            select_sql = [q for q in rec.queries if "SELECT t.realm" in q][-1]
            assert "ORDER BY (t.payload->>'seq')::numeric ASC, t.id ASC" in select_sql

            # Verify PostgreSQL 18 uses idx_<table>_payload_seq_num for the ORDER BY.
            await raw_conn.execute(f'ANALYZE "{vt}"')
            async with raw_conn.transaction():
                await raw_conn.execute("SET LOCAL enable_seqscan = off")
                await raw_conn.execute("SET LOCAL enable_sort = off")
                plan = "\n".join(
                    r["QUERY PLAN"]
                    for r in await raw_conn.fetch(
                        f'EXPLAIN SELECT t.id FROM "{vt}" t WHERE t.realm = $1 '
                        "ORDER BY (t.payload->>'seq')::numeric ASC, t.id ASC LIMIT 5",
                        realm,
                    )
                )
                assert idx_name in plan, f"Expected {idx_name} in plan:\n{plan}"
        finally:
            await raw_conn.close()


# ------------------------------------------------------------------ Issue #12


@requires_pg
class TestIssue12NestedJsonbPaths:
    @pytest.mark.asyncio
    async def test_nested_index_eq_filters_where_order_by_and_explain(
        self, any_client, clean_realm, tracked_tables
    ):
        realm = clean_realm
        vt = f"nest_v_{uuid.uuid4().hex[:8]}"
        et = f"nest_e_{uuid.uuid4().hex[:8]}"
        tracked_tables.extend([vt, et])
        await any_client.create_vertex_table(
            vt, realm=realm, temporal_keys=(), history=False, audited=False, gin_opclass=None
        )
        await any_client.create_edge_table(
            et,
            from_vertex_table=vt,
            to_vertex_table=vt,
            realm=realm,
            temporal_keys=(),
            history=False,
            audited=False,
            gin_opclass=None,
        )

        # Create nested B-tree indexes via dot-path and tuple-in-sequence forms.
        idx_hold = await any_client.create_payload_index(vt, realm, "legal_hold.held")
        idx_lease = await any_client.create_payload_index(vt, realm, "lease.until")
        idx_seq = await any_client.create_payload_index(
            vt, realm, "meta.seq", numeric=True
        )
        idx_rank = await any_client.create_payload_index(
            vt, realm, [("meta", "rank")], numeric=True
        )
        idx_deep = await any_client.create_payload_index(vt, realm, "a.b.c")
        idx_comp = await any_client.create_payload_index(
            vt, realm, ("legal_hold.held", "lease.until")
        )
        idx_flat = await any_client.create_payload_index(vt, realm, "status")

        assert idx_hold == f"idx_{vt}_payload_legal_hold_held"
        assert idx_lease == f"idx_{vt}_payload_lease_until"
        assert idx_seq == f"idx_{vt}_payload_meta_seq_num"
        assert idx_rank == f"idx_{vt}_payload_meta_rank_num"
        assert idx_deep == f"idx_{vt}_payload_a_b_c"
        assert idx_flat == f"idx_{vt}_payload_status"

        # Seed nested JSONB vertices.
        v1 = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={
                "status": "active",
                "legal_hold": {"held": True, "reason": "litigation"},
                "lease": {"until": "2026-01-15T00:00:00Z"},
                "meta": {"seq": 10, "rank": 2, "note": None},
                "a": {"b": {"c": "deep-one"}},
            },
        )
        v2 = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={
                "status": "active",
                "legal_hold": {"held": False},
                "lease": {"until": "2026-06-01T00:00:00Z"},
                "meta": {"seq": 2, "rank": 10},
                "a": {"b": {"c": "deep-two"}},
            },
        )
        v3 = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={
                "status": "closed",
                "legal_hold": {"held": True, "reason": None},
                "lease": {"until": "2026-03-01T00:00:00Z"},
                "meta": {"seq": 1, "rank": 1},
            },
        )
        v4 = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={
                "status": "closed",
                "meta": {"seq": 11, "rank": 3},
            },
        )

        # Seed nested JSONB edges too.
        e1 = await any_client.add_edge(
            et,
            realm=realm,
            from_id=v1.id,
            to_id=v2.id,
            relation_type="holds",
            payload={"legal_hold": {"held": True}, "meta": {"seq": 10}},
        )
        e2 = await any_client.add_edge(
            et,
            realm=realm,
            from_id=v2.id,
            to_id=v3.id,
            relation_type="holds",
            payload={"legal_hold": {"held": False}, "meta": {"seq": 2}},
        )

        # 1. eq_filters with dot-paths AND tuple keys.
        held_dot = await any_client.find_vertices(
            vt, realm=realm, eq_filters={"legal_hold.held": True}
        )
        held_tup = await any_client.find_vertices(
            vt, realm=realm, eq_filters={("legal_hold", "held"): True}
        )
        assert {v.id for v in held_dot} == {v1.id, v3.id}
        assert {v.id for v in held_tup} == {v1.id, v3.id}

        assert [
            v.id
            for v in await any_client.find_vertices(
                vt, realm=realm, eq_filters={"lease.until": "2026-06-01T00:00:00Z"}
            )
        ] == [v2.id]
        assert [
            v.id
            for v in await any_client.find_vertices(
                vt, realm=realm, eq_filters={("meta", "seq"): 10}
            )
        ] == [v1.id]
        assert [
            v.id
            for v in await any_client.find_vertices(
                vt, realm=realm, eq_filters={"a.b.c": "deep-two"}
            )
        ] == [v2.id]

        # JSON_NULL vs ABSENT on nested paths!
        null_note = await any_client.find_vertices(
            vt, realm=realm, eq_filters={"meta.note": JSON_NULL}
        )
        assert [v.id for v in null_note] == [v1.id]

        absent_note = await any_client.find_vertices(
            vt, realm=realm, eq_filters={("meta", "note"): ABSENT}
        )
        assert {v.id for v in absent_note} == {v2.id, v3.id, v4.id}

        absent_reason = await any_client.find_vertices(
            vt, realm=realm, eq_filters={"legal_hold.reason": ABSENT}
        )
        # v3 has explicit null (NOT absent), v1 has string, v2 & v4 are absent.
        assert {v.id for v in absent_reason} == {v2.id, v4.id}

        # count_vertices & count_edges with nested eq_filters and where.
        assert (
            await any_client.count_vertices(
                vt, realm=realm, eq_filters={"legal_hold.held": True}
            )
            == 2
        )
        assert (
            await any_client.count_edges(
                et, realm=realm, eq_filters={("legal_hold", "held"): True}
            )
            == 1
        )

        # 2. where predicates with dot-paths AND tuple keys.
        w_lease = await any_client.find_vertices(
            vt,
            realm=realm,
            where=[("lease.until", ">=", "2026-03-01T00:00:00Z")],
            order_by="lease.until",
        )
        assert [v.id for v in w_lease] == [v3.id, v2.id]

        w_seq = await any_client.find_vertices(
            vt,
            realm=realm,
            where=[(("meta", "seq"), ">=", 2), ("meta.seq", "<=", 10)],
            order_by="meta.seq",
        )
        # Numeric inference works even across tuple where + dot-string order_by!
        assert [v.payload["meta"]["seq"] for v in w_seq] == [2, 10]

        w_in = await any_client.find_vertices(
            vt, realm=realm, where=[("meta.seq", "in", [1, 11])], order_by=("meta", "seq")
        )
        assert [v.payload["meta"]["seq"] for v in w_in] == [1, 11]

        w_null = await any_client.find_vertices(
            vt, realm=realm, where=[("legal_hold.reason", "is_null", None)]
        )
        assert {v.id for v in w_null} == {v2.id, v3.id, v4.id}

        w_not_null = await any_client.find_vertices(
            vt, realm=realm, where=[(("legal_hold", "reason"), "not_null", None)]
        )
        assert [v.id for v in w_not_null] == [v1.id]

        # 3. order_by + order_by_numeric + cursor pagination on nested paths.
        by_seq_dot = await any_client.find_vertices(
            vt, realm=realm, order_by="meta.seq", order_by_numeric=True
        )
        assert [v.payload["meta"]["seq"] for v in by_seq_dot] == [1, 2, 10, 11]

        by_rank_tup = await any_client.find_vertices(
            vt, realm=realm, order_by=("meta", "rank"), order_by_numeric=True
        )
        assert [v.payload["meta"]["rank"] for v in by_rank_tup] == [1, 2, 3, 10]

        # Keyset pagination on nested numeric field.
        p1 = await any_client.find_vertices(
            vt, realm=realm, order_by=("meta", "seq"), order_by_numeric=True, limit=2
        )
        p2 = await any_client.find_vertices(
            vt,
            realm=realm,
            order_by="meta.seq",
            order_by_numeric=True,
            after_cursor=(p1[-1].payload["meta"]["seq"], p1[-1].id),
            limit=2,
        )
        assert [v.payload["meta"]["seq"] for v in p1] == [1, 2]
        assert [v.payload["meta"]["seq"] for v in p2] == [10, 11]

        # Edges with nested where + order_by_numeric.
        edges_sorted = await any_client.find_edges(
            et, realm=realm, order_by="meta.seq", order_by_numeric=True
        )
        assert [e.id for e in edges_sorted] == [e2.id, e1.id]

        # 4. Verify real PostgreSQL 18 index definitions and EXPLAIN index usage!
        raw = await asyncpg.connect(DSN)
        try:
            idx_defs = {
                r["indexname"]: r["indexdef"]
                for r in await raw.fetch(
                    "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = $1",
                    vt,
                )
            }
            assert "#>>" in idx_defs[idx_hold]
            assert "->> 'legal_hold.held'" not in idx_defs[idx_hold]
            assert "#>>" in idx_defs[idx_lease]
            assert "#>>" in idx_defs[idx_seq]
            assert "::numeric" in idx_defs[idx_seq]
            assert "#>>" in idx_defs[idx_rank]
            assert "#>>" in idx_defs[idx_comp]
            # Single-segment index keeps historical ->> expression!
            assert "->> 'status'" in idx_defs[idx_flat]

            # Add extra rows so planner stats see populated non-NULL nested entries.
            for k in range(20, 40):
                await any_client.add_vertex(
                    vt,
                    realm=realm,
                    payload={
                        "legal_hold": {"held": False},
                        "lease": {"until": f"2027-01-{k - 19:02d}T00:00:00Z"},
                        "meta": {"seq": k, "rank": k},
                    },
                )

            await raw.execute(f'ANALYZE "{vt}"')
            # Verify the nested B-tree indexes are populated (NOT 100% NULL!).
            stat_rows = await raw.fetch(
                "SELECT tablename, null_frac FROM pg_stats WHERE tablename = ANY($1::text[])",
                [idx_hold, idx_lease, idx_seq],
            )
            stats_by_idx = {r["tablename"]: float(r["null_frac"]) for r in stat_rows}
            assert stats_by_idx[idx_seq] == 0.0, stats_by_idx
            assert stats_by_idx[idx_hold] < 0.2, stats_by_idx
            assert stats_by_idx[idx_lease] < 0.2, stats_by_idx
            async with raw.transaction():
                await raw.execute("SET LOCAL enable_seqscan = off")
                plan_eq = "\n".join(
                    r["QUERY PLAN"]
                    for r in await raw.fetch(
                        f'EXPLAIN SELECT t.id FROM "{vt}" t '
                        "WHERE t.realm = $1 AND (t.payload #>> ARRAY['legal_hold', 'held']) = $2",
                        realm,
                        "true",
                    )
                )
                assert idx_hold in plan_eq or idx_comp in plan_eq, plan_eq
                assert "{legal_hold,held}" in plan_eq, plan_eq

                plan_where = "\n".join(
                    r["QUERY PLAN"]
                    for r in await raw.fetch(
                        f'EXPLAIN SELECT t.id FROM "{vt}" t '
                        "WHERE t.realm = $1 AND (t.payload #>> ARRAY['lease', 'until']) >= $2",
                        realm,
                        "2026-03-01T00:00:00Z",
                    )
                )
                assert (idx_lease in plan_where or idx_comp in plan_where), plan_where
                assert "{lease,until}" in plan_where, plan_where

                await raw.execute("SET LOCAL enable_sort = off")
                plan_ord = "\n".join(
                    r["QUERY PLAN"]
                    for r in await raw.fetch(
                        f'EXPLAIN SELECT t.id FROM "{vt}" t '
                        "WHERE t.realm = $1 "
                        "ORDER BY ((t.payload #>> ARRAY['meta', 'seq'])::numeric) ASC, t.id ASC",
                        realm,
                    )
                )
                assert idx_seq in plan_ord, plan_ord
        finally:
            await raw.close()

        # delete_vertices with nested where path.
        deleted = await any_client.delete_vertices(
            vt, realm=realm, where=[("legal_hold.held", "=", True)]
        )
        assert deleted == 2

    @pytest.mark.asyncio
    async def test_nested_path_validation_rejects_malformed_and_injection(
        self, any_client, clean_realm, tracked_tables
    ):
        realm = clean_realm
        vt = f"nest_val_{uuid.uuid4().hex[:8]}"
        tracked_tables.append(vt)
        await any_client.create_vertex_table(
            vt, realm=realm, temporal_keys=(), history=False, audited=False
        )

        bad_paths = [
            "",
            ".leading",
            "trailing.",
            "double..dot",
            "a.b'); DROP TABLE x; --",
            (),
            ("a", ""),
            ("a", "b.c"),
            ("a", "b' OR '1'='1"),
            ("a", 123),
        ]
        for bad in bad_paths:
            with pytest.raises(ValueError):
                await any_client.find_vertices(vt, realm=realm, where=[(bad, "=", "x")])
            with pytest.raises(ValueError):
                await any_client.find_vertices(vt, realm=realm, order_by=bad)
            if isinstance(bad, (str, tuple)):
                with pytest.raises(ValueError):
                    await any_client.find_vertices(vt, realm=realm, eq_filters={bad: "x"})

        for bad_idx in (
            ".leading",
            "trailing.",
            "double..dot",
            "a.b'); DROP TABLE x; --",
            [("a", "b'); DROP TABLE x; --")],
            [("a", "")],
            [()],
        ):
            with pytest.raises(ValueError):
                await any_client.create_payload_index(vt, realm, bad_idx)


# ------------------------------------------------------------------ Issue #13


@requires_pg
class TestIssue13UnsetKeys:
    @pytest.mark.asyncio
    async def test_update_vertex_unset_keys_atomic_and_sibling_safe(
        self, any_client, clean_realm, tracked_tables
    ):
        realm = clean_realm
        vt = f"unset_upd_{uuid.uuid4().hex[:8]}"
        tracked_tables.append(vt)
        await any_client.create_vertex_table(
            vt, realm=realm, temporal_keys=(), history=False, audited=True
        )

        v = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={
                "counsel_cfg": "v1",
                "suspension": {"reason": "pending"},
                "watchdog_ts": "2026-01-01",
                "audit_stamp": "worker-1",
            },
        )

        # Simulate a concurrent worker adding a sibling key before our update.
        worker_v = await any_client.update_vertex(
            vt, realm, v.id, payload={"run_ids": ["r1", "r2"]}
        )
        assert worker_v is not None

        # Unset suspension + watchdog_ts while merging counsel_cfg="v2":
        # sibling keys (audit_stamp, run_ids) written by other workers MUST survive.
        updated = await any_client.update_vertex(
            vt,
            realm,
            v.id,
            payload={"counsel_cfg": "v2"},
            unset_keys=["suspension", "watchdog_ts"],
            expected_updated_at=worker_v.updated_at,
        )
        assert updated is not None
        assert updated.updated_at > worker_v.updated_at
        assert updated.payload == {
            "counsel_cfg": "v2",
            "audit_stamp": "worker-1",
            "run_ids": ["r1", "r2"],
        }

        # Unset-only with payload=None and payload={} (including missing key no-op).
        u2 = await any_client.update_vertex(
            vt, realm, v.id, payload=None, unset_keys=["audit_stamp", "does_not_exist"]
        )
        assert u2 is not None
        assert u2.payload == {"counsel_cfg": "v2", "run_ids": ["r1", "r2"]}

        u3 = await any_client.update_vertex(
            vt, realm, v.id, payload={}, unset_keys=["run_ids"]
        )
        assert u3 is not None
        assert u3.payload == {"counsel_cfg": "v2"}

        # Overlap: key in both unset_keys and payload takes new value from payload.
        u4 = await any_client.update_vertex(
            vt,
            realm,
            v.id,
            payload={"counsel_cfg": "v3", "extra": True},
            unset_keys=["counsel_cfg"],
        )
        assert u4 is not None
        assert u4.payload == {"counsel_cfg": "v3", "extra": True}

        # Stale expected_updated_at raises ConcurrentModificationError.
        with pytest.raises(ConcurrentModificationError):
            await any_client.update_vertex(
                vt,
                realm,
                v.id,
                unset_keys=["extra"],
                expected_updated_at=worker_v.updated_at,
            )

        # Missing vertex returns None.
        missing = await any_client.update_vertex(
            vt, realm, 999999999, unset_keys=["extra"]
        )
        assert missing is None

        # Verify persisted state via fresh read.
        fresh = await any_client.get_vertex(vt, realm, v.id)
        assert fresh is not None
        assert fresh.payload == {"counsel_cfg": "v3", "extra": True}

    @pytest.mark.asyncio
    async def test_upsert_vertex_and_edge_unset_keys(
        self, any_client, clean_realm, has_pgvector, tracked_tables
    ):
        realm = clean_realm
        vt = f"unset_ups_{uuid.uuid4().hex[:8]}"
        et = f"unset_edge_{uuid.uuid4().hex[:8]}"
        tracked_tables.extend([vt, et])
        v_kwargs = {"vector_dim": 3} if has_pgvector else {}
        await any_client.create_vertex_table(
            vt, realm=realm, temporal_keys=(), history=False, audited=False, **v_kwargs
        )
        await any_client.create_edge_table(
            et,
            from_vertex_table=vt,
            to_vertex_table=vt,
            realm=realm,
            temporal_keys=(),
            history=False,
            audited=False,
            **v_kwargs,
        )

        # Insert path with unset_keys on a brand-new vertex ID.
        v_new = await any_client.upsert_vertex(
            vt,
            realm,
            vertex_id=100,
            payload={"keep": "yes", "drop_me": "temp", "sibling": "worker"},
            unset_keys=["absent_key"],
        )
        assert v_new.payload == {"keep": "yes", "drop_me": "temp", "sibling": "worker"}

        # Conflict path: atomically drop "drop_me" and update "keep", keeping "sibling".
        v_upd = await any_client.upsert_vertex(
            vt,
            realm,
            vertex_id=v_new.id,
            payload={"keep": "updated"},
            unset_keys=["drop_me"],
            expected_updated_at=v_new.updated_at,
        )
        assert v_upd.payload == {"keep": "updated", "sibling": "worker"}

        # Exercise embedding + unset_keys + expected_updated_at branch if pgvector available.
        if has_pgvector:
            v_emb = await any_client.upsert_vertex(
                vt,
                realm,
                vertex_id=v_new.id,
                payload={"keep": "with_vec"},
                embedding=[0.1, 0.2, 0.3],
                unset_keys=["sibling"],
                expected_updated_at=v_upd.updated_at,
            )
            assert v_emb.payload == {"keep": "with_vec"}
            assert v_emb.embedding == pytest.approx([0.1, 0.2, 0.3])

        # Edge upsert with unset_keys (insert + conflict).
        v2 = await any_client.add_vertex(vt, realm=realm, payload={"x": 1})
        e_new = await any_client.upsert_edge(
            et,
            realm,
            from_id=v_new.id,
            to_id=v2.id,
            relation_type="rel",
            edge_id=200,
            payload={"weight": 1, "stale": True, "sibling": "keep"},
            unset_keys=["nonexistent"],
        )
        assert e_new.payload == {"weight": 1, "stale": True, "sibling": "keep"}

        e_upd = await any_client.upsert_edge(
            et,
            realm,
            from_id=v_new.id,
            to_id=v2.id,
            relation_type="rel",
            edge_id=e_new.id,
            payload={"weight": 2},
            unset_keys=["stale"],
            embedding=[0.4, 0.5, 0.6] if has_pgvector else None,
        )
        assert e_upd.payload == {"weight": 2, "sibling": "keep"}

    @pytest.mark.asyncio
    async def test_unset_keys_validation_and_backward_compat_sql(
        self, any_client, pg_client, clean_realm, tracked_tables
    ):
        realm = clean_realm
        vt = f"unset_val_{uuid.uuid4().hex[:8]}"
        et = f"unset_vale_{uuid.uuid4().hex[:8]}"
        tracked_tables.extend([vt, et])
        await any_client.create_vertex_table(
            vt, realm=realm, temporal_keys=(), history=False, audited=False
        )
        await any_client.create_edge_table(
            et,
            from_vertex_table=vt,
            to_vertex_table=vt,
            realm=realm,
            temporal_keys=(),
            history=False,
            audited=False,
        )
        v = await any_client.add_vertex(vt, realm=realm, payload={"a": 1, "b": 2})

        # replace=True + non-empty unset_keys raises ValueError everywhere.
        with pytest.raises(ValueError, match="replace=True"):
            await any_client.update_vertex(
                vt, realm, v.id, payload={"a": 2}, replace=True, unset_keys=["b"]
            )
        with pytest.raises(ValueError, match="replace=True"):
            await any_client.upsert_vertex(
                vt, realm, v.id, payload={"a": 2}, replace=True, unset_keys=["b"]
            )
        with pytest.raises(ValueError, match="replace=True"):
            await any_client.upsert_edge(
                et,
                realm,
                from_id=v.id,
                to_id=v.id,
                relation_type="r",
                payload={"a": 2},
                replace=True,
                unset_keys=["b"],
            )

        # replace=True + empty unset_keys=[] is allowed.
        replaced = await any_client.update_vertex(
            vt, realm, v.id, payload={"only": 1}, replace=True, unset_keys=[]
        )
        assert replaced is not None
        assert replaced.payload == {"only": 1}

        # Bare string and invalid keys rejected before SQL.
        for bad in ("a", ["bad key!"], ["x'); DROP TABLE x; --"], [""], [123]):
            with pytest.raises(ValueError):
                await any_client.update_vertex(vt, realm, v.id, unset_keys=bad)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                await any_client.upsert_vertex(vt, realm, v.id, unset_keys=bad)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                await any_client.upsert_edge(
                    et, realm, from_id=v.id, to_id=v.id, relation_type="r", unset_keys=bad  # type: ignore[arg-type]
                )

        # Verify unset_keys=None preserves 100% existing SQL shape.
        raw_conn = await asyncpg.connect(DSN)
        try:
            rec = RecordingConnection(raw_conn)
            c_rec = AsyncPostGraph(rec)
            await c_rec.update_vertex(vt, realm, v.id, payload={"z": 9})
            upd_sql = [q for q in rec.queries if q.startswith("UPDATE ")][-1]
            assert "SET payload = payload || $3::jsonb" in upd_sql
            assert "text[]" not in upd_sql

            rec.queries.clear()
            await c_rec.upsert_vertex(vt, realm, v.id, payload={"z": 10})
            ups_sql = [q for q in rec.queries if q.startswith("INSERT INTO ")][-1]
            assert f'payload = "{vt}".payload || EXCLUDED.payload' in ups_sql
            assert "text[]" not in ups_sql
        finally:
            await raw_conn.close()
