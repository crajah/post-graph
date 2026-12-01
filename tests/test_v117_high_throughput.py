"""Comprehensive test suite for post-graph 1.17.0 (Issue #7).

Covers all 9 capabilities consistently across both ``AsyncPostGraph`` and
``SQLAlchemyPostGraph`` (shared-schema and ``schema_per_realm=True``):

1. Multi-space batched reads (``spaces=``) across all vertex, edge, search, and
   watermark surfaces + plain non-default ``t.space = $N`` predicate + ``reading()``
   read-only session context manager (including outer-TX reuse & poison-on-exit).
2. ``table_watermarks()`` single-query ``UNION ALL`` digest (zero payload reads,
   honors ``FORCE RLS``).
3. ``get_vertices_by_ids()`` & ``get_edges_by_ids()`` single-query ``id = ANY(...)``.
4. Zero ``jsonb_each`` projection + nested dot-path ``payload_fields`` &
   ``exclude_payload_fields`` with PG 17+ ``JSON_TABLE`` AND PG 16 direct fallback
   verified byte-for-byte identical across edge cases.
5. Keyset / cursor pagination (``after_cursor`` / ``before_cursor``) across ASC/DESC,
   ties, numeric/text ``order_by``, ``order_by_column``, and default ``id`` order.
6. ``raw_payload=True`` UTF-8 JSON ``bytes`` passthrough across all read surfaces.
7. Optional ``temporal_keys=()`` and ``history=False`` on ``create_vertex_table`` /
   ``create_edge_table`` (including clean ``TableNotFoundError`` on ``*_data`` calls).
8. Outgoing edge index ``idx_{table}_from (realm, from_id)`` alongside ``idx_{table}_to``.
9. B-tree-aligned ``eq_filters`` (verified via ``EXPLAIN`` against ``create_payload_index``)
   and configurable ``gin_opclass`` (``"jsonb_ops"``, ``"jsonb_path_ops"``, ``None``).
"""

import json
import uuid
from pathlib import Path

import asyncpg
import pytest
from conftest import DSN, RecordingConnection, drop_role, grant_role

from post_graph import (
    ABSENT,
    JSON_NULL,
    RESERVED_SPACE_ALL,
    AsyncPostGraph,
    PostGraphError,
    ReservedSpaceError,
    TableNotFoundError,
    TableWatermark,
)


@pytest.fixture(params=["asyncpg", "sqlalchemy"])
def any_client(request, pg_client, sa_client):
    """Run each test identically against both AsyncPostGraph and SQLAlchemyPostGraph."""
    return pg_client if request.param == "asyncpg" else sa_client


class TestStaticSqlGuards:
    """Static source checks: zero ``jsonb_each(`` or redundant ``default`` OR predicates."""

    def test_no_jsonb_each_projection_in_source(self):
        pkg_dir = Path(__file__).resolve().parent.parent / "post_graph"
        for py_file in sorted(pkg_dir.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            assert "jsonb_each(" not in src, f"Found jsonb_each( in {py_file.name}"
            assert "= 'default' AND" not in src, (
                f"Found legacy redundant default space OR predicate in {py_file.name}"
            )


class TestMultiSpaceAndPlainSpacePredicate:
    """Multi-space ``spaces=`` batching, 0-SQL empty short-circuit, and plain non-default predicate."""

    @pytest.mark.asyncio
    async def test_multi_space_reads_and_searches(self, any_client, clean_realm, has_pgvector):
        realm = clean_realm
        vt = f"msv_{uuid.uuid4().hex[:8]}"
        et = f"mse_{uuid.uuid4().hex[:8]}"
        await any_client.create_vertex_table(
            vt,
            realm=realm,
            vector_dim=4 if has_pgvector else None,
            temporal_keys=(),
            audited=False,
        )
        await any_client.create_edge_table(
            et,
            from_vertex_table=vt,
            to_vertex_table=vt,
            realm=realm,
            vector_dim=4 if has_pgvector else None,
            temporal_keys=(),
            audited=False,
        )

        v_def = await any_client.add_vertex(
            vt,
            realm=realm,
            space="default",
            payload={"tag": "shared", "body": "verdict alpha"},
            embedding=[1.0, 0.0, 0.0, 0.0] if has_pgvector else None,
        )
        v_a = await any_client.add_vertex(
            vt,
            realm=realm,
            space="case:a",
            payload={"tag": "shared", "body": "verdict beta"},
            embedding=[0.9, 0.1, 0.0, 0.0] if has_pgvector else None,
        )
        v_b = await any_client.add_vertex(
            vt,
            realm=realm,
            space="case:b",
            payload={"tag": "shared", "body": "verdict gamma"},
            embedding=[0.8, 0.2, 0.0, 0.0] if has_pgvector else None,
        )
        v_c = await any_client.add_vertex(
            vt,
            realm=realm,
            space="case:c",
            payload={"tag": "shared", "body": "verdict delta"},
            embedding=[0.7, 0.3, 0.0, 0.0] if has_pgvector else None,
        )

        e_a = await any_client.add_edge(
            et,
            realm=realm,
            from_id=v_a.id,
            to_id=v_b.id,
            relation_type="cites",
            space="case:a",
            payload={"note": "evidence alpha"},
            embedding=[1.0, 0.0, 0.0, 0.0] if has_pgvector else None,
        )
        e_b = await any_client.add_edge(
            et,
            realm=realm,
            from_id=v_b.id,
            to_id=v_c.id,
            relation_type="cites",
            space="case:b",
            payload={"note": "evidence beta"},
            embedding=[0.9, 0.1, 0.0, 0.0] if has_pgvector else None,
        )
        await any_client.add_edge(
            et,
            realm=realm,
            from_id=v_c.id,
            to_id=v_def.id,
            relation_type="cites",
            space="case:c",
            payload={"note": "evidence gamma"},
            embedding=[0.8, 0.2, 0.0, 0.0] if has_pgvector else None,
        )

        # Vertices: get_vertices, find_vertices, count_vertices, newest_vertex, multi_realm
        got = await any_client.get_vertices(vt, realm, spaces=["case:a", "case:b"])
        assert [v.id for v in got] == [v_a.id, v_b.id]

        found = await any_client.find_vertices(
            vt, realm, filters={"tag": "shared"}, spaces=["default", "case:b"]
        )
        assert [v.id for v in found] == [v_def.id, v_b.id]

        cnt = await any_client.count_vertices(vt, realm, spaces=["case:a", "case:c"])
        assert cnt == 2

        newest = await any_client.newest_vertex(vt, realm, spaces=["case:a", "case:b"])
        assert newest is not None and newest.id == v_b.id

        mr = await any_client.get_vertices_multi_realm(vt, [realm], spaces=["case:b", "case:c"])
        assert [v.id for v in mr] == [v_b.id, v_c.id]

        # Edges: get_edges, find_edges, count_edges, multi_realm
        got_e = await any_client.get_edges(et, realm, spaces=["case:a", "case:b"])
        assert [e.id for e in got_e] == [e_a.id, e_b.id]

        found_e = await any_client.find_edges(et, realm, spaces=["case:a", "case:b"])
        assert [e.id for e in found_e] == [e_a.id, e_b.id]

        assert await any_client.count_edges(et, realm, spaces=["case:a", "case:b"]) == 2
        mr_e = await any_client.get_edges_multi_realm(et, [realm], spaces=["case:a", "case:b"])
        assert [e.id for e in mr_e] == [e_a.id, e_b.id]

        # Full-text search across spaces
        ft_v = await any_client.fulltext_search_vertices(
            vt, realm, "verdict", fields=["body"], spaces=["case:a", "case:c"]
        )
        assert {v.id for v in ft_v} == {v_a.id, v_c.id}
        ft_e = await any_client.fulltext_search_edges(
            et, realm, "evidence", fields=["note"], spaces=["case:a", "case:b"]
        )
        assert {e.id for e in ft_e} == {e_a.id, e_b.id}

        # Vector search across spaces
        if has_pgvector:
            vs_v = await any_client.vector_search(
                vt, realm, [1.0, 0.0, 0.0, 0.0], top_k=10, spaces=["case:a", "case:c"]
            )
            assert {v.id for v, _ in vs_v} == {v_a.id, v_c.id}
            vs_e = await any_client.vector_search_edges(
                et, realm, [1.0, 0.0, 0.0, 0.0], top_k=10, spaces=["case:a", "case:b"]
            )
            assert {e.id for e, _ in vs_e} == {e_a.id, e_b.id}

        # Validation errors: mutually exclusive, bare string, reserved __all__
        with pytest.raises(PostGraphError):
            await any_client.find_vertices(vt, realm, space="case:a", spaces=["case:b"])
        with pytest.raises(PostGraphError):
            await any_client.get_vertices(vt, realm, spaces="case:a")  # type: ignore[arg-type]
        with pytest.raises(ReservedSpaceError):
            await any_client.get_vertices(vt, realm, spaces=[RESERVED_SPACE_ALL])

        # Empty spaces=[] returns empty/0 cleanly
        assert await any_client.get_vertices(vt, realm, spaces=[]) == []
        assert await any_client.find_vertices(vt, realm, spaces=[]) == []
        assert await any_client.count_vertices(vt, realm, spaces=[]) == 0
        assert await any_client.count_edges(et, realm, spaces=[]) == 0
        assert await any_client.newest_vertex(vt, realm, spaces=[]) is None
        assert await any_client.get_edges(et, realm, spaces=[]) == []
        assert await any_client.find_edges(et, realm, spaces=[]) == []

    @pytest.mark.asyncio
    async def test_recorded_sql_plain_space_and_zero_sql_empty_spaces(self, clean_realm):
        realm = clean_realm
        vt = f"sqlsp_{uuid.uuid4().hex[:8]}"
        raw = await asyncpg.connect(DSN)
        try:
            rec = RecordingConnection(raw)
            client = AsyncPostGraph(connection_or_pool=rec)
            await client.create_vertex_table(vt, realm=realm, temporal_keys=(), audited=False)
            await client.add_vertex(vt, realm=realm, space="case:42", payload={"k": 1})
            await client.get_vertices(vt, realm, space="case:42", include_embedding=False)

            rec.queries.clear()
            rows = await client.find_vertices(
                vt, realm, space="case:42", include_embedding=False
            )
            assert len(rows) == 1
            assert len(rec.queries) == 1
            q_single = rec.queries[0]
            assert "t.space = $2" in q_single
            assert "IS NULL" not in q_single

            rec.queries.clear()
            rows_many = await client.find_vertices(
                vt, realm, spaces=["case:42", "case:99"], include_embedding=False
            )
            assert len(rows_many) == 1
            assert "t.space = ANY($2::text[])" in rec.queries[0]
            assert "IS NULL" not in rec.queries[0]

            rec.queries.clear()
            assert await client.find_vertices(vt, realm, spaces=[]) == []
            assert await client.count_vertices(vt, realm, spaces=[]) == 0
            assert await client.get_vertices_by_ids(vt, realm, []) == []
            wms = await client.table_watermarks([vt], realm, spaces=[])
            assert wms[vt] == TableWatermark(row_count=0, max_id=None, max_updated_at=None)
            assert rec.queries == []
        finally:
            await raw.close()


class TestReadingContextManager:
    """``reading()`` single-connection read-only session on both clients."""

    @pytest.mark.asyncio
    async def test_reading_single_tx_readonly_and_poison_on_exit(self, any_client, clean_realm):
        realm = clean_realm
        vt = f"ro_{uuid.uuid4().hex[:8]}"
        await any_client.create_vertex_table(vt, realm=realm, temporal_keys=(), audited=False)
        v1 = await any_client.add_vertex(vt, realm=realm, space="s1", payload={"n": 1})
        v2 = await any_client.add_vertex(vt, realm=realm, space="s2", payload={"n": 2})

        async with any_client.reading(idle_in_transaction_timeout_ms=5000) as ro:
            all_rows = await ro.get_vertices(vt, realm, include_embedding=False)
            assert [v.id for v in all_rows] == [v1.id, v2.id]
            by_ids = await ro.get_vertices_by_ids(vt, realm, [v2.id], include_embedding=False)
            assert [v.id for v in by_ids] == [v2.id]
            wms = await ro.table_watermarks([vt], realm)
            assert wms[vt].row_count == 2

            # Writes inside a standalone READ ONLY reading() block must be rejected by Postgres.
            with pytest.raises(Exception):
                await ro.add_vertex(vt, realm=realm, payload={"n": 3})

        # Yielded client is poisoned after exit.
        with pytest.raises(PostGraphError):
            await ro.get_vertices(vt, realm)

    @pytest.mark.asyncio
    async def test_reading_inside_outer_transaction_reuses_tx(self, any_client, clean_realm):
        realm = clean_realm
        vt = f"rotx_{uuid.uuid4().hex[:8]}"
        await any_client.create_vertex_table(vt, realm=realm, temporal_keys=(), audited=False)

        # Mirrors RoleAssumingPool / transaction() where conn is already inside an outer TX.
        async with any_client.transaction(user_id="tester") as tx_client:
            v1 = await tx_client.add_vertex(vt, realm=realm, payload={"n": 10})
            async with tx_client.reading() as ro:
                got = await ro.get_vertex(vt, realm, v1.id, include_embedding=False)
                assert got is not None and got.payload == {"n": 10}
            # Outer transaction still commits cleanly.
            v2 = await tx_client.add_vertex(vt, realm=realm, payload={"n": 20})
            assert v2.id != v1.id

        assert await any_client.count_vertices(vt, realm) == 2

    @pytest.mark.asyncio
    async def test_reading_validation_rejects_bad_timeout(self, any_client):
        for bad in (0, -100, True):
            with pytest.raises(ValueError):
                async with any_client.reading(idle_in_transaction_timeout_ms=bad):
                    pass


class TestTableWatermarks:
    """Single-query ``table_watermarks()`` across multiple tables, spaces, and FORCE RLS."""

    @pytest.mark.asyncio
    async def test_watermarks_multi_table_and_single_query(self, any_client, clean_realm):
        realm = clean_realm
        t1 = f"wm1_{uuid.uuid4().hex[:8]}"
        t2 = f"wm2_{uuid.uuid4().hex[:8]}"
        t3 = f"wm3_{uuid.uuid4().hex[:8]}"
        for t in (t1, t2, t3):
            await any_client.create_vertex_table(
                t, realm=realm, temporal_keys=(), history=False, audited=False
            )

        v1 = await any_client.add_vertex(t1, realm=realm, space="case:1", payload={"x": 1})
        v2 = await any_client.add_vertex(t1, realm=realm, space="case:2", payload={"x": 2})
        v3 = await any_client.add_vertex(t2, realm=realm, space="case:1", payload={"x": 3})

        wms = await any_client.table_watermarks([t1, t2, t3], realm)
        assert list(wms.keys()) == [t1, t2, t3]
        assert wms[t1].row_count == 2
        assert wms[t1].max_id == int(v2.id)
        assert wms[t1].max_updated_at is not None
        assert wms[t2].row_count == 1
        assert wms[t2].max_id == int(v3.id)
        assert wms[t3] == TableWatermark(row_count=0, max_id=None, max_updated_at=None)
        assert wms[t1].to_dict()["row_count"] == 2

        # Space-scoped & multi-space watermarks
        wm_c1 = await any_client.table_watermarks([t1, t2, t3], realm, space="case:1")
        assert wm_c1[t1].row_count == 1 and wm_c1[t1].max_id == int(v1.id)
        assert wm_c1[t2].row_count == 1
        assert wm_c1[t3].row_count == 0

        wm_multi = await any_client.table_watermarks(
            [t1, t2], realm, spaces=["case:1", "case:2"]
        )
        assert wm_multi[t1].row_count == 2
        assert wm_multi[t2].row_count == 1

        # Missing table raises TableNotFoundError
        with pytest.raises(TableNotFoundError):
            await any_client.table_watermarks([t1, "nonexistent_wm_tbl"], realm)

        # Bare string rejected
        with pytest.raises(PostGraphError):
            await any_client.table_watermarks(t1, realm)  # type: ignore[arg-type]

        # Empty table list returns {}
        assert await any_client.table_watermarks([], realm) == {}

    @pytest.mark.asyncio
    async def test_watermarks_single_sql_and_rls(self, pg_client, clean_realm):
        realm = clean_realm
        t1 = f"wmrls1_{uuid.uuid4().hex[:8]}"
        t2 = f"wmrls2_{uuid.uuid4().hex[:8]}"
        await pg_client.create_vertex_table(
            t1, realm=realm, temporal_keys=(), history=False, audited=False
        )
        await pg_client.create_vertex_table(
            t2, realm=realm, temporal_keys=(), history=False, audited=False
        )
        v_vis = await pg_client.add_vertex(t1, realm=realm, space="visible", payload={"a": 1})
        await pg_client.add_vertex(t1, realm=realm, space="hidden", payload={"a": 2})
        await pg_client.add_vertex(t2, realm=realm, space="hidden", payload={"a": 3})

        # Verify single UNION ALL SQL with zero payload column reference
        raw = await asyncpg.connect(DSN)
        try:
            rec = RecordingConnection(raw)
            client = AsyncPostGraph(connection_or_pool=rec)
            wms = await client.table_watermarks([t1, t2], realm, space="visible")
            assert len(rec.queries) == 1
            sql = rec.queries[0]
            assert "UNION ALL" in sql
            assert "payload" not in sql.lower()
            assert wms[t1].row_count == 1 and wms[t1].max_id == int(v_vis.id)
            assert wms[t2].row_count == 0
        finally:
            await raw.close()

        # Verify FORCE RLS hides rows from restricted role
        role = f"rls_wm_{uuid.uuid4().hex[:8]}"
        await grant_role(
            pg_client,
            role,
            [f'GRANT SELECT ON "{t}" TO "{role}"' for t in (t1, t2)],
        )
        try:
            for t in (t1, t2):
                await pg_client.execute(f'ALTER TABLE "{t}" ENABLE ROW LEVEL SECURITY')
                await pg_client.execute(f'ALTER TABLE "{t}" FORCE ROW LEVEL SECURITY')
                await pg_client.execute(
                    f"""CREATE POLICY "p_{t}" ON "{t}"
                        FOR SELECT TO "{role}"
                        USING (space = 'visible')"""
                )
            conn = await asyncpg.connect(DSN)
            try:
                async with conn.transaction():
                    await conn.execute(f'SET LOCAL ROLE "{role}"')
                    rls_client = AsyncPostGraph(connection_or_pool=conn)
                    wms_rls = await rls_client.table_watermarks([t1, t2], realm)
                    assert wms_rls[t1].row_count == 1
                    assert wms_rls[t1].max_id == int(v_vis.id)
                    assert wms_rls[t2].row_count == 0
                    assert wms_rls[t2].max_id is None
            finally:
                await conn.close()
        finally:
            await drop_role(pg_client, role)


class TestBatchGetByIds:
    """``get_vertices_by_ids()`` & ``get_edges_by_ids()`` across both clients."""

    @pytest.mark.asyncio
    async def test_get_vertices_and_edges_by_ids(self, any_client, clean_realm, has_pgvector):
        realm = clean_realm
        vt = f"bidv_{uuid.uuid4().hex[:8]}"
        et = f"bide_{uuid.uuid4().hex[:8]}"
        await any_client.create_vertex_table(
            vt,
            realm=realm,
            vector_dim=4 if has_pgvector else None,
            temporal_keys=(),
            audited=False,
        )
        await any_client.create_edge_table(
            et,
            from_vertex_table=vt,
            to_vertex_table=vt,
            realm=realm,
            vector_dim=4 if has_pgvector else None,
            temporal_keys=(),
            audited=False,
        )
        v1 = await any_client.add_vertex(
            vt,
            realm=realm,
            space="s1",
            payload={"name": "one", "extra": "big"},
            embedding=[1.0, 0.0, 0.0, 0.0] if has_pgvector else None,
        )
        v2 = await any_client.add_vertex(
            vt,
            realm=realm,
            space="s2",
            payload={"name": "two", "extra": "big"},
            embedding=[0.0, 1.0, 0.0, 0.0] if has_pgvector else None,
        )
        v3 = await any_client.add_vertex(
            vt,
            realm=realm,
            space="s3",
            payload={"name": "three", "extra": "big"},
            embedding=[0.0, 0.0, 1.0, 0.0] if has_pgvector else None,
        )

        # Accepts int, str, FQID, duplicates, missing IDs; ordered by id ASC
        res = await any_client.get_vertices_by_ids(
            vt,
            realm,
            [v3.fqid, int(v1.id), v1.id, "999999"],
            payload_fields=["name"],
            include_embedding=False,
        )
        assert [v.id for v in res] == [v1.id, v3.id]
        assert [v.payload for v in res] == [{"name": "one"}, {"name": "three"}]
        assert all(v.embedding is None for v in res)

        # Space filter & spaces filter & raw_payload
        res_s = await any_client.get_vertices_by_ids(
            vt, realm, [v1.id, v2.id, v3.id], spaces=["s1", "s3"], raw_payload=True
        )
        assert [v.id for v in res_s] == [v1.id, v3.id]
        assert isinstance(res_s[0].payload, bytes)
        assert json.loads(res_s[0].payload) == {"name": "one", "extra": "big"}

        # Edges by IDs
        e1 = await any_client.add_edge(
            et, realm=realm, from_id=v1.id, to_id=v2.id, relation_type="r1", space="s1", payload={"w": 1}
        )
        e2 = await any_client.add_edge(
            et, realm=realm, from_id=v2.id, to_id=v3.id, relation_type="r2", space="s2", payload={"w": 2}
        )
        got_e = await any_client.get_edges_by_ids(
            et, realm, [e2.fqid, int(e1.id)], relation_type="r1", payload_fields=["w"]
        )
        assert [e.id for e in got_e] == [e1.id]
        assert got_e[0].payload == {"w": 1}

        assert await any_client.get_vertices_by_ids(vt, realm, []) == []
        assert await any_client.get_edges_by_ids(et, realm, []) == []


class TestNestedAndFastProjection:
    """Fast direct / ``JSON_TABLE`` projection (zero ``jsonb_each``) + nested dot-paths."""

    @pytest.mark.asyncio
    async def test_nested_projection_jt_and_direct_parity(
        self, any_client, clean_realm, pg_client
    ):
        realm = clean_realm
        vt = f"nproj_{uuid.uuid4().hex[:8]}"
        await any_client.create_vertex_table(
            vt, realm=realm, temporal_keys=(), history=False, audited=False
        )

        # Six rich edge-case payloads
        v_normal = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={
                "identity": {"display_name": "Elena", "seat": 3, "secret": "drop"},
                "verdict": {"outcome": "guilty", "note": None, "deep": {"a": 1, "b": 2}},
                "persona": {"age_bracket": "30-39", "traits": ["calm", "analytical"]},
                "score": 0,
                "flag": False,
                "explicit_null": None,
                "blob": "X" * 4096,
            },
        )
        v_non_obj = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={"identity": "string_not_object", "verdict": [1, 2, 3]},
        )
        v_arr_objs = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={"identity": [{"display_name": "SneakyLaxMode"}]},
        )
        v_empty = await any_client.add_vertex(vt, realm=realm, payload={})

        fields = [
            "identity.display_name",
            "identity.seat",
            "verdict.outcome",
            "verdict.note",
            "verdict.missing",
            "verdict.deep.a",
            "persona.age_bracket",
            "score",
            "flag",
            "explicit_null",
            "nonexistent.nested.path",
        ]

        expected = {
            v_normal.id: {
                "identity": {"display_name": "Elena", "seat": 3},
                "verdict": {"outcome": "guilty", "note": None, "deep": {"a": 1}},
                "persona": {"age_bracket": "30-39"},
                "score": 0,
                "flag": False,
                "explicit_null": None,
            },
            v_non_obj.id: {},
            v_arr_objs.id: {},  # strict JSONPath MUST NOT unwrap arrays!
            v_empty.id: {},
        }

        # Verify auto-detection first, then test all paths supported by this PG server
        # (PG 17+ exercises BOTH JSON_TABLE and forced PG 16 direct fallback for exact parity;
        # PG 16 exercises the direct fallback and asserts auto-detection chose False).
        server_ver_num = int(
            (await pg_client.fetchrow("SHOW server_version_num"))["server_version_num"]
        )
        modes = (True, False) if server_ver_num >= 170000 else (False,)

        orig_flag = getattr(any_client, "_pg_supports_json_table", None)
        try:
            any_client._pg_supports_json_table = None
            auto_rows = await any_client.find_vertices(
                vt, realm, payload_fields=fields, include_embedding=False
            )
            assert {v.id: v.payload for v in auto_rows} == expected
            assert any_client._pg_supports_json_table is (server_ver_num >= 170000)

            for supports_jt in modes:
                any_client._pg_supports_json_table = supports_jt
                rows = await any_client.find_vertices(
                    vt, realm, payload_fields=fields, include_embedding=False
                )
                actual = {v.id: v.payload for v in rows}
                assert actual == expected, f"Mismatch for supports_jt={supports_jt}: {actual}"

                # Parent subsumes child regardless of order
                for overlap in (
                    ["identity", "identity.seat"],
                    ["identity.seat", "identity"],
                ):
                    one = await any_client.get_vertex(
                        vt, realm, v_normal.id, payload_fields=overlap, include_embedding=False
                    )
                    assert one is not None
                    assert one.payload == {
                        "identity": {"display_name": "Elena", "seat": 3, "secret": "drop"}
                    }

                # Nested exclude_payload_fields (top-level + dot-path combined)
                exc_row = await any_client.get_vertex(
                    vt,
                    realm,
                    v_normal.id,
                    exclude_payload_fields=["blob", "identity.secret", "persona.traits", "verdict.deep.b"],
                    include_embedding=False,
                )
                assert exc_row is not None
                assert "blob" not in exc_row.payload
                assert exc_row.payload["identity"] == {"display_name": "Elena", "seat": 3}
                assert exc_row.payload["persona"] == {"age_bracket": "30-39"}
                assert exc_row.payload["verdict"]["deep"] == {"a": 1}
        finally:
            any_client._pg_supports_json_table = orig_flag

        # Invalid dot-paths fail fast
        for bad in (".a", "a.", "a..b", "a.b;DROP TABLE x"):
            with pytest.raises(ValueError, match="Invalid payload key"):
                await any_client.find_vertices(vt, realm, payload_fields=[bad])

    @pytest.mark.asyncio
    async def test_recorded_sql_uses_zero_jsonb_each_and_uses_json_table_on_pg17_plus(
        self, clean_realm
    ):
        realm = clean_realm
        vt = f"jt_sql_{uuid.uuid4().hex[:8]}"
        raw = await asyncpg.connect(DSN)
        try:
            rec = RecordingConnection(raw)
            client = AsyncPostGraph(connection_or_pool=rec)
            await client.create_vertex_table(
                vt, realm=realm, temporal_keys=(), history=False, audited=False
            )
            await client.add_vertex(
                vt, realm=realm, payload={"identity": {"name": "Ada"}, "blob": "Z" * 1024}
            )
            rec.queries.clear()
            rows = await client.find_vertices(
                vt, realm, payload_fields=["identity.name"], include_embedding=False
            )
            assert rows[0].payload == {"identity": {"name": "Ada"}}
            sql = rec.queries[0]
            assert "jsonb_each" not in sql
            if raw.get_server_version().major >= 17:
                assert "JSON_TABLE" in sql
        finally:
            await raw.close()


class TestKeysetCursorPagination:
    """``after_cursor`` / ``before_cursor`` across ASC, DESC, ties, numeric/text, and edges."""

    @pytest.mark.asyncio
    async def test_cursor_pagination_all_orderings(self, any_client, clean_realm):
        realm = clean_realm
        vt = f"curv_{uuid.uuid4().hex[:8]}"
        et = f"cure_{uuid.uuid4().hex[:8]}"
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

        # Insert 7 rows with ties on numeric "score" and text "bucket"
        specs = [
            (10, "a"),
            (10, "b"),
            (20, "a"),
            (20, "a"),
            (20, "c"),
            (30, "b"),
            (30, "c"),
        ]
        created = []
        for score, bucket in specs:
            created.append(
                await any_client.add_vertex(
                    vt, realm=realm, payload={"score": score, "bucket": bucket}
                )
            )

        # 1. Default id ASC pagination with scalar cursor
        all_ids = [v.id for v in created]
        collected = []
        cursor = None
        while True:
            page = await any_client.find_vertices(
                vt, realm, limit=2, after_cursor=cursor, include_embedding=False
            )
            if not page:
                break
            collected.extend(v.id for v in page)
            cursor = page[-1].id
        assert collected == all_ids

        # 2. order_by_column="id", descending=True pagination
        collected_desc = []
        cursor = None
        while True:
            page = await any_client.find_vertices(
                vt,
                realm,
                order_by_column="id",
                descending=True,
                limit=3,
                after_cursor=cursor,
                include_embedding=False,
            )
            if not page:
                break
            collected_desc.extend(v.id for v in page)
            cursor = page[-1].id
        assert collected_desc == list(reversed(all_ids))

        # 3. Numeric order_by="score" with ties, both ASC and DESC
        for desc in (False, True):
            full = await any_client.find_vertices(
                vt,
                realm,
                where=[("score", ">=", 0)],
                order_by="score",
                descending=desc,
                include_embedding=False,
            )
            paged = []
            cur = None
            while True:
                page = await any_client.find_vertices(
                    vt,
                    realm,
                    order_by="score",
                    descending=desc,
                    limit=2,
                    after_cursor=cur,
                    include_embedding=False,
                )
                if not page:
                    break
                paged.extend(v.id for v in page)
                cur = (page[-1].payload["score"], page[-1].id)
            assert paged == [v.id for v in full], f"Mismatch for numeric desc={desc}"

        # 4. Text order_by="bucket" with ties + bounded (after_cursor, before_cursor) slice
        full_txt = await any_client.find_vertices(
            vt, realm, order_by="bucket", descending=False, include_embedding=False
        )
        mid = await any_client.find_vertices(
            vt,
            realm,
            order_by="bucket",
            descending=False,
            after_cursor=(full_txt[1].payload["bucket"], full_txt[1].id),
            before_cursor=(full_txt[5].payload["bucket"], full_txt[5].id),
            include_embedding=False,
        )
        assert [v.id for v in mid] == [v.id for v in full_txt[2:5]]

        # 5. Edges cursor pagination
        edges = []
        for i in range(5):
            edges.append(
                await any_client.add_edge(
                    et,
                    realm=realm,
                    from_id=created[i].id,
                    to_id=created[i + 1].id,
                    relation_type="seq",
                    payload={"ord": i % 2},
                )
            )
        full_e = await any_client.find_edges(
            et, realm, where=[("ord", ">=", 0)], order_by="ord", descending=True
        )
        paged_e = []
        cur_e = None
        while True:
            page = await any_client.find_edges(
                et, realm, order_by="ord", descending=True, limit=2, after_cursor=cur_e
            )
            if not page:
                break
            paged_e.extend(e.id for e in page)
            cur_e = (page[-1].payload["ord"], page[-1].id)
        assert paged_e == [e.id for e in full_e]

        # Validation errors
        with pytest.raises(ValueError):
            await any_client.find_vertices(vt, realm, order_by="score", after_cursor=42)
        with pytest.raises(ValueError):
            await any_client.find_vertices(
                vt, realm, order_by="score", after_cursor=(10, 1), before_cursor=("text", 2)
            )


class TestRawPayloadBytes:
    """``raw_payload=True`` returns UTF-8 JSON ``bytes`` across all read surfaces."""

    @pytest.mark.asyncio
    async def test_raw_payload_across_surfaces(self, any_client, clean_realm, has_pgvector):
        realm = clean_realm
        vt = f"rawv_{uuid.uuid4().hex[:8]}"
        et = f"rawe_{uuid.uuid4().hex[:8]}"
        await any_client.create_vertex_table(
            vt,
            realm=realm,
            vector_dim=4 if has_pgvector else None,
            temporal_keys=(),
            audited=False,
        )
        await any_client.create_edge_table(
            et,
            from_vertex_table=vt,
            to_vertex_table=vt,
            realm=realm,
            vector_dim=4 if has_pgvector else None,
            temporal_keys=(),
            audited=False,
        )

        payload = {"title": "hello café", "nested": {"k": 42}, "drop": "bye"}
        v = await any_client.add_vertex(
            vt,
            realm=realm,
            payload=payload,
            embedding=[1.0, 0.0, 0.0, 0.0] if has_pgvector else None,
        )
        e = await any_client.add_edge(
            et,
            realm=realm,
            from_id=v.id,
            to_id=v.id,
            relation_type="self",
            payload=payload,
            embedding=[1.0, 0.0, 0.0, 0.0] if has_pgvector else None,
        )
        d = await any_client.add_vertex_data(vt, realm=realm, vertex_id=v.id, payload=payload)

        # Unprojected, projected, nested-projected, excluded, empty projection
        v_raw = await any_client.get_vertex(vt, realm, v.id, raw_payload=True)
        assert v_raw is not None and isinstance(v_raw.payload, bytes)
        assert json.loads(v_raw.payload) == payload
        assert v_raw.to_dict()["payload"] == payload  # to_dict() remains JSON-serializable

        v_uuid = await any_client.get_vertex_by_uuid(
            vt, realm, v.uuid, payload_fields=["nested.k"], raw_payload=True
        )
        assert v_uuid is not None and isinstance(v_uuid.payload, bytes)
        assert json.loads(v_uuid.payload) == {"nested": {"k": 42}}

        v_exc = (
            await any_client.find_vertices(
                vt, realm, exclude_payload_fields=["drop"], raw_payload=True
            )
        )[0]
        assert isinstance(v_exc.payload, bytes)
        assert json.loads(v_exc.payload) == {"title": "hello café", "nested": {"k": 42}}

        v_empty_proj = (
            await any_client.get_vertices(vt, realm, payload_fields=[], raw_payload=True)
        )[0]
        assert isinstance(v_empty_proj.payload, bytes)
        assert json.loads(v_empty_proj.payload) == {}

        v_newest = await any_client.newest_vertex(vt, realm, raw_payload=True)
        assert v_newest is not None and isinstance(v_newest.payload, bytes)

        v_ft = (
            await any_client.fulltext_search_vertices(
                vt, realm, "hello", fields=["title"], raw_payload=True
            )
        )[0]
        assert isinstance(v_ft.payload, bytes)

        # Edge + data record surfaces
        e_raw = await any_client.get_edge(et, realm, e.id, raw_payload=True)
        assert e_raw is not None and isinstance(e_raw.payload, bytes)
        assert json.loads(e_raw.payload) == payload
        assert e_raw.to_dict()["payload"] == payload

        d_raw = await any_client.get_latest_vertex_data(
            vt, realm, v.id, payload_fields=["title"], raw_payload=True
        )
        assert d_raw is not None and isinstance(d_raw.payload, bytes)
        assert json.loads(d_raw.payload) == {"title": "hello café"}
        assert d_raw.to_dict()["payload"] == {"title": "hello café"}

        d_by_id = await any_client.get_vertex_data_by_id(
            vt, realm, d.data_id, raw_payload=True
        )
        assert d_by_id is not None and isinstance(d_by_id.payload, bytes)

        if has_pgvector:
            vs_v = await any_client.vector_search(
                vt, realm, [1.0, 0.0, 0.0, 0.0], top_k=1, raw_payload=True
            )
            assert isinstance(vs_v[0][0].payload, bytes)
            vs_e = await any_client.vector_search_edges(
                et, realm, [1.0, 0.0, 0.0, 0.0], top_k=1, raw_payload=True
            )
            assert isinstance(vs_e[0][0].payload, bytes)


class TestTableOptionsEdgeFromIndexAndEqFilters:
    """``temporal_keys=()``, ``history=False``, ``gin_opclass``, ``idx_*_from``, and ``eq_filters``."""

    @pytest.mark.asyncio
    async def test_lean_table_options_and_edge_from_index(self, any_client, clean_realm, pg_client):
        realm = clean_realm
        v_lean = f"vlean_{uuid.uuid4().hex[:8]}"
        v_pathops = f"vpo_{uuid.uuid4().hex[:8]}"
        e_lean = f"elean_{uuid.uuid4().hex[:8]}"

        await any_client.create_vertex_table(
            v_lean,
            realm=realm,
            temporal_keys=(),
            audited=False,
            history=False,
            gin_opclass=None,
        )
        await any_client.create_vertex_table(
            v_pathops,
            realm=realm,
            temporal_keys=(),
            audited=False,
            history=False,
            gin_opclass="jsonb_path_ops",
        )
        await any_client.create_edge_table(
            e_lean,
            from_vertex_table=v_lean,
            to_vertex_table=v_lean,
            realm=realm,
            temporal_keys=(),
            audited=False,
            history=False,
            gin_opclass="jsonb_path_ops",
        )

        # Invalid gin_opclass rejected
        with pytest.raises(ValueError, match="gin_opclass"):
            await any_client.create_vertex_table(
                f"badgin_{uuid.uuid4().hex[:8]}", realm=realm, gin_opclass="bogus"
            )

        # Verify zero temporal columns, no _data / _audit tables, no GIN on v_lean
        cols_lean = await pg_client.fetch(
            "SELECT attname FROM pg_attribute WHERE attrelid = to_regclass($1) AND attnum > 0 AND NOT attisdropped",
            f'"{v_lean}"',
        )
        col_names = {r["attname"] for r in cols_lean}
        assert "t_created" not in col_names
        assert "t_expired" not in col_names

        assert (await pg_client.fetchrow("SELECT to_regclass($1) AS r", f'"{v_lean}_data"'))["r"] is None
        assert (await pg_client.fetchrow("SELECT to_regclass($1) AS r", f'"{v_lean}_audit"'))["r"] is None
        assert (await pg_client.fetchrow("SELECT to_regclass($1) AS r", f'"{e_lean}_data"'))["r"] is None

        idx_lean = await pg_client.fetch(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = $1", v_lean
        )
        assert not any(r["indexname"] == f"idx_{v_lean}_payload" for r in idx_lean)

        idx_po = await pg_client.fetch(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = $1", v_pathops
        )
        po_def = {r["indexname"]: r["indexdef"] for r in idx_po}
        assert f"idx_{v_pathops}_payload" in po_def
        assert "jsonb_path_ops" in po_def[f"idx_{v_pathops}_payload"]

        # Edge table has BOTH idx_{table}_from and idx_{table}_to
        idx_edge = await pg_client.fetch(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = $1", e_lean
        )
        edge_defs = {r["indexname"]: r["indexdef"] for r in idx_edge}
        assert f"idx_{e_lean}_from" in edge_defs
        assert "(realm, from_id)" in edge_defs[f"idx_{e_lean}_from"]
        assert f"idx_{e_lean}_to" in edge_defs
        assert "(realm, to_id)" in edge_defs[f"idx_{e_lean}_to"]
        assert "jsonb_path_ops" in edge_defs[f"idx_{e_lean}_payload"]

        # CRUD works cleanly on history=False tables; *_data raises TableNotFoundError
        v1 = await any_client.add_vertex(v_lean, realm=realm, payload={"k": "v"})
        assert (await any_client.get_vertex(v_lean, realm, v1.id)).payload == {"k": "v"}
        with pytest.raises(TableNotFoundError):
            await any_client.add_vertex_data(v_lean, realm=realm, vertex_id=v1.id, payload={"a": 1})
        with pytest.raises(TableNotFoundError):
            await any_client.get_vertex_data(v_lean, realm=realm, vertex_id=v1.id)
        with pytest.raises(TableNotFoundError):
            await any_client.get_vertex_data_by_id(v_lean, realm=realm, data_id=1)

    @pytest.mark.asyncio
    async def test_eq_filters_semantics_and_btree_index_alignment(
        self, any_client, clean_realm, pg_client
    ):
        realm = clean_realm
        vt = f"eqf_{uuid.uuid4().hex[:8]}"
        et = f"eqfe_{uuid.uuid4().hex[:8]}"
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
        idx_name = await any_client.create_payload_index(vt, realm, "entity_key", numeric=False)
        num_idx = await any_client.create_payload_index(vt, realm, "seq", numeric=True)

        v1 = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={"entity_key": "k1", "seq": 10, "active": True, "nullable": None},
        )
        v2 = await any_client.add_vertex(
            vt,
            realm=realm,
            payload={"entity_key": "k2", "seq": 20, "active": False},
        )
        await any_client.add_edge(
            et,
            realm=realm,
            from_id=v1.id,
            to_id=v2.id,
            relation_type="links",
            payload={"kind": "direct", "weight": 5},
        )

        # Text, numeric, bool, JSON_NULL, ABSENT eq_filters
        assert [v.id for v in await any_client.find_vertices(vt, realm, eq_filters={"entity_key": "k1"})] == [v1.id]
        assert [v.id for v in await any_client.find_vertices(vt, realm, eq_filters={"seq": 20})] == [v2.id]
        assert [v.id for v in await any_client.find_vertices(vt, realm, eq_filters={"active": True})] == [v1.id]
        assert [v.id for v in await any_client.find_vertices(vt, realm, eq_filters={"nullable": JSON_NULL})] == [v1.id]
        assert [v.id for v in await any_client.find_vertices(vt, realm, eq_filters={"nullable": ABSENT})] == [v2.id]
        assert await any_client.count_vertices(vt, realm, eq_filters={"entity_key": "k1", "seq": 10}) == 1
        assert await any_client.count_edges(et, realm, eq_filters={"kind": "direct", "weight": 5}) == 1
        assert len(await any_client.find_edges(et, realm, eq_filters={"kind": "direct"})) == 1

        # None is rejected
        with pytest.raises(ValueError, match="JSON_NULL"):
            await any_client.find_vertices(vt, realm, eq_filters={"nullable": None})

        # Verify via EXPLAIN (with seqscan disabled) that Postgres uses BOTH B-tree indexes!
        raw = await asyncpg.connect(DSN)
        try:
            async with raw.transaction():
                await raw.execute("SET LOCAL enable_seqscan = off")
                plan_txt = "\n".join(
                    r["QUERY PLAN"]
                    for r in await raw.fetch(
                        f'EXPLAIN SELECT id FROM "{vt}" t WHERE t.realm = $1 AND (t.payload->>\'entity_key\') = $2',
                        realm,
                        "k1",
                    )
                )
                assert idx_name in plan_txt, f"Expected {idx_name} in plan:\n{plan_txt}"
                plan_num = "\n".join(
                    r["QUERY PLAN"]
                    for r in await raw.fetch(
                        f'EXPLAIN SELECT id FROM "{vt}" t WHERE t.realm = $1 AND ((t.payload->>\'seq\')::numeric) = $2::numeric',
                        realm,
                        10,
                    )
                )
                assert num_idx in plan_num, f"Expected {num_idx} in plan:\n{plan_num}"
        finally:
            await raw.close()


class TestSchemaPerRealmParity:
    """Verify v1.17.0 features work cleanly under ``schema_per_realm=True`` on both clients."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend", ["asyncpg", "sqlalchemy"])
    async def test_spr_watermarks_batch_ids_reading_nested_and_cursor(
        self, backend, pg_client_spr, sa_client_spr, clean_realm_spr
    ):
        client = pg_client_spr if backend == "asyncpg" else sa_client_spr
        realm = clean_realm_spr
        vt = f"sprv_{uuid.uuid4().hex[:8]}"
        await client.create_vertex_table(
            vt,
            realm=realm,
            temporal_keys=(),
            history=False,
            audited=False,
            gin_opclass="jsonb_path_ops",
        )
        v1 = await client.add_vertex(
            vt, realm=realm, space="s1", payload={"meta": {"k": "a", "drop": 1}, "rank": 1}
        )
        v2 = await client.add_vertex(
            vt, realm=realm, space="s2", payload={"meta": {"k": "b", "drop": 2}, "rank": 2}
        )
        v3 = await client.add_vertex(
            vt, realm=realm, space="s3", payload={"meta": {"k": "c", "drop": 3}, "rank": 3}
        )

        async with client.reading() as ro:
            wms = await ro.table_watermarks([vt], realm, spaces=["s1", "s2"])
            assert wms[vt].row_count == 2
            assert wms[vt].max_id == int(v2.id)

            by_ids = await ro.get_vertices_by_ids(
                vt,
                realm,
                [v3.id, v1.id],
                spaces=["s1", "s3"],
                payload_fields=["meta.k"],
                raw_payload=True,
                include_embedding=False,
            )
            assert [v.id for v in by_ids] == [v1.id, v3.id]
            assert [json.loads(v.payload) for v in by_ids] == [
                {"meta": {"k": "a"}},
                {"meta": {"k": "c"}},
            ]

            page2 = await ro.find_vertices(
                vt,
                realm,
                order_by="rank",
                after_cursor=(1, v1.id),
                eq_filters={"rank": 2},
                include_embedding=False,
            )
            assert [v.id for v in page2] == [v2.id]
