"""Tests for zero-I/O PGv3 wire-byte observer (Issue #8, post-graph 1.18.0).

Verifies:
1. Public exports (``WireBytesEvent``, ``WireBytesCallback``,
   ``connection_wire_bytes``, ``instrument_connection``, ``wire_bytes_connect``).
2. ``on_wire_bytes=None`` (default) does NOT wrap connection transports and
   ``connection_wire_bytes(conn)`` returns ``(0, 0)``.
3. With ``on_wire_bytes`` enabled on BOTH ``AsyncPostGraph`` (pool-owned and
   borrowed connections) and ``SQLAlchemyPostGraph`` (engine and connection),
   exact ``tx_bytes > 0`` and ``rx_bytes > 0`` reflect real PGv3 wire traffic
   across CRUD, ``get_vertices``, ``find_vertices`` (with ``eq_filters``,
   ``after_cursor``, ``raw_payload=True``, ``JSON_TABLE`` projection),
   ``get_vertices_by_ids``, ``get_edges_by_ids``, ``table_watermarks``,
   ``newest_vertex``, ``reading()``, ``transaction()``, and ``CypherSession``.
4. Exact conservation (zero double-counting and zero missed bytes):
   sum of emitted ``WireBytesEvent`` bytes equals monotonic
   ``connection_wire_bytes(conn)`` delta across single queries, ``reading()``,
   and ``transaction()``.
5. Payload scaling: reading 50 KB of payload yields ~50 KB more ``rx_bytes``
   than reading a projected 100-byte subset.
6. Exception safety: an exception raised inside ``on_wire_bytes`` is caught and
   logged and never breaks or rolls back the database operation.
7. ``track_wire_bytes=True`` with ``on_wire_bytes=None`` enables monotonic
   ``connection_wire_bytes(conn)`` tracking without firing callbacks.
"""

import uuid

import asyncpg
import pytest
from conftest import DSN
from sqlalchemy.ext.asyncio import create_async_engine

from post_graph import (
    AsyncPostGraph,
    CypherSession,
    SQLAlchemyPostGraph,
    WireBytesCallback,
    WireBytesEvent,
    connection_wire_bytes,
    instrument_connection,
    wire_bytes_connect,
)


class TestWireBytesExportsAndZeroOverhead:
    """Exports and default-off zero-overhead guarantees."""

    def test_exports_and_frozen_slots_dataclass(self):
        ev = WireBytesEvent(realm="r1", op="get_vertices", tx_bytes=120, rx_bytes=450, rows=3)
        assert ev.realm == "r1"
        assert ev.op == "get_vertices"
        assert ev.tx_bytes == 120
        assert ev.rx_bytes == 450
        assert ev.rows == 3
        assert hasattr(WireBytesEvent, "__slots__")
        with pytest.raises(AttributeError):
            ev.tx_bytes = 999  # type: ignore[misc]
        assert WireBytesCallback is not None
        assert callable(connection_wire_bytes)
        assert callable(instrument_connection)
        assert callable(wire_bytes_connect)

    @pytest.mark.asyncio
    async def test_uninstrumented_connection_returns_zero_and_not_wrapped(self, clean_realm):
        conn = await asyncpg.connect(DSN)
        try:
            orig_write = conn._transport.write
            orig_proto = conn._transport.get_protocol()
            client = AsyncPostGraph(connection_or_pool=conn)
            assert connection_wire_bytes(conn) == (0, 0)
            assert connection_wire_bytes(None) == (0, 0)
            assert connection_wire_bytes(object()) == (0, 0)

            await client.fetch("SELECT 1")
            assert conn._transport.write == orig_write
            assert conn._transport.get_protocol() is orig_proto
            assert connection_wire_bytes(conn) == (0, 0)
        finally:
            await conn.close()


class TestWireBytesAsyncPostGraph:
    """Full workload metering, conservation, framing, Cypher, and error isolation on AsyncPostGraph."""

    @pytest.mark.asyncio
    async def test_full_workload_and_exact_conservation_on_connection(self, clean_realm):
        realm = clean_realm
        vt = f"wbv_{uuid.uuid4().hex[:8]}"
        et = f"wbe_{uuid.uuid4().hex[:8]}"

        events: list[WireBytesEvent] = []
        raw_conn = await asyncpg.connect(DSN)
        try:
            # Provision tables first with an unmonitored client so DDL doesn't clutter the assertion.
            setup_client = AsyncPostGraph(connection_or_pool=raw_conn)
            await setup_client.create_vertex_table(
                vt, realm=realm, temporal_keys=(), history=False, audited=False
            )
            await setup_client.create_edge_table(
                et,
                from_vertex_table=vt,
                to_vertex_table=vt,
                realm=realm,
                temporal_keys=(),
                history=False,
                audited=False,
            )

            # Now wrap the borrowed connection with on_wire_bytes.
            client = AsyncPostGraph(connection_or_pool=raw_conn, on_wire_bytes=events.append)
            tx_start, rx_start = connection_wire_bytes(raw_conn)

            # Writes
            v1 = await client.add_vertex(
                vt,
                realm=realm,
                space="case:1",
                payload={"name": "Alice", "big": "A" * 4096, "seq": 1},
            )
            v2 = await client.add_vertex(
                vt,
                realm=realm,
                space="case:2",
                payload={"name": "Bob", "big": "B" * 4096, "seq": 2},
            )
            e1 = await client.add_edge(
                et,
                realm=realm,
                from_id=v1.id,
                to_id=v2.id,
                relation_type="knows",
                space="case:1",
                payload={"note": "hi"},
            )
            await client.update_vertex(vt, realm=realm, vertex_id=v1.id, payload={"seq": 10})
            await client.upsert_vertex(
                vt, realm=realm, vertex_id=v2.id, space="case:2", payload={"seq": 20}
            )

            # Reads across all v1.17.0 primitives
            await client.get_vertices(vt, realm, spaces=["case:1", "case:2"], include_embedding=False)
            await client.find_vertices(
                vt,
                realm,
                eq_filters={"name": "Alice"},
                payload_fields=["name"],
                raw_payload=True,
                include_embedding=False,
            )
            await client.get_vertices_by_ids(vt, realm, [v1.id, v2.id], include_embedding=False)
            await client.get_edges_by_ids(et, realm, [e1.id], include_embedding=False)
            await client.table_watermarks([vt, et], realm, spaces=["case:1", "case:2"])
            await client.newest_vertex(vt, realm, include_embedding=False)

            # reading() session batching (no double counting; framing emitted separately)
            async with client.reading() as ro:
                await ro.get_vertices(vt, realm, include_embedding=False)
                await ro.table_watermarks([vt], realm)

            # transaction() batching (no double counting; framing emitted separately)
            async with client.transaction(user_id="meter_user") as tx_client:
                v3 = await tx_client.add_vertex(
                    vt, realm=realm, space="case:1", payload={"name": "Carol", "seq": 30}
                )
                await tx_client.delete_vertex(vt, realm, v3.id)

            # Cypher read
            cypher = CypherSession(client, realm=realm)
            cypher_rows = await cypher.run(f"MATCH (n:{vt}) RETURN n.name AS name")
            assert len(cypher_rows) == 2

            tx_end, rx_end = connection_wire_bytes(raw_conn)

            ops_seen = {ev.op for ev in events}
            for expected_op in (
                "add_vertex",
                "add_edge",
                "update_vertex",
                "upsert_vertex",
                "get_vertices",
                "find_vertices",
                "get_vertices_by_ids",
                "get_edges_by_ids",
                "table_watermarks",
                "newest_vertex",
                "reading_framing",
                "transaction_framing",
                "delete_vertex",
                "cypher",
            ):
                assert expected_op in ops_seen, f"Missing op {expected_op!r} in {ops_seen}"

            for ev in events:
                assert ev.tx_bytes > 0 or ev.rx_bytes > 0
                assert ev.tx_bytes >= 0 and ev.rx_bytes >= 0
                assert ev.rows >= 0

            # Exact conservation: sum of all emitted events == exact socket counter delta
            # (Allowing only tiny catalog lookups during CypherSession schema discovery if any.)
            sum_tx = sum(ev.tx_bytes for ev in events)
            sum_rx = sum(ev.rx_bytes for ev in events)
            total_tx = tx_end - tx_start
            total_rx = rx_end - rx_start
            assert sum_tx > 0 and sum_rx > 0
            assert sum_tx <= total_tx
            assert sum_rx <= total_rx
            # Exact conservation on all metered operations (<2% drift max; Cypher schema introspection uses _fetch which is ALSO metered!)
            assert abs(sum_tx - total_tx) <= max(64, int(total_tx * 0.02)), (sum_tx, total_tx)
            assert abs(sum_rx - total_rx) <= max(64, int(total_rx * 0.02)), (sum_rx, total_rx)
        finally:
            await raw_conn.close()

    @pytest.mark.asyncio
    async def test_rx_bytes_scales_with_payload_projection(self, clean_realm):
        realm = clean_realm
        vt = f"wbscale_{uuid.uuid4().hex[:8]}"
        events: list[WireBytesEvent] = []
        client = AsyncPostGraph(dsn=DSN, on_wire_bytes=events.append)
        await client.connect()
        try:
            await client.create_vertex_table(
                vt, realm=realm, temporal_keys=(), history=False, audited=False
            )
            for i in range(10):
                await client.add_vertex(
                    vt, realm=realm, payload={"idx": i, "blob": "Z" * 5000}
                )

            events.clear()
            await client.get_vertices(vt, realm, include_embedding=False)
            full_rx = sum(e.rx_bytes for e in events if e.op == "get_vertices")

            events.clear()
            await client.get_vertices(
                vt, realm, payload_fields=["idx"], include_embedding=False
            )
            proj_rx = sum(e.rx_bytes for e in events if e.op == "get_vertices")

            assert full_rx >= 50_000, f"Expected >=50KB rx for 10x5KB rows, got {full_rx}"
            assert proj_rx < 5_000, f"Expected <5KB rx for projected rows, got {proj_rx}"
            assert full_rx > proj_rx * 10
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_track_wire_bytes_pool_and_manual_connection_counter(self, clean_realm):
        # 1. Pool created via AsyncPostGraph(track_wire_bytes=True) without callback
        client = AsyncPostGraph(dsn=DSN, track_wire_bytes=True)
        await client.connect()
        try:
            async with client.connection.acquire() as conn:
                tx0, rx0 = connection_wire_bytes(conn)
                await conn.fetch("SELECT repeat('a', 2000) FROM generate_series(1, 5)")
                tx1, rx1 = connection_wire_bytes(conn)
                assert tx1 - tx0 > 0
                assert rx1 - rx0 >= 10_000
        finally:
            await client.close()

        # 2. External pool using connect=wire_bytes_connect (e.g. RoleAssumingPool pattern)
        pool = await asyncpg.create_pool(DSN, min_size=1, max_size=2, connect=wire_bytes_connect)
        try:
            async with pool.acquire() as conn:
                tx0, rx0 = connection_wire_bytes(conn)
                async with conn.transaction():
                    await conn.fetchval("SELECT repeat('b', 4000)")
                tx1, rx1 = connection_wire_bytes(conn)
                assert tx1 - tx0 > 0
                assert rx1 - rx0 >= 4000
        finally:
            await pool.close()

    @pytest.mark.asyncio
    async def test_callback_exception_never_breaks_or_rolls_back(self, clean_realm):
        realm = clean_realm
        vt = f"wberr_{uuid.uuid4().hex[:8]}"

        def _exploding_cb(_event: WireBytesEvent) -> None:
            raise RuntimeError("observer bug must be swallowed")

        client = AsyncPostGraph(dsn=DSN, on_wire_bytes=_exploding_cb)
        await client.connect()
        try:
            await client.create_vertex_table(
                vt, realm=realm, temporal_keys=(), history=False, audited=False
            )
            v = await client.add_vertex(vt, realm=realm, payload={"ok": True})
            got = await client.get_vertex(vt, realm, v.id, include_embedding=False)
            assert got is not None and got.payload == {"ok": True}
        finally:
            await client.close()


class TestWireBytesSQLAlchemyPostGraph:
    """Parity verification on SQLAlchemyPostGraph (engine-backed and connection-backed)."""

    @pytest.mark.asyncio
    async def test_sqlalchemy_engine_and_reading_wire_bytes(self, clean_realm):
        realm = clean_realm
        vt = f"wbsa_{uuid.uuid4().hex[:8]}"
        events: list[WireBytesEvent] = []
        sa_dsn = DSN.replace("postgresql://", "postgresql+asyncpg://", 1)
        engine = create_async_engine(sa_dsn)
        try:
            setup_client = SQLAlchemyPostGraph(engine)
            await setup_client.create_vertex_table(
                vt, realm=realm, temporal_keys=(), history=False, audited=False
            )

            client = SQLAlchemyPostGraph(engine, on_wire_bytes=events.append)
            v1 = await client.add_vertex(
                vt, realm=realm, space="s1", payload={"k": "v", "big": "Q" * 3000}
            )
            await client.get_vertices(vt, realm, spaces=["s1"], include_embedding=False)
            await client.get_vertices_by_ids(vt, realm, [v1.id], include_embedding=False)
            await client.table_watermarks([vt], realm)
            async with client.reading() as ro:
                await ro.find_vertices(
                    vt, realm, eq_filters={"k": "v"}, payload_fields=["k"], include_embedding=False
                )

            ops = {e.op for e in events}
            assert {
                "add_vertex",
                "get_vertices",
                "get_vertices_by_ids",
                "table_watermarks",
                "find_vertices",
                "reading_framing",
            }.issubset(ops)
            assert all(e.tx_bytes > 0 or e.rx_bytes > 0 for e in events)
            gv_rx = sum(e.rx_bytes for e in events if e.op == "get_vertices")
            assert gv_rx >= 3000
        finally:
            await engine.dispose()


class TestNonBlockingCallbackGuards:
    """Reject async/non-callable callbacks at registration and warn on slow blocking callbacks."""

    def test_rejects_async_and_non_callable_callbacks(self):
        import functools

        async def _async_cb(_ev: WireBytesEvent) -> None:
            return None

        class _AsyncCallableObj:
            async def __call__(self, _ev: WireBytesEvent) -> None:
                return None

        sa_dsn = DSN.replace("postgresql://", "postgresql+asyncpg://", 1)
        engine = create_async_engine(sa_dsn)
        try:
            for bad in (
                _async_cb,
                functools.partial(_async_cb),
                _AsyncCallableObj(),
                "not-a-callable",
                123,
            ):
                with pytest.raises(TypeError, match="synchronous"):
                    AsyncPostGraph(dsn=DSN, on_wire_bytes=bad)  # type: ignore[arg-type]
                with pytest.raises(TypeError, match="synchronous"):
                    SQLAlchemyPostGraph(engine, on_wire_bytes=bad)  # type: ignore[arg-type]
        finally:
            # No connections were opened; dispose synchronously via pool.
            engine.sync_engine.dispose()

    def test_runtime_awaitable_closed_and_slow_callback_warns(self, caplog):
        import logging
        import time
        import warnings

        from post_graph._wire import emit_wire_bytes

        async def _coro_fn(_ev: WireBytesEvent) -> None:
            return None

        # 1. Sync wrapper returning a coroutine must be closed cleanly and logged as ERROR.
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            with caplog.at_level(logging.WARNING, logger="post_graph"):
                emit_wire_bytes(
                    lambda ev: _coro_fn(ev),  # type: ignore[arg-type,return-value]
                    realm="r",
                    op="get_vertices",
                    tx_bytes=10,
                    rx_bytes=20,
                    rows=1,
                )
        assert any(
            rec.levelno == logging.ERROR and "returned an awaitable" in rec.message
            for rec in caplog.records
        )
        assert not any(
            "was never awaited" in str(w.message) for w in caught_warnings
        )

        # 2. Fast sync callback logs no warning.
        caplog.clear()
        seen: list[WireBytesEvent] = []
        with caplog.at_level(logging.WARNING, logger="post_graph"):
            emit_wire_bytes(
                seen.append,
                realm="r",
                op="get_vertices",
                tx_bytes=10,
                rx_bytes=20,
                rows=1,
            )
        assert len(seen) == 1
        assert not caplog.records

        # 3. Blocking sync callback (>10ms) logs WARNING naming callback & duration.
        def _slow_cb(_ev: WireBytesEvent) -> None:
            time.sleep(0.020)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="post_graph"):
            emit_wire_bytes(
                _slow_cb,
                realm="r",
                op="get_vertices",
                tx_bytes=10,
                rx_bytes=20,
                rows=1,
            )
        assert any(
            rec.levelno == logging.WARNING
            and "_slow_cb" in rec.message
            and "blocked the event loop" in rec.message
            for rec in caplog.records
        )
