import asyncio
import json
import logging
import random
import re
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import text
from sqlalchemy.exc import DataError, DBAPIError, IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from post_graph import promoted as _promoted
from post_graph._ddl import is_concurrent_creation, is_retryable_ddl
from post_graph._query import (
    ADVISORY_CLASSID,
    EDGE_ORDER_COLUMNS,
    VERTEX_ORDER_COLUMNS,
    advisory_key,
    sequence_advance_sql,
    should_sync_sequence,
    validate_order_column,
)
from post_graph._shared import (
    PG_COLUMN_EXISTS_SA_SQL,
    RESERVED_SPACE_ALL,
    SharedLogic,
)
from post_graph._wire import (
    WireBytesCallback,
    connection_wire_bytes,
    emit_wire_bytes,
    instrument_connection,
    override_wire_context,
    row_count_of,
    validate_wire_bytes_callback,
)
from post_graph.errors import (
    CommitFailedError,
    ConcurrentModificationError,
    EdgeNotFoundError,
    NestedTransactionError,
    PostGraphError,
    ReservedSpaceError,
    TableNotFoundError,
    VertexNotFoundError,
)
from post_graph.models import (
    ABSENT,
    JSON_NULL,
    DataRecord,
    Edge,
    TableWatermark,
    Vertex,
)
from post_graph.signals import RipplePolicy, decode_signals, utc_now

logger = logging.getLogger("post_graph")


class SQLAlchemyPostGraph(SharedLogic):
    def __init__(
        self,
        engine_or_connection: Union[AsyncEngine, AsyncConnection],
        schema_per_realm: bool = False,
        *,
        enable_value_learning: bool = False,
        enable_pgm: bool = False,
        on_wire_bytes: Optional[WireBytesCallback] = None,
        track_wire_bytes: bool = False,
    ):
        self.engine_or_connection = engine_or_connection
        self.schema_per_realm = schema_per_realm
        self.enable_value_learning = bool(enable_value_learning)
        self.enable_pgm = bool(enable_pgm)
        self._schema_cache = {}
        self._promoted_cache = {}
        self._pgm_tables_ready = set()
        self._pg_supports_json_table: Optional[bool] = None
        self._on_wire_bytes: Optional[WireBytesCallback] = validate_wire_bytes_callback(
            on_wire_bytes
        )
        self._track_wire_bytes: bool = bool(track_wire_bytes or self._on_wire_bytes is not None)
        if self._track_wire_bytes and isinstance(engine_or_connection, AsyncConnection):
            instrument_connection(engine_or_connection)
        # Set on the client transaction() yields: the actor every call in the
        # block is attributed to unless it names its own, and the marker that
        # makes a nested transaction() refuse.
        self._tx_user_id: Optional[str] = None
        # Set when that block exits, so a reference kept past it fails loudly.
        self._poisoned = False

    @classmethod
    def from_dsn(
        cls,
        dsn: str,
        schema_per_realm: bool = False,
        pool_size: int = 5,
        max_overflow: int = 10,
        pool_timeout: float = 30.0,
        pool_recycle: int = 1800,
        pool_pre_ping: bool = True,
        *,
        enable_value_learning: bool = False,
        enable_pgm: bool = False,
        on_wire_bytes: Optional[WireBytesCallback] = None,
        track_wire_bytes: bool = False,
        **engine_kwargs,
    ) -> "SQLAlchemyPostGraph":
        """Create a client with a configured connection pool.

        Wraps ``create_async_engine`` with pool parameters exposed as
        keyword arguments for easy tuning.
        """
        from sqlalchemy.ext.asyncio import create_async_engine

        engine = create_async_engine(
            dsn,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_timeout=pool_timeout,
            pool_recycle=pool_recycle,
            pool_pre_ping=pool_pre_ping,
            **engine_kwargs,
        )
        return cls(
            engine,
            schema_per_realm=schema_per_realm,
            enable_value_learning=enable_value_learning,
            enable_pgm=enable_pgm,
            on_wire_bytes=on_wire_bytes,
            track_wire_bytes=track_wire_bytes,
        )

    def get_pool_status(self) -> Optional[Dict[str, Any]]:
        """Return live pool status or None if not backed by an engine."""
        if not isinstance(self.engine_or_connection, AsyncEngine):
            return None
        pool = self.engine_or_connection.pool
        return {
            "size": pool.size(),
            "checked_in": pool.checkedin(),
            "checked_out": pool.checkedout(),
            "overflow": pool.overflow(),
        }

    def _validate_identifier(self, identifier: str):
        """Ensure identifiers are safe and valid to prevent SQL injection."""
        if not identifier or not isinstance(identifier, str):
            raise ValueError("Identifier must be a non-empty string.")
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", identifier):
            raise ValueError(
                f"Invalid identifier name: '{identifier}'. Only alphanumeric characters and underscores are allowed."
            )

    @staticmethod
    def _prepare_filters(filters):
        """Split filters into a containment dict and a list of absent keys.

        Returns ``(containment_json_or_None, absent_keys)``. ``None`` as a
        value is rejected outright: it could mean JSON null, a missing key, or
        "skip this filter", and each reading returns different rows. The
        sentinels say which one is meant.
        """
        containment = {}
        absent = []
        for key, val in (filters or {}).items():
            if val is None:
                raise ValueError(
                    f"Filter value for {key!r} is None, which is ambiguous. "
                    f"Use post_graph.JSON_NULL to match an explicit JSON null, "
                    f"or post_graph.ABSENT to match a key that is not present."
                )
            if val is ABSENT:
                absent.append(key)
            elif val is JSON_NULL:
                containment[key] = None
            else:
                containment[key] = val
        return (json.dumps(containment) if containment else None), absent

    _PAYLOAD_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
    _WHERE_OPS = ("=", "!=", "<", "<=", ">", ">=", "is_null", "not_null", "in")

    @classmethod
    def _validate_payload_key(cls, key):
        """Keys interpolate into the payload accessor, so they are constrained.

        Broader than table identifiers -- dots and dashes are ordinary in JSON
        keys -- but still nothing that could escape a single-quoted string.
        """
        if not isinstance(key, str) or not cls._PAYLOAD_KEY_RE.match(key):
            raise ValueError(
                f"Invalid payload key: {key!r}. Allowed: letters, digits, underscore, dot and dash."
            )
        return key

    @staticmethod
    def _where_value_is_numeric(value) -> bool:
        """int/float compare numerically; str compares as text; bool is text
        (JSONB renders true/false, which numeric casts reject)."""
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @classmethod
    def _compile_where(cls, where, params):
        """Named-parameter twin of the asyncpg client's builder: same triples,
        same semantics, ':wN' binds instead of '$n'. Supports top-level keys,
        dot-paths (e.g. ``'legal_hold.held'``), and path segment sequences.
        Returns (sql, numeric_keys)."""
        sql = ""
        numeric_keys = set()
        for n, item in enumerate(where or []):
            try:
                key, op, value = item
            except (TypeError, ValueError):
                raise ValueError(f"where entries are (key, op, value) triples; got {item!r}")
            segments = cls._validate_payload_path(key, cls._validate_payload_key)
            if op not in cls._WHERE_OPS:
                raise ValueError(f"Unknown where op {op!r}. Allowed: {cls._WHERE_OPS}")
            accessor = cls._payload_accessor_sql(segments, alias="t", numeric=False)
            num_accessor = cls._payload_accessor_sql(segments, alias="t", numeric=True)
            if op == "is_null":
                sql += f" AND {accessor} IS NULL"
            elif op == "not_null":
                sql += f" AND {accessor} IS NOT NULL"
            elif op == "in":
                if not isinstance(value, (list, tuple, set)) or not value:
                    raise ValueError(f"'in' needs a non-empty list/tuple for {key!r}")
                value = list(value)
                numeric = all(cls._where_value_is_numeric(v) for v in value)
                names = []
                for j, v in enumerate(value):
                    pname = f"w{n}_{j}"
                    params[pname] = (
                        float(v)
                        if numeric
                        else "true"
                        if v is True
                        else "false"
                        if v is False
                        else str(v)
                    )
                    names.append(f"CAST(:{pname} AS numeric)" if numeric else f":{pname}")
                if numeric:
                    sql += f" AND {num_accessor} IN ({', '.join(names)})"
                    numeric_keys.add(segments)
                else:
                    sql += f" AND {accessor} IN ({', '.join(names)})"
            else:
                if value is None:
                    raise ValueError(
                        f"({key!r}, {op!r}, None): comparisons with None are "
                        f"ambiguous; use the 'is_null' / 'not_null' ops."
                    )
                pname = f"w{n}"
                if cls._where_value_is_numeric(value):
                    params[pname] = value
                    sql += f" AND {num_accessor} {op} CAST(:{pname} AS numeric)"
                    numeric_keys.add(segments)
                else:
                    params[pname] = (
                        "true" if value is True else "false" if value is False else str(value)
                    )
                    sql += f" AND {accessor} {op} :{pname}"
        return sql, numeric_keys

    def _get_table_ref(self, table_name: str, realm: Optional[str] = None) -> str:
        """Construct table reference string based on schema_per_realm setting."""
        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    "realm must be specified when schema_per_realm mode is enabled."
                )
            self._validate_identifier(realm)
            return f'"{realm}"."{table_name}"'
        else:
            return f'"{table_name}"'

    async def execute(self, conn: AsyncConnection, query: str, **params) -> Any:
        """Execute a SQL statement."""
        return await conn.execute(text(query), params)

    async def fetch(self, conn: AsyncConnection, query_str: str, **params) -> List[Dict[str, Any]]:
        """Execute a SQL query and return all rows as dicts."""
        result = await conn.execute(text(query_str), params)
        rows = result.mappings().all()
        return [dict(r) for r in rows]

    async def fetchrow(
        self, conn: AsyncConnection, query_str: str, **params
    ) -> Optional[Dict[str, Any]]:
        """Execute a SQL query and return the first row as a dict."""
        result = await conn.execute(text(query_str), params)
        row = result.mappings().first()
        return dict(row) if row else None

    # Backward-compatible aliases
    _execute = execute
    _fetch = fetch
    _fetchrow = fetchrow

    #: Statements that have a transactional path and must not take this one.
    _TRANSACTIONAL_STATEMENTS = frozenset(
        {
            "insert",
            "update",
            "delete",
            "merge",
            "copy",
            "truncate",
            "with",
        }
    )

    async def execute_outside_transaction(self, statement: str) -> None:
        """Run one statement with no transaction around it.

        The SQLAlchemy counterpart; see the asyncpg method for the class of
        statements this is for, why it is a separate method rather than a flag,
        and why it refuses instead of working around a transaction it finds
        already open.

        SQLAlchemy opens a transaction on ``connect()`` whether or not the
        caller asks, so this runs on a connection whose isolation level is
        ``AUTOCOMMIT`` -- the dialect's way of not issuing ``BEGIN`` at all.
        Measured: a plain ``engine.connect()`` fails on ``VACUUM`` with the same
        ``ActiveSQLTransactionError`` the asyncpg client gets inside one.

        Returns ``None`` rather than a command tag. SQLAlchemy's asyncpg adapter
        does not surface ``statusmessage``, so there is no tag to return, and a
        manufactured one would be worse than none.
        """
        if not (statement or "").strip():
            raise PostGraphError("execute_outside_transaction needs a statement.")

        bare = statement.strip().rstrip(";").rstrip()
        if ";" in bare:
            raise PostGraphError(
                "execute_outside_transaction takes one statement. PostgreSQL "
                "runs a multi-statement string as a single implicit "
                "transaction, so a statement in this class fails inside one -- "
                "reporting a transaction you never opened. Issue them in "
                "separate calls."
            )

        first = statement.strip().split(None, 1)[0].lstrip("(").lower()
        if first in self._TRANSACTIONAL_STATEMENTS:
            raise PostGraphError(
                f"execute_outside_transaction refuses a statement beginning "
                f"'{first}': it has a transactional path and belongs on it. "
                f"Outside a transaction nothing has set app.current_user_id, so "
                f"an audit trigger would record the write with an empty user -- "
                f"a provenance hole that stays invisible until someone reads the "
                f"audit table and finds rows attributed to nobody."
            )

        target = self.engine_or_connection
        if isinstance(target, AsyncConnection):
            if target.in_transaction():
                raise PostGraphError(
                    "execute_outside_transaction was called on a "
                    "connection-bound client while the caller holds an open "
                    "transaction on it. Commit or roll back first, or build a "
                    "separate client over an engine for this. This method will "
                    "not open a second connection to work around it: a client "
                    "that quietly held one would make 'every DDL call is inside "
                    "a transaction' unenforceable for every caller, not just "
                    "this one."
                )
            conn = await target.execution_options(isolation_level="AUTOCOMMIT")
            await conn.execute(text(statement))
            return

        autocommit = target.execution_options(isolation_level="AUTOCOMMIT")
        async with autocommit.connect() as conn:
            await conn.execute(text(statement))

    @property
    def _bound(self) -> bool:
        """Whether this client holds a connection rather than an engine.

        Also the choke point for the poison check. The read paths here
        dispatch on this rather than through ``_run_in_tx`` or ``_provision``,
        so a client stashed past its ``transaction()`` block otherwise reached
        a closed connection and SQLAlchemy reported it as
        ``ResourceClosedError`` -- true, and not the mistake that was made.
        Putting the check where the connection is chosen is the one place it
        cannot be forgotten.
        """
        self._assert_usable()
        return isinstance(self.engine_or_connection, AsyncConnection)

    def _assert_usable(self) -> None:
        """Refuse a client whose transaction() block has already exited."""
        if self._poisoned:
            raise PostGraphError(
                "This client was yielded by transaction() and that block has "
                "exited. Its connection is closed or back in the pool, so a "
                "write here would land outside any transaction. Use the "
                "client the block was opened on."
            )

    async def _run_read(
        self, fn, *, op: str, realm: Optional[str] = None, commit: bool = False
    ):
        """Acquire a connection (if engine-backed), run *fn*, and emit wire bytes when observed."""
        cb = self._on_wire_bytes
        if cb is None:
            if self._bound:
                return await fn(self.engine_or_connection)
            async with self.engine_or_connection.connect() as conn:
                result = await fn(conn)
                if commit:
                    await conn.commit()
                return result

        async def _observed(conn, *, do_commit: bool):
            instrument_connection(conn)
            tx0, rx0 = connection_wire_bytes(conn)
            result = None
            succeeded = False
            try:
                result = await fn(conn)
                if do_commit:
                    await conn.commit()
                succeeded = True
                return result
            finally:
                tx1, rx1 = connection_wire_bytes(conn)
                d_tx = tx1 - tx0
                d_rx = rx1 - rx0
                if succeeded or d_tx > 0 or d_rx > 0:
                    emit_wire_bytes(
                        cb,
                        realm=realm,
                        op=op,
                        tx_bytes=d_tx,
                        rx_bytes=d_rx,
                        rows=row_count_of(result) if succeeded else 0,
                    )

        if self._bound:
            return await _observed(self.engine_or_connection, do_commit=False)
        async with self.engine_or_connection.connect() as conn:
            return await _observed(conn, do_commit=commit)

    async def _run_in_tx(
        self,
        func,
        user_id: Optional[str] = None,
        *,
        op: str = "write",
        realm: Optional[str] = None,
    ):
        """Helper to run a function block within a transaction and optional audit user context."""
        self._assert_usable()
        # Inside transaction(), a call that named no actor is attributed to the
        # transaction's rather than to nobody.
        user_id = user_id if user_id else self._tx_user_id

        async def _execute_block(conn):
            if user_id:
                await conn.execute(
                    text("SELECT set_config('app.current_user_id', :user_id, true)"),
                    {"user_id": str(user_id)},
                )
            else:
                await conn.execute(text("SELECT set_config('app.current_user_id', '', true)"))
            return await func(conn)

        cb = self._on_wire_bytes
        if cb is None:
            if self._bound:
                if self.engine_or_connection.in_transaction():
                    return await _execute_block(self.engine_or_connection)
                else:
                    async with self.engine_or_connection.begin():
                        return await _execute_block(self.engine_or_connection)
            else:
                async with self.engine_or_connection.begin() as conn:
                    return await _execute_block(conn)

        async def _observed_tx(conn, *, open_tx: bool):
            instrument_connection(conn)
            tx0, rx0 = connection_wire_bytes(conn)
            result = None
            succeeded = False
            try:
                if open_tx:
                    async with conn.begin():
                        result = await _execute_block(conn)
                else:
                    result = await _execute_block(conn)
                succeeded = True
                return result
            finally:
                tx1, rx1 = connection_wire_bytes(conn)
                d_tx = tx1 - tx0
                d_rx = rx1 - rx0
                if succeeded or d_tx > 0 or d_rx > 0:
                    emit_wire_bytes(
                        cb,
                        realm=realm,
                        op=op,
                        tx_bytes=d_tx,
                        rx_bytes=d_rx,
                        rows=row_count_of(result) if succeeded else 0,
                    )

        if self._bound:
            return await _observed_tx(
                self.engine_or_connection,
                open_tx=not self.engine_or_connection.in_transaction(),
            )
        async with self.engine_or_connection.connect() as conn:
            return await _observed_tx(conn, open_tx=True)

    async def _table_exists(
        self, conn: AsyncConnection, table_name: str, realm: Optional[str] = None
    ) -> bool:
        """Check if a table exists in PostgreSQL catalog."""
        self._validate_identifier(table_name)
        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    "realm must be specified when checking table existence in schema_per_realm mode."
                )
            self._validate_identifier(realm)
            query = """
            SELECT 1 
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = :realm AND c.relname = :table_name AND c.relkind = 'r'
            """
            row = await self._fetchrow(conn, query, realm=realm, table_name=table_name)
        else:
            query = """
            SELECT 1 
            FROM pg_class c
            WHERE c.relname = :table_name AND c.relkind = 'r' AND pg_table_is_visible(c.oid)
            """
            row = await self._fetchrow(conn, query, table_name=table_name)
        return row is not None

    async def _table_has_column(
        self,
        conn: AsyncConnection,
        table_name: str,
        realm: Optional[str] = None,
        column_name: str = "embedding",
    ) -> bool:
        """Return True if *table_name* has *column_name*, cached per (realm, table, column)."""
        cached = self._lookup_cached_column(realm, table_name, column_name)
        if cached is not None:
            return cached
        table_ref = self._get_table_ref(table_name, realm)
        row = await self._fetchrow(
            conn, PG_COLUMN_EXISTS_SA_SQL, table_ref=table_ref, col_name=column_name
        )
        if not row or not row["rel_exists"]:
            return False
        present = bool(row["col_exists"])
        self._store_cached_column(realm, table_name, column_name, present)
        return present

    async def _table_has_embedding(
        self, conn: AsyncConnection, table_name: str, realm: Optional[str] = None
    ) -> bool:
        """Return True if the given table has an 'embedding' column."""
        return await self._table_has_column(conn, table_name, realm, "embedding")

    async def _sig_fetch(
        self, conn: AsyncConnection, sql: str, params: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        result = await conn.execute(text(sql), params)
        return [dict(r) for r in result.mappings().all()]

    async def _sig_fetchrow(
        self, conn: AsyncConnection, sql: str, params: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        result = await conn.execute(text(sql), params)
        row = result.mappings().first()
        return dict(row) if row is not None else None

    async def _sig_execute(
        self, conn: AsyncConnection, sql: str, params: Dict[str, Any]
    ) -> None:
        await conn.execute(text(sql), params)

    async def _sig_execute_ddl(self, ddl: str) -> None:
        async def _op(conn):
            await self._execute_ddl(conn, ddl)

        await self._provision(_op)

    async def _sig_get_edge_schema(
        self, conn: AsyncConnection, edge_table: str, realm: str
    ) -> Dict[str, str]:
        return await self.get_edge_schema(conn, edge_table, realm=realm)

    async def _execute_ddl(
        self, conn: AsyncConnection, sql: str, tolerate_existing: bool = True
    ) -> None:
        """Run one provisioning statement, tolerating a concurrent creator.

        The savepoint is the whole point. Unlike the asyncpg client, this one
        runs every statement of a table's provisioning inside a single
        transaction, so an error would poison the transaction and every
        following statement would fail with "current transaction is aborted"
        rather than with anything informative. A nested transaction confines
        the loss to the statement that raced.

        A statement that lost a race has still achieved what the caller wanted.
        Anything else propagates: a table or index silently swallowed becomes a
        wrong answer much later.

        ``tolerate_existing=False`` drops that tolerance, for a statement that
        is not a creation and so has no "someone else already did it" reading.
        See the asyncpg client for why ``REASSIGN OWNED`` is that case.
        """
        try:
            async with conn.begin_nested():
                await conn.execute(text(sql))
        except Exception as e:
            if not (tolerate_existing and is_concurrent_creation(e)):
                raise
            logger.debug("DDL raced with a concurrent creator, ignoring: %s", str(e)[:160])

    async def _provision(self, op, attempts: int = 8):
        """Run a provisioning transaction, retrying if it deadlocks.

        Also the choke point for the poison check: every read and every DDL
        path here goes through it, so a client stashed past its
        ``transaction()`` block fails with this library's message rather than
        SQLAlchemy's about a closed connection.

        Deadlock is unavoidable when several sessions take locks on a schema, a
        trigger function and the catalog in whatever order they arrive, and it
        aborts the whole transaction rather than a single statement -- so it
        cannot be recovered at the savepoint level and the transaction is
        retried entire. PostgreSQL guarantees one participant survives, so the
        losers converge. Jitter keeps replicas from backing off in lockstep and
        deadlocking again on the retry.
        """
        self._assert_usable()
        for attempt in range(1, max(1, attempts) + 1):
            try:
                if self._bound:
                    return await op(self.engine_or_connection)
                async with self.engine_or_connection.begin() as conn:
                    return await op(conn)
            except Exception as e:
                if is_retryable_ddl(e) and attempt < attempts:
                    # Exponential, not linear: contention scales with replica
                    # count and a linear ramp runs out of road.
                    delay = min(2.0, 0.05 * (2 ** (attempt - 1))) * (1.0 + random.random())
                    logger.debug(
                        "Provisioning contended (attempt %d/%d), retrying in %.3fs: %s",
                        attempt,
                        attempts,
                        delay,
                        str(e)[:120],
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

    async def reassign_owned_to(self, role: str) -> None:
        """Give every object this role owns in the current database to *role*.

        The SQLAlchemy counterpart; see the asyncpg method for the deployment
        this repairs, why the reach is the whole database rather than one
        realm, and why the source role is fixed to ``CURRENT_USER``.

        Raises ``ValueError`` for an identifier that is not a bare name.
        """
        self._validate_identifier(role)
        sql = f'REASSIGN OWNED BY CURRENT_USER TO "{role}"'

        async def _op(conn):
            await self._execute_ddl(conn, sql, tolerate_existing=False)

        await self._provision(_op)

    async def purge_record_audit(self, table_name: str, realm: str, record_ids) -> int:
        """Delete the shadow audit rows for specific records. Returns the count.

        The SQLAlchemy counterpart; see the asyncpg method for why both
        ``old_row`` and ``new_row`` have to be matched and why a missing audit
        table is 0 rather than an error.
        """
        self._validate_identifier(table_name)
        if self.schema_per_realm:
            self._validate_identifier(realm)
        ids = self._normalise_ids(record_ids)
        if not ids:
            return 0
        audit_ref = self._get_table_ref(f"{table_name}_audit", realm)

        async def _op(conn):
            present = (
                await conn.execute(text("SELECT to_regclass(:ref) IS NOT NULL"), {"ref": audit_ref})
            ).scalar()
            if not present:
                return 0
            result = await conn.execute(
                text(
                    f"DELETE FROM {audit_ref} WHERE realm = :realm AND ("
                    f"((old_row->>'id')::bigint = ANY(:ids)) OR "
                    f"((new_row->>'id')::bigint = ANY(:ids)))"
                ),
                {"realm": realm, "ids": ids},
            )
            return int(result.rowcount)

        return await self._provision(_op)

    async def realm_exists(self, realm: str) -> bool:
        """Whether this realm exists. See the asyncpg method."""
        self._validate_identifier(realm)

        async def _op(conn):
            if self.schema_per_realm:
                row = (
                    await conn.execute(
                        text(
                            "SELECT 1 FROM information_schema.schemata WHERE schema_name = :realm"
                        ),
                        {"realm": realm},
                    )
                ).first()
                return row is not None
            rows = (
                await conn.execute(
                    text(
                        "SELECT DISTINCT table_name FROM information_schema.columns "
                        "WHERE column_name = 'realm' "
                        "AND table_schema = CURRENT_SCHEMA()"
                    )
                )
            ).fetchall()
            for r in rows:
                ref = self._get_table_ref(r[0])
                hit = (
                    await conn.execute(
                        text(f"SELECT 1 FROM {ref} WHERE realm = :realm LIMIT 1"), {"realm": realm}
                    )
                ).first()
                if hit is not None:
                    return True
            return False

        return await self._provision(_op)

    async def list_realms(self, *, prefix: Optional[str] = None) -> List[str]:
        """Existing realm names, sorted. ``prefix`` matches literally."""

        async def _op(conn):
            if self.schema_per_realm:
                sql = (
                    "SELECT schema_name FROM information_schema.schemata "
                    "WHERE schema_name NOT IN "
                    "('pg_catalog', 'information_schema') "
                    "AND schema_name NOT LIKE 'pg!_%' ESCAPE '!'"
                )
                params: Dict[str, Any] = {}
                if prefix:
                    params["prefix"] = self._like_literal(prefix) + "%"
                    sql += " AND schema_name LIKE :prefix ESCAPE '!'"
                rows = (await conn.execute(text(sql + " ORDER BY 1"), params)).fetchall()
                return sorted(r[0] for r in rows)
            tables = (
                await conn.execute(
                    text(
                        "SELECT DISTINCT table_name FROM information_schema.columns "
                        "WHERE column_name = 'realm' "
                        "AND table_schema = CURRENT_SCHEMA()"
                    )
                )
            ).fetchall()
            found: Set[str] = set()
            for t in tables:
                ref = self._get_table_ref(t[0])
                for r in (await conn.execute(text(f"SELECT DISTINCT realm FROM {ref}"))).fetchall():
                    found.add(r[0])
            if prefix:
                found = {n for n in found if n.startswith(prefix)}
            return sorted(found)

        return await self._provision(_op)

    async def table_exists(self, table_name: str, realm: Optional[str] = None) -> bool:
        """Whether this relation exists. The public form of ``_table_exists``."""

        async def _op(conn):
            return await self._table_exists(conn, table_name, realm)

        return await self._provision(_op)

    async def drop_realm(self, realm: str, *, cascade: bool = True) -> bool:
        """Drop this realm's schema. True if it was there. See the asyncpg method."""
        self._validate_identifier(realm)
        if not self.schema_per_realm:
            raise PostGraphError(
                "drop_realm needs schema_per_realm: without it a realm is a "
                "column value in shared tables, not a schema, and there is "
                "nothing to drop. Use delete_realm to remove its rows."
            )
        existed = await self.realm_exists(realm)

        async def _op(conn):
            await self._execute_ddl(
                conn,
                f'DROP SCHEMA IF EXISTS "{realm}"' + (" CASCADE" if cascade else ""),
                tolerate_existing=False,
            )

        await self._provision(_op)
        for cache in (self._schema_cache, self._promoted_cache, self._col_cache_dict()):
            for key in [k for k in cache if isinstance(k, tuple) and k and k[0] == realm]:
                cache.pop(key, None)
        self._pgm_ready_set().discard((True, realm))
        return existed

    async def tables_containing_text(
        self,
        needle: str,
        *,
        include_realms: Optional[Sequence[str]] = None,
        exclude_realm_prefixes: Optional[Sequence[str]] = None,
    ) -> Set[str]:
        """``{"schema.table"}`` for every table holding *needle*.

        The SQLAlchemy counterpart; see the asyncpg method. Deliberately not
        fast: it is for tests and erasure receipts, not a request path.
        """
        if not isinstance(needle, str) or needle == "":
            raise ValueError("tables_containing_text needs a non-empty needle.")
        pattern = f"%{self._like_literal(needle)}%"
        included = set(include_realms or ())
        excluded = tuple(exclude_realm_prefixes or ())

        async def _list(conn):
            return (
                await conn.execute(
                    text(
                        "SELECT n.nspname, c.relname FROM pg_class c "
                        "JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE c.relkind IN ('r', 'p') "
                        "AND n.nspname NOT IN ('pg_catalog', 'information_schema') "
                        "AND n.nspname NOT LIKE 'pg!_%' ESCAPE '!' "
                        "ORDER BY 1, 2"
                    )
                )
            ).fetchall()

        relations = await self._provision(_list)
        hits: Set[str] = set()
        for schema, table in relations:
            if excluded and schema not in included and any(schema.startswith(p) for p in excluded):
                continue
            if include_realms is not None and schema not in included:
                continue

            async def _probe(conn, schema=schema, table=table):
                return (
                    await conn.execute(
                        text(
                            f'SELECT 1 FROM "{schema}"."{table}" t '
                            f"WHERE t::text LIKE :pattern ESCAPE '!' LIMIT 1"
                        ),
                        {"pattern": pattern},
                    )
                ).first()

            try:
                found = await self._provision(_probe)
            except Exception as e:  # noqa: BLE001
                logger.debug("Skipping %s.%s during text scan: %s", schema, table, str(e)[:120])
                continue
            if found is not None:
                hits.add(f"{schema}.{table}")
        return hits

    @staticmethod
    async def ensure_database(
        dsn: str, *, database: str, maintenance_database: str = "postgres"
    ) -> str:
        """Create *database* if it is absent; return a DSN pointing at it.

        The SQLAlchemy counterpart; see the asyncpg method for the validation,
        the deploy-herd race and why the DSN is rewritten on the way out.
        Runs on an AUTOCOMMIT connection, since ``CREATE DATABASE`` cannot be
        inside a transaction and SQLAlchemy opens one otherwise.
        """
        from sqlalchemy.ext.asyncio import create_async_engine

        SQLAlchemyPostGraph._validate_database_name(database, what="database")
        SQLAlchemyPostGraph._validate_database_name(
            maintenance_database, what="maintenance_database"
        )

        def _with_path(target: str) -> str:
            parsed = urlsplit(dsn)
            return urlunsplit(parsed._replace(path=f"/{target}"))

        engine = create_async_engine(_with_path(maintenance_database)).execution_options(
            isolation_level="AUTOCOMMIT"
        )
        try:
            async with engine.connect() as conn:
                exists = (
                    await conn.execute(
                        text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": database}
                    )
                ).scalar()
                if not exists:
                    try:
                        await conn.execute(text(f'CREATE DATABASE "{database}"'))
                    except Exception as e:  # noqa: BLE001
                        # A lost race is success: the database exists. Both
                        # shapes it takes -- 42P04, and a unique violation on
                        # pg_database's own index -- are concurrent creation.
                        if not is_concurrent_creation(e):
                            raise PostGraphError(
                                f"ensure_database could not create {database!r}: {e}."
                            ) from e
                        logger.debug("Database %r created concurrently.", database)
        except PostGraphError:
            raise
        except Exception as e:  # noqa: BLE001
            raise PostGraphError(
                f"ensure_database could not reach the maintenance database "
                f"{maintenance_database!r} in order to create {database!r}: {e}."
            ) from e
        finally:
            await engine.dispose()
        return _with_path(database)

    @asynccontextmanager
    async def transaction(
        self, *, user_id: str, idle_in_transaction_timeout_ms: Optional[int] = None
    ):
        """One transaction spanning several calls; yields a client bound to it.

        The SQLAlchemy counterpart; see the asyncpg method for why the actor is
        remembered, why nesting is refused, why the timeout is ``SET LOCAL``
        and why the yielded client is poisoned on exit.
        """
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(
                "transaction() requires a non-empty user_id: it is the actor "
                "every write in the block is attributed to."
            )
        if self._tx_user_id is not None:
            raise NestedTransactionError(
                "transaction() is already open on this client. A nested block "
                "would be a SAVEPOINT whose exit commits nothing, so a caller "
                "believing it had committed would be wrong with nothing to "
                "say so. Use the client you were given."
            )
        ms = idle_in_transaction_timeout_ms
        if ms is not None and (isinstance(ms, bool) or not isinstance(ms, int) or ms <= 0):
            raise ValueError(f"idle_in_transaction_timeout_ms must be a positive int, got {ms!r}.")

        target = self.engine_or_connection
        own_connection = not isinstance(target, AsyncConnection)
        conn = await target.connect() if own_connection else target
        cb = self._on_wire_bytes
        if cb is not None or self._track_wire_bytes:
            instrument_connection(conn)
        scoped = SQLAlchemyPostGraph(
            conn,
            schema_per_realm=self.schema_per_realm,
            enable_value_learning=self.enable_value_learning,
            enable_pgm=self.enable_pgm,
            on_wire_bytes=cb,
            track_wire_bytes=self._track_wire_bytes,
        )
        scoped._tx_user_id = user_id
        scoped._schema_cache = self._schema_cache
        scoped._promoted_cache = self._promoted_cache
        scoped._column_cache = self._col_cache_dict()
        scoped._signal_specs = self._signal_specs_dict()
        scoped._pgm_tables_ready = self._pgm_ready_set()
        scoped._pg_supports_json_table = self._pg_supports_json_table
        framing_tx = 0
        framing_rx = 0
        if cb is not None:
            ftx0, frx0 = connection_wire_bytes(conn)
        tx = await conn.begin()
        try:
            if ms is not None:
                await conn.execute(
                    text(f"SET LOCAL idle_in_transaction_session_timeout = '{ms}ms'")
                )
            if cb is not None:
                ftx1, frx1 = connection_wire_bytes(conn)
                framing_tx += ftx1 - ftx0
                framing_rx += frx1 - frx0
            yield scoped
        except BaseException:
            try:
                if cb is not None:
                    ftx0, frx0 = connection_wire_bytes(conn)
                await tx.rollback()
                if cb is not None:
                    ftx1, frx1 = connection_wire_bytes(conn)
                    framing_tx += ftx1 - ftx0
                    framing_rx += frx1 - frx0
            except Exception as rollback_error:  # noqa: BLE001
                logger.warning(
                    "Rollback failed after an error in transaction(); the "
                    "original exception is being re-raised: %s",
                    rollback_error,
                )
            raise
        else:
            try:
                if cb is not None:
                    ftx0, frx0 = connection_wire_bytes(conn)
                await tx.commit()
                if cb is not None:
                    ftx1, frx1 = connection_wire_bytes(conn)
                    framing_tx += ftx1 - ftx0
                    framing_rx += frx1 - frx0
            except Exception as e:  # noqa: BLE001
                raise CommitFailedError(
                    f"The transaction body completed and COMMIT failed: {e}. "
                    f"Any effect outside the database has happened; whether "
                    f"the writes are durable is unknown."
                ) from e
        finally:
            scoped._poisoned = True
            if cb is not None and (framing_tx > 0 or framing_rx > 0):
                emit_wire_bytes(
                    cb,
                    realm=None,
                    op="transaction_framing",
                    tx_bytes=framing_tx,
                    rx_bytes=framing_rx,
                    rows=0,
                )
            if own_connection:
                await conn.close()

    @asynccontextmanager
    async def reading(self, *, idle_in_transaction_timeout_ms: Optional[int] = None):
        """Read-only session spanning several reads over a single connection & transaction.

        SQLAlchemy counterpart of :meth:`AsyncPostGraph.reading`. Reuses a
        single connection and opens a PostgreSQL ``READ ONLY`` transaction when
        not already inside an outer transaction. The yielded client is poisoned
        on exit.
        """
        self._assert_usable()
        ms = idle_in_transaction_timeout_ms
        if ms is not None and (isinstance(ms, bool) or not isinstance(ms, int) or ms <= 0):
            raise ValueError(f"idle_in_transaction_timeout_ms must be a positive int, got {ms!r}.")

        target = self.engine_or_connection
        own_connection = not isinstance(target, AsyncConnection)
        conn = await target.connect() if own_connection else target
        cb = self._on_wire_bytes
        if cb is not None or self._track_wire_bytes:
            instrument_connection(conn)
        scoped = SQLAlchemyPostGraph(
            conn,
            schema_per_realm=self.schema_per_realm,
            enable_value_learning=self.enable_value_learning,
            enable_pgm=self.enable_pgm,
            on_wire_bytes=cb,
            track_wire_bytes=self._track_wire_bytes,
        )
        scoped._schema_cache = self._schema_cache
        scoped._promoted_cache = self._promoted_cache
        scoped._column_cache = self._col_cache_dict()
        scoped._signal_specs = self._signal_specs_dict()
        scoped._pgm_tables_ready = self._pgm_ready_set()
        scoped._pg_supports_json_table = self._pg_supports_json_table
        framing_tx = 0
        framing_rx = 0
        try:
            if conn.in_transaction():
                if ms is not None:
                    if cb is not None:
                        ftx0, frx0 = connection_wire_bytes(conn)
                    await conn.execute(
                        text(f"SET LOCAL idle_in_transaction_session_timeout = '{ms}ms'")
                    )
                    if cb is not None:
                        ftx1, frx1 = connection_wire_bytes(conn)
                        framing_tx += ftx1 - ftx0
                        framing_rx += frx1 - frx0
                yield scoped
            else:
                if cb is not None:
                    ftx0, frx0 = connection_wire_bytes(conn)
                tx = await conn.begin()
                try:
                    await conn.execute(text("SET TRANSACTION READ ONLY"))
                    if ms is not None:
                        await conn.execute(
                            text(f"SET LOCAL idle_in_transaction_session_timeout = '{ms}ms'")
                        )
                    if cb is not None:
                        ftx1, frx1 = connection_wire_bytes(conn)
                        framing_tx += ftx1 - ftx0
                        framing_rx += frx1 - frx0
                    yield scoped
                except BaseException:
                    try:
                        if cb is not None:
                            ftx0, frx0 = connection_wire_bytes(conn)
                        await tx.rollback()
                        if cb is not None:
                            ftx1, frx1 = connection_wire_bytes(conn)
                            framing_tx += ftx1 - ftx0
                            framing_rx += frx1 - frx0
                    except Exception as rollback_error:  # noqa: BLE001
                        logger.warning(
                            "Rollback failed after an error in reading(); "
                            "original exception is being re-raised: %s",
                            rollback_error,
                        )
                    raise
                else:
                    if cb is not None:
                        ftx0, frx0 = connection_wire_bytes(conn)
                    await tx.commit()
                    if cb is not None:
                        ftx1, frx1 = connection_wire_bytes(conn)
                        framing_tx += ftx1 - ftx0
                        framing_rx += frx1 - frx0
        finally:
            scoped._poisoned = True
            if cb is not None and (framing_tx > 0 or framing_rx > 0):
                emit_wire_bytes(
                    cb,
                    realm=None,
                    op="reading_framing",
                    tx_bytes=framing_tx,
                    rx_bytes=framing_rx,
                    rows=0,
                )
            if own_connection:
                await conn.close()

    async def create_vertex_table(
        self,
        table_name: str,
        realm: Optional[str] = None,
        vector_dim: Optional[int] = None,
        vector_columns: Optional[Dict[str, int]] = None,
        temporal_keys: Optional[Sequence[str]] = None,
        promoted_keys: Optional[Sequence[str]] = None,
        audited: bool = True,
        history: bool = True,
        gin_opclass: Optional[str] = "jsonb_ops",
        signals: bool = False,
    ):
        """Create a new vertex table and its associated shadow tables, indexes, and triggers.

        ``audited=False`` skips the shadow audit table and its trigger, for
        tables whose every write does not need recording -- caches, scratch
        realms, high-churn queues where the audit table would outgrow the data
        it shadows. Re-running with ``audited=False`` on a table that was
        audited drops the trigger, so auditing genuinely stops; rows already
        recorded are left alone and removed only by :meth:`drop_audit_table`.

        ``history=False`` skips creating the append-only ``{table_name}_data``
        shadow table and its indexes.

        ``temporal_keys=()`` omits the default ``t_created`` / ``t_expired``
        generated columns and their indexes on non-temporal tables.

        ``gin_opclass`` controls the default GIN index on ``payload``:
        ``"jsonb_ops"`` (default), ``"jsonb_path_ops"``, or ``None``.
        """
        self._validate_identifier(table_name)
        gin_opclass = self._validate_gin_opclass(gin_opclass)
        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    "realm must be specified in schema_per_realm mode when creating a table."
                )
            self._validate_identifier(realm)

        table_ref = self._get_table_ref(table_name, realm)
        audit_table_ref = self._get_table_ref(f"{table_name}_audit", realm)
        data_table_ref = self._get_table_ref(f"{table_name}_data", realm) if history else None

        # Resolve schema prefix for triggers/functions
        if self.schema_per_realm:
            schema_prefix = f'"{realm}".'
        else:
            schema_prefix = ""

        async def _op(conn):
            if self.schema_per_realm:
                await self._execute_ddl(conn, (f'CREATE SCHEMA IF NOT EXISTS "{realm}"'))

            # Create trigger function for updated_at
            await self._execute_ddl(
                conn,
                (
                    f"""
                CREATE OR REPLACE FUNCTION {schema_prefix}update_modified_column()
                RETURNS TRIGGER AS $$
                BEGIN
                    NEW.updated_at = now();
                    RETURN NEW;
                END;
                $$ language 'plpgsql';
            """
                ),
            )

            # Create shared trigger function for auditing
            await self._execute_ddl(
                conn,
                (
                    f"""
                CREATE OR REPLACE FUNCTION {schema_prefix}audit_trigger_func()
                RETURNS TRIGGER AS $$
                DECLARE
                    v_user_id TEXT;
                    v_old_row JSONB := NULL;
                    v_new_row JSONB := NULL;
                    v_realm TEXT;
                BEGIN
                    v_user_id := NULLIF(current_setting('app.current_user_id', true), '');
                    
                    IF (TG_OP = 'DELETE') THEN
                        v_old_row := to_jsonb(OLD);
                        v_realm := OLD.realm;
                    ELSIF (TG_OP = 'UPDATE') THEN
                        v_old_row := to_jsonb(OLD);
                        v_new_row := to_jsonb(NEW);
                        v_realm := NEW.realm;
                    ELSIF (TG_OP = 'INSERT') THEN
                        v_new_row := to_jsonb(NEW);
                        v_realm := NEW.realm;
                    END IF;

                    EXECUTE format(
                        'INSERT INTO %I.%I (realm, action, changed_by, old_row, new_row) VALUES ($1, $2, $3, $4, $5)',
                        TG_TABLE_SCHEMA, TG_TABLE_NAME || '_audit'
                    ) USING v_realm, TG_OP, v_user_id, v_old_row, v_new_row;

                    IF (TG_OP = 'DELETE') THEN
                        RETURN OLD;
                    ELSE
                        RETURN NEW;
                    END IF;
                END;
                $$ LANGUAGE plpgsql;
            """
                ),
            )

            # 1. Create main table
            query = f"""
            CREATE TABLE IF NOT EXISTS {table_ref} (
                realm TEXT NOT NULL,
                id BIGSERIAL,
                space VARCHAR(255) DEFAULT 'default' NOT NULL,
                uuid UUID DEFAULT gen_random_uuid() NOT NULL,
                fqid TEXT GENERATED ALWAYS AS (realm || '/' || '{table_name}' || '/' || id::text) STORED NOT NULL,
                payload JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (realm, id)
            );
            """
            await self._execute_ddl(conn, (query))
            await self._execute_ddl(
                conn,
                (
                    f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS space VARCHAR(255) DEFAULT 'default';"
                ),
            )
            await self._execute_ddl(
                conn,
                (
                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_space" ON {table_ref} (realm, space);'
                ),
            )
            await self._execute_ddl(
                conn,
                (
                    f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS fqid TEXT GENERATED ALWAYS AS (realm || '/' || '{table_name}' || '/' || id::text) STORED;"
                ),
            )
            await self._execute_ddl(
                conn,
                (
                    f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS uuid UUID DEFAULT gen_random_uuid();"
                ),
            )
            # Hot payload keys as generated, indexed columns; see promoted.py.
            for _stmt in _promoted.all_column_ddl(
                table_ref, table_name, temporal_keys, promoted_keys
            ):
                await self._execute_ddl(conn, (_stmt))
            self._promoted_cache.pop((realm, table_name), None)
            await self._execute_ddl(
                conn,
                (
                    f'CREATE UNIQUE INDEX IF NOT EXISTS "idx_{table_name}_uuid" ON {table_ref} (uuid);'
                ),
            )
            if signals:
                await self._execute_ddl(
                    conn,
                    f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS signals JSONB NOT NULL DEFAULT '{{}}'::jsonb;",
                )
                self._store_cached_column(realm, table_name, "signals", True)
            elif self._lookup_cached_column(realm, table_name, "signals") is not True:
                self._store_cached_column(realm, table_name, "signals", False)

            # 2. Create shadow audit table, unless the table is declared unaudited
            if audited:
                audit_query = f"""
                CREATE TABLE IF NOT EXISTS {audit_table_ref} (
                    audit_id BIGSERIAL PRIMARY KEY,
                    realm TEXT NOT NULL,
                    space VARCHAR(255) DEFAULT 'default',
                    action TEXT NOT NULL,
                    changed_by TEXT,
                    changed_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    old_row JSONB,
                    new_row JSONB
                );
                """
                await self._execute_ddl(conn, (audit_query))

            # 3. Create append-only data table (unless history=False)
            if history and data_table_ref is not None:
                data_query = f"""
                CREATE TABLE IF NOT EXISTS {data_table_ref} (
                    data_id BIGSERIAL PRIMARY KEY,
                    realm TEXT NOT NULL,
                    id BIGINT NOT NULL,
                    space VARCHAR(255) DEFAULT 'default' NOT NULL,
                    payload JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (realm, id) REFERENCES {table_ref}(realm, id) ON DELETE CASCADE
                );
                """
                await self._execute_ddl(conn, (data_query))
                await self._execute_ddl(
                    conn,
                    (
                        f"ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS space VARCHAR(255) DEFAULT 'default';"
                    ),
                )
                await self._execute_ddl(
                    conn,
                    (
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_space" ON {data_table_ref} (realm, space);'
                    ),
                )
                await self._execute_ddl(
                    conn,
                    (
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_id" ON {data_table_ref} (realm, id);'
                    ),
                )
                await self._execute_ddl(
                    conn,
                    (
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_payload" ON {data_table_ref} USING gin (payload);'
                    ),
                )

            # 4. Add vector columns. Must run after the data table exists (if
            # history=True), since the embedding column is added to both tables.
            if vector_dim and vector_dim > 0:
                try:
                    await self._execute_ddl(conn, ("CREATE EXTENSION IF NOT EXISTS vector;"))
                    await self._execute_ddl(
                        conn,
                        (
                            f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS embedding vector({vector_dim});"
                        ),
                    )
                    await self._execute_ddl(
                        conn,
                        (
                            f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_embedding" ON {table_ref} USING hnsw (embedding vector_cosine_ops);'
                        ),
                    )
                    if data_table_ref is not None:
                        await self._execute_ddl(
                            conn,
                            (
                                f"ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS embedding vector({vector_dim});"
                            ),
                        )
                        await self._execute_ddl(
                            conn,
                            (
                                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_embedding" ON {data_table_ref} USING hnsw (embedding vector_cosine_ops);'
                            ),
                        )
                except Exception as e:
                    raise PostGraphError(
                        f"Failed to initialize pgvector extension or embedding column for table '{table_name}': {e}"
                    )

            if vector_columns:
                try:
                    await self._execute_ddl(conn, ("CREATE EXTENSION IF NOT EXISTS vector;"))
                    for col_name, dim in vector_columns.items():
                        self._validate_identifier(col_name)
                        await self._execute_ddl(
                            conn,
                            (
                                f'ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS "{col_name}" vector({dim});'
                            ),
                        )
                        await self._execute_ddl(
                            conn,
                            (
                                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_{col_name}" ON {table_ref} USING hnsw ("{col_name}" vector_cosine_ops);'
                            ),
                        )
                        if data_table_ref is not None:
                            await self._execute_ddl(
                                conn,
                                (
                                    f'ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS "{col_name}" vector({dim});'
                                ),
                            )
                            await self._execute_ddl(
                                conn,
                                (
                                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_{col_name}" ON {data_table_ref} USING hnsw ("{col_name}" vector_cosine_ops);'
                                ),
                            )
                except Exception as e:
                    raise PostGraphError(
                        f"Failed to add vector columns to table '{table_name}': {e}"
                    )

            # 4b. Create GIN index on payload (unless gin_opclass=None)
            if gin_opclass == "jsonb_ops":
                await self._execute_ddl(
                    conn,
                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_payload" ON {table_ref} USING gin (payload);',
                )
            elif gin_opclass == "jsonb_path_ops":
                await self._execute_ddl(
                    conn,
                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_payload" ON {table_ref} USING gin (payload jsonb_path_ops);',
                )

            await self._execute_ddl(
                conn, (f'DROP TRIGGER IF EXISTS "update_{table_name}_modtime" ON {table_ref};')
            )
            await self._execute_ddl(
                conn,
                (
                    f"""
                CREATE TRIGGER "update_{table_name}_modtime"
                BEFORE UPDATE ON {table_ref}
                FOR EACH ROW
                EXECUTE FUNCTION {schema_prefix}update_modified_column();
            """
                ),
            )

            # 5. Create trigger for auditing
            # The drop runs unconditionally so that re-declaring an existing
            # table as unaudited actually stops the auditing; what it already
            # recorded is removed only by an explicit drop_audit_table call.
            await self._execute_ddl(
                conn, (f'DROP TRIGGER IF EXISTS "audit_{table_name}_trigger" ON {table_ref};')
            )
            if audited:
                await self._execute_ddl(
                    conn,
                    (
                        f"""
                    CREATE TRIGGER "audit_{table_name}_trigger"
                    AFTER INSERT OR UPDATE OR DELETE ON {table_ref}
                    FOR EACH ROW
                    EXECUTE FUNCTION {schema_prefix}audit_trigger_func();
                """
                    ),
                )

        await self._provision(_op)
        self._record_vector_columns_created(
            realm, table_name, vector_dim, vector_columns, history=history
        )

    async def create_edge_table(
        self,
        table_name: Optional[str] = None,
        *,
        from_vertex_table: str,
        to_vertex_table: str,
        cascade_delete_from: bool = False,
        cascade_delete_to: bool = False,
        realm: Optional[str] = None,
        vector_dim: Optional[int] = None,
        vector_columns: Optional[Dict[str, int]] = None,
        temporal_keys: Optional[Sequence[str]] = None,
        promoted_keys: Optional[Sequence[str]] = None,
        audited: bool = True,
        history: bool = True,
        gin_opclass: Optional[str] = "jsonb_ops",
        signals: bool = False,
    ):
        """Create a new edge table linking two vertex tables, plus shadow tables and constraints.

        ``audited=False`` skips the shadow audit table and its trigger, for
        tables whose every write does not need recording -- caches, scratch
        realms, high-churn queues where the audit table would outgrow the data
        it shadows. Re-running with ``audited=False`` on a table that was
        audited drops the trigger, so auditing genuinely stops; rows already
        recorded are left alone and removed only by :meth:`drop_audit_table`.

        ``history=False`` skips creating the append-only ``{table_name}_data``
        shadow table and its indexes.

        ``temporal_keys=()`` omits the default ``t_created`` / ``t_expired``
        generated columns and their indexes on non-temporal edge tables.

        ``gin_opclass`` controls the default GIN index on ``payload``:
        ``"jsonb_ops"`` (default), ``"jsonb_path_ops"``, or ``None``.
        """
        # Validate vertex table identifiers
        self._validate_identifier(from_vertex_table)
        self._validate_identifier(to_vertex_table)
        gin_opclass = self._validate_gin_opclass(gin_opclass)

        # Determine effective edge table name: default is "{from}TO{to}" if not provided
        if not table_name:
            table_name = f"{from_vertex_table}TO{to_vertex_table}"
        else:
            self._validate_identifier(table_name)

        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    "realm must be specified in schema_per_realm mode when creating an edge table."
                )
            self._validate_identifier(realm)

        table_ref = self._get_table_ref(table_name, realm)
        audit_table_ref = self._get_table_ref(f"{table_name}_audit", realm)
        data_table_ref = self._get_table_ref(f"{table_name}_data", realm) if history else None
        from_vertex_ref = self._get_table_ref(from_vertex_table, realm)
        to_vertex_ref = self._get_table_ref(to_vertex_table, realm)

        # Resolve schema prefix for triggers/functions
        if self.schema_per_realm:
            schema_prefix = f'"{realm}".'
        else:
            schema_prefix = ""

        async def _op(conn):
            # Check that from_vertex_table and to_vertex_table exist
            if not await self._table_exists(conn, from_vertex_table, realm=realm):
                raise TableNotFoundError(
                    f"Referenced from_vertex_table '{from_vertex_table}' does not exist."
                )
            if not await self._table_exists(conn, to_vertex_table, realm=realm):
                raise TableNotFoundError(
                    f"Referenced to_vertex_table '{to_vertex_table}' does not exist."
                )

            # 1. Create main edge table
            query = f"""
            CREATE TABLE IF NOT EXISTS {table_ref} (
                realm TEXT NOT NULL,
                id BIGSERIAL,
                space VARCHAR(255) DEFAULT 'default' NOT NULL,
                uuid UUID DEFAULT gen_random_uuid() NOT NULL,
                fqid TEXT GENERATED ALWAYS AS (realm || '/' || '{table_name}' || '/' || id::text) STORED NOT NULL,
                from_id BIGINT NOT NULL,
                to_id BIGINT NOT NULL,
                relation_type TEXT NOT NULL,
                payload JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (realm, id),
                FOREIGN KEY (realm, from_id) REFERENCES {from_vertex_ref}(realm, id) ON DELETE CASCADE,
                FOREIGN KEY (realm, to_id) REFERENCES {to_vertex_ref}(realm, id) ON DELETE CASCADE
            );
            """
            await self._execute_ddl(conn, (query))
            await self._execute_ddl(
                conn,
                (
                    f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS space VARCHAR(255) DEFAULT 'default';"
                ),
            )
            await self._execute_ddl(
                conn,
                (
                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_space" ON {table_ref} (realm, space);'
                ),
            )
            await self._execute_ddl(
                conn,
                (
                    f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS fqid TEXT GENERATED ALWAYS AS (realm || '/' || '{table_name}' || '/' || id::text) STORED;"
                ),
            )
            await self._execute_ddl(
                conn,
                (
                    f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS uuid UUID DEFAULT gen_random_uuid();"
                ),
            )
            # Hot payload keys as generated, indexed columns; see promoted.py.
            for _stmt in _promoted.all_column_ddl(
                table_ref, table_name, temporal_keys, promoted_keys
            ):
                await self._execute_ddl(conn, (_stmt))
            self._promoted_cache.pop((realm, table_name), None)
            await self._execute_ddl(
                conn,
                (
                    f'CREATE UNIQUE INDEX IF NOT EXISTS "idx_{table_name}_uuid" ON {table_ref} (uuid);'
                ),
            )
            if signals:
                await self._execute_ddl(
                    conn,
                    f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS signals JSONB NOT NULL DEFAULT '{{}}'::jsonb;",
                )
                self._store_cached_column(realm, table_name, "signals", True)
            elif self._lookup_cached_column(realm, table_name, "signals") is not True:
                self._store_cached_column(realm, table_name, "signals", False)

            # 2. Create shadow audit table, unless the table is declared unaudited
            if audited:
                audit_query = f"""
                CREATE TABLE IF NOT EXISTS {audit_table_ref} (
                    audit_id BIGSERIAL PRIMARY KEY,
                    realm TEXT NOT NULL,
                    space VARCHAR(255) DEFAULT 'default',
                    action TEXT NOT NULL,
                    changed_by TEXT,
                    changed_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    old_row JSONB,
                    new_row JSONB
                );
                """
                await self._execute_ddl(conn, (audit_query))

            # 3. Create append-only data table (unless history=False)
            if history and data_table_ref is not None:
                data_query = f"""
                CREATE TABLE IF NOT EXISTS {data_table_ref} (
                    data_id BIGSERIAL PRIMARY KEY,
                    realm TEXT NOT NULL,
                    id BIGINT NOT NULL,
                    space VARCHAR(255) DEFAULT 'default' NOT NULL,
                    payload JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (realm, id) REFERENCES {table_ref}(realm, id) ON DELETE CASCADE
                );
                """
                await self._execute_ddl(conn, (data_query))
                await self._execute_ddl(
                    conn,
                    (
                        f"ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS space VARCHAR(255) DEFAULT 'default';"
                    ),
                )
                await self._execute_ddl(
                    conn,
                    (
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_space" ON {data_table_ref} (realm, space);'
                    ),
                )
                await self._execute_ddl(
                    conn,
                    (
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_id" ON {data_table_ref} (realm, id);'
                    ),
                )
                await self._execute_ddl(
                    conn,
                    (
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_payload" ON {data_table_ref} USING gin (payload);'
                    ),
                )

            # 3a. Create indexes (both outgoing from_id and incoming to_id, plus optional payload GIN)
            await self._execute_ddl(
                conn,
                (
                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_from" ON {table_ref} (realm, from_id);'
                ),
            )
            await self._execute_ddl(
                conn,
                (
                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_to" ON {table_ref} (realm, to_id);'
                ),
            )
            if gin_opclass == "jsonb_ops":
                await self._execute_ddl(
                    conn,
                    (
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_payload" ON {table_ref} USING gin (payload);'
                    ),
                )
            elif gin_opclass == "jsonb_path_ops":
                await self._execute_ddl(
                    conn,
                    (
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_payload" ON {table_ref} USING gin (payload jsonb_path_ops);'
                    ),
                )

            # 3b. Add vector columns
            if vector_dim and vector_dim > 0:
                try:
                    await self._execute_ddl(conn, ("CREATE EXTENSION IF NOT EXISTS vector;"))
                    await self._execute_ddl(
                        conn,
                        (
                            f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS embedding vector({vector_dim});"
                        ),
                    )
                    await self._execute_ddl(
                        conn,
                        (
                            f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_embedding" ON {table_ref} USING hnsw (embedding vector_cosine_ops);'
                        ),
                    )
                    if data_table_ref is not None:
                        await self._execute_ddl(
                            conn,
                            (
                                f"ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS embedding vector({vector_dim});"
                            ),
                        )
                        await self._execute_ddl(
                            conn,
                            (
                                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_embedding" ON {data_table_ref} USING hnsw (embedding vector_cosine_ops);'
                            ),
                        )
                except Exception as e:
                    raise PostGraphError(
                        f"Failed to initialize pgvector extension or embedding column for edge table '{table_name}': {e}"
                    )

            if vector_columns:
                try:
                    await self._execute_ddl(conn, ("CREATE EXTENSION IF NOT EXISTS vector;"))
                    for col_name, dim in vector_columns.items():
                        self._validate_identifier(col_name)
                        await self._execute_ddl(
                            conn,
                            (
                                f'ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS "{col_name}" vector({dim});'
                            ),
                        )
                        await self._execute_ddl(
                            conn,
                            (
                                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_{col_name}" ON {table_ref} USING hnsw ("{col_name}" vector_cosine_ops);'
                            ),
                        )
                        if data_table_ref is not None:
                            await self._execute_ddl(
                                conn,
                                (
                                    f'ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS "{col_name}" vector({dim});'
                                ),
                            )
                            await self._execute_ddl(
                                conn,
                                (
                                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_{col_name}" ON {data_table_ref} USING hnsw ("{col_name}" vector_cosine_ops);'
                                ),
                            )
                except Exception as e:
                    raise PostGraphError(
                        f"Failed to add vector columns to edge table '{table_name}': {e}"
                    )

            # 4. Create trigger for updated_at
            await self._execute_ddl(
                conn, (f'DROP TRIGGER IF EXISTS "update_{table_name}_modtime" ON {table_ref};')
            )
            await self._execute_ddl(
                conn,
                (
                    f"""
                CREATE TRIGGER "update_{table_name}_modtime"
                BEFORE UPDATE ON {table_ref}
                FOR EACH ROW
                EXECUTE FUNCTION {schema_prefix}update_modified_column();
            """
                ),
            )

            # 5. Create trigger for auditing
            # The drop runs unconditionally so that re-declaring an existing
            # table as unaudited actually stops the auditing; what it already
            # recorded is removed only by an explicit drop_audit_table call.
            await self._execute_ddl(
                conn, (f'DROP TRIGGER IF EXISTS "audit_{table_name}_trigger" ON {table_ref};')
            )
            if audited:
                await self._execute_ddl(
                    conn,
                    (
                        f"""
                    CREATE TRIGGER "audit_{table_name}_trigger"
                    AFTER INSERT OR UPDATE OR DELETE ON {table_ref}
                    FOR EACH ROW
                    EXECUTE FUNCTION {schema_prefix}audit_trigger_func();
                """
                    ),
                )

            # 6. Create custom cascade delete trigger if either boolean is True
            await self._execute_ddl(
                conn,
                (f'DROP TRIGGER IF EXISTS "cascade_delete_trigger_{table_name}" ON {table_ref};'),
            )
            await self._execute_ddl(
                conn,
                (f'DROP FUNCTION IF EXISTS {schema_prefix}"cascade_delete_func_{table_name}"();'),
            )
            if cascade_delete_from or cascade_delete_to:
                from_clause = (
                    f"DELETE FROM {from_vertex_ref} WHERE realm = OLD.realm AND id = OLD.from_id;"
                    if cascade_delete_from
                    else ""
                )
                to_clause = (
                    f"DELETE FROM {to_vertex_ref} WHERE realm = OLD.realm AND id = OLD.to_id;"
                    if cascade_delete_to
                    else ""
                )

                await self._execute_ddl(
                    conn,
                    (
                        f"""
                    CREATE OR REPLACE FUNCTION {schema_prefix}"cascade_delete_func_{table_name}"()
                    RETURNS TRIGGER AS $$
                    BEGIN
                        {from_clause}
                        {to_clause}
                        RETURN OLD;
                    END;
                    $$ LANGUAGE plpgsql;
                """
                    ),
                )
                await self._execute_ddl(
                    conn,
                    (
                        f"""
                    CREATE TRIGGER "cascade_delete_trigger_{table_name}"
                    AFTER DELETE ON {table_ref}
                    FOR EACH ROW
                    EXECUTE FUNCTION {schema_prefix}"cascade_delete_func_{table_name}"();
                """
                    ),
                )

        await self._provision(_op)
        self._record_vector_columns_created(
            realm, table_name, vector_dim, vector_columns, history=history
        )

        # Clear cached schema as a new edge is declared
        cache_key = (realm, table_name) if self.schema_per_realm else table_name
        self._schema_cache.pop(cache_key, None)

    async def add_vertex(
        self,
        table_name: str,
        realm: str,
        vertex_id: Optional[Union[str, int]] = None,
        payload: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
        embeddings: Optional[Dict[str, List[float]]] = None,
        user_id: Optional[str] = None,
        space: Optional[str] = "default",
        sync_sequence: bool = True,
    ) -> Vertex:
        """Add a new vertex. Raises TableExistsError if it already exists."""
        self._validate_identifier(table_name)
        if space == RESERVED_SPACE_ALL:
            raise ReservedSpaceError(
                f"'{RESERVED_SPACE_ALL}' is a reserved space name and cannot be used for creation. It is only valid as a query-time filter."
            )
        payload_json = json.dumps(payload or {})
        table_ref = self._get_table_ref(table_name, realm)
        vec_str = f"[{','.join(str(x) for x in embedding)}]" if embedding else None
        eff_space = space or "default"

        async def _op(conn):
            nonlocal vertex_id
            table_ref_pg = (
                f'"{realm}"."{table_name}"' if self.schema_per_realm else f'"{table_name}"'
            )
            if vertex_id is None:
                seq_query = f"SELECT nextval(pg_get_serial_sequence('{table_ref_pg}', 'id'))"
                v_id_int = (await conn.execute(text(seq_query))).scalar()
            else:
                v_id_int = (
                    int(str(vertex_id).split("/")[-1]) if "/" in str(vertex_id) else int(vertex_id)
                )

            v_id_str = str(v_id_int)

            try:
                has_emb = (
                    await self._table_has_embedding(conn, table_name, realm)
                    if vec_str
                    else False
                )
                if vec_str and has_emb:
                    query = f"""
                    INSERT INTO {table_ref} (realm, id, space, payload, embedding)
                    VALUES (:realm, :id, :space, CAST(:payload AS JSONB), CAST(:vec AS vector))
                    RETURNING realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text, CAST(embedding AS TEXT) AS embedding_text
                    """
                    kwargs = {
                        "realm": realm,
                        "id": v_id_int,
                        "space": eff_space,
                        "payload": payload_json,
                        "vec": vec_str,
                    }
                else:
                    query = f"""
                    INSERT INTO {table_ref} (realm, id, space, payload)
                    VALUES (:realm, :id, :space, CAST(:payload AS JSONB))
                    RETURNING realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text
                    """
                    kwargs = {
                        "realm": realm,
                        "id": v_id_int,
                        "space": eff_space,
                        "payload": payload_json,
                    }

                row = await self._fetchrow(conn, query, **kwargs)
                if vertex_id is not None and should_sync_sequence(v_id_int, sync_sequence):
                    await conn.execute(
                        text(sequence_advance_sql(table_ref_pg, param=":seq_id")),
                        {"seq_id": v_id_int},
                    )

                emb_dict = None
                if embeddings:
                    set_parts = []
                    up_params: Dict[str, Any] = {"_emb_realm": realm, "_emb_id": row["id"]}
                    for i, (col_name, vec) in enumerate(embeddings.items()):
                        self._validate_identifier(col_name)
                        pname = f"_emb_v{i}"
                        up_params[pname] = f"[{','.join(str(x) for x in vec)}]"
                        set_parts.append(f'"{col_name}" = CAST(:{pname} AS vector)')
                    if set_parts:
                        await conn.execute(
                            text(
                                f"UPDATE {table_ref} SET {', '.join(set_parts)} WHERE realm = :_emb_realm AND id = :_emb_id"
                            ),
                            up_params,
                        )
                        emb_dict = dict(embeddings)

                emb = None
                if "embedding_text" in row and row["embedding_text"]:
                    emb = [
                        float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                return Vertex(
                    realm=row["realm"],
                    id=str(row["id"]),
                    space=row.get("space") or "default",
                    fqid=row["fqid"],
                    payload=row["payload"]
                    if isinstance(row["payload"], dict)
                    else json.loads(row["payload"]),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    table_name=table_name,
                    embedding=emb,
                    embeddings=emb_dict,
                    uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                    _client=self,
                )
            except IntegrityError as e:
                if "unique" in str(e).lower() or "duplicate" in str(e).lower():
                    raise self._unique_error(
                        e, kind="Vertex", record_id=v_id_str, table_name=table_name, realm=realm
                    ) from e
                raise PostGraphError(f"Integrity error: {e}")
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_in_tx(_op, user_id, op='add_vertex', realm=realm)

    async def insert_vertex(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        payload: Optional[Dict[str, Any]] = None,
        *,
        space: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """Insert one row under a supplied id. True if written, False if the id was taken.

        The SQLAlchemy counterpart of the asyncpg method; see that docstring
        for why this emits no ``RETURNING``, no conflict target and no
        ``setval``, and why ``space`` is keyword-only with no default.

        Reads the answer from ``rowcount`` rather than from a command tag,
        which is the same number: 1 written, 0 already there.
        """
        self._validate_identifier(table_name)
        if space == RESERVED_SPACE_ALL:
            raise ReservedSpaceError(
                f"'{RESERVED_SPACE_ALL}' is a reserved space name and cannot be used for "
                f"creation. It is only valid as a query-time filter."
            )
        if vertex_id is None:
            raise PostGraphError(
                "insert_vertex requires a vertex_id: its contract is an id-keyed insert "
                "whose conflict is the caller's idempotency key. Use add_vertex for a "
                "sequence-assigned id."
            )
        v_id_int = int(str(vertex_id).split("/")[-1]) if "/" in str(vertex_id) else int(vertex_id)
        payload_json = json.dumps(payload or {})
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            query = (
                f"INSERT INTO {table_ref} (realm, id, space, payload) "
                f"VALUES (:realm, :id, :space, CAST(:payload AS JSONB)) "
                f"ON CONFLICT DO NOTHING"
            )
            try:
                result = await conn.execute(
                    text(query),
                    {
                        "realm": realm,
                        "id": v_id_int,
                        "space": space,
                        "payload": payload_json,
                    },
                )
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")
            if result.rowcount not in (0, 1):
                raise PostGraphError(
                    f"insert_vertex wrote {result.rowcount} rows for a single-row insert "
                    f"into '{table_name}' in realm '{realm}'."
                )
            return result.rowcount == 1

        return await self._run_in_tx(_op, user_id, op='insert_vertex', realm=realm)

    async def upsert_vertex(
        self,
        table_name: str,
        realm: str,
        vertex_id: Optional[Union[str, int]] = None,
        payload: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
        embeddings: Optional[Dict[str, List[float]]] = None,
        user_id: Optional[str] = None,
        space: Optional[str] = "default",
        replace: bool = False,
        *,
        unset_keys: Optional[Sequence[str]] = None,
        expected_updated_at: Optional[datetime] = None,
    ) -> Vertex:
        """Upsert a vertex, merging the payload JSONB on conflict.

        ``replace=False`` (the default) merges the supplied payload into the
        stored one, so keys not mentioned here survive. Pass ``unset_keys=[...]``
        with ``replace=False`` to atomically remove named top-level keys before
        merging ``payload`` while preserving untouched sibling keys; any key
        explicitly provided in ``payload`` takes precedence on both insert and
        conflict update. Combining ``replace=True`` with non-empty
        ``unset_keys`` raises ``ValueError``. Pass ``replace=True`` to overwrite
        the payload column outright.
        """
        self._validate_identifier(table_name)
        if space == RESERVED_SPACE_ALL:
            raise ReservedSpaceError(
                f"'{RESERVED_SPACE_ALL}' is a reserved space name and cannot be used for creation. It is only valid as a query-time filter."
            )
        if expected_updated_at is not None and vertex_id is None:
            raise ValueError(
                "expected_updated_at requires vertex_id: a sequence-assigned "
                "id is a row that does not exist yet, so there is no prior "
                "updated_at for it to have moved from."
            )
        unset_list = self._validate_unset_keys(
            unset_keys, replace=replace, validate_payload_key=self._validate_payload_key
        )
        payload_json = json.dumps(payload or {})
        table_ref = self._get_table_ref(table_name, realm)
        vec_str = f"[{','.join(str(x) for x in embedding)}]" if embedding else None
        eff_space = space or "default"

        # Merge by default; replace only when the caller asks.
        if unset_list is not None:
            payload_sql = f"({table_ref}.payload - CAST(:_unset_keys AS text[])) || EXCLUDED.payload"
        elif replace:
            payload_sql = "EXCLUDED.payload"
        else:
            payload_sql = f"{table_ref}.payload || EXCLUDED.payload"

        async def _op(conn):
            nonlocal vertex_id
            table_ref_pg = (
                f'"{realm}"."{table_name}"' if self.schema_per_realm else f'"{table_name}"'
            )
            if vertex_id is None:
                seq_query = f"SELECT nextval(pg_get_serial_sequence('{table_ref_pg}', 'id'))"
                v_id_int = (await conn.execute(text(seq_query))).scalar()
            else:
                v_id_int = (
                    int(str(vertex_id).split("/")[-1]) if "/" in str(vertex_id) else int(vertex_id)
                )

            v_id_str = str(v_id_int)
            cas = ""
            if expected_updated_at is not None:
                cas = f" WHERE {table_ref}.updated_at = :_cas_ts"

            try:
                has_emb = (
                    await self._table_has_embedding(conn, table_name, realm)
                    if vec_str
                    else False
                )
                if vec_str and has_emb:
                    query = f"""
                    INSERT INTO {table_ref} (realm, id, space, payload, embedding)
                    VALUES (:realm, :id, :space, CAST(:payload AS JSONB), CAST(:vec AS vector))
                    ON CONFLICT (realm, id) DO UPDATE
                    SET space = EXCLUDED.space,
                        payload = {payload_sql},
                        embedding = EXCLUDED.embedding,
                        updated_at = clock_timestamp(){cas}
                    RETURNING realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text, CAST(embedding AS TEXT) AS embedding_text
                    """
                    kwargs = {
                        "realm": realm,
                        "id": v_id_int,
                        "space": eff_space,
                        "payload": payload_json,
                        "vec": vec_str,
                    }
                else:
                    query = f"""
                    INSERT INTO {table_ref} (realm, id, space, payload)
                    VALUES (:realm, :id, :space, CAST(:payload AS JSONB))
                    ON CONFLICT (realm, id) DO UPDATE
                    SET space = EXCLUDED.space,
                        payload = {payload_sql},
                        updated_at = clock_timestamp(){cas}
                    RETURNING realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text
                    """
                    kwargs = {
                        "realm": realm,
                        "id": v_id_int,
                        "space": eff_space,
                        "payload": payload_json,
                    }

                if unset_list is not None:
                    kwargs["_unset_keys"] = unset_list
                if expected_updated_at is not None:
                    kwargs["_cas_ts"] = expected_updated_at

                row = await self._fetchrow(conn, query, **kwargs)
                if row is None:
                    # The only way RETURNING yields nothing: the row existed,
                    # so the INSERT took the conflict path, and the DO UPDATE's
                    # WHERE rejected it.
                    raise ConcurrentModificationError(
                        f"Vertex '{v_id_str}' in table '{table_name}', realm "
                        f"'{realm}' was modified since updated_at="
                        f"{expected_updated_at!r}; the upsert was not applied."
                    )

                emb_dict = None
                if embeddings:
                    set_parts = []
                    up_params: Dict[str, Any] = {"_emb_realm": realm, "_emb_id": row["id"]}
                    for i, (col_name, vec) in enumerate(embeddings.items()):
                        self._validate_identifier(col_name)
                        pname = f"_emb_v{i}"
                        up_params[pname] = f"[{','.join(str(x) for x in vec)}]"
                        set_parts.append(f'"{col_name}" = CAST(:{pname} AS vector)')
                    if set_parts:
                        await conn.execute(
                            text(
                                f"UPDATE {table_ref} SET {', '.join(set_parts)} WHERE realm = :_emb_realm AND id = :_emb_id"
                            ),
                            up_params,
                        )
                        emb_dict = dict(embeddings)

                emb = None
                if "embedding_text" in row and row["embedding_text"]:
                    emb = [
                        float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                return Vertex(
                    realm=row["realm"],
                    id=str(row["id"]),
                    space=row.get("space") or "default",
                    fqid=row["fqid"],
                    payload=row["payload"]
                    if isinstance(row["payload"], dict)
                    else json.loads(row["payload"]),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    table_name=table_name,
                    embedding=emb,
                    embeddings=emb_dict,
                    uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                    _client=self,
                )
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_in_tx(_op, user_id, op='upsert_vertex', realm=realm)

    async def update_vertex(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        payload: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
        embeddings: Optional[Dict[str, List[float]]] = None,
        user_id: Optional[str] = None,
        space: Optional[str] = None,
        replace: bool = False,
        *,
        unset_keys: Optional[Sequence[str]] = None,
        expected_updated_at: Optional[datetime] = None,
    ) -> Optional[Vertex]:
        """Update an existing vertex. Emits a bare UPDATE and never an INSERT.

        The SQLAlchemy counterpart of the asyncpg method; see that docstring
        for why ``upsert_vertex`` cannot be used by a role that holds only
        ``UPDATE``, why ``space=None`` leaves the space alone here, how
        ``unset_keys`` removes top-level keys atomically without ``replace=True``,
        and for the two grants an *audited* table additionally needs.

        Returns the updated :class:`Vertex`, or ``None`` when no row matches
        ``(realm, vertex_id)``. It never creates the row.
        """
        self._validate_identifier(table_name)
        if space == RESERVED_SPACE_ALL:
            raise ReservedSpaceError(
                f"'{RESERVED_SPACE_ALL}' is a reserved space name and cannot be used for a write. It is only valid as a query-time filter."
            )
        unset_list = self._validate_unset_keys(
            unset_keys, replace=replace, validate_payload_key=self._validate_payload_key
        )
        has_payload_merge = bool(payload)
        payload_json = json.dumps(payload or {})
        table_ref = self._get_table_ref(table_name, realm)
        vec_str = f"[{','.join(str(x) for x in embedding)}]" if embedding else None

        # Identical to upsert_vertex's payload_sql, so a caller moving
        # between the two gets the same row, including `||`'s NULL propagation.
        if unset_list is None:
            payload_sql = "CAST(:payload AS JSONB)" if replace else "payload || CAST(:payload AS JSONB)"
        elif not has_payload_merge:
            payload_sql = "payload - CAST(:_unset_keys AS text[])"
        else:
            payload_sql = "(payload - CAST(:_unset_keys AS text[])) || CAST(:payload AS JSONB)"

        async def _op(conn):
            v_id_int = (
                int(str(vertex_id).split("/")[-1]) if "/" in str(vertex_id) else int(vertex_id)
            )

            set_parts = [f"payload = {payload_sql}", "updated_at = clock_timestamp()"]
            kwargs: Dict[str, Any] = {"realm": realm, "id": v_id_int}
            if unset_list is None or has_payload_merge:
                kwargs["payload"] = payload_json
            if unset_list is not None:
                kwargs["_unset_keys"] = unset_list

            # None means leave the space alone, unlike upsert_vertex.
            if space is not None:
                kwargs["space"] = space
                set_parts.append("space = :space")

            returning = (
                "realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text"
            )
            if vec_str and await self._table_has_embedding(conn, table_name, realm):
                kwargs["vec"] = vec_str
                set_parts.append("embedding = CAST(:vec AS vector)")
                returning += ", CAST(embedding AS TEXT) AS embedding_text"

            emb_dict = None
            if embeddings:
                for i, (col_name, vec) in enumerate(embeddings.items()):
                    self._validate_identifier(col_name)
                    pname = f"_emb_v{i}"
                    kwargs[pname] = f"[{','.join(str(x) for x in vec)}]"
                    set_parts.append(f'"{col_name}" = CAST(:{pname} AS vector)')
                emb_dict = dict(embeddings)

            cas = ""
            if expected_updated_at is not None:
                kwargs["_cas_ts"] = expected_updated_at
                cas = " AND updated_at = :_cas_ts"

            query = f"""
            UPDATE {table_ref}
            SET {", ".join(set_parts)}
            WHERE realm = :realm AND id = :id{cas}
            RETURNING {returning}
            """
            try:
                row = await self._fetchrow(conn, query, **kwargs)
            except IntegrityError as e:
                if "unique" in str(e).lower() or "duplicate" in str(e).lower():
                    raise self._unique_error(
                        e,
                        kind="Vertex",
                        record_id=str(v_id_int),
                        table_name=table_name,
                        realm=realm,
                    ) from e
                raise PostGraphError(f"Integrity error: {e}")
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")
            if row is None:
                if expected_updated_at is not None:
                    # Nothing to update and somebody else updated it are
                    # different answers; a missing row is not a lost race.
                    still_there = await self._fetchrow(
                        conn,
                        f"SELECT 1 AS ok FROM {table_ref} WHERE realm = :realm AND id = :id",
                        realm=realm,
                        id=v_id_int,
                    )
                    if still_there is not None:
                        raise ConcurrentModificationError(
                            f"Vertex '{v_id_int}' in table '{table_name}', "
                            f"realm '{realm}' was modified since updated_at="
                            f"{expected_updated_at!r}; the update was not "
                            f"applied."
                        )
                return None

            emb = None
            if "embedding_text" in row and row["embedding_text"]:
                emb = [float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()]
            return Vertex(
                realm=row["realm"],
                id=str(row["id"]),
                space=row.get("space") or "default",
                fqid=row["fqid"],
                payload=row["payload"]
                if isinstance(row["payload"], dict)
                else json.loads(row["payload"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                table_name=table_name,
                embedding=emb,
                embeddings=emb_dict,
                uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                _client=self,
            )

        return await self._run_in_tx(_op, user_id, op='update_vertex', realm=realm)

    async def batch_upsert_vertices(
        self,
        table_name: str,
        realm: str,
        items: List[Dict[str, Any]],
        user_id: Optional[str] = None,
    ) -> List[Vertex]:
        """Upsert multiple vertices in a single transaction.

        Each dict in *items* may contain: ``vertex_id``, ``payload``,
        ``embedding``, ``space``.
        """
        results = []
        for item in items:
            v = await self.upsert_vertex(
                table_name,
                realm=realm,
                vertex_id=item.get("vertex_id"),
                payload=item.get("payload"),
                embedding=item.get("embedding"),
                space=item.get("space", "default"),
                replace=item.get("replace", False),
                user_id=user_id,
            )
            results.append(v)
        return results

    async def batch_upsert_edges(
        self,
        table_name: str,
        realm: str,
        items: List[Dict[str, Any]],
        user_id: Optional[str] = None,
    ) -> List[Edge]:
        """Upsert multiple edges in a single transaction.

        Each dict in *items* must contain ``from_id``, ``to_id``, and
        ``relation_type``.  Optional: ``edge_id``, ``payload``, ``space``.
        """
        results = []
        for item in items:
            e = await self.upsert_edge(
                table_name,
                realm=realm,
                from_id=item["from_id"],
                to_id=item["to_id"],
                relation_type=item["relation_type"],
                edge_id=item.get("edge_id"),
                payload=item.get("payload"),
                embedding=item.get("embedding"),
                space=item.get("space", "default"),
                replace=item.get("replace", False),
                user_id=user_id,
            )
            results.append(e)
        return results

    async def get_vertex(
        self,
        table_name: str,
        realm: str,
        vertex_id: str,
        strict: bool = False,
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> Optional[Vertex]:
        """Fetch a vertex by realm and id or uuid.

        When *strict* is True, raises VertexNotFoundError instead of returning None.
        """
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        v_str = str(vertex_id).strip()

        if len(v_str) == 36 and "-" in v_str:
            result = await self.get_vertex_by_uuid(
                table_name,
                realm,
                v_str,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                include_signals=include_signals,
                raw_payload=raw_payload,
            )
            if strict and result is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )
            return result

        try:
            v_id_int = int(v_str.split("/")[-1]) if "/" in v_str else int(v_str)
        except ValueError:
            result = await self.get_vertex_by_uuid(
                table_name,
                realm,
                v_str,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                include_signals=include_signals,
                raw_payload=raw_payload,
            )
            if strict and result is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )
            return result

        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "id": v_id_int}
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm AND t.id = :id
            """
            try:
                row = await self._fetchrow(conn, query, **params)
                if not row:
                    return None

                emb = None
                if "embedding_text" in row and row["embedding_text"]:
                    emb = [
                        float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()
                    ]

                return Vertex(
                    realm=row["realm"],
                    id=str(row["id"]),
                    space=row.get("space") or "default",
                    fqid=row["fqid"],
                    payload=self._decode_payload(row["payload"], raw_payload),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    table_name=table_name,
                    embedding=emb,
                    uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                    signals=decode_signals(row["signals"]) if has_sig else None,
                    _client=self,
                )
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        result = await self._run_read(_op, op='get_vertex', realm=realm)
        if strict and result is None:
            raise VertexNotFoundError(
                f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
            )
        return result

    async def get_vertices(
        self,
        table_name: str,
        realm: str,
        space: Optional[str] = None,
        limit: Optional[int] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> List[Vertex]:
        """Fetch all vertices in a realm, optionally filtered by ``space`` or ``spaces``."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if space_mode == "empty":
            return []
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            params: Dict[str, Any] = {"realm": realm}
            space_clause = self._space_clause_sa("t", space_mode, space_val, params)

            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)

            limit_clause = ""
            if limit:
                params["limit"] = limit
                limit_clause = " LIMIT :limit"

            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm{space_clause}
            ORDER BY t.id ASC{limit_clause}
            """
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
                vertices = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    vertices.append(
                        Vertex(
                            realm=row["realm"],
                            id=str(row["id"]),
                            space=row.get("space") or "default",
                            fqid=row["fqid"],
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            signals=decode_signals(row["signals"]) if has_sig else None,
                            _client=self,
                        )
                    )
                return vertices
            except ProgrammingError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

        return await self._run_read(_op, op='get_vertices', realm=realm)

    async def get_vertices_by_ids(
        self,
        table_name: str,
        realm: str,
        vertex_ids: Sequence[Union[int, str]],
        *,
        space: Optional[str] = None,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> List[Vertex]:
        """Fetch multiple vertices by integer ID or FQID in a single ``id = ANY(...)`` query."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        ids_int = list(dict.fromkeys(self._normalise_ids(vertex_ids)))
        if not ids_int or space_mode == "empty":
            return []
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "ids": ids_int}
            space_clause = self._space_clause_sa("t", space_mode, space_val, params)
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm AND t.id = ANY(CAST(:ids AS bigint[])){space_clause}
            ORDER BY t.id ASC
            """
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
                vertices = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    vertices.append(
                        Vertex(
                            realm=row["realm"],
                            id=str(row["id"]),
                            space=row.get("space") or "default",
                            fqid=row["fqid"],
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            signals=decode_signals(row["signals"]) if has_sig else None,
                            _client=self,
                        )
                    )
                return vertices
            except ProgrammingError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

        return await self._run_read(_op, op='get_vertices_by_ids', realm=realm)

    async def table_watermarks(
        self,
        tables: Sequence[str],
        realm: str,
        *,
        space: Optional[str] = None,
        spaces: Optional[Sequence[str]] = None,
    ) -> Dict[str, TableWatermark]:
        """Compute lightweight ``(row_count, max_id, max_updated_at)`` watermarks across tables in one query."""
        if isinstance(tables, (str, bytes)):
            raise PostGraphError(
                "tables must be a sequence of table names, not a bare string."
            )
        table_list = list(dict.fromkeys(tables))
        for tbl in table_list:
            self._validate_identifier(tbl)
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if not table_list:
            return {}
        if space_mode == "empty":
            return {
                tbl: TableWatermark(row_count=0, max_id=None, max_updated_at=None)
                for tbl in table_list
            }

        async def _op(conn):
            params: Dict[str, Any] = {"realm": realm}
            space_clause = self._space_clause_sa("t", space_mode, space_val, params)
            branches = []
            for tbl in table_list:
                tref = self._get_table_ref(tbl, realm)
                branches.append(
                    f"SELECT '{tbl}'::text AS _tbl, "
                    f"COUNT(*)::bigint AS row_count, "
                    f"MAX(t.id)::bigint AS max_id, "
                    f"MAX(t.updated_at) AS max_updated_at "
                    f"FROM {tref} t "
                    f"WHERE t.realm = :realm{space_clause}"
                )
            query = " UNION ALL ".join(branches)
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
            except ProgrammingError as e:
                raise TableNotFoundError(
                    f"One or more tables in {table_list!r} do not exist: {e}"
                )
            by_name = {
                row["_tbl"]: TableWatermark(
                    row_count=int(row["row_count"]),
                    max_id=int(row["max_id"]) if row["max_id"] is not None else None,
                    max_updated_at=row["max_updated_at"],
                )
                for row in rows
            }
            return {
                tbl: by_name.get(
                    tbl, TableWatermark(row_count=0, max_id=None, max_updated_at=None)
                )
                for tbl in table_list
            }

        return await self._run_read(_op, op='table_watermarks', realm=realm)

    async def get_vertices_multi_realm(
        self,
        table_name: str,
        realms: List[str],
        space: Optional[str] = None,
        limit: Optional[int] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> List[Vertex]:
        """Fetch vertices across multiple realms."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if not realms or space_mode == "empty":
            return []

        async def _op(conn):
            supports_jt = self._conn_supports_json_table(conn)
            if self.schema_per_realm:
                parts = []
                params: Dict[str, Any] = {}
                payload_expr = self._payload_select_expr_sa(
                    "t",
                    inc_fields,
                    exc_fields,
                    params,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                for i, r in enumerate(realms):
                    tref = self._get_table_ref(table_name, r)
                    has_emb = (
                        await self._table_has_embedding(conn, table_name, r)
                        if include_embedding
                        else False
                    )
                    rp = f"r{i}"
                    params[rp] = r
                    space_clause = self._space_clause_sa(
                        "t", space_mode, space_val, params, param_name=f"sp{i}"
                    )
                    emb_expr = self._embedding_select_clause("t", has_emb, union_branch=True)
                    parts.append(
                        f"SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_expr} FROM {tref} t WHERE t.realm = :{rp}{space_clause}"
                    )
                query = " UNION ALL ".join(parts) + " ORDER BY realm, id ASC"
                if limit:
                    params["limit"] = limit
                    query += " LIMIT :limit"
            else:
                table_ref = self._get_table_ref(table_name, realms[0])
                has_emb = (
                    await self._table_has_embedding(conn, table_name, realms[0])
                    if include_embedding
                    else False
                )
                params = {"realms": realms}
                space_clause = self._space_clause_sa("t", space_mode, space_val, params)
                payload_expr = self._payload_select_expr_sa(
                    "t",
                    inc_fields,
                    exc_fields,
                    params,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                emb_expr = self._embedding_select_clause("t", has_emb)
                limit_clause = ""
                if limit:
                    params["limit"] = limit
                    limit_clause = " LIMIT :limit"
                query = f"""
                SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                       t.uuid::text AS uuid_text{emb_expr}
                FROM {table_ref} t
                WHERE t.realm = ANY(:realms){space_clause}
                ORDER BY t.realm, t.id ASC{limit_clause}
                """
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
                vertices = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    vertices.append(
                        Vertex(
                            realm=row["realm"],
                            id=str(row["id"]),
                            space=row.get("space") or "default",
                            fqid=row["fqid"],
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            _client=self,
                        )
                    )
                return vertices
            except ProgrammingError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

        return await self._run_read(_op, op='get_vertices_multi_realm', realm=(realms[0] if len(realms) == 1 else None))

    async def advisory_xact_lock(self, table_name: str, realm: str) -> None:
        """Serialise writers to one (realm, table) for the rest of this transaction.

        The SQLAlchemy counterpart of the asyncpg method; see that docstring
        for why the transaction-scoped form is the only correct one behind a
        transaction-mode pooler, and why the key is derived rather than passed.

        Raises on an **engine**-bound client, where the lock would be taken on
        a checked-out connection and released with its own implicit
        transaction, and on a connection that is **not in a transaction**,
        where it is released before this returns. Both fail silently otherwise.
        """
        self._validate_identifier(table_name)
        conn = self.engine_or_connection
        if not isinstance(conn, AsyncConnection):
            raise PostGraphError(
                "advisory_xact_lock needs a connection-bound client: over an engine the "
                "lock would be taken on a checked-out connection and released at the end "
                "of its own implicit transaction, before the caller's write. Construct "
                "the client over an AsyncConnection with a transaction already open."
            )
        if not conn.in_transaction():
            raise PostGraphError(
                "advisory_xact_lock must be called inside a transaction: a "
                "transaction-scoped lock taken outside one is released by the implicit "
                "transaction that took it, so it is already gone when this returns."
            )
        await conn.execute(
            text("SELECT pg_advisory_xact_lock(CAST(:classid AS int), CAST(:objid AS int))"),
            {"classid": ADVISORY_CLASSID, "objid": advisory_key(realm, table_name)},
        )

    async def newest_vertex(
        self,
        table_name: str,
        realm: str,
        space: Optional[str] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> Optional[Vertex]:
        """The most recently inserted row of a vertex table, or None if empty.

        Ordered by ``id``, not by any payload timestamp: two rows can share an
        instant and clock skew must not be able to reorder them. Insert order
        is the order of commits only while writers are serialised -- take
        :meth:`advisory_xact_lock` in the same transaction if more than one
        writer can append here.
        """
        with override_wire_context(op="newest_vertex"):
            rows = await self.find_vertices(
                table_name,
                realm=realm,
                space=space,
                spaces=spaces,
                order_by_column="id",
                descending=True,
                limit=1,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                include_signals=include_signals,
                raw_payload=raw_payload,
            )
        return rows[0] if rows else None

    async def find_vertices(
        self,
        table_name: str,
        realm: str,
        filters: Optional[Dict[str, Any]] = None,
        space: Optional[str] = None,
        limit: Optional[int] = None,
        where: Optional[List[tuple]] = None,
        order_by: Optional[Union[str, Sequence[str]]] = None,
        order_by_column: Optional[str] = None,
        descending: bool = False,
        *,
        order_by_numeric: bool = False,
        spaces: Optional[Sequence[str]] = None,
        eq_filters: Optional[Dict[Union[str, Tuple[str, ...]], Any]] = None,
        after_cursor: Optional[Union[Tuple[Any, Union[int, str]], int, str]] = None,
        before_cursor: Optional[Union[Tuple[Any, Union[int, str]], int, str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> List[Vertex]:
        """Find vertices whose payload matches the given key-value filters.

        Behaves identically to :meth:`AsyncPostGraph.find_vertices`, including
        *order_by_numeric*, *eq_filters*, *after_cursor*, *before_cursor*,
        *spaces*, *payload_fields*, *exclude_payload_fields*, and *raw_payload*.
        """
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        table_ref = self._get_table_ref(table_name, realm)
        order_by_path: Optional[Tuple[str, ...]] = None
        if order_by is not None:
            order_by_path = self._validate_payload_path(order_by, self._validate_payload_key)
        if order_by_column is not None:
            if order_by is not None:
                raise PostGraphError(
                    "Pass order_by (a payload key) or order_by_column (a real column), not both."
                )
            validate_order_column(order_by_column, VERTEX_ORDER_COLUMNS)
        if space_mode == "empty":
            return []

        async def _op(conn):
            params: Dict[str, Any] = {"realm": realm}
            clauses = self._space_clause_sa("t", space_mode, space_val, params)
            containment, absent_keys = self._prepare_filters(filters)
            if containment is not None:
                params["fjson"] = containment
                clauses += " AND t.payload @> CAST(:fjson AS jsonb)"
            for i, key in enumerate(absent_keys):
                pname = f"fabs{i}"
                params[pname] = key
                clauses += f" AND NOT jsonb_exists(t.payload, :{pname})"
            clauses += self._compile_eq_filters_sa(
                eq_filters, params, validate_payload_key=self._validate_payload_key
            )
            where_sql, numeric_keys = self._compile_where(where, params)
            clauses += where_sql
            cursor_sql, order_clause = self._compile_order_and_cursors_sa(
                order_by=order_by_path,
                order_by_column=order_by_column,
                descending=descending,
                numeric_keys=numeric_keys,
                after_cursor=after_cursor,
                before_cursor=before_cursor,
                params=params,
                order_by_numeric=order_by_numeric,
            )
            clauses += cursor_sql
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)
            limit_clause = ""
            if limit:
                params["limit"] = limit
                limit_clause = " LIMIT :limit"
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm{clauses}
            {order_clause}{limit_clause}
            """
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
                vertices = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    vertices.append(
                        Vertex(
                            realm=row["realm"],
                            id=str(row["id"]),
                            space=row.get("space") or "default",
                            fqid=row["fqid"],
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            signals=decode_signals(row["signals"]) if has_sig else None,
                            _client=self,
                        )
                    )
                return vertices
            except ProgrammingError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

        return await self._run_read(_op, op='find_vertices', realm=realm)

    async def get_vertex_by_uuid(
        self,
        table_name: str,
        realm: str,
        uuid: str,
        strict: bool = False,
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> Optional[Vertex]:
        """Fetch a vertex record by its UUID.

        When *strict* is True, raises VertexNotFoundError instead of returning None.
        """
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        table_ref = self._get_table_ref(table_name, realm)
        uuid_str = str(uuid).strip()

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "uuid": uuid_str}
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm AND t.uuid = CAST(:uuid AS UUID)
            """
            try:
                row = await self._fetchrow(conn, query, **params)
                if not row:
                    return None

                emb = None
                if "embedding_text" in row and row["embedding_text"]:
                    emb = [
                        float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()
                    ]

                return Vertex(
                    realm=row["realm"],
                    id=str(row["id"]),
                    space=row.get("space") or "default",
                    fqid=row["fqid"],
                    payload=self._decode_payload(row["payload"], raw_payload),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    table_name=table_name,
                    embedding=emb,
                    uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                    signals=decode_signals(row["signals"]) if has_sig else None,
                    _client=self,
                )
            except (ProgrammingError, DataError, DBAPIError) as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                return None

        result = await self._run_read(_op, op='get_vertex_by_uuid', realm=realm)
        if strict and result is None:
            raise VertexNotFoundError(
                f"Vertex with uuid '{uuid}' not found in table '{table_name}', realm '{realm}'."
            )
        return result

    async def vector_search(
        self,
        table_name: str,
        realm: str,
        query_vector: List[float],
        top_k: int = 5,
        distance_metric: str = "cosine",
        search_data_table: bool = False,
        search_scope: str = "main",
        space: Optional[str] = None,
        column_name: str = "embedding",
        where: Optional[List[tuple]] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> List[Tuple[Vertex, float]]:
        """Perform vector similarity search on vertex embeddings using pgvector.

        *where* applies the same payload predicates as :meth:`find_vertices`
        inside the search (main scope only; other scopes raise), so a filtered
        top-k is a genuine top-k rather than a post-filtered remainder."""
        self._validate_identifier(table_name)
        self._validate_identifier(column_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        col = f'"{column_name}"'
        table_ref = self._get_table_ref(table_name, realm)
        data_table_ref = self._get_table_ref(f"{table_name}_data", realm)
        vec_str = f"[{','.join(str(x) for x in query_vector)}]"

        op = "<=>"
        if distance_metric == "l2":
            op = "<->"
        elif distance_metric == "inner_product":
            op = "<#>"

        scope = search_scope.lower()
        if search_data_table and scope == "main":
            scope = "data"
        if where and scope != "main":
            raise ValueError(
                "vector_search(where=...) is supported for the 'main' scope "
                "only; filtering the data/both scopes is not implemented."
            )
        if space_mode == "empty":
            return []

        async def _op(conn):
            fetch_params: Dict[str, Any] = {"realm": realm, "vec": vec_str, "top_k": top_k}
            supports_jt = self._conn_supports_json_table(conn)

            if scope == "data":
                space_filter_d = self._space_clause_sa("d", space_mode, space_val, fetch_params)
                has_emb = (
                    await self._table_has_column(conn, table_name, realm, column_name)
                    if include_embedding
                    else False
                )
                payload_expr = self._payload_select_expr_sa(
                    "v",
                    inc_fields,
                    exc_fields,
                    fetch_params,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                emb_expr = self._embedding_select_clause("v", has_emb, column_name=column_name)
                query = f"""
                WITH best AS (
                    SELECT d.realm, d.id, MIN(d.{col} {op} CAST(:vec AS vector)) AS distance
                    FROM {data_table_ref} d
                    WHERE d.realm = :realm AND d.{col} IS NOT NULL{space_filter_d}
                    GROUP BY d.realm, d.id
                )
                SELECT v.realm, v.id, v.space, v.fqid, {payload_expr}, v.created_at, v.updated_at,
                       v.uuid::text AS uuid_text{emb_expr},
                       b.distance
                FROM best b
                JOIN {table_ref} v ON b.realm = v.realm AND b.id = v.id
                ORDER BY b.distance ASC
                LIMIT :top_k
                """
            elif scope == "both":
                space_filter_combined = self._space_clause_sa(
                    "", space_mode, space_val, fetch_params
                )
                payload_expr = self._payload_select_expr_sa(
                    "v",
                    inc_fields,
                    exc_fields,
                    fetch_params,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                emb_expr = self._embedding_select_clause(
                    "v", include_embedding, column_name=column_name
                )
                query = f"""
                WITH combined AS (
                    SELECT realm, id, ({col} {op} CAST(:vec AS vector)) AS distance
                    FROM {table_ref}
                    WHERE realm = :realm AND {col} IS NOT NULL{space_filter_combined}

                    UNION ALL

                    SELECT realm, id, ({col} {op} CAST(:vec AS vector)) AS distance
                    FROM {data_table_ref}
                    WHERE realm = :realm AND {col} IS NOT NULL{space_filter_combined}
                ),
                best AS (
                    SELECT realm, id, MIN(distance) AS distance
                    FROM combined
                    GROUP BY realm, id
                )
                SELECT v.realm, v.id, v.space, v.fqid, {payload_expr}, v.created_at, v.updated_at,
                       v.uuid::text AS uuid_text{emb_expr},
                       b.distance
                FROM best b
                JOIN {table_ref} v ON b.realm = v.realm AND b.id = v.id
                ORDER BY b.distance ASC
                LIMIT :top_k
                """
            else:
                space_filter_t = self._space_clause_sa("t", space_mode, space_val, fetch_params)
                where_sql, _nk = self._compile_where(where, fetch_params)
                payload_expr = self._payload_select_expr_sa(
                    "t",
                    inc_fields,
                    exc_fields,
                    fetch_params,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                emb_expr = self._embedding_select_clause(
                    "t", include_embedding, column_name=column_name
                )
                query = f"""
                SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                       t.uuid::text AS uuid_text{emb_expr},
                       (t.{col} {op} CAST(:vec AS vector)) AS distance
                FROM {table_ref} t
                WHERE t.realm = :realm AND t.{col} IS NOT NULL{space_filter_t}{where_sql}
                ORDER BY t.{col} {op} CAST(:vec AS vector) ASC
                LIMIT :top_k
                """

            try:
                rows = await self._fetch(conn, query, **fetch_params)
            except ProgrammingError as e:
                err_lower = str(e).lower()
                if "column " in err_lower and "does not exist" in err_lower:
                    logger.warning(
                        f"Table '{table_name}' or data table does not have a vector embedding column."
                    )
                    return []
                if "does not exist" in err_lower:
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                logger.warning(f"Vector search failed: {e}")
                return []

            results = []
            for r in rows:
                emb = None
                if "embedding_text" in r and r["embedding_text"]:
                    emb = [
                        float(x) for x in r["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                v = Vertex(
                    realm=r["realm"],
                    id=str(r["id"]),
                    space=r.get("space") or "default",
                    fqid=r["fqid"],
                    payload=self._decode_payload(r["payload"], raw_payload),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    table_name=table_name,
                    embedding=emb,
                    uuid=str(r["uuid_text"]) if r.get("uuid_text") else None,
                    _client=self,
                )
                dist = float(r["distance"])
                results.append((v, dist))
            return results

        return await self._run_read(_op, op='vector_search', realm=realm)

    async def vector_search_edges(
        self,
        table_name: str,
        realm: str,
        query_vector: List[float],
        top_k: int = 5,
        distance_metric: str = "cosine",
        space: Optional[str] = None,
        relation_type: Optional[str] = None,
        column_name: str = "embedding",
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> List[Tuple[Edge, float]]:
        """Perform vector similarity search over edge embeddings using pgvector.

        Requires the edge table to have been created with a ``vector_dim``
        or ``vector_columns``.

        Distance metrics match :meth:`vector_search`: 'cosine', 'l2', 'inner_product'.
        """
        self._validate_identifier(table_name)
        self._validate_identifier(column_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if space_mode == "empty":
            return []
        col = f'"{column_name}"'
        table_ref = self._get_table_ref(table_name, realm)
        vec_str = f"[{','.join(str(x) for x in query_vector)}]"

        op = "<=>"
        if distance_metric == "l2":
            op = "<->"
        elif distance_metric == "inner_product":
            op = "<#>"

        async def _op(conn):
            fetch_params: Dict[str, Any] = {"realm": realm, "vec": vec_str, "top_k": top_k}
            filters = self._space_clause_sa("t", space_mode, space_val, fetch_params)
            if relation_type:
                fetch_params["rel_type"] = relation_type
                filters += " AND t.relation_type = :rel_type"

            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                fetch_params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", include_embedding, column_name=column_name)

            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type,
                   {payload_expr}, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_expr},
                   (t.{col} {op} CAST(:vec AS vector)) AS distance
            FROM {table_ref} t
            WHERE t.realm = :realm AND t.{col} IS NOT NULL{filters}
            ORDER BY t.{col} {op} CAST(:vec AS vector) ASC
            LIMIT :top_k
            """
            try:
                rows = await self._fetch(conn, query, **fetch_params)
            except ProgrammingError as e:
                err_lower = str(e).lower()
                if "column " in err_lower and "does not exist" in err_lower:
                    logger.warning(
                        f"Edge table '{table_name}' has no vector embedding column. "
                        f"Recreate it with create_edge_table(..., vector_dim=N)."
                    )
                    return []
                if "does not exist" in err_lower:
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
                logger.warning(f"Vector search on edges failed: {e}")
                return []

            results = []
            for r in rows:
                emb = None
                if "embedding_text" in r and r["embedding_text"]:
                    emb = [
                        float(x) for x in r["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                e = Edge(
                    realm=r["realm"],
                    id=str(r["id"]),
                    from_id=str(r["from_id"]),
                    to_id=str(r["to_id"]),
                    relation_type=r["relation_type"],
                    space=r.get("space") or "default",
                    fqid=r["fqid"],
                    payload=self._decode_payload(r["payload"], raw_payload),
                    embedding=emb,
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    table_name=table_name,
                    uuid=str(r["uuid_text"]) if r.get("uuid_text") else None,
                    _client=self,
                )
                results.append((e, float(r["distance"])))
            return results

        return await self._run_read(_op, op='vector_search_edges', realm=realm)

    async def count_vertices(
        self,
        table_name: str,
        realm: str,
        filters: Optional[Dict[str, Any]] = None,
        space: Optional[str] = None,
        where: Optional[List[tuple]] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        eq_filters: Optional[Dict[Union[str, Tuple[str, ...]], Any]] = None,
    ) -> int:
        """COUNT(*) under the same predicates as :meth:`find_vertices`;
        transfers the number, not the rows."""
        self._validate_identifier(table_name)
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if space_mode == "empty":
            return 0
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            params: Dict[str, Any] = {"realm": realm}
            clauses = self._space_clause_sa("t", space_mode, space_val, params)
            containment, absent_keys = self._prepare_filters(filters)
            if containment is not None:
                params["fjson"] = containment
                clauses += " AND t.payload @> CAST(:fjson AS jsonb)"
            for i, key in enumerate(absent_keys):
                pname = f"fabs{i}"
                params[pname] = key
                clauses += f" AND NOT jsonb_exists(t.payload, :{pname})"
            clauses += self._compile_eq_filters_sa(
                eq_filters, params, validate_payload_key=self._validate_payload_key
            )
            where_sql, _ = self._compile_where(where, params)
            clauses += where_sql
            try:
                result = await conn.execute(
                    text(f"SELECT COUNT(*) FROM {table_ref} t WHERE t.realm = :realm{clauses}"),
                    params,
                )
                return int(result.scalar_one())
            except ProgrammingError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

        return await self._run_read(_op, op='count_vertices', realm=realm)

    async def count_edges(
        self,
        table_name: str,
        realm: str,
        filters: Optional[Dict[str, Any]] = None,
        space: Optional[str] = None,
        relation_type: Optional[str] = None,
        where: Optional[List[tuple]] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        eq_filters: Optional[Dict[Union[str, Tuple[str, ...]], Any]] = None,
    ) -> int:
        """COUNT(*) over edges under the same predicates as :meth:`find_edges`."""
        self._validate_identifier(table_name)
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if space_mode == "empty":
            return 0
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            params: Dict[str, Any] = {"realm": realm}
            clauses = self._space_clause_sa("t", space_mode, space_val, params)
            if relation_type:
                params["rtype"] = relation_type
                clauses += " AND t.relation_type = :rtype"
            containment, absent_keys = self._prepare_filters(filters)
            if containment is not None:
                params["fjson"] = containment
                clauses += " AND t.payload @> CAST(:fjson AS jsonb)"
            for i, key in enumerate(absent_keys):
                pname = f"fabs{i}"
                params[pname] = key
                clauses += f" AND NOT jsonb_exists(t.payload, :{pname})"
            clauses += self._compile_eq_filters_sa(
                eq_filters, params, validate_payload_key=self._validate_payload_key
            )
            where_sql, _ = self._compile_where(where, params)
            clauses += where_sql
            try:
                result = await conn.execute(
                    text(f"SELECT COUNT(*) FROM {table_ref} t WHERE t.realm = :realm{clauses}"),
                    params,
                )
                return int(result.scalar_one())
            except ProgrammingError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

        return await self._run_read(_op, op='count_edges', realm=realm)

    async def delete_vertices(
        self,
        table_name: str,
        realm: str,
        where: List[tuple],
        space: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> int:
        """Bulk-delete vertices matching *where*; returns rows deleted.

        Edges cascade away and the audit triggers record each deletion. An
        empty or absent *where* is refused: a full-table delete must be the
        explicit :meth:`delete_realm`.
        """
        if not where:
            raise ValueError(
                "delete_vertices requires a non-empty where; to remove an "
                "entire realm use delete_realm, which is explicit about it."
            )
        self._validate_identifier(table_name)
        space_mode, space_val = self._resolve_space_filter(space, None)
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            params: Dict[str, Any] = {"realm": realm}
            clauses = self._space_clause_sa("t", space_mode, space_val, params)
            where_sql, _ = self._compile_where(where, params)
            clauses += where_sql
            try:
                res = await conn.execute(
                    text(f"DELETE FROM {table_ref} t WHERE t.realm = :realm{clauses}"), params
                )
                return int(res.rowcount)
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_in_tx(_op, user_id, op='delete_vertices', realm=realm)

    async def create_payload_index(
        self,
        table_name: str,
        realm: str,
        key: Union[str, Sequence[Union[str, Sequence[str]]]],
        numeric: bool = False,
        *,
        unique: bool = False,
        scope_by_space: bool = True,
        index_name: Optional[str] = None,
    ) -> str:
        """Index the ``(payload->>'key')`` or nested ``(payload #>> ARRAY[...])``
        expression; returns the index name.

        Dot-separated nested paths (for example ``"legal_hold.held"``) and
        single-element sequences of path segments (``[("legal_hold", "held")]``)
        compile to ``((payload #>> ARRAY['legal_hold', 'held']))`` (or with
        ``::numeric`` when ``numeric=True``), matching nested ``where``,
        ``eq_filters``, and ``order_by`` expressions. Single-segment keys keep
        the exact historical ``((payload->>'key'))`` expression and name.

        Idempotent, deterministically named from table and key; with
        ``numeric=True`` the expression carries the cast the numeric
        comparisons use, and the build fails if existing rows hold
        non-numeric text under the key -- the correct time to find out.
        """
        self._validate_identifier(table_name)
        keys = self._payload_index_keys(
            key, numeric=numeric, validate_payload_key=self._validate_payload_key
        )
        table_ref = self._get_table_ref(table_name, realm)
        final_name, columns = self._plan_payload_index(
            table_name,
            keys,
            numeric=numeric,
            unique=unique,
            scope_by_space=scope_by_space,
            index_name=index_name,
            validate_identifier=self._validate_identifier,
        )
        index_name = final_name
        unique_sql = "UNIQUE " if unique else ""

        async def _op(conn):
            try:
                await conn.execute(
                    text(
                        f'CREATE {unique_sql}INDEX IF NOT EXISTS "{index_name}" '
                        f"ON {table_ref} ({', '.join(columns)})"
                    )
                )
                return index_name
            except IntegrityError as e:
                if is_concurrent_creation(e):
                    logger.debug("Payload index %r created concurrently.", index_name)
                    return index_name
                raise self._unique_error(
                    e,
                    kind=f"Unique index {index_name!r}",
                    record_id=None,
                    table_name=table_name,
                    realm=realm,
                ) from e
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                if is_concurrent_creation(e):
                    logger.debug("Payload index %r created concurrently.", index_name)
                    return index_name
                raise PostGraphError(f"Programming error: {e}")
            except Exception as e:
                # IF NOT EXISTS is check-then-create, so replicas indexing the
                # same hot key at once collide on pg_class. The index exists
                # either way, which is the whole contract.
                if not is_concurrent_creation(e):
                    raise
                logger.debug("Payload index %r created concurrently.", index_name)
                return index_name

        if self._bound:
            name = await _op(self.engine_or_connection)
            await self.engine_or_connection.commit()
            return name
        async with self.engine_or_connection.begin() as conn:
            return await _op(conn)

    async def delete_vertex(
        self, table_name: str, realm: str, vertex_id: str, user_id: Optional[str] = None
    ) -> bool:
        """Delete a vertex. Cascading foreign keys will automatically delete referencing edges."""
        self._validate_identifier(table_name)
        table_ref = self._get_table_ref(table_name, realm)
        v_str = str(vertex_id)

        async def _op(conn):
            query = f"""
            DELETE FROM {table_ref}
            WHERE realm = :realm AND ((CASE WHEN :id ~ '^[0-9]+$' THEN id = CAST(:id AS BIGINT) ELSE FALSE END) OR fqid = :id)
            """
            try:
                res = await conn.execute(text(query), {"realm": realm, "id": v_str})
                return res.rowcount == 1
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_in_tx(_op, user_id, op='delete_vertex', realm=realm)

    async def fulltext_search_vertices(
        self,
        table_name: str,
        realm: str,
        query: str,
        fields: Optional[List[str]] = None,
        config: str = "english",
        limit: int = 20,
        space: Optional[str] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> List[Vertex]:
        """Full-text search on vertex payload fields using tsvector/tsquery."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if space_mode == "empty":
            return []
        table_ref = self._get_table_ref(table_name, realm)

        if fields:
            # Field names are interpolated into the tsvector expression, so
            # they get the same identifier check as table names.
            for f in fields:
                self._validate_identifier(f)
            ts_expr = " || ' ' || ".join(f"COALESCE(t.payload->>'{f}', '')" for f in fields)
        else:
            ts_expr = """(SELECT string_agg(value::text, ' ') FROM jsonb_each_text(t.payload))"""

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "query": query, "lim": limit}
            space_clause = self._space_clause_sa("t", space_mode, space_val, params)
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sql = f"""
            SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr},
                   ts_rank(to_tsvector('{config}', {ts_expr}), plainto_tsquery('{config}', :query)) AS rank
            FROM {table_ref} t
            WHERE t.realm = :realm
              AND to_tsvector('{config}', {ts_expr}) @@ plainto_tsquery('{config}', :query){space_clause}
            ORDER BY rank DESC
            LIMIT :lim
            """
            try:
                result = await conn.execute(text(sql), params)
                rows = result.mappings().all()
                vertices = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    vertices.append(
                        Vertex(
                            realm=row["realm"],
                            id=str(row["id"]),
                            space=row.get("space") or "default",
                            fqid=row["fqid"],
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            _client=self,
                        )
                    )
                return vertices
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_read(_op, op='fulltext_search_vertices', realm=realm, commit=True)

    async def fulltext_search_edges(
        self,
        table_name: str,
        realm: str,
        query: str,
        fields: Optional[List[str]] = None,
        config: str = "english",
        limit: int = 20,
        space: Optional[str] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> List[Edge]:
        """Full-text search on edge payload fields using tsvector/tsquery."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if space_mode == "empty":
            return []
        table_ref = self._get_table_ref(table_name, realm)

        if fields:
            # Field names are interpolated into the tsvector expression, so
            # they get the same identifier check as table names.
            for f in fields:
                self._validate_identifier(f)
            ts_expr = " || ' ' || ".join(f"COALESCE(t.payload->>'{f}', '')" for f in fields)
        else:
            ts_expr = """(SELECT string_agg(value::text, ' ') FROM jsonb_each_text(t.payload))"""

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "query": query, "lim": limit}
            space_clause = self._space_clause_sa("t", space_mode, space_val, params)
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sql = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id,
                   t.relation_type, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr},
                   ts_rank(to_tsvector('{config}', {ts_expr}), plainto_tsquery('{config}', :query)) AS rank
            FROM {table_ref} t
            WHERE t.realm = :realm
              AND to_tsvector('{config}', {ts_expr}) @@ plainto_tsquery('{config}', :query){space_clause}
            ORDER BY rank DESC
            LIMIT :lim
            """
            try:
                result = await conn.execute(text(sql), params)
                rows = result.mappings().all()
                edges = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    edges.append(
                        Edge(
                            realm=row["realm"],
                            id=str(row["id"]),
                            fqid=row["fqid"],
                            from_id=str(row["from_id"]),
                            to_id=str(row["to_id"]),
                            relation_type=row["relation_type"],
                            space=row.get("space") or "default",
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            _client=self,
                        )
                    )
                return edges
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_read(_op, op='fulltext_search_edges', realm=realm, commit=True)

    async def add_edge(
        self,
        table_name: str,
        realm: str,
        from_id: str,
        to_id: str,
        relation_type: str,
        edge_id: Optional[Union[str, int]] = None,
        payload: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        check_cycle: Union[bool, List[str]] = False,
        space: Optional[str] = "default",
        embedding: Optional[List[float]] = None,
        sync_sequence: bool = True,
        propagate_signals: bool = False,
        signal_policy: Optional[RipplePolicy] = None,
    ) -> Edge:
        """Add a new edge. Raises TableExistsError if it already exists.

        ``embedding`` is stored when the edge table was created with a
        ``vector_dim``, enabling semantic search over relationships.
        """
        self._validate_identifier(table_name)
        if space == RESERVED_SPACE_ALL:
            raise ReservedSpaceError(
                f"'{RESERVED_SPACE_ALL}' is a reserved space name and cannot be used for creation. It is only valid as a query-time filter."
            )
        payload_json = json.dumps(payload or {})
        table_ref = self._get_table_ref(table_name, realm)
        vec_str = f"[{','.join(str(x) for x in embedding)}]" if embedding else None
        eff_space = space or "default"

        async def _op(conn):
            nonlocal edge_id
            schema = await self.get_edge_schema(conn, table_name, realm=realm)
            from_table = schema["from_id"]
            to_table = schema["to_id"]

            table_ref_pg = (
                f'"{realm}"."{table_name}"' if self.schema_per_realm else f'"{table_name}"'
            )
            if edge_id is None:
                seq_query = f"SELECT nextval(pg_get_serial_sequence('{table_ref_pg}', 'id'))"
                e_id_int = (await conn.execute(text(seq_query))).scalar()
            else:
                e_id_int = int(str(edge_id).split("/")[-1]) if "/" in str(edge_id) else int(edge_id)

            from_id_int = int(str(from_id).split("/")[-1]) if "/" in str(from_id) else int(from_id)
            to_id_int = int(str(to_id).split("/")[-1]) if "/" in str(to_id) else int(to_id)

            e_id_str = str(e_id_int)

            if check_cycle:
                cycle_tables = check_cycle if isinstance(check_cycle, list) else [table_name]

                path = await self.shortest_path(
                    realm=realm,
                    start_table=to_table,
                    start_id=str(to_id_int),
                    target_table=from_table,
                    target_id=str(from_id_int),
                    edge_tables=cycle_tables,
                    conn=conn,
                )
                if path:
                    from post_graph.errors import CyclicReferenceError

                    raise CyclicReferenceError(
                        f"Adding edge '{e_id_str}' from '{from_id}' to '{to_id}' would create a cyclic reference. "
                        f"Existing path: {' -> '.join(path['path'])}"
                    )

            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if vec_str
                else False
            )
            if vec_str and has_emb:
                query = f"""
                INSERT INTO {table_ref} (realm, id, space, from_id, to_id, relation_type, payload, embedding)
                VALUES (:realm, :id, :space, :from_id, :to_id, :relation_type, CAST(:payload AS JSONB), CAST(:vec AS vector))
                RETURNING realm, id, space, fqid, from_id, to_id, relation_type, payload, created_at, updated_at, uuid::text AS uuid_text, CAST(embedding AS TEXT) AS embedding_text
                """
                kwargs = {
                    "realm": realm,
                    "id": e_id_int,
                    "space": eff_space,
                    "from_id": from_id_int,
                    "to_id": to_id_int,
                    "relation_type": relation_type,
                    "payload": payload_json,
                    "vec": vec_str,
                }
            else:
                if vec_str and not has_emb:
                    logger.warning(
                        f"Edge table '{table_name}' has no embedding column; the supplied embedding was not stored. "
                        f"Recreate the table with create_edge_table(..., vector_dim=N)."
                    )
                query = f"""
                INSERT INTO {table_ref} (realm, id, space, from_id, to_id, relation_type, payload)
                VALUES (:realm, :id, :space, :from_id, :to_id, :relation_type, CAST(:payload AS JSONB))
                RETURNING realm, id, space, fqid, from_id, to_id, relation_type, payload, created_at, updated_at, uuid::text AS uuid_text
                """
                kwargs = {
                    "realm": realm,
                    "id": e_id_int,
                    "space": eff_space,
                    "from_id": from_id_int,
                    "to_id": to_id_int,
                    "relation_type": relation_type,
                    "payload": payload_json,
                }

            try:
                row = await self._fetchrow(conn, query, **kwargs)
                if edge_id is not None and should_sync_sequence(e_id_int, sync_sequence):
                    await conn.execute(
                        text(sequence_advance_sql(table_ref_pg, param=":seq_id")),
                        {"seq_id": e_id_int},
                    )
                emb = None
                if "embedding_text" in row and row["embedding_text"]:
                    emb = [
                        float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                edge_obj = Edge(
                    realm=row["realm"],
                    id=str(row["id"]),
                    fqid=row["fqid"],
                    from_id=str(row["from_id"]),
                    to_id=str(row["to_id"]),
                    relation_type=row["relation_type"],
                    space=row.get("space") or "default",
                    payload=row["payload"]
                    if isinstance(row["payload"], dict)
                    else json.loads(row["payload"]),
                    embedding=emb,
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    table_name=table_name,
                    uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                    _client=self,
                )
                if propagate_signals:
                    await self._propagate_across_edge_on_conn(
                        conn,
                        table_name,
                        realm,
                        edge_obj,
                        policy=signal_policy,
                        ts_now=utc_now(),
                    )
                return edge_obj
            except IntegrityError as e:
                if "unique" in str(e).lower() or "duplicate" in str(e).lower():
                    raise self._unique_error(
                        e, kind="Edge", record_id=e_id_str, table_name=table_name, realm=realm
                    ) from e
                elif "foreign key" in str(e).lower():
                    raise VertexNotFoundError(
                        f"Foreign key violation: referenced vertices do not exist. Details: {e}"
                    )
                raise PostGraphError(f"Integrity error: {e}")
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_in_tx(_op, user_id, op='add_edge', realm=realm)

    async def upsert_edge(
        self,
        table_name: str,
        realm: str,
        from_id: str,
        to_id: str,
        relation_type: str,
        edge_id: Optional[Union[str, int]] = None,
        payload: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        check_cycle: Union[bool, List[str]] = False,
        space: Optional[str] = "default",
        embedding: Optional[List[float]] = None,
        replace: bool = False,
        *,
        unset_keys: Optional[Sequence[str]] = None,
    ) -> Edge:
        """Upsert an edge, merging the payload JSONB on conflict.

        ``replace=False`` (the default) merges the supplied payload into the
        stored one, so keys not mentioned here survive. Pass ``unset_keys=[...]``
        with ``replace=False`` to atomically remove named top-level keys on
        conflict before merging ``payload`` while preserving untouched sibling
        keys; combining ``replace=True`` with non-empty ``unset_keys`` raises
        ``ValueError``. Pass ``replace=True`` to overwrite the payload column
        outright.

        ``embedding`` is stored when the edge table has a vector column, and
        replaces any previous embedding for the edge.
        """
        self._validate_identifier(table_name)
        if space == RESERVED_SPACE_ALL:
            raise ReservedSpaceError(
                f"'{RESERVED_SPACE_ALL}' is a reserved space name and cannot be used for creation. It is only valid as a query-time filter."
            )
        unset_list = self._validate_unset_keys(
            unset_keys, replace=replace, validate_payload_key=self._validate_payload_key
        )
        payload_json = json.dumps(payload or {})
        table_ref = self._get_table_ref(table_name, realm)
        vec_str = f"[{','.join(str(x) for x in embedding)}]" if embedding else None
        eff_space = space or "default"

        # Merge by default; replace only when the caller asks.
        if unset_list is not None:
            payload_sql = f"({table_ref}.payload - CAST(:_unset_keys AS text[])) || EXCLUDED.payload"
        elif replace:
            payload_sql = "EXCLUDED.payload"
        else:
            payload_sql = f"{table_ref}.payload || EXCLUDED.payload"

        async def _op(conn):
            nonlocal edge_id
            schema = await self.get_edge_schema(conn, table_name, realm=realm)
            from_table = schema["from_id"]
            to_table = schema["to_id"]

            table_ref_pg = (
                f'"{realm}"."{table_name}"' if self.schema_per_realm else f'"{table_name}"'
            )
            if edge_id is None:
                seq_query = f"SELECT nextval(pg_get_serial_sequence('{table_ref_pg}', 'id'))"
                e_id_int = (await conn.execute(text(seq_query))).scalar()
            else:
                e_id_int = int(str(edge_id).split("/")[-1]) if "/" in str(edge_id) else int(edge_id)

            from_id_int = int(str(from_id).split("/")[-1]) if "/" in str(from_id) else int(from_id)
            to_id_int = int(str(to_id).split("/")[-1]) if "/" in str(to_id) else int(to_id)

            str(e_id_int)

            if check_cycle:
                cycle_tables = check_cycle if isinstance(check_cycle, list) else [table_name]

                path = await self.shortest_path(
                    realm=realm,
                    start_table=to_table,
                    start_id=str(to_id_int),
                    target_table=from_table,
                    target_id=str(from_id_int),
                    edge_tables=cycle_tables,
                    conn=conn,
                    direction="out",
                )
                if path:
                    from post_graph.errors import CyclicReferenceError

                    raise CyclicReferenceError(
                        f"Adding edge from '{from_id}' to '{to_id}' in table '{table_name}' would create a cycle."
                    )

            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if vec_str
                else False
            )
            if vec_str and has_emb:
                query = f"""
                INSERT INTO {table_ref} (realm, id, space, from_id, to_id, relation_type, payload, embedding)
                VALUES (:realm, :id, :space, :from_id, :to_id, :relation_type, CAST(:payload AS JSONB), CAST(:vec AS vector))
                ON CONFLICT (realm, id) DO UPDATE
                SET space = EXCLUDED.space,
                    from_id = EXCLUDED.from_id,
                    to_id = EXCLUDED.to_id,
                    relation_type = EXCLUDED.relation_type,
                    payload = {payload_sql},
                    embedding = EXCLUDED.embedding,
                    updated_at = clock_timestamp()
                RETURNING realm, id, space, fqid, from_id, to_id, relation_type, payload, created_at, updated_at, uuid::text AS uuid_text, CAST(embedding AS TEXT) AS embedding_text
                """
                kwargs = {
                    "realm": realm,
                    "id": e_id_int,
                    "space": eff_space,
                    "from_id": from_id_int,
                    "to_id": to_id_int,
                    "relation_type": relation_type,
                    "payload": payload_json,
                    "vec": vec_str,
                }
            else:
                if vec_str and not has_emb:
                    logger.warning(
                        f"Edge table '{table_name}' has no embedding column; the supplied embedding was not stored. "
                        f"Recreate the table with create_edge_table(..., vector_dim=N)."
                    )
                query = f"""
                INSERT INTO {table_ref} (realm, id, space, from_id, to_id, relation_type, payload)
                VALUES (:realm, :id, :space, :from_id, :to_id, :relation_type, CAST(:payload AS JSONB))
                ON CONFLICT (realm, id) DO UPDATE
                SET space = EXCLUDED.space,
                    from_id = EXCLUDED.from_id,
                    to_id = EXCLUDED.to_id,
                    relation_type = EXCLUDED.relation_type,
                    payload = {payload_sql},
                    updated_at = clock_timestamp()
                RETURNING realm, id, space, fqid, from_id, to_id, relation_type, payload, created_at, updated_at, uuid::text AS uuid_text
                """
                kwargs = {
                    "realm": realm,
                    "id": e_id_int,
                    "space": eff_space,
                    "from_id": from_id_int,
                    "to_id": to_id_int,
                    "relation_type": relation_type,
                    "payload": payload_json,
                }

            if unset_list is not None:
                kwargs["_unset_keys"] = unset_list

            try:
                row = await self._fetchrow(conn, query, **kwargs)
                emb = None
                if "embedding_text" in row and row["embedding_text"]:
                    emb = [
                        float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                return Edge(
                    realm=row["realm"],
                    id=str(row["id"]),
                    fqid=row["fqid"],
                    from_id=str(row["from_id"]),
                    to_id=str(row["to_id"]),
                    relation_type=row["relation_type"],
                    space=row.get("space") or "default",
                    payload=row["payload"]
                    if isinstance(row["payload"], dict)
                    else json.loads(row["payload"]),
                    embedding=emb,
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    table_name=table_name,
                    uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                    _client=self,
                )
            except IntegrityError as e:
                if "foreign key" in str(e).lower():
                    raise VertexNotFoundError(
                        f"Foreign key violation: referenced vertices do not exist. Details: {e}"
                    )
                if "unique" in str(e).lower() or "duplicate" in str(e).lower():
                    # Reachable through a second uniqueness on the table: the
                    # ON CONFLICT target absorbs (realm, id).
                    raise self._unique_error(
                        e, kind="Edge", record_id=None, table_name=table_name, realm=realm
                    ) from e
                raise PostGraphError(f"Integrity error: {e}")
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_in_tx(_op, user_id, op='upsert_edge', realm=realm)

    async def get_edge(
        self,
        table_name: str,
        realm: str,
        edge_id: str,
        strict: bool = False,
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> Optional[Edge]:
        """Fetch an edge by realm and id or uuid.

        When *strict* is True, raises EdgeNotFoundError instead of returning None.
        """
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        e_str = str(edge_id).strip()

        if len(e_str) == 36 and "-" in e_str:
            result = await self.get_edge_by_uuid(
                table_name,
                realm,
                e_str,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                include_signals=include_signals,
                raw_payload=raw_payload,
            )
            if strict and result is None:
                raise EdgeNotFoundError(
                    f"Edge '{edge_id}' not found in table '{table_name}', realm '{realm}'."
                )
            return result

        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "id": e_str}
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type,
                   {payload_expr}, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm AND ((CASE WHEN :id ~ '^[0-9]+$' THEN t.id = CAST(:id AS BIGINT) ELSE FALSE END) OR t.fqid = :id)
            """
            try:
                return await self._fetchrow(conn, query, **params)
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        row = await self._run_read(_op, op='get_edge', realm=realm)

        if not row:
            result = await self.get_edge_by_uuid(
                table_name,
                realm,
                e_str,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                include_signals=include_signals,
                raw_payload=raw_payload,
            )
            if strict and result is None:
                raise EdgeNotFoundError(
                    f"Edge '{edge_id}' not found in table '{table_name}', realm '{realm}'."
                )
            return result

        emb = None
        if "embedding_text" in row and row["embedding_text"]:
            emb = [float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()]
        return Edge(
            realm=row["realm"],
            id=str(row["id"]),
            fqid=row["fqid"],
            from_id=str(row["from_id"]),
            to_id=str(row["to_id"]),
            relation_type=row["relation_type"],
            space=row.get("space") or "default",
            payload=self._decode_payload(row["payload"], raw_payload),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            table_name=table_name,
            embedding=emb,
            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
            signals=decode_signals(row["signals"]) if "signals" in row else None,
            _client=self,
        )

    async def get_edge_by_uuid(
        self,
        table_name: str,
        realm: str,
        uuid: str,
        strict: bool = False,
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> Optional[Edge]:
        """Fetch an edge record by its UUID.

        When *strict* is True, raises EdgeNotFoundError instead of returning None.
        """
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        table_ref = self._get_table_ref(table_name, realm)
        uuid_str = str(uuid).strip()

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "uuid": uuid_str}
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type,
                   {payload_expr}, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm AND t.uuid = CAST(:uuid AS UUID)
            """
            try:
                row = await self._fetchrow(conn, query, **params)
                if not row:
                    return None
                emb = None
                if "embedding_text" in row and row["embedding_text"]:
                    emb = [
                        float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                return Edge(
                    realm=row["realm"],
                    id=str(row["id"]),
                    fqid=row["fqid"],
                    from_id=str(row["from_id"]),
                    to_id=str(row["to_id"]),
                    relation_type=row["relation_type"],
                    space=row.get("space") or "default",
                    payload=self._decode_payload(row["payload"], raw_payload),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    table_name=table_name,
                    embedding=emb,
                    uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                    signals=decode_signals(row["signals"]) if has_sig else None,
                    _client=self,
                )
            except (ProgrammingError, DataError, DBAPIError) as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
                return None

        result = await self._run_read(_op, op='get_edge_by_uuid', realm=realm)
        if strict and result is None:
            raise EdgeNotFoundError(
                f"Edge with uuid '{uuid}' not found in table '{table_name}', realm '{realm}'."
            )
        return result

    async def get_edges(
        self,
        table_name: str,
        realm: str,
        space: Optional[str] = None,
        limit: Optional[int] = None,
        relation_type: Optional[str] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> List[Edge]:
        """Fetch all edges in a realm, optionally filtered by space(s) and relation_type."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if space_mode == "empty":
            return []
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            params: Dict[str, Any] = {"realm": realm}
            filters = self._space_clause_sa("t", space_mode, space_val, params)
            if relation_type:
                params["relation_type"] = relation_type
                filters += " AND t.relation_type = :relation_type"

            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)

            limit_clause = ""
            if limit:
                params["limit"] = limit
                limit_clause = " LIMIT :limit"

            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id,
                   t.relation_type, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm{filters}
            ORDER BY t.id ASC{limit_clause}
            """
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
                edges = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    edges.append(
                        Edge(
                            realm=row["realm"],
                            id=str(row["id"]),
                            fqid=row["fqid"],
                            from_id=str(row["from_id"]),
                            to_id=str(row["to_id"]),
                            relation_type=row["relation_type"],
                            space=row.get("space") or "default",
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            signals=decode_signals(row["signals"]) if has_sig else None,
                            _client=self,
                        )
                    )
                return edges
            except ProgrammingError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

        return await self._run_read(_op, op='get_edges', realm=realm)

    async def get_edges_by_ids(
        self,
        table_name: str,
        realm: str,
        edge_ids: Sequence[Union[int, str]],
        *,
        space: Optional[str] = None,
        spaces: Optional[Sequence[str]] = None,
        relation_type: Optional[str] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> List[Edge]:
        """Fetch multiple edges by integer ID or FQID in a single ``id = ANY(...)`` query."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        ids_int = list(dict.fromkeys(self._normalise_ids(edge_ids)))
        if not ids_int or space_mode == "empty":
            return []
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "ids": ids_int}
            filters = self._space_clause_sa("t", space_mode, space_val, params)
            if relation_type:
                params["relation_type"] = relation_type
                filters += " AND t.relation_type = :relation_type"
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id,
                   t.relation_type, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm AND t.id = ANY(CAST(:ids AS bigint[])){filters}
            ORDER BY t.id ASC
            """
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
                edges = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    edges.append(
                        Edge(
                            realm=row["realm"],
                            id=str(row["id"]),
                            fqid=row["fqid"],
                            from_id=str(row["from_id"]),
                            to_id=str(row["to_id"]),
                            relation_type=row["relation_type"],
                            space=row.get("space") or "default",
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            signals=decode_signals(row["signals"]) if has_sig else None,
                            _client=self,
                        )
                    )
                return edges
            except ProgrammingError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

        return await self._run_read(_op, op='get_edges_by_ids', realm=realm)

    async def get_edges_multi_realm(
        self,
        table_name: str,
        realms: List[str],
        space: Optional[str] = None,
        limit: Optional[int] = None,
        relation_type: Optional[str] = None,
        *,
        spaces: Optional[Sequence[str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> List[Edge]:
        """Fetch edges across multiple realms."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if not realms or space_mode == "empty":
            return []

        async def _op(conn):
            supports_jt = self._conn_supports_json_table(conn)
            if self.schema_per_realm:
                parts = []
                params: Dict[str, Any] = {}
                payload_expr = self._payload_select_expr_sa(
                    "t",
                    inc_fields,
                    exc_fields,
                    params,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                for i, r in enumerate(realms):
                    tref = self._get_table_ref(table_name, r)
                    has_emb = (
                        await self._table_has_embedding(conn, table_name, r)
                        if include_embedding
                        else False
                    )
                    rp = f"r{i}"
                    params[rp] = r
                    extra = self._space_clause_sa(
                        "t", space_mode, space_val, params, param_name=f"sp{i}"
                    )
                    if relation_type:
                        rt = f"rt{i}"
                        params[rt] = relation_type
                        extra += f" AND t.relation_type = :{rt}"
                    emb_expr = self._embedding_select_clause("t", has_emb, union_branch=True)
                    parts.append(
                        f"SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type, {payload_expr}, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_expr} FROM {tref} t WHERE t.realm = :{rp}{extra}"
                    )
                query = " UNION ALL ".join(parts) + " ORDER BY realm, id ASC"
                if limit:
                    params["limit"] = limit
                    query += " LIMIT :limit"
            else:
                table_ref = self._get_table_ref(table_name, realms[0])
                has_emb = (
                    await self._table_has_embedding(conn, table_name, realms[0])
                    if include_embedding
                    else False
                )
                params = {"realms": realms}
                extra = self._space_clause_sa("t", space_mode, space_val, params)
                if relation_type:
                    params["relation_type"] = relation_type
                    extra += " AND t.relation_type = :relation_type"
                payload_expr = self._payload_select_expr_sa(
                    "t",
                    inc_fields,
                    exc_fields,
                    params,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                emb_expr = self._embedding_select_clause("t", has_emb)
                limit_clause = ""
                if limit:
                    params["limit"] = limit
                    limit_clause = " LIMIT :limit"
                query = f"""
                SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id,
                       t.relation_type, {payload_expr}, t.created_at, t.updated_at,
                       t.uuid::text AS uuid_text{emb_expr}
                FROM {table_ref} t
                WHERE t.realm = ANY(:realms){extra}
                ORDER BY t.realm, t.id ASC{limit_clause}
                """
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
                edges = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    edges.append(
                        Edge(
                            realm=row["realm"],
                            id=str(row["id"]),
                            fqid=row["fqid"],
                            from_id=str(row["from_id"]),
                            to_id=str(row["to_id"]),
                            relation_type=row["relation_type"],
                            space=row.get("space") or "default",
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            _client=self,
                        )
                    )
                return edges
            except ProgrammingError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

        return await self._run_read(_op, op='get_edges_multi_realm', realm=(realms[0] if len(realms) == 1 else None))

    async def find_edges(
        self,
        table_name: str,
        realm: str,
        filters: Optional[Dict[str, Any]] = None,
        space: Optional[str] = None,
        relation_type: Optional[str] = None,
        limit: Optional[int] = None,
        where: Optional[List[tuple]] = None,
        order_by: Optional[Union[str, Sequence[str]]] = None,
        order_by_column: Optional[str] = None,
        descending: bool = False,
        *,
        order_by_numeric: bool = False,
        spaces: Optional[Sequence[str]] = None,
        eq_filters: Optional[Dict[Union[str, Tuple[str, ...]], Any]] = None,
        after_cursor: Optional[Union[Tuple[Any, Union[int, str]], int, str]] = None,
        before_cursor: Optional[Union[Tuple[Any, Union[int, str]], int, str]] = None,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        include_signals: bool = True,
        raw_payload: bool = False,
    ) -> List[Edge]:
        """Find edges whose payload matches the given key-value filters.

        Behaves identically to :meth:`AsyncPostGraph.find_edges`.
        """
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        order_by_path: Optional[Tuple[str, ...]] = None
        if order_by is not None:
            order_by_path = self._validate_payload_path(order_by, self._validate_payload_key)
        if order_by_column is not None:
            if order_by is not None:
                raise PostGraphError(
                    "Pass order_by (a payload key) or order_by_column (a real column), not both."
                )
            validate_order_column(order_by_column, EDGE_ORDER_COLUMNS)
        if space_mode == "empty":
            return []
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            params: Dict[str, Any] = {"realm": realm}
            clauses = self._space_clause_sa("t", space_mode, space_val, params)
            if relation_type:
                params["relation_type"] = relation_type
                clauses += " AND t.relation_type = :relation_type"
            containment, absent_keys = self._prepare_filters(filters)
            if containment is not None:
                params["fjson"] = containment
                clauses += " AND t.payload @> CAST(:fjson AS jsonb)"
            for i, key in enumerate(absent_keys):
                pname = f"fabs{i}"
                params[pname] = key
                clauses += f" AND NOT jsonb_exists(t.payload, :{pname})"
            clauses += self._compile_eq_filters_sa(
                eq_filters, params, validate_payload_key=self._validate_payload_key
            )
            where_sql, numeric_keys = self._compile_where(where, params)
            clauses += where_sql
            cursor_sql, order_clause = self._compile_order_and_cursors_sa(
                order_by=order_by_path,
                order_by_column=order_by_column,
                descending=descending,
                numeric_keys=numeric_keys,
                after_cursor=after_cursor,
                before_cursor=before_cursor,
                params=params,
                order_by_numeric=order_by_numeric,
            )
            clauses += cursor_sql
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, table_name, realm)
                if include_signals
                else False
            )
            payload_expr = self._payload_select_expr_sa(
                "t",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", has_emb)
            sig_expr = self._signals_select_clause("t", has_sig)
            limit_clause = ""
            if limit:
                params["limit"] = limit
                limit_clause = " LIMIT :limit"
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id,
                   t.relation_type, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = :realm{clauses}
            {order_clause}{limit_clause}
            """
            try:
                result = await conn.execute(text(query), params)
                rows = result.mappings().all()
                edges = []
                for row in rows:
                    emb = None
                    if "embedding_text" in row and row["embedding_text"]:
                        emb = [
                            float(x)
                            for x in row["embedding_text"].strip("[]").split(",")
                            if x.strip()
                        ]
                    edges.append(
                        Edge(
                            realm=row["realm"],
                            id=str(row["id"]),
                            fqid=row["fqid"],
                            from_id=str(row["from_id"]),
                            to_id=str(row["to_id"]),
                            relation_type=row["relation_type"],
                            space=row.get("space") or "default",
                            payload=self._decode_payload(row["payload"], raw_payload),
                            created_at=row["created_at"],
                            updated_at=row["updated_at"],
                            table_name=table_name,
                            embedding=emb,
                            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                            signals=decode_signals(row["signals"]) if has_sig else None,
                            _client=self,
                        )
                    )
                return edges
            except ProgrammingError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

        return await self._run_read(_op, op='find_edges', realm=realm)

    async def delete_edge(
        self, table_name: str, realm: str, edge_id: str, user_id: Optional[str] = None
    ) -> bool:
        """Delete an edge."""
        self._validate_identifier(table_name)
        table_ref = self._get_table_ref(table_name, realm)
        e_str = str(edge_id)

        async def _op(conn):
            query = f"""
            DELETE FROM {table_ref} 
            WHERE realm = :realm AND ((CASE WHEN :id ~ '^[0-9]+$' THEN id = CAST(:id AS BIGINT) ELSE FALSE END) OR fqid = :id)
            """
            try:
                res = await conn.execute(text(query), {"realm": realm, "id": e_str})
                return res.rowcount == 1
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
                raise PostGraphError(f"Programming error: {e}")

        return await self._run_in_tx(_op, user_id, op='delete_edge', realm=realm)

    async def drop_audit_table(
        self, table_name: str, realm: Optional[str] = None, user_id: Optional[str] = None
    ) -> bool:
        """Drop a table's shadow audit table and stop it being written to.

        Deliberately a separate, explicit call rather than a side effect of
        anything else. An audit table is the record of what was done to the
        data, so nothing removes it implicitly -- not creating a table as
        unaudited, not deleting a realm's rows. Removing that record is a
        decision, and it is made here.

        Two effects, in order: the audit trigger is dropped, so writes to the
        base table stop being recorded; then the audit table itself is dropped,
        discarding what was recorded already. The base table and its data are
        untouched.

        Returns True if an audit table existed and was dropped, False if there
        was nothing to drop -- so calling it twice is safe, and calling it on a
        table created with ``audited=False`` is a no-op rather than an error.

        Auditing can be restored by calling the create method again with
        ``audited=True``: the trigger comes back and recording resumes. What was
        discarded does not.
        """
        self._validate_identifier(table_name)
        if self.schema_per_realm and not realm:
            raise PostGraphError(
                "realm must be specified in schema_per_realm mode when dropping an audit table."
            )
        table_ref = self._get_table_ref(table_name, realm)
        audit_table_ref = self._get_table_ref(f"{table_name}_audit", realm)

        async def _op(conn):
            res = await conn.execute(
                text("SELECT to_regclass(:ref) IS NOT NULL"), {"ref": audit_table_ref}
            )
            existed = res.scalar()
            # Drop the trigger first. Dropping the table out from under a live
            # trigger would leave every subsequent write to the base table
            # failing on a missing audit target.
            await conn.execute(
                text(f'DROP TRIGGER IF EXISTS "audit_{table_name}_trigger" ON {table_ref};')
            )
            await conn.execute(text(f"DROP TABLE IF EXISTS {audit_table_ref};"))
            return bool(existed)

        return await self._run_in_tx(_op, user_id, op='drop_audit_table', realm=realm)

    async def delete_realm(self, realm: str, user_id: Optional[str] = None) -> int:
        """Delete all rows belonging to a specific realm from all graph tables (vertices, edges, and audit tables)."""

        async def _op(conn):
            if self.schema_per_realm:
                query = """
                SELECT DISTINCT table_name 
                FROM information_schema.columns 
                WHERE column_name = 'realm' 
                  AND table_schema = :realm
                """
                rows = await self._fetch(conn, query, realm=realm)
            else:
                query = """
                SELECT DISTINCT table_name 
                FROM information_schema.columns 
                WHERE column_name = 'realm' 
                  AND table_schema = CURRENT_SCHEMA()
                """
                rows = await self._fetch(conn, query)

            tables = [row["table_name"] for row in rows]

            total_deleted = 0
            for table in tables:
                table_ref = self._get_table_ref(table, realm)
                delete_query = f"DELETE FROM {table_ref} WHERE realm = :realm"
                res = await conn.execute(text(delete_query), {"realm": realm})
                total_deleted += res.rowcount
            return total_deleted

        return await self._run_in_tx(_op, user_id, op='delete_realm', realm=realm)

    async def get_edge_schema(
        self, conn: AsyncConnection, edge_table: str, realm: Optional[str] = None
    ) -> Dict[str, str]:
        """
        Query system catalog pg_constraint to discover referenced vertex tables
        for 'from_id' and 'to_id' keys of the edge table. Caches the schema.
        """
        cache_key = (realm, edge_table) if self.schema_per_realm else edge_table
        if cache_key in self._schema_cache:
            return self._schema_cache[cache_key]

        self._validate_identifier(edge_table)
        table_ref = self._get_table_ref(edge_table, realm)

        query = """
        SELECT 
            a.attname AS column_name,
            c.relname AS referenced_table
        FROM pg_constraint con
        JOIN pg_class c ON con.confrelid = c.oid
        JOIN pg_attribute a ON a.attnum = ANY(con.conkey) AND a.attrelid = con.conrelid
        WHERE con.conrelid = CAST(:table_ref AS regclass)
          AND con.contype = 'f'
          AND a.attname IN ('from_id', 'to_id');
        """

        try:
            rows = await self._fetch(conn, query, table_ref=table_ref)
        except ProgrammingError as e:
            if "does not exist" in str(e).lower():
                raise TableNotFoundError(f"Edge table '{edge_table}' does not exist.")
            raise PostGraphError(f"Error querying schema for '{edge_table}': {e}")

        schema = {}
        for row in rows:
            schema[row["column_name"]] = row["referenced_table"]

        if len(schema) < 2:
            raise PostGraphError(
                f"Edge table '{edge_table}' is missing proper foreign key constraints "
                f"on 'from_id' and/or 'to_id' referencing vertex tables."
            )

        self._schema_cache[cache_key] = schema
        return schema

    async def get_neighbors(
        self,
        realm: str,
        vertex_table: str,
        vertex_id: str,
        edge_tables: List[str],
        direction: str = "out",
    ) -> List[Tuple[Vertex, Edge]]:
        """
        Get direct neighbor vertices and connecting edges.
        Returns a list of tuples: (NeighborVertex, ConnectingEdge)
        """
        self._validate_identifier(vertex_table)
        if direction not in ("out", "in", "both"):
            raise ValueError("Direction must be 'out', 'in', or 'both'")

        v_id_int = int(str(vertex_id).split("/")[-1]) if "/" in str(vertex_id) else int(vertex_id)

        async def _op(conn):
            results = []
            for edge_table in edge_tables:
                self._validate_identifier(edge_table)
                schema = await self.get_edge_schema(conn, edge_table, realm=realm)

                from_ref = schema["from_id"]
                to_ref = schema["to_id"]

                queries = []

                # 1. Outgoing paths: from_id is the start, to_id is the neighbor
                if direction in ("out", "both") and from_ref == vertex_table:
                    edge_ref = self._get_table_ref(edge_table, realm)
                    to_ref_ref = self._get_table_ref(to_ref, realm)
                    queries.append(
                        (
                            to_ref,
                            f"""
                        SELECT
                            v.id AS v_id, v.space AS v_space, v.fqid AS v_fqid, v.payload AS v_payload, v.created_at AS v_created_at, v.updated_at AS v_updated_at,
                            e.id AS e_id, e.space AS e_space, e.fqid AS e_fqid, e.from_id AS e_from, e.to_id AS e_to, e.relation_type AS e_rel, e.payload AS e_payload, e.created_at AS e_created_at, e.updated_at AS e_updated_at
                        FROM {edge_ref} e
                        JOIN {to_ref_ref} v ON e.realm = v.realm AND e.to_id = v.id
                        WHERE e.realm = :realm AND e.from_id = :vertex_id
                        """,
                        )
                    )

                # 2. Incoming paths: to_id is the start, from_id is the neighbor
                if direction in ("in", "both") and to_ref == vertex_table:
                    edge_ref = self._get_table_ref(edge_table, realm)
                    from_ref_ref = self._get_table_ref(from_ref, realm)
                    queries.append(
                        (
                            from_ref,
                            f"""
                        SELECT
                            v.id AS v_id, v.space AS v_space, v.fqid AS v_fqid, v.payload AS v_payload, v.created_at AS v_created_at, v.updated_at AS v_updated_at,
                            e.id AS e_id, e.space AS e_space, e.fqid AS e_fqid, e.from_id AS e_from, e.to_id AS e_to, e.relation_type AS e_rel, e.payload AS e_payload, e.created_at AS e_created_at, e.updated_at AS e_updated_at
                        FROM {edge_ref} e
                        JOIN {from_ref_ref} v ON e.realm = v.realm AND e.from_id = v.id
                        WHERE e.realm = :realm AND e.to_id = :vertex_id
                        """,
                        )
                    )

                for neighbor_table, sql in queries:
                    rows = await self._fetch(conn, sql, realm=realm, vertex_id=v_id_int)
                    for r in rows:
                        v = Vertex(
                            realm=realm,
                            id=str(r["v_id"]),
                            space=r.get("v_space") or "default",
                            fqid=r["v_fqid"],
                            payload=r["v_payload"]
                            if isinstance(r["v_payload"], dict)
                            else json.loads(r["v_payload"]),
                            created_at=r["v_created_at"],
                            updated_at=r["v_updated_at"],
                            table_name=neighbor_table,
                            _client=self,
                        )
                        e = Edge(
                            realm=realm,
                            id=str(r["e_id"]),
                            fqid=r["e_fqid"],
                            from_id=str(r["e_from"]),
                            to_id=str(r["e_to"]),
                            relation_type=r["e_rel"],
                            space=r.get("e_space") or "default",
                            payload=r["e_payload"]
                            if isinstance(r["e_payload"], dict)
                            else json.loads(r["e_payload"]),
                            created_at=r["e_created_at"],
                            updated_at=r["e_updated_at"],
                            table_name=edge_table,
                            _client=self,
                        )
                        results.append((v, e))

            return results

        return await self._run_read(_op, op='get_neighbors', realm=realm)

    @staticmethod
    def _padded_date_sql(expr: str) -> str:
        """Pad a partial ISO date so string comparison orders it correctly.

        '2020' must compare below '2020-06-01', so a bare year becomes
        '2020-01-01'. Kept identical to how callers pad the ``as_of`` argument,
        because a mismatch would silently answer temporal queries differently
        one hop out than it does at the source vertex.
        """
        return (
            f"(split_part({expr}, '-', 1) || '-' || "
            f"COALESCE(NULLIF(split_part({expr}, '-', 2), ''), '01') || '-' || "
            f"COALESCE(NULLIF(split_part({expr}, '-', 3), ''), '01'))"
        )

    async def _promoted_columns(self, conn, table_name: str, realm: Optional[str] = None) -> set:
        """Promoted column names present on a table, cached.

        A table created before promotion existed, or with different keys, simply
        lacks the column — callers fall back to the payload expression, which
        returns the same rows more slowly.
        """
        cache_key = (realm, table_name)
        if cache_key in self._promoted_cache:
            return self._promoted_cache[cache_key]
        schema = realm if self.schema_per_realm else "public"
        rows = await self._fetch(
            conn,
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = :s AND table_name = :t "
            "AND (column_name LIKE 'pt\\_%' OR column_name LIKE 'p\\_%')",
            s=schema,
            t=table_name,
        )
        cols = {r["column_name"] for r in rows}
        self._promoted_cache[cache_key] = cols
        return cols

    def _edge_filter_sql(
        self,
        relation_types: Optional[List[str]],
        as_of: Optional[str],
        payload_null_keys: Optional[List[str]],
        space: Optional[str],
        valid_from_key: str,
        valid_to_key: str,
        promoted_columns: Optional[set] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Build the WHERE fragment applied to every edge step of a traversal.

        Returned as a fragment plus its bind parameters so both traversal
        directions share one definition; drift between them would make an 'in'
        walk observe a different graph from an 'out' walk.
        """
        clauses: List[str] = []
        params: Dict[str, Any] = {}

        if relation_types:
            clauses.append("relation_type = ANY(CAST(:rel_types AS text[]))")
            params["rel_types"] = list(relation_types)

        if space and space != RESERVED_SPACE_ALL:
            clauses.append("space = :trav_space")
            params["trav_space"] = space

        # A relation with no stated period holds at every date: silence about
        # when a fact applied means it applied throughout, not that it never did.
        if as_of:
            at = self._padded_date_sql("CAST(:trav_as_of AS text)")
            vf_col = _promoted.temporal_column(valid_from_key)
            vt_col = _promoted.temporal_column(valid_to_key)
            if promoted_columns and vf_col in promoted_columns and vt_col in promoted_columns:
                # Indexed generated columns holding the same normalised date the
                # expression below computes: identical rows, index instead of scan.
                clauses.append(
                    f'(("{vf_col}" IS NULL OR "{vf_col}" <= {at}) AND '
                    f'("{vt_col}" IS NULL OR "{vt_col}" >= {at}))'
                )
            else:
                vf = f"payload->>'{valid_from_key}'"
                vt = f"payload->>'{valid_to_key}'"
                clauses.append(
                    f"(({vf} IS NULL OR {self._padded_date_sql(vf)} <= {at}) AND "
                    f"({vt} IS NULL OR {self._padded_date_sql(vt)} >= {at}))"
                )
            params["trav_as_of"] = as_of

        for key in payload_null_keys or []:
            self._validate_identifier(key)
            col = _promoted.generic_column(key)
            if promoted_columns and col in promoted_columns:
                clauses.append(f'"{col}" IS NULL')
            else:
                clauses.append(f"payload->>'{key}' IS NULL")

        return ("".join(f" AND {c}" for c in clauses), params)

    async def traverse(
        self,
        realm: str,
        start_table: str,
        start_id: str,
        edge_tables: List[str],
        max_depth: int = 3,
        direction: str = "out",
        relation_types: Optional[List[str]] = None,
        as_of: Optional[str] = None,
        payload_null_keys: Optional[List[str]] = None,
        space: Optional[str] = None,
        valid_from_key: str = "valid_from",
        valid_to_key: str = "valid_to",
    ) -> List[Dict[str, Any]]:
        """
        Perform a dynamic graph traversal starting from (start_table, start_id)
        up to max_depth. scoped to a specific realm.

        Optional filters, all applied to every step rather than to the final
        result, so a walk is never routed *through* an edge the caller excluded:

        ``relation_types``   follow only these relation types.
        ``as_of``            follow only edges whose stated validity covers this
                             date; edges stating no period always qualify.
        ``payload_null_keys`` follow only edges where these payload keys are
                             absent or null — how a caller excludes edges it has
                             marked, such as superseded ones.
        ``space``            confine the walk to one space. Without it a
                             traversal that started from a correctly scoped
                             vertex will still wander into other tenants' data.
        """
        self._validate_identifier(start_table)
        if direction not in ("out", "in", "both"):
            raise ValueError("Direction must be 'out', 'in', or 'both'")

        start_id_str = str(start_id).split("/")[-1] if "/" in str(start_id) else str(start_id)

        async def _op(conn):
            # One filter fragment is shared by every edge table in the walk, so a
            # promoted column may only be used when *all* of them have it.
            promoted_columns = None
            for _et in edge_tables:
                _cols = await self._promoted_columns(conn, _et, realm)
                promoted_columns = _cols if promoted_columns is None else (promoted_columns & _cols)

            filter_sql, filter_params = self._edge_filter_sql(
                relation_types,
                as_of,
                payload_null_keys,
                space,
                valid_from_key,
                valid_to_key,
                promoted_columns=promoted_columns,
            )

            subqueries = []
            for edge_table in edge_tables:
                schema = await self.get_edge_schema(conn, edge_table, realm=realm)
                from_ref = schema["from_id"]
                to_ref = schema["to_id"]
                edge_ref = self._get_table_ref(edge_table, realm)

                if direction in ("out", "both"):
                    subqueries.append(f"""
                    SELECT 
                        CAST(to_id AS text) AS next_id, 
                        CAST('{to_ref}' AS text) AS next_table,
                        CAST(id AS text) AS edge_id,
                        relation_type,
                        payload,
                        CAST('{edge_table}' AS text) AS edge_table
                    FROM {edge_ref}
                    WHERE realm = :realm AND from_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN CAST(t.current_id AS BIGINT) ELSE NULL END) AND t.current_table = '{from_ref}'{filter_sql}
                    """)

                if direction in ("in", "both"):
                    subqueries.append(f"""
                    SELECT 
                        CAST(from_id AS text) AS next_id, 
                        CAST('{from_ref}' AS text) AS next_table,
                        CAST(id AS text) AS edge_id,
                        relation_type,
                        payload,
                        CAST('{edge_table}' AS text) AS edge_table
                    FROM {edge_ref}
                    WHERE realm = :realm AND to_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN CAST(t.current_id AS BIGINT) ELSE NULL END) AND t.current_table = '{to_ref}'{filter_sql}
                    """)

            if not subqueries:
                return []

            union_all_steps = "\nUNION ALL\n".join(subqueries)

            cte_query = f"""
            WITH RECURSIVE graph_traversal AS (
                -- Anchor Member
                SELECT 
                    CAST(:start_id AS text) AS current_id,
                    CAST(:start_table AS text) AS current_table,
                    0 AS depth,
                    ARRAY[CAST(:start_table AS text) || ':' || CAST(:start_id AS text)]::text[] AS path,
                    ARRAY[]::text[] AS edge_path,
                    ARRAY[]::text[] AS edge_ids
                
                UNION ALL
                
                -- Recursive Member
                SELECT 
                    step.next_id,
                    step.next_table,
                    t.depth + 1,
                    t.path || (step.next_table || ':' || step.next_id),
                    t.edge_path || (step.edge_table || ':' || step.relation_type),
                    t.edge_ids || step.edge_id
                FROM graph_traversal t
                CROSS JOIN LATERAL (
                    {union_all_steps}
                ) step
                WHERE t.depth < :max_depth
                  AND NOT ((step.next_table || ':' || step.next_id) = ANY(t.path))
            )
            SELECT current_id, current_table, depth, path, edge_path, edge_ids FROM graph_traversal;
            """

            rows = await self._fetch(
                conn,
                cte_query,
                realm=realm,
                start_id=start_id_str,
                start_table=start_table,
                max_depth=max_depth,
                **filter_params,
            )

            return [
                {
                    "id": row["current_id"],
                    "table_name": row["current_table"],
                    "depth": row["depth"],
                    "path": row["path"],
                    "edge_path": row["edge_path"],
                    "edge_ids": row["edge_ids"],
                }
                for row in rows
            ]

        return await self._run_read(_op, op='traverse', realm=realm)

    async def shortest_path(
        self,
        realm: str,
        start_table: str,
        start_id: str,
        target_table: str,
        target_id: str,
        edge_tables: List[str],
        max_depth: int = 5,
        direction: str = "out",
        conn=None,
    ) -> Optional[Dict[str, Any]]:
        """
        Find shortest path from (start_table, start_id) to (target_table, target_id)
        in a specific realm. Returns None if no path exists.
        """
        self._validate_identifier(start_table)
        self._validate_identifier(target_table)
        if direction not in ("out", "in", "both"):
            raise ValueError("Direction must be 'out', 'in', or 'both'")

        start_id_str = str(start_id).split("/")[-1] if "/" in str(start_id) else str(start_id)
        target_id_str = str(target_id).split("/")[-1] if "/" in str(target_id) else str(target_id)

        async def _op(c):
            subqueries = []
            for edge_table in edge_tables:
                schema = await self.get_edge_schema(c, edge_table, realm=realm)
                from_ref = schema["from_id"]
                to_ref = schema["to_id"]
                edge_ref = self._get_table_ref(edge_table, realm)

                if direction in ("out", "both"):
                    subqueries.append(f"""
                    SELECT 
                        CAST(to_id AS text) AS next_id, 
                        CAST('{to_ref}' AS text) AS next_table,
                        CAST(id AS text) AS edge_id,
                        relation_type,
                        CAST('{edge_table}' AS text) AS edge_table
                    FROM {edge_ref}
                    WHERE realm = :realm AND from_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN CAST(t.current_id AS BIGINT) ELSE NULL END) AND t.current_table = '{from_ref}'
                    """)

                if direction in ("in", "both"):
                    subqueries.append(f"""
                    SELECT 
                        CAST(from_id AS text) AS next_id, 
                        CAST('{from_ref}' AS text) AS next_table,
                        CAST(id AS text) AS edge_id,
                        relation_type,
                        CAST('{edge_table}' AS text) AS edge_table
                    FROM {edge_ref}
                    WHERE realm = :realm AND to_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN CAST(t.current_id AS BIGINT) ELSE NULL END) AND t.current_table = '{to_ref}'
                    """)

            if not subqueries:
                return None

            union_all_steps = "\nUNION ALL\n".join(subqueries)

            cte_query = f"""
            WITH RECURSIVE graph_traversal AS (
                -- Anchor Member
                SELECT 
                    CAST(:start_id AS text) AS current_id,
                    CAST(:start_table AS text) AS current_table,
                    0 AS depth,
                    ARRAY[CAST(:start_table AS text) || ':' || CAST(:start_id AS text)]::text[] AS path,
                    ARRAY[]::text[] AS edge_path,
                    ARRAY[]::text[] AS edge_ids
                
                UNION ALL
                
                -- Recursive Member
                SELECT 
                    step.next_id,
                    step.next_table,
                    t.depth + 1,
                    t.path || (step.next_table || ':' || step.next_id),
                    t.edge_path || (step.edge_table || ':' || step.relation_type),
                    t.edge_ids || step.edge_id
                FROM graph_traversal t
                CROSS JOIN LATERAL (
                    {union_all_steps}
                ) step
                WHERE t.depth < :max_depth
                  AND NOT ((step.next_table || ':' || step.next_id) = ANY(t.path))
                  AND NOT (t.current_id = :target_id AND t.current_table = :target_table)
            )
            SELECT depth, path, edge_path, edge_ids
            FROM graph_traversal 
            WHERE current_id = :target_id AND current_table = :target_table
            ORDER BY depth ASC
            LIMIT 1;
            """

            row = await self._fetchrow(
                c,
                cte_query,
                realm=realm,
                start_id=start_id_str,
                start_table=start_table,
                max_depth=max_depth,
                target_id=target_id_str,
                target_table=target_table,
            )

            if not row:
                return None

            return {
                "depth": row["depth"],
                "path": row["path"],
                "edge_path": row["edge_path"],
                "edge_ids": row["edge_ids"],
            }

        if conn:
            return await _op(conn)
        else:
            return await self._run_read(_op, op='shortest_path', realm=realm)

    async def connected_components(
        self,
        realm: str,
        vertex_table: str,
        edge_tables: List[str],
        direction: str = "both",
    ) -> List[List[str]]:
        """Return connected components as lists of vertex IDs."""
        self._validate_identifier(vertex_table)
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in', or 'both'")

        vtable_ref = self._get_table_ref(vertex_table, realm)

        async def _op(conn):
            subqueries: list = []
            for et in edge_tables:
                self._validate_identifier(et)
                schema = await self.get_edge_schema(conn, et, realm=realm)
                eref = self._get_table_ref(et, realm)
                if schema["from_id"] == vertex_table:
                    if direction in ("out", "both"):
                        subqueries.append(
                            f"SELECT CAST(from_id AS text) AS src, CAST(to_id AS text) AS dst FROM {eref} WHERE realm = :realm"
                        )
                    if direction in ("in", "both"):
                        subqueries.append(
                            f"SELECT CAST(to_id AS text) AS src, CAST(from_id AS text) AS dst FROM {eref} WHERE realm = :realm"
                        )
                elif schema["to_id"] == vertex_table:
                    if direction in ("out", "both"):
                        subqueries.append(
                            f"SELECT CAST(to_id AS text) AS src, CAST(from_id AS text) AS dst FROM {eref} WHERE realm = :realm"
                        )
                    if direction in ("in", "both"):
                        subqueries.append(
                            f"SELECT CAST(from_id AS text) AS src, CAST(to_id AS text) AS dst FROM {eref} WHERE realm = :realm"
                        )

            if not subqueries:
                result = await conn.execute(
                    text(f"SELECT CAST(id AS text) FROM {vtable_ref} WHERE realm = :realm"),
                    {"realm": realm},
                )
                return [[str(r[0]) for r in result.fetchall()]]

            edges_union = "\nUNION ALL\n".join(subqueries)
            query = f"""
            WITH all_edges AS ({edges_union}),
            RECURSIVE flood AS (
                SELECT CAST(id AS text) AS vid, CAST(id AS text) AS component_root
                FROM {vtable_ref} WHERE realm = :realm

                UNION

                SELECT f.vid,
                       LEAST(f.component_root, e.dst) AS component_root
                FROM flood f
                JOIN all_edges e ON f.vid = e.src
            )
            SELECT component_root, array_agg(DISTINCT vid) AS members
            FROM flood
            GROUP BY component_root
            """
            result = await conn.execute(text(query), {"realm": realm})
            return [list(r[1]) for r in result.fetchall()]

        return await self._run_read(_op, op='connected_components', realm=realm)

    async def weighted_shortest_path(
        self,
        realm: str,
        start_table: str,
        start_id: str,
        target_table: str,
        target_id: str,
        edge_tables: List[str],
        weight_field: str = "weight",
        max_depth: int = 10,
        direction: str = "out",
    ) -> Optional[Dict[str, Any]]:
        """Dijkstra-style weighted shortest path using a payload field as weight."""
        self._validate_identifier(start_table)
        # weight_field is interpolated into the traversal subqueries.
        self._validate_identifier(weight_field)
        self._validate_identifier(target_table)
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in', or 'both'")

        start_id_str = str(start_id).split("/")[-1] if "/" in str(start_id) else str(start_id)
        target_id_str = str(target_id).split("/")[-1] if "/" in str(target_id) else str(target_id)

        async def _op(conn):
            subqueries: list = []
            for et in edge_tables:
                schema = await self.get_edge_schema(conn, et, realm=realm)
                from_ref = schema["from_id"]
                to_ref = schema["to_id"]
                eref = self._get_table_ref(et, realm)

                if direction in ("out", "both"):
                    subqueries.append(f"""
                    SELECT CAST(to_id AS text) AS next_id,
                           CAST('{to_ref}' AS text) AS next_table,
                           CAST(id AS text) AS edge_id,
                           relation_type,
                           CAST('{et}' AS text) AS edge_table,
                           COALESCE(CAST(payload->>'{weight_field}' AS double precision), 1.0) AS edge_weight
                    FROM {eref}
                    WHERE realm = :realm
                      AND from_id = (CASE WHEN t.current_id ~ '^[0-9]+$$' THEN CAST(t.current_id AS bigint) ELSE NULL END)
                      AND t.current_table = '{from_ref}'
                    """)

                if direction in ("in", "both"):
                    subqueries.append(f"""
                    SELECT CAST(from_id AS text) AS next_id,
                           CAST('{from_ref}' AS text) AS next_table,
                           CAST(id AS text) AS edge_id,
                           relation_type,
                           CAST('{et}' AS text) AS edge_table,
                           COALESCE(CAST(payload->>'{weight_field}' AS double precision), 1.0) AS edge_weight
                    FROM {eref}
                    WHERE realm = :realm
                      AND to_id = (CASE WHEN t.current_id ~ '^[0-9]+$$' THEN CAST(t.current_id AS bigint) ELSE NULL END)
                      AND t.current_table = '{to_ref}'
                    """)

            if not subqueries:
                return None

            union_all = "\nUNION ALL\n".join(subqueries)

            cte_query = f"""
            WITH RECURSIVE graph_traversal AS (
                SELECT
                    CAST(:start_id AS text) AS current_id,
                    CAST(:start_table AS text) AS current_table,
                    0 AS depth,
                    ARRAY[CAST(:start_table AS text) || ':' || CAST(:start_id AS text)]::text[] AS path,
                    ARRAY[]::text[] AS edge_path,
                    ARRAY[]::text[] AS edge_ids,
                    CAST(0.0 AS double precision) AS total_weight

                UNION ALL

                SELECT
                    step.next_id,
                    step.next_table,
                    t.depth + 1,
                    t.path || (step.next_table || ':' || step.next_id),
                    t.edge_path || (step.edge_table || ':' || step.relation_type),
                    t.edge_ids || step.edge_id,
                    t.total_weight + step.edge_weight
                FROM graph_traversal t
                CROSS JOIN LATERAL (
                    {union_all}
                ) step
                WHERE t.depth < :max_depth
                  AND NOT ((step.next_table || ':' || step.next_id) = ANY(t.path))
            )
            SELECT depth, path, edge_path, edge_ids, total_weight
            FROM graph_traversal
            WHERE current_id = :target_id AND current_table = :target_table
            ORDER BY total_weight ASC
            LIMIT 1;
            """

            params = {
                "realm": realm,
                "start_id": start_id_str,
                "start_table": start_table,
                "max_depth": max_depth,
                "target_id": target_id_str,
                "target_table": target_table,
            }

            result = await conn.execute(text(cte_query), params)
            row = result.mappings().first()
            if not row:
                return None
            return {
                "depth": row["depth"],
                "path": list(row["path"]),
                "edge_path": list(row["edge_path"]),
                "edge_ids": list(row["edge_ids"]),
                "total_weight": float(row["total_weight"]),
            }

        return await self._run_read(_op, op='weighted_shortest_path', realm=realm)

    async def add_vertex_data(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        payload: Dict[str, Any],
        timestamp: Optional[Any] = None,
        embedding: Optional[List[float]] = None,
        user_id: Optional[str] = None,
    ) -> DataRecord:
        """Append a historical record to {table_name}_data table for a vertex."""
        self._validate_identifier(table_name)
        v_id_int = int(str(vertex_id).split("/")[-1]) if "/" in str(vertex_id) else int(vertex_id)
        payload_json = json.dumps(payload or {})
        data_t_name = f"{table_name}_data"
        data_table_ref = self._get_table_ref(data_t_name, realm)
        vec_str = f"[{','.join(str(x) for x in embedding)}]" if embedding is not None else None

        async def _op(conn):
            has_emb = False
            if vec_str:
                has_emb = await self._table_has_embedding(conn, data_t_name, realm)

            if vec_str and not has_emb:
                logger.warning(
                    f"Data table '{table_name}_data' has no embedding column; the supplied embedding "
                    f"was not stored. Recreate '{table_name}' with a vector_dim to enable it."
                )

            try:
                if vec_str and has_emb:
                    if timestamp:
                        query = f"""
                        INSERT INTO {data_table_ref} (realm, id, payload, timestamp, embedding)
                        VALUES (:realm, :id, CAST(:payload AS JSONB), :timestamp, CAST(:vec AS vector))
                        RETURNING data_id, realm, id, payload, timestamp, CAST(embedding AS TEXT) AS embedding_text
                        """
                        row = await self._fetchrow(
                            conn,
                            query,
                            realm=realm,
                            id=v_id_int,
                            payload=payload_json,
                            timestamp=timestamp,
                            vec=vec_str,
                        )
                    else:
                        query = f"""
                        INSERT INTO {data_table_ref} (realm, id, payload, embedding)
                        VALUES (:realm, :id, CAST(:payload AS JSONB), CAST(:vec AS vector))
                        RETURNING data_id, realm, id, payload, timestamp, CAST(embedding AS TEXT) AS embedding_text
                        """
                        row = await self._fetchrow(
                            conn, query, realm=realm, id=v_id_int, payload=payload_json, vec=vec_str
                        )
                else:
                    if timestamp:
                        query = f"""
                        INSERT INTO {data_table_ref} (realm, id, payload, timestamp)
                        VALUES (:realm, :id, CAST(:payload AS JSONB), :timestamp)
                        RETURNING data_id, realm, id, payload, timestamp
                        """
                        row = await self._fetchrow(
                            conn,
                            query,
                            realm=realm,
                            id=v_id_int,
                            payload=payload_json,
                            timestamp=timestamp,
                        )
                    else:
                        query = f"""
                        INSERT INTO {data_table_ref} (realm, id, payload)
                        VALUES (:realm, :id, CAST(:payload AS JSONB))
                        RETURNING data_id, realm, id, payload, timestamp
                        """
                        row = await self._fetchrow(
                            conn, query, realm=realm, id=v_id_int, payload=payload_json
                        )
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(
                        f"Data table '{table_name}_data' does not exist "
                        f"(was '{table_name}' created with history=False?)."
                    )
                raise PostGraphError(f"Programming error: {e}")

            emb = None
            if "embedding_text" in row and row["embedding_text"]:
                emb = [float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()]

            return DataRecord(
                data_id=str(row["data_id"]),
                realm=row["realm"],
                id=str(row["id"]),
                payload=row["payload"]
                if isinstance(row["payload"], dict)
                else json.loads(row["payload"]),
                timestamp=row["timestamp"],
                embedding=emb,
            )

        return await self._run_in_tx(_op, user_id, op='add_vertex_data', realm=realm)

    async def get_vertex_data(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        limit: Optional[int] = None,
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> List[DataRecord]:
        """Fetch append-only data records for a vertex sorted by timestamp descending."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        v_id_int = int(str(vertex_id).split("/")[-1]) if "/" in str(vertex_id) else int(vertex_id)
        data_t_name = f"{table_name}_data"
        data_table_ref = self._get_table_ref(data_t_name, realm)

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, data_t_name, realm)
                if include_embedding
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "id": v_id_int}
            payload_expr = self._payload_select_expr_sa(
                "d",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("d", has_emb)
            limit_clause = ""
            if limit and limit > 0:
                params["limit"] = limit
                limit_clause = "LIMIT :limit"
            query = f"""
            SELECT d.data_id, d.realm, d.id, {payload_expr}, d.timestamp{emb_expr}
            FROM {data_table_ref} d
            WHERE d.realm = :realm AND d.id = :id
            ORDER BY d.timestamp DESC, d.data_id DESC
            {limit_clause}
            """
            try:
                rows = await self._fetch(conn, query, **params)
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(
                        f"Data table '{table_name}_data' does not exist "
                        f"(was '{table_name}' created with history=False?)."
                    )
                raise PostGraphError(f"Programming error: {e}")
            results = []
            for r in rows:
                emb = None
                if "embedding_text" in r and r["embedding_text"]:
                    emb = [
                        float(x) for x in r["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                results.append(
                    DataRecord(
                        data_id=str(r["data_id"]),
                        realm=r["realm"],
                        id=str(r["id"]),
                        payload=self._decode_payload(r["payload"], raw_payload),
                        timestamp=r["timestamp"],
                        embedding=emb,
                    )
                )
            return results

        return await self._run_read(_op, op='get_vertex_data', realm=realm)

    async def get_latest_vertex_data(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> Optional[DataRecord]:
        """Fetch the latest append-only data record (version) for a vertex."""
        with override_wire_context(op="get_latest_vertex_data"):
            records = await self.get_vertex_data(
                table_name,
                realm,
                vertex_id,
                limit=1,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                raw_payload=raw_payload,
            )
        return records[0] if records else None

    async def get_vertex_data_by_id(
        self,
        table_name: str,
        realm: str,
        data_id: Union[str, int],
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> Optional[DataRecord]:
        """Query a specific data entry / version by its sequential data_id."""
        self._validate_identifier(table_name)
        inc_fields, exc_fields = self._validate_payload_projection(
            payload_fields, exclude_payload_fields, validate_payload_key=self._validate_payload_key
        )
        d_id_int = int(data_id)
        data_t_name = f"{table_name}_data"
        data_table_ref = self._get_table_ref(data_t_name, realm)

        async def _op(conn):
            has_emb = (
                await self._table_has_embedding(conn, data_t_name, realm)
                if include_embedding
                else False
            )
            params: Dict[str, Any] = {"realm": realm, "data_id": d_id_int}
            payload_expr = self._payload_select_expr_sa(
                "d",
                inc_fields,
                exc_fields,
                params,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("d", has_emb)
            query = f"""
            SELECT d.data_id, d.realm, d.id, {payload_expr}, d.timestamp{emb_expr}
            FROM {data_table_ref} d
            WHERE d.realm = :realm AND d.data_id = :data_id
            """
            try:
                r = await self._fetchrow(conn, query, **params)
            except ProgrammingError as e:
                if "does not exist" in str(e).lower():
                    raise TableNotFoundError(
                        f"Data table '{table_name}_data' does not exist "
                        f"(was '{table_name}' created with history=False?)."
                    )
                raise PostGraphError(f"Programming error: {e}")
            if not r:
                return None
            emb = None
            if "embedding_text" in r and r["embedding_text"]:
                emb = [float(x) for x in r["embedding_text"].strip("[]").split(",") if x.strip()]
            return DataRecord(
                data_id=str(r["data_id"]),
                realm=r["realm"],
                id=str(r["id"]),
                payload=self._decode_payload(r["payload"], raw_payload),
                timestamp=r["timestamp"],
                embedding=emb,
            )

        return await self._run_read(_op, op='get_vertex_data_by_id', realm=realm)

    async def add_edge_data(
        self,
        table_name: str,
        realm: str,
        edge_id: Union[str, int],
        payload: Dict[str, Any],
        timestamp: Optional[Any] = None,
        embedding: Optional[List[float]] = None,
        user_id: Optional[str] = None,
    ) -> DataRecord:
        """Append a historical record to {table_name}_data table for an edge."""
        with override_wire_context(op="add_edge_data"):
            return await self.add_vertex_data(
                table_name,
                realm,
                edge_id,
                payload,
                timestamp=timestamp,
                embedding=embedding,
                user_id=user_id,
            )

    async def get_edge_data(
        self,
        table_name: str,
        realm: str,
        edge_id: Union[str, int],
        limit: Optional[int] = None,
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> List[DataRecord]:
        """Fetch append-only data records for an edge sorted by timestamp descending."""
        with override_wire_context(op="get_edge_data"):
            return await self.get_vertex_data(
                table_name,
                realm,
                edge_id,
                limit=limit,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                raw_payload=raw_payload,
            )

    async def get_latest_edge_data(
        self,
        table_name: str,
        realm: str,
        edge_id: Union[str, int],
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> Optional[DataRecord]:
        """Fetch the latest append-only data record for an edge."""
        with override_wire_context(op="get_latest_edge_data"):
            return await self.get_latest_vertex_data(
                table_name,
                realm,
                edge_id,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                raw_payload=raw_payload,
            )

    async def get_edge_data_by_id(
        self,
        table_name: str,
        realm: str,
        data_id: Union[str, int],
        *,
        payload_fields: Optional[Sequence[str]] = None,
        exclude_payload_fields: Optional[Sequence[str]] = None,
        include_embedding: bool = True,
        raw_payload: bool = False,
    ) -> Optional[DataRecord]:
        """Query a specific data entry by its sequential data_id for an edge."""
        with override_wire_context(op="get_edge_data_by_id"):
            return await self.get_vertex_data_by_id(
                table_name,
                realm,
                data_id,
                payload_fields=payload_fields,
                exclude_payload_fields=exclude_payload_fields,
                include_embedding=include_embedding,
                raw_payload=raw_payload,
            )
