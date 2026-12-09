import asyncio
import json
import logging
import random
import re
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
from urllib.parse import urlsplit, urlunsplit

import asyncpg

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
    PG_COLUMN_EXISTS_ASYNC_SQL,
    RESERVED_SPACE_ALL,
    SharedLogic,
)
from post_graph._signals_engine import compile_named_to_asyncpg
from post_graph._wire import (
    WireBytesCallback,
    connection_wire_bytes,
    emit_wire_bytes,
    instrument_connection,
    override_wire_context,
    row_count_of,
    validate_wire_bytes_callback,
    wire_bytes_connect,
)
from post_graph.errors import (
    CommitFailedError,
    ConcurrentModificationError,
    EdgeNotFoundError,
    NestedTransactionError,
    PostGraphError,
    ReservedSpaceError,
    TableNotFoundError,
    UniqueConstraintError,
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


class AsyncPostGraph(SharedLogic):
    def __init__(
        self,
        # Any object with an async-context-manager ``acquire()`` is driven as a
        # pool; anything else as a single connection. See ``_is_pool``.
        connection_or_pool: Optional[Any] = None,
        dsn: Optional[str] = None,
        schema_per_realm: bool = False,
        pool_min_size: int = 1,
        pool_max_size: int = 10,
        pool_max_queries: int = 50000,
        pool_max_inactive_connection_lifetime: float = 300.0,
        *,
        enable_value_learning: bool = False,
        enable_pgm: bool = False,
        on_wire_bytes: Optional[WireBytesCallback] = None,
        track_wire_bytes: bool = False,
        **conn_kwargs,
    ):
        self.connection = connection_or_pool
        self.dsn = dsn
        self.schema_per_realm = schema_per_realm
        self.enable_value_learning = bool(enable_value_learning)
        self.enable_pgm = bool(enable_pgm)
        self.conn_kwargs = conn_kwargs
        self._pool_config = {
            "min_size": pool_min_size,
            "max_size": pool_max_size,
            "max_queries": pool_max_queries,
            "max_inactive_connection_lifetime": pool_max_inactive_connection_lifetime,
        }
        self._pool = None
        self._schema_cache = {}
        self._promoted_cache = {}
        self._pgm_tables_ready = set()
        self._pg_supports_json_table: Optional[bool] = None
        self._on_wire_bytes: Optional[WireBytesCallback] = validate_wire_bytes_callback(
            on_wire_bytes
        )
        self._track_wire_bytes: bool = bool(track_wire_bytes or self._on_wire_bytes is not None)
        if self._track_wire_bytes and connection_or_pool is not None and not hasattr(
            connection_or_pool, "acquire"
        ):
            instrument_connection(connection_or_pool)
        # Set on the client yielded by transaction(): the actor every call in
        # the block is attributed to unless it names its own, and the marker
        # that makes a nested transaction() refuse.
        self._tx_user_id: Optional[str] = None
        # Set when that block exits, so a reference kept past it fails loudly
        # instead of writing outside a transaction on somebody else's
        # connection.
        self._poisoned = False

    async def connect(self, retries: int = 5, retry_base_delay: float = 0.5):
        """Establish connection or connection pool to PostgreSQL.

        Refuses on a client yielded by ``transaction()``: that client borrowed
        its connection and does not own one to open.

        The pool opens ``pool_min_size`` connections eagerly (default 1) and
        grows to ``pool_max_size`` under load. The lazy default matters for
        fleets: N workers at the old eager default of 10 demanded 10N server
        connections at deploy time, before any of them had done any work.

        ``sorry, too many clients`` at startup is usually a deploy herd, not a
        steady state, so connect retries it -- and ``cannot connect now``
        (server still starting) -- with exponential backoff and jitter,
        ``retries`` times. Set ``retries=0`` to fail immediately. Sizing rule
        for fleets: workers x pool_max_size must stay below the server's
        max_connections with headroom for everything else; past that point no
        client-side setting helps and a pooler such as PgBouncer belongs in
        between.
        """
        if self._tx_user_id is not None:
            raise PostGraphError(
                "connect() is not available on the client transaction() "
                "yielded: it borrowed its connection and owns nothing to open."
            )
        if self.connection is None:
            kwargs = {**self._pool_config, **self.conn_kwargs}
            if self._track_wire_bytes:
                user_connect = kwargs.get("connect")
                if user_connect is None:
                    kwargs["connect"] = wire_bytes_connect
                else:
                    async def _wrapped_connect(*args, _orig=user_connect, **kw):
                        conn = await _orig(*args, **kw)
                        instrument_connection(conn)
                        return conn

                    kwargs["connect"] = _wrapped_connect
            attempt = 0
            while True:
                try:
                    if self.dsn:
                        self._pool = await asyncpg.create_pool(self.dsn, **kwargs)
                    else:
                        self._pool = await asyncpg.create_pool(**kwargs)
                    break
                except (asyncpg.TooManyConnectionsError, asyncpg.CannotConnectNowError) as e:
                    if attempt >= retries:
                        raise
                    delay = retry_base_delay * (2**attempt) * (0.5 + random.random())
                    logger.warning(
                        "connect(): %s; retry %d/%d in %.1fs",
                        e.__class__.__name__,
                        attempt + 1,
                        retries,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    attempt += 1
            self.connection = self._pool

    async def close(self):
        """Close connection pool if it was managed by this client.

        Refuses on a client yielded by ``transaction()``: closing a borrowed
        connection mid-transaction would strand the block that owns it.
        """
        if self._tx_user_id is not None:
            raise PostGraphError(
                "close() is not available on the client transaction() "
                "yielded: the connection belongs to the block, which releases "
                "it on exit."
            )
        if self._pool:
            await self._pool.close()

    @property
    def _is_pool(self) -> bool:
        """Whether ``self.connection`` is something to acquire from.

        Dispatch is on capability, not on type. ``isinstance(..., asyncpg.Pool)``
        was the test here, and it meant that a *wrapper* around a pool -- one
        whose ``acquire()`` sets a role, a ``search_path`` or a statement
        timeout on the connection it hands out -- was driven as though it were
        a single connection, so ``acquire()`` was never called and the first
        query died on ``AttributeError: no attribute 'fetch'``.

        Such a wrapper is the only safe shape behind PgBouncer in transaction
        mode, where a session-level ``SET ROLE`` would leave a server
        connection wearing one tenant's role for the next client. Requiring
        callers to subclass ``asyncpg.Pool`` to get it is requiring them to
        import asyncpg, which is exactly what a caller using this library to
        own its SQL is trying not to do.

        An asyncpg ``Pool`` answers True as before. A ``Connection`` has no
        ``acquire``, and neither does a ``PoolConnectionProxy`` -- attribute
        lookup on it delegates to the connection it wraps, and it is also an
        ``asyncpg.Connection`` for ``isinstance``, so both halves of the test
        exclude it. A borrowed connection must take the connection branch or
        the caller's own transaction is silently abandoned.

        A poisoned client raises here rather than answering. This property is
        consulted at every site that decides which connection to use -- the
        writes, and the twenty-odd reads that dispatch without going through
        ``_run_in_tx`` -- so it is the one place the check cannot be
        forgotten. A client stashed past its ``transaction()`` block otherwise
        reached a connection already back in the pool, and the driver reported
        that as a released connection rather than as the mistake it is.
        """
        self._assert_usable()
        conn = self.connection
        if conn is None:
            return False
        return hasattr(conn, "acquire") and not isinstance(conn, asyncpg.Connection)

    def get_pool_config(self) -> Dict[str, Any]:
        """Return the current pool configuration."""
        return dict(self._pool_config)

    def get_pool_status(self) -> Optional[Dict[str, Any]]:
        """Return live pool status (sizes, free count) or None if not pooled."""
        if not self._pool:
            return None
        return {
            "min_size": self._pool.get_min_size(),
            "max_size": self._pool.get_max_size(),
            "size": self._pool.get_size(),
            "free_size": self._pool.get_idle_size(),
        }

    def _validate_identifier(self, identifier: str):
        """Ensure identifiers are safe and valid to prevent SQL injection."""
        if not identifier or not isinstance(identifier, str):
            raise ValueError("Identifier must be a non-empty string.")
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", identifier):
            raise ValueError(
                f"Invalid identifier: '{identifier}'. Must be alphanumeric and underscores only, "
                f"starting with a letter or underscore."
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
        """The cast rule: int/float compare numerically, str compares as text.

        bool is excluded from numeric although it subclasses int -- JSONB
        renders booleans as true/false, and casting those to numeric raises.
        Callers storing zero-padded sortable strings (fixed-width timestamps)
        rely on text ordering, which is why str never casts.
        """
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @classmethod
    def _compile_where(cls, where, params):
        """Compile [(key, op, value)] triples into ' AND ...' SQL, appending
        bound parameters to *params*. Keys may be top-level strings, dot-paths
        (e.g. ``'legal_hold.held'``), or path segment sequences
        (e.g. ``('legal_hold', 'held')``). Keys are validated; values always bind.

        Returns (sql, numeric_keys) containing the normalized path tuples that
        were compared numerically, so ORDER BY on the same path can pick the
        matching cast.
        """
        sql = ""
        numeric_keys = set()
        for item in where or []:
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
                # ->> / #>> yields SQL NULL for an absent key AND for JSON null,
                # so one predicate covers both, which is what a scheduler's
                # "not done yet" means.
                sql += f" AND {accessor} IS NULL"
            elif op == "not_null":
                sql += f" AND {accessor} IS NOT NULL"
            elif op == "in":
                if not isinstance(value, (list, tuple, set)) or not value:
                    raise ValueError(f"'in' needs a non-empty list/tuple for {key!r}")
                value = list(value)
                if all(cls._where_value_is_numeric(v) for v in value):
                    params.append([float(v) for v in value])
                    sql += f" AND {num_accessor} = ANY(${len(params)}::numeric[])"
                    numeric_keys.add(segments)
                else:
                    params.append(
                        [
                            ("true" if v is True else "false" if v is False else str(v))
                            for v in value
                        ]
                    )
                    sql += f" AND {accessor} = ANY(${len(params)}::text[])"
            else:
                if value is None:
                    raise ValueError(
                        f"({key!r}, {op!r}, None): comparisons with None are "
                        f"ambiguous; use the 'is_null' / 'not_null' ops."
                    )
                if cls._where_value_is_numeric(value):
                    params.append(value)
                    sql += f" AND {num_accessor} {op} ${len(params)}::numeric"
                    numeric_keys.add(segments)
                else:
                    params.append(
                        "true" if value is True else "false" if value is False else str(value)
                    )
                    sql += f" AND {accessor} {op} ${len(params)}"
        return sql, numeric_keys

    def _get_table_ref(self, table_name: str, realm: Optional[str] = None) -> str:
        """Get the table reference. Qualifies with schema (realm) if schema_per_realm is active."""
        self._validate_identifier(table_name)
        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    f"Realm must be specified for table reference '{table_name}' under schema_per_realm mode."
                )
            self._validate_identifier(realm)
            return f'"{realm}"."{table_name}"'
        return f'"{table_name}"'

    async def execute(self, query: str, *args) -> str:
        """Execute a SQL statement and return the status string."""
        self._assert_usable()
        return await self._run_read(
            lambda conn: conn.execute(query, *args), op="execute", realm=None
        )

    async def fetch(self, query: str, *args) -> List[asyncpg.Record]:
        """Execute a SQL query and return all rows."""
        self._assert_usable()
        return await self._run_read(
            lambda conn: conn.fetch(query, *args), op="fetch", realm=None
        )

    async def fetchrow(self, query: str, *args) -> Optional[asyncpg.Record]:
        """Execute a SQL query and return the first row."""
        self._assert_usable()
        return await self._run_read(
            lambda conn: conn.fetchrow(query, *args), op="fetchrow", realm=None
        )

    # Backward-compatible aliases
    _execute = execute
    _fetch = fetch
    _fetchrow = fetchrow

    #: Statements that have a transactional path and must not take this one.
    #: A first-word check: it catches the mistake, not the determined.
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

    async def execute_outside_transaction(self, statement: str) -> str:
        """Run one statement with no transaction around it, and return its tag.

        For the class of statements PostgreSQL refuses inside a transaction
        block: ``VACUUM``, ``CREATE INDEX CONCURRENTLY``, ``DROP INDEX
        CONCURRENTLY``, ``REINDEX CONCURRENTLY``, ``CREATE DATABASE``, ``DROP
        DATABASE``, ``ALTER SYSTEM``, ``CREATE``/``DROP TABLESPACE``. Every
        other write here runs inside a transaction on purpose, so these had no
        path a caller could *rely* on -- ``execute`` happens not to open one,
        but that is an implementation detail of ``execute``, and a caller whose
        own architecture forbids opening a connection needs the guarantee and
        not the coincidence.

        A separate method rather than a flag on an existing one: a flag is
        something a request-path caller can pass. Named for the property rather
        than for maintenance, because ``CREATE DATABASE`` is in the class and is
        not maintenance.

        One statement per call, and that is PostgreSQL's rule rather than this
        library's: a multi-statement simple query runs as one *implicit*
        transaction, so ``VACUUM; VACUUM;`` is refused with the very error this
        method exists to escape, and in a mixed pair a failure in the second
        statement rolls the first one back. Both measured. A block holding a
        connection for several statements would therefore buy nothing and read
        like a transaction, so there isn't one.

        It refuses rather than work around three situations, because in each the
        name would stop being true:

        * the connection it acquired is **already inside a transaction**. A pool
          wrapper whose ``acquire()`` opens one -- to hold a ``SET LOCAL ROLE``
          for a tenant, which is the only safe shape behind a transaction-mode
          pooler -- cannot serve this method. Measured: the statement fails with
          ``ActiveSQLTransactionError`` exactly as it does inside any other
          transaction, so the refusal names the wrapper instead of leaving the
          driver to report a transaction the caller never opened.
        * the client is bound to a single connection and **the caller holds a
          transaction** on it. This will not open a second connection to get
          around that. A client that quietly held one would make "every DDL call
          is inside a transaction" unenforceable for every caller, which is
          usually the guard that made someone want this method in the first
          place.
        * the client has **no connection yet**.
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
                f"audit table and finds rows attributed to nobody. Use the "
                f"method for the write, or execute() inside a transaction."
            )

        if self.connection is None:
            raise PostGraphError(
                "execute_outside_transaction has no connection: call connect() "
                "first, or construct the client over a pool or connection."
            )

        if self._is_pool:
            async with self.connection.acquire() as conn:
                self._assert_no_transaction(conn, acquired=True)
                return await conn.execute(statement)

        self._assert_no_transaction(self.connection, acquired=False)
        return await self.connection.execute(statement)

    @staticmethod
    def _assert_no_transaction(conn, acquired: bool) -> None:
        """Refuse a connection that is already in a transaction.

        Skipped when the object cannot answer -- a wrapper may yield something
        without ``is_in_transaction``. PostgreSQL still refuses the statement in
        that case; this only buys a message that names the cause.
        """
        probe = getattr(conn, "is_in_transaction", None)
        if probe is None or not probe():
            return
        if acquired:
            raise PostGraphError(
                "execute_outside_transaction acquired a connection that is "
                "already inside a transaction, so a statement PostgreSQL "
                "refuses inside one cannot run on it. A pool wrapper whose "
                "acquire() opens a transaction -- to hold a SET LOCAL ROLE, for "
                "instance -- cannot serve this method. Give it a pool or "
                "connection that hands over an idle session."
            )
        raise PostGraphError(
            "execute_outside_transaction was called on a connection-bound "
            "client while the caller holds an open transaction on it. Commit or "
            "roll back first, or build a separate client over a pool for this. "
            "This method will not open a second connection to work around it: a "
            "client that quietly held one would make 'every DDL call is inside a "
            "transaction' unenforceable for every caller, not just this one."
        )

    def _assert_usable(self) -> None:
        """Refuse a client whose transaction() block has already exited."""
        if self._poisoned:
            raise PostGraphError(
                "This client was yielded by transaction() and that block has "
                "exited. Its connection has gone back to the pool and may be "
                "serving another request, so a write here would land outside "
                "any transaction on somebody else's session. Use the client "
                "the block was opened on."
            )

    async def _run_read(self, fn, *, op: str, realm: Optional[str] = None):
        """Acquire a connection (if pool-backed), run *fn*, and emit wire bytes when observed."""
        cb = self._on_wire_bytes
        if cb is None:
            if self._is_pool:
                async with self.connection.acquire() as conn:
                    return await fn(conn)
            return await fn(self.connection)

        async def _observed(conn):
            instrument_connection(conn)
            tx0, rx0 = connection_wire_bytes(conn)
            result = None
            succeeded = False
            try:
                result = await fn(conn)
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

        if self._is_pool:
            async with self.connection.acquire() as conn:
                return await _observed(conn)
        return await _observed(self.connection)

    async def _run_in_tx(
        self,
        func,
        user_id: Optional[str] = None,
        *,
        op: str = "write",
        realm: Optional[str] = None,
    ):
        """Helper to run a block of operations inside a transaction, setting the user_id session context."""
        self._assert_usable()
        # Inside transaction(), a call that named no actor is attributed to the
        # transaction's. Otherwise it would set app.current_user_id to '' and
        # its audit row would record no actor at all.
        user_id = user_id if user_id else self._tx_user_id

        async def _execute_block(conn):
            if user_id:
                # Set transaction-local session variable for auditing
                await conn.execute(
                    "SELECT set_config('app.current_user_id', $1, true)", str(user_id)
                )
            else:
                await conn.execute("SELECT set_config('app.current_user_id', '', true)")
            return await func(conn)

        cb = self._on_wire_bytes
        if cb is None:
            if self._is_pool:
                async with self.connection.acquire() as conn:
                    async with conn.transaction():
                        return await _execute_block(conn)
            else:
                async with self.connection.transaction():
                    return await _execute_block(self.connection)

        async def _observed_tx(conn):
            instrument_connection(conn)
            tx0, rx0 = connection_wire_bytes(conn)
            result = None
            succeeded = False
            try:
                async with conn.transaction():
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

        if self._is_pool:
            async with self.connection.acquire() as conn:
                return await _observed_tx(conn)
        return await _observed_tx(self.connection)

    async def _table_exists(self, table_name: str, realm: Optional[str] = None) -> bool:
        """Check if a table exists in the database within the proper schema namespace."""
        self._validate_identifier(table_name)
        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    f"Realm must be specified for _table_exists('{table_name}') in schema_per_realm mode."
                )
            self._validate_identifier(realm)
            query = """
            SELECT 1 
            FROM pg_class c
            JOIN pg_namespace n ON c.relnamespace = n.oid
            WHERE c.relname = $1 AND c.relkind = 'r' AND n.nspname = $2
            """
            row = await self._fetchrow(query, table_name, realm)
        else:
            query = """
            SELECT 1 
            FROM pg_class c
            WHERE c.relname = $1 AND c.relkind = 'r' AND pg_table_is_visible(c.oid)
            """
            row = await self._fetchrow(query, table_name)
        return row is not None

    async def _table_has_column(
        self,
        conn,
        table_name: str,
        realm: Optional[str] = None,
        column_name: str = "embedding",
    ) -> bool:
        """Return True if *table_name* has *column_name*, cached per (realm, table, column)."""
        cached = self._lookup_cached_column(realm, table_name, column_name)
        if cached is not None:
            return cached
        table_ref = self._get_table_ref(table_name, realm)
        row = await conn.fetchrow(PG_COLUMN_EXISTS_ASYNC_SQL, table_ref, column_name)
        if not row or not row["rel_exists"]:
            return False
        present = bool(row["col_exists"])
        self._store_cached_column(realm, table_name, column_name, present)
        return present

    async def _table_has_embedding(
        self, conn, table_name: str, realm: Optional[str] = None
    ) -> bool:
        """Return True if the given table has an 'embedding' column."""
        return await self._table_has_column(conn, table_name, realm, "embedding")

    async def _sig_fetch(self, conn, sql: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        compiled, args = compile_named_to_asyncpg(sql, params)
        rows = await conn.fetch(compiled, *args)
        return [dict(r) for r in rows]

    async def _sig_fetchrow(
        self, conn, sql: str, params: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        compiled, args = compile_named_to_asyncpg(sql, params)
        row = await conn.fetchrow(compiled, *args)
        return dict(row) if row is not None else None

    async def _sig_execute(self, conn, sql: str, params: Dict[str, Any]) -> None:
        compiled, args = compile_named_to_asyncpg(sql, params)
        await conn.execute(compiled, *args)

    async def _sig_execute_ddl(self, ddl: str) -> None:
        await self._execute_ddl(ddl)

    async def _sig_get_edge_schema(self, conn, edge_table: str, realm: str) -> Dict[str, str]:
        return await self.get_edge_schema(edge_table, realm=realm, conn=conn)

    async def _add_vector_column(
        self,
        table_name: str,
        table_ref: str,
        data_table_ref: Optional[str],
        vector_dim: int,
    ):
        """Add pgvector embedding columns and HNSW indexes to a table (and its data table if present).

        Callers must invoke this only after the target table(s) exist.
        """
        try:
            await self._execute_ddl("CREATE EXTENSION IF NOT EXISTS vector;")
            await self._execute_ddl(
                f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS embedding vector({vector_dim});"
            )
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_embedding" ON {table_ref} USING hnsw (embedding vector_cosine_ops);'
            )
            if data_table_ref is not None:
                await self._execute_ddl(
                    f"ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS embedding vector({vector_dim});"
                )
                await self._execute_ddl(
                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_embedding" ON {data_table_ref} USING hnsw (embedding vector_cosine_ops);'
                )
        except Exception as e:
            raise PostGraphError(
                f"Failed to initialize pgvector extension or embedding column for table '{table_name}': {e}"
            )

    async def _add_vector_columns(
        self,
        table_name: str,
        table_ref: str,
        data_table_ref: Optional[str],
        columns: Dict[str, int],
    ):
        """Add multiple named pgvector columns with HNSW indexes."""
        try:
            await self._execute_ddl("CREATE EXTENSION IF NOT EXISTS vector;")
            for col_name, dim in columns.items():
                self._validate_identifier(col_name)
                await self._execute_ddl(
                    f'ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS "{col_name}" vector({dim});'
                )
                await self._execute_ddl(
                    f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_{col_name}" ON {table_ref} USING hnsw ("{col_name}" vector_cosine_ops);'
                )
                if data_table_ref is not None:
                    await self._execute_ddl(
                        f'ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS "{col_name}" vector({dim});'
                    )
                    await self._execute_ddl(
                        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_{col_name}" ON {data_table_ref} USING hnsw ("{col_name}" vector_cosine_ops);'
                    )
        except Exception as e:
            raise PostGraphError(f"Failed to add vector columns to table '{table_name}': {e}")

    async def _execute_ddl(
        self, sql: str, attempts: int = 8, tolerate_existing: bool = True
    ) -> None:
        """Run a provisioning statement, tolerating a concurrent creator.

        Two different things go wrong when replicas provision the same realm at
        once, and they need opposite treatment.

        A statement that *lost a race* has still achieved what the caller
        wanted -- the object exists -- so it is ignored. Each statement is
        autocommit here, so that costs only the statement and provisioning
        continues.

        A statement killed to break a *deadlock* has achieved nothing, and
        deadlocks are unavoidable when several sessions take locks on a schema,
        a trigger function and the catalog in whatever order they arrive. That
        is retried with jittered backoff: PostgreSQL guarantees one participant
        survives, so the losers converge instead of spinning. The jitter
        matters -- replicas that back off in lockstep simply deadlock again.

        Anything else propagates. A table or index silently swallowed becomes a
        wrong answer much later, which is far worse than failing now.

        ``tolerate_existing=False`` keeps the retry and drops the swallow, for a
        statement that is not a creation and so has no "someone else already did
        it" reading. ``REASSIGN OWNED`` is the case: it rewrites catalogue rows
        rather than inserting them, and a concurrent writer makes it fail with
        ``tuple concurrently updated`` -- which ``is_concurrent_creation``
        matches, because for ``CREATE OR REPLACE FUNCTION`` that message really
        does mean the work is done. For a reassignment it means the opposite,
        and swallowing it would report success over objects whose ownership
        never moved. It stays retryable either way.
        """
        for attempt in range(1, max(1, attempts) + 1):
            try:
                await self._execute(sql)
                return
            except Exception as e:
                if tolerate_existing and is_concurrent_creation(e):
                    logger.debug("DDL raced with a concurrent creator, ignoring: %s", str(e)[:160])
                    return
                if is_retryable_ddl(e) and attempt < attempts:
                    # Exponential, not linear. Contention scales with replica
                    # count, and a linear ramp over five tries tops out under a
                    # second -- enough for six replicas, not for twenty.
                    delay = min(2.0, 0.05 * (2 ** (attempt - 1))) * (1.0 + random.random())
                    logger.debug(
                        "DDL contended (attempt %d/%d), retrying in %.3fs: %s",
                        attempt,
                        attempts,
                        delay,
                        str(e)[:120],
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

    @staticmethod
    async def ensure_database(
        dsn: str, *, database: str, maintenance_database: str = "postgres"
    ) -> str:
        """Create *database* if it is absent; return a DSN pointing at it.

        The bootstrap a first deploy needs and cannot do through an ordinary
        client, because connecting requires the database to exist. So this is
        a static method that opens one connection to *maintenance_database*,
        looks, creates if needed, and closes.

        ``CREATE DATABASE`` cannot run inside a transaction, so the connection
        is used directly rather than through this library's transactional
        paths. It takes no bound parameter either, which is why the name is
        validated as a bare identifier first -- before any connection is
        opened, so a bad name costs nothing and reaches nothing.

        Idempotent under a deploy herd: several replicas starting together all
        see the database absent and race to create it. The loser gets
        ``DuplicateDatabaseError``, which is success -- the database exists,
        which is the whole contract.

        The returned DSN has its path rewritten to *database*, so a caller
        whose configured DSN still names the maintenance database gets a
        usable one back rather than silently working against ``postgres``.

        Driver exceptions are translated: a caller reaching for this is
        bootstrapping, and a raw asyncpg error at that point names neither the
        database nor what to do about it.
        """
        AsyncPostGraph._validate_database_name(database, what="database")
        AsyncPostGraph._validate_database_name(maintenance_database, what="maintenance_database")

        def _with_path(target: str) -> str:
            parsed = urlsplit(dsn)
            return urlunsplit(parsed._replace(path=f"/{target}"))

        try:
            conn = await asyncpg.connect(_with_path(maintenance_database))
        except asyncpg.InvalidCatalogNameError as e:
            raise PostGraphError(
                f"ensure_database cannot reach the maintenance database "
                f"{maintenance_database!r}: {e}. Name one that exists with "
                f"maintenance_database=."
            ) from e
        except asyncpg.InsufficientPrivilegeError as e:
            raise PostGraphError(
                f"ensure_database was refused a connection to {maintenance_database!r}: {e}."
            ) from e
        except OSError as e:
            raise PostGraphError(
                f"ensure_database could not connect in order to create {database!r}: {e}."
            ) from e

        try:
            exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", database)
            if not exists:
                try:
                    await conn.execute(f'CREATE DATABASE "{database}"')
                except asyncpg.DuplicateDatabaseError:
                    # Another replica won the race. The database exists, which
                    # is what was asked for.
                    logger.debug("Database %r created concurrently.", database)
                except asyncpg.UniqueViolationError as e:
                    # The other shape the same race takes. PostgreSQL does not
                    # always reach the duplicate-database check: with several
                    # CREATE DATABASE statements in flight the loser can fail
                    # on pg_database's own unique index instead, which is 23505
                    # and not 42P04. Measured -- four concurrent callers
                    # produce it reliably, so treating only the tidy error as
                    # success crashes one replica of a deploy herd.
                    if not is_concurrent_creation(e):
                        raise
                    logger.debug(
                        "Database %r created concurrently (%s).",
                        database,
                        getattr(e, "constraint_name", None),
                    )
                except asyncpg.InsufficientPrivilegeError as e:
                    raise PostGraphError(
                        f"ensure_database may not create {database!r}: {e}. "
                        f"The connected role needs CREATEDB, or the database "
                        f"has to be created for it."
                    ) from e
        finally:
            await conn.close()

        return _with_path(database)

    @asynccontextmanager
    async def transaction(
        self, *, user_id: str, idle_in_transaction_timeout_ms: Optional[int] = None
    ):
        """One transaction spanning several calls; yields a client bound to it.

        Every write here is already atomic on its own. This is for the cases
        where two of them have to be atomic *together* -- a grant and the row
        that records it -- which no amount of care at the call site can
        arrange from outside.

        ``user_id`` is required and is the transaction's actor. It is also
        remembered: a call inside the block that passes no ``user_id`` is
        attributed to this one rather than to nobody. Without that, the second
        write in a block would blank ``app.current_user_id`` and its audit row
        would record an empty actor -- the audit trail quietly losing exactly
        the writes that were important enough to group.

        An inner call may still pass its own ``user_id`` to attribute that one
        write differently, and doing so does not affect the calls after it.

        ``idle_in_transaction_timeout_ms`` is applied with ``SET LOCAL``, so it
        reverts on commit or rollback and cannot leak onto a pooled backend
        that another request borrows next. A session-level ``SET`` would, and
        a startup parameter is either dropped or refused by a pooler in
        transaction mode.

        On a clean exit the transaction commits. If the commit itself fails,
        that is :class:`~post_graph.errors.CommitFailedError` rather than an
        ordinary error: everything in the block ran, so any external effect it
        had -- a charge, an email -- has happened, and the caller needs to
        reconcile rather than retry. On any exception inside the block the
        transaction rolls back and the original exception propagates; a
        rollback that itself fails is logged and suppressed, because losing
        the original exception to a secondary failure on a dead socket is
        worse than not knowing the rollback failed.

        The yielded client is poisoned when the block exits. A reference
        stashed outside and used later would otherwise be writing, outside any
        transaction, on a connection now serving somebody else.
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
        if ms is not None:
            # isinstance(True, int) is True in Python, and True would become
            # '1ms', a timeout that fires immediately.
            if isinstance(ms, bool) or not isinstance(ms, int) or ms <= 0:
                raise ValueError(
                    f"idle_in_transaction_timeout_ms must be a positive int, got {ms!r}."
                )
        if self.connection is None:
            raise PostGraphError("transaction() needs a connection: call connect() first.")

        async def _run(conn):
            cb = self._on_wire_bytes
            if cb is not None or self._track_wire_bytes:
                instrument_connection(conn)
            scoped = AsyncPostGraph(
                connection_or_pool=conn,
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
            tx = conn.transaction()
            if cb is not None:
                ftx0, frx0 = connection_wire_bytes(conn)
            await tx.start()
            try:
                if ms is not None:
                    await conn.execute(f"SET LOCAL idle_in_transaction_session_timeout = '{ms}ms'")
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
                        f"The transaction body completed and COMMIT failed: "
                        f"{e}. Any effect outside the database has happened; "
                        f"whether the writes are durable is unknown."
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

        if self._is_pool:
            async with self.connection.acquire() as conn:
                async for scoped in _run(conn):
                    yield scoped
        else:
            async for scoped in _run(self.connection):
                yield scoped

    @asynccontextmanager
    async def reading(self, *, idle_in_transaction_timeout_ms: Optional[int] = None):
        """Read-only session spanning several reads over a single connection & transaction.

        Eliminates per-call pool checkout, ``BEGIN``/``COMMIT``, and custom
        role-assuming overhead when an application needs to execute multiple
        reads as one logical snapshot (for example, dashboard hydration).

        When the underlying connection is not already inside a transaction,
        opens a PostgreSQL ``READ ONLY`` transaction so accidental writes fail
        loudly and all reads share a consistent snapshot. When the connection
        is already inside an outer transaction (e.g., an RLS role-assuming pool
        wrapper or an active :meth:`transaction`), reuses that connection and
        transaction without issuing a nested ``SET TRANSACTION READ ONLY``.

        The yielded client is poisoned when the block exits.
        """
        self._assert_usable()
        ms = idle_in_transaction_timeout_ms
        if ms is not None:
            if isinstance(ms, bool) or not isinstance(ms, int) or ms <= 0:
                raise ValueError(
                    f"idle_in_transaction_timeout_ms must be a positive int, got {ms!r}."
                )
        if self.connection is None:
            raise PostGraphError("reading() needs a connection: call connect() first.")

        def _conn_in_tx(conn) -> bool:
            cur = conn
            for _ in range(4):
                fn = getattr(cur, "is_in_transaction", None)
                if callable(fn):
                    return bool(fn())
                nxt = getattr(cur, "_conn", None)
                if nxt is None or nxt is cur:
                    break
                cur = nxt
            return False

        async def _run(conn):
            cb = self._on_wire_bytes
            if cb is not None or self._track_wire_bytes:
                instrument_connection(conn)
            scoped = AsyncPostGraph(
                connection_or_pool=conn,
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
            if _conn_in_tx(conn):
                try:
                    if ms is not None:
                        if cb is not None:
                            ftx0, frx0 = connection_wire_bytes(conn)
                        await conn.execute(
                            f"SET LOCAL idle_in_transaction_session_timeout = '{ms}ms'"
                        )
                        if cb is not None:
                            ftx1, frx1 = connection_wire_bytes(conn)
                            framing_tx += ftx1 - ftx0
                            framing_rx += frx1 - frx0
                    yield scoped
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
            else:
                tx = conn.transaction(readonly=True)
                if cb is not None:
                    ftx0, frx0 = connection_wire_bytes(conn)
                await tx.start()
                try:
                    if ms is not None:
                        await conn.execute(
                            f"SET LOCAL idle_in_transaction_session_timeout = '{ms}ms'"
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

        if self._is_pool:
            async with self.connection.acquire() as conn:
                async for scoped in _run(conn):
                    yield scoped
        else:
            async for scoped in _run(self.connection):
                yield scoped

    async def purge_record_audit(self, table_name: str, realm: str, record_ids) -> int:
        """Delete the shadow audit rows for specific records. Returns the count.

        The audit table is a full copy of every version of a row, so deleting
        a row from the live table leaves its contents behind -- and for a row
        holding something a person asked to have deleted, that is the whole of
        the problem rather than a detail of it. Dropping the realm removes it,
        but that is everything the person has; this is one record.

        Matches ``old_row`` **and** ``new_row``, because the two hold different
        halves of the history: an INSERT audit row has ``old_row`` NULL and the
        contents under ``new_row``, a DELETE has it the other way about, and an
        UPDATE has both. Matching only ``old_row`` would leave the original
        INSERT copy in place, which is the copy that has been there longest.

        Returns 0 without touching the database for an empty id list, and 0
        when there is no audit table -- a table declared ``audited=False``, or
        one whose audit table was dropped. Neither is an error: the caller
        asked for the audit rows to be gone and they are.

        Accepts one id or many; ``realm/table/42`` is read as 42, as the write
        methods do.
        """
        self._validate_identifier(table_name)
        if self.schema_per_realm:
            self._validate_identifier(realm)
        ids = self._normalise_ids(record_ids)
        if not ids:
            return 0

        audit_ref = self._get_table_ref(f"{table_name}_audit", realm)

        async def _op(conn):
            present = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", audit_ref)
            if not present:
                return 0
            status = await conn.execute(
                f"DELETE FROM {audit_ref} WHERE realm = $1 AND ("
                f"((old_row->>'id')::bigint = ANY($2::bigint[])) OR "
                f"((new_row->>'id')::bigint = ANY($2::bigint[])))",
                realm,
                ids,
            )
            tag = (status or "").strip().split()
            if len(tag) != 2 or tag[0] != "DELETE":
                raise PostGraphError(
                    f"purge_record_audit could not read a row count from "
                    f"command tag {status!r} on '{table_name}_audit'."
                )
            return int(tag[1])

        if self._is_pool:
            async with self.connection.acquire() as conn:
                return await _op(conn)
        return await _op(self.connection)

    # ------------------------------------------------- realm and catalogue

    async def realm_exists(self, realm: str) -> bool:
        """Whether this realm exists.

        Under ``schema_per_realm`` that is a schema; otherwise a realm is a
        column value, so this asks whether any row carries it.
        """
        self._validate_identifier(realm)
        if self.schema_per_realm:
            row = await self._fetchrow(
                "SELECT 1 AS ok FROM information_schema.schemata WHERE schema_name = $1", realm
            )
            return row is not None
        rows = await self._fetch(
            "SELECT DISTINCT table_name FROM information_schema.columns "
            "WHERE column_name = 'realm' AND table_schema = CURRENT_SCHEMA()"
        )
        for r in rows:
            ref = self._get_table_ref(r["table_name"])
            hit = await self._fetchrow(f"SELECT 1 AS ok FROM {ref} WHERE realm = $1 LIMIT 1", realm)
            if hit is not None:
                return True
        return False

    async def list_realms(self, *, prefix: Optional[str] = None) -> List[str]:
        """Existing realm names, sorted.

        ``prefix`` matches literally: ``_`` and ``%`` in it are escaped, so
        ``prefix="learner_"`` does not also return ``learners_archive``.
        """
        params: List[Any] = []
        if self.schema_per_realm:
            sql = (
                "SELECT schema_name AS name FROM information_schema.schemata "
                "WHERE schema_name NOT IN ('pg_catalog', 'information_schema') "
                "AND schema_name NOT LIKE 'pg!_%' ESCAPE '!'"
            )
            if prefix:
                params.append(self._like_literal(prefix) + "%")
                sql += f" AND schema_name LIKE ${len(params)} ESCAPE '!'"
        else:
            rows = await self._fetch(
                "SELECT DISTINCT table_name FROM information_schema.columns "
                "WHERE column_name = 'realm' AND table_schema = CURRENT_SCHEMA()"
            )
            found: Set[str] = set()
            for r in rows:
                ref = self._get_table_ref(r["table_name"])
                for row in await self._fetch(f"SELECT DISTINCT realm FROM {ref}"):
                    found.add(row["realm"])
            if prefix:
                found = {name for name in found if name.startswith(prefix)}
            return sorted(found)
        return sorted(r["name"] for r in await self._fetch(sql + " ORDER BY 1", *params))

    async def table_exists(self, table_name: str, realm: Optional[str] = None) -> bool:
        """Whether this relation exists. The public form of ``_table_exists``.

        Answers for a base table and for its ``_data`` and ``_audit``
        companions alike, since each is an ordinary relation.
        """
        return await self._table_exists(table_name, realm)

    async def drop_realm(self, realm: str, *, cascade: bool = True) -> bool:
        """Drop this realm's schema. True if it was there, False if it was not.

        Only under ``schema_per_realm``: without it a realm is a column value
        spread across shared tables and there is no schema to drop, so this
        refuses rather than guessing. ``delete_realm`` removes the rows in
        that mode.

        ``tolerate_existing=False`` on the DDL, because a drop has no "someone
        else already created it" reading: swallowing a catalogue race here
        would report a realm gone that is still there.
        """
        self._validate_identifier(realm)
        if not self.schema_per_realm:
            raise PostGraphError(
                "drop_realm needs schema_per_realm: without it a realm is a "
                "column value in shared tables, not a schema, and there is "
                "nothing to drop. Use delete_realm to remove its rows."
            )
        existed = await self.realm_exists(realm)
        await self._execute_ddl(
            f'DROP SCHEMA IF EXISTS "{realm}"' + (" CASCADE" if cascade else ""),
            tolerate_existing=False,
        )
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
        """``{"schema.table"}`` for every table holding *needle* anywhere in a row.

        A residue check, for asserting that something asked to be deleted is
        actually gone. It casts the whole row to text, so it finds the needle
        in a payload, in a shadow ``_data`` row and in an ``_audit`` copy
        alike -- the places a deletion tends to miss.

        Deliberately not fast. One ``LIMIT 1`` probe per table, sequential
        scans, no indexes: it is for tests and for erasure receipts, not for a
        request path.

        ``needle`` is matched literally; ``_`` and ``%`` within it are escaped.
        ``exclude_realm_prefixes`` skips whole families of schemas unless
        ``include_realms`` names them, which keeps such an assertion quick on
        a cluster carrying hundreds of unrelated per-tenant schemas.
        """
        if not isinstance(needle, str) or needle == "":
            raise ValueError("tables_containing_text needs a non-empty needle.")
        pattern = f"%{self._like_literal(needle)}%"
        included = set(include_realms or ())
        excluded = tuple(exclude_realm_prefixes or ())

        relations = await self._fetch(
            "SELECT n.nspname AS schema, c.relname AS table FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE c.relkind IN ('r', 'p') "
            "AND n.nspname NOT IN ('pg_catalog', 'information_schema') "
            "AND n.nspname NOT LIKE 'pg!_%' ESCAPE '!' "
            "ORDER BY 1, 2"
        )

        hits: Set[str] = set()
        for row in relations:
            schema, table = row["schema"], row["table"]
            if excluded and schema not in included and any(schema.startswith(p) for p in excluded):
                continue
            if include_realms is not None and schema not in included:
                continue
            try:
                found = await self._fetchrow(
                    f'SELECT 1 AS ok FROM "{schema}"."{table}" t '
                    f"WHERE t::text LIKE $1 ESCAPE '!' LIMIT 1",
                    pattern,
                )
            except Exception as e:  # noqa: BLE001
                # A table the connected role cannot read, or one dropped
                # between the catalogue read and the probe. Neither is an
                # answer about the needle, and neither should fail the scan.
                logger.debug("Skipping %s.%s during text scan: %s", schema, table, str(e)[:120])
                continue
            if found is not None:
                hits.add(f"{schema}.{table}")
        return hits

    async def reassign_owned_to(self, role: str) -> None:
        """Give every object this role owns in the current database to *role*.

        Emits ``REASSIGN OWNED BY CURRENT_USER TO "<role>"``.

        For the deployment where a subordinate role created objects that should
        belong to somebody else: a batch indexer connecting as a writer role
        with a longer ``statement_timeout``, which happens to be the first
        session to reach a realm and so creates its tables. Everything it makes
        -- tables, their ``_data`` and ``_audit`` companions, every
        ``BIGSERIAL`` sequence and every index -- is then owned by the writer,
        and the owning role can no longer ``ALTER`` them, nor can ``pg_dump``
        take ``ACCESS SHARE`` on them. One statement repairs all of it as a
        catalogue update, in milliseconds, with no data copied and no re-index.

        **The reach is the whole database, not one realm.** PostgreSQL moves
        every object ``CURRENT_USER`` owns in the current database across all
        schemas, plus any cluster-global objects it owns. That is what makes it
        a one-statement repair; it is also why a role that owns objects beyond
        the realm in hand will hand those over too. Where that is not wanted,
        ``ALTER TABLE ... OWNER TO`` per object is the narrower tool and this
        library does not wrap it.

        The source role is fixed to ``CURRENT_USER`` and is not a parameter.
        PostgreSQL would accept ``REASSIGN OWNED BY <other> TO <role>`` from a
        session holding privileges of both, so taking the left-hand side as an
        argument would make this a method for pulling objects *away* from
        another role. Fixed as it is, it can only give away what the connected
        role already owns, which is a capability every connected role has over
        itself anyway.

        Idempotent and cheap: with no matching ``pg_shdepend`` rows PostgreSQL
        takes no relation lock and returns cleanly, so it is safe to call
        unconditionally at start-up. Handing objects to the role that already
        owns them is likewise a no-op.

        Transactional, unlike ``VACUUM``: it runs inside or outside an explicit
        transaction block, so it needs no special connection and is safe behind
        a transaction-mode pooler.

        Raises ``ValueError`` for an identifier that is not a bare name.
        ``REASSIGN OWNED`` takes no bound parameter, so validating the
        identifier before quoting it is the only defence there is.
        """
        self._validate_identifier(role)
        # tolerate_existing=False: see _execute_ddl. A reassignment that lost a
        # catalogue race has achieved nothing, and reporting success over
        # objects whose ownership never moved would leave the caller's backups
        # failing with no indication of why.
        await self._execute_ddl(
            f'REASSIGN OWNED BY CURRENT_USER TO "{role}"',
            tolerate_existing=False,
        )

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
        shadow table and its indexes (useful for tables that never call
        ``add_vertex_data`` / ``get_vertex_data``).

        ``temporal_keys=()`` omits the default ``t_created`` / ``t_expired``
        generated columns and their indexes on non-temporal tables.

        ``gin_opclass`` controls the default GIN index on ``payload``:
        ``"jsonb_ops"`` (default), ``"jsonb_path_ops"`` (smaller & faster for
        ``@>`` containment queries when ``?`` existence operators are not
        indexed), or ``None`` to skip creating ``idx_{table_name}_payload``.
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
            await self._execute_ddl(f'CREATE SCHEMA IF NOT EXISTS "{realm}"')
        else:
            schema_prefix = ""

        # Create trigger function for updated_at
        await self._execute_ddl(f"""
            CREATE OR REPLACE FUNCTION {schema_prefix}update_modified_column()
            RETURNS TRIGGER AS $$
            BEGIN
                -- clock_timestamp(), not now(): now() is the transaction's
                -- start time, so two writes to one row inside a transaction
                -- would leave updated_at unchanged between them. That makes
                -- updated_at unusable as a compare-and-swap token for the
                -- second write, which is the whole point of expected_updated_at.
                -- An existing realm picks this up when a table is next declared.
                NEW.updated_at = clock_timestamp();
                RETURN NEW;
            END;
            $$ language 'plpgsql';
        """)

        # Create shared trigger function for auditing
        await self._execute_ddl(f"""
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
        """)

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
        await self._execute_ddl(query)
        await self._execute_ddl(
            f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS space VARCHAR(255) DEFAULT 'default';"
        )
        await self._execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_space" ON {table_ref} (realm, space);'
        )
        await self._execute_ddl(
            f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS fqid TEXT GENERATED ALWAYS AS (realm || '/' || '{table_name}' || '/' || id::text) STORED;"
        )
        await self._execute_ddl(
            f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS uuid UUID DEFAULT gen_random_uuid();"
        )
        await self._execute_ddl(
            f'CREATE UNIQUE INDEX IF NOT EXISTS "idx_{table_name}_uuid" ON {table_ref} (uuid);'
        )
        if signals:
            await self._execute_ddl(
                f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS signals JSONB NOT NULL DEFAULT '{{}}'::jsonb;"
            )
            self._store_cached_column(realm, table_name, "signals", True)
        elif self._lookup_cached_column(realm, table_name, "signals") is not True:
            self._store_cached_column(realm, table_name, "signals", False)

        # Hot payload keys as generated, indexed columns. Maintained by
        # PostgreSQL from payload, so writers are unaffected; see promoted.py.
        for stmt in _promoted.all_column_ddl(table_ref, table_name, temporal_keys, promoted_keys):
            await self._execute_ddl(stmt)
        self._promoted_cache.pop((realm, table_name), None)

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
            await self._execute_ddl(audit_query)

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
            await self._execute_ddl(data_query)
            await self._execute_ddl(
                f"ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS space VARCHAR(255) DEFAULT 'default';"
            )
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_space" ON {data_table_ref} (realm, space);'
            )
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_id" ON {data_table_ref} (realm, id);'
            )
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_payload" ON {data_table_ref} USING gin (payload);'
            )

        # 4. Add vector columns. This must run after the data table exists (if
        # history=True), since the embedding column is added to both tables.
        if vector_dim and vector_dim > 0:
            await self._add_vector_column(table_name, table_ref, data_table_ref, vector_dim)
        if vector_columns:
            await self._add_vector_columns(table_name, table_ref, data_table_ref, vector_columns)
        self._record_vector_columns_created(
            realm, table_name, vector_dim, vector_columns, history=history
        )

        # 5. Create GIN index on payload (unless gin_opclass=None)
        if gin_opclass == "jsonb_ops":
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_payload" ON {table_ref} USING gin (payload);'
            )
        elif gin_opclass == "jsonb_path_ops":
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_payload" ON {table_ref} USING gin (payload jsonb_path_ops);'
            )

        # 5. Create trigger for updated_at
        await self._execute_ddl(
            f'DROP TRIGGER IF EXISTS "update_{table_name}_modtime" ON {table_ref};'
        )
        await self._execute_ddl(f"""
            CREATE TRIGGER "update_{table_name}_modtime"
            BEFORE UPDATE ON {table_ref}
            FOR EACH ROW
            EXECUTE FUNCTION {schema_prefix}update_modified_column();
        """)

        # 6. Create trigger for auditing. The drop runs unconditionally so
        # that re-declaring an existing table as unaudited actually stops the
        # auditing; what the table already recorded is left alone, and is
        # removed only by an explicit drop_audit_table call.
        await self._execute_ddl(
            f'DROP TRIGGER IF EXISTS "audit_{table_name}_trigger" ON {table_ref};'
        )
        if audited:
            await self._execute_ddl(f"""
                CREATE TRIGGER "audit_{table_name}_trigger"
                AFTER INSERT OR UPDATE OR DELETE ON {table_ref}
                FOR EACH ROW
                EXECUTE FUNCTION {schema_prefix}audit_trigger_func();
            """)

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

        When ``vector_dim`` is given, the edge table gains a pgvector ``embedding``
        column with an HNSW index, so relationships can be retrieved by semantic
        similarity the same way vertices are.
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

        # Check that from_vertex_table and to_vertex_table exist
        if not await self._table_exists(from_vertex_table, realm=realm):
            raise TableNotFoundError(
                f"Referenced from_vertex_table '{from_vertex_table}' does not exist."
            )
        if not await self._table_exists(to_vertex_table, realm=realm):
            raise TableNotFoundError(
                f"Referenced to_vertex_table '{to_vertex_table}' does not exist."
            )

        # Resolve schema prefix for triggers/functions
        if self.schema_per_realm:
            schema_prefix = f'"{realm}".'
        else:
            schema_prefix = ""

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
        await self._execute_ddl(query)
        await self._execute_ddl(
            f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS space VARCHAR(255) DEFAULT 'default';"
        )
        await self._execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_space" ON {table_ref} (realm, space);'
        )
        await self._execute_ddl(
            f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS fqid TEXT GENERATED ALWAYS AS (realm || '/' || '{table_name}' || '/' || id::text) STORED;"
        )
        await self._execute_ddl(
            f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS uuid UUID DEFAULT gen_random_uuid();"
        )
        await self._execute_ddl(
            f'CREATE UNIQUE INDEX IF NOT EXISTS "idx_{table_name}_uuid" ON {table_ref} (uuid);'
        )
        if signals:
            await self._execute_ddl(
                f"ALTER TABLE {table_ref} ADD COLUMN IF NOT EXISTS signals JSONB NOT NULL DEFAULT '{{}}'::jsonb;"
            )
            self._store_cached_column(realm, table_name, "signals", True)
        elif self._lookup_cached_column(realm, table_name, "signals") is not True:
            self._store_cached_column(realm, table_name, "signals", False)

        # Hot payload keys as generated, indexed columns. Maintained by
        # PostgreSQL from payload, so writers are unaffected; see promoted.py.
        for stmt in _promoted.all_column_ddl(table_ref, table_name, temporal_keys, promoted_keys):
            await self._execute_ddl(stmt)
        self._promoted_cache.pop((realm, table_name), None)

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
            await self._execute_ddl(audit_query)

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
            await self._execute_ddl(data_query)
            await self._execute_ddl(
                f"ALTER TABLE {data_table_ref} ADD COLUMN IF NOT EXISTS space VARCHAR(255) DEFAULT 'default';"
            )
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_space" ON {data_table_ref} (realm, space);'
            )
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_id" ON {data_table_ref} (realm, id);'
            )
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_data_payload" ON {data_table_ref} USING gin (payload);'
            )

        # 3a. Add vector columns, after the target table(s) exist.
        if vector_dim and vector_dim > 0:
            await self._add_vector_column(table_name, table_ref, data_table_ref, vector_dim)
        if vector_columns:
            await self._add_vector_columns(table_name, table_ref, data_table_ref, vector_columns)
        self._record_vector_columns_created(
            realm, table_name, vector_dim, vector_columns, history=history
        )

        # 3b. Create indexes (both outgoing from_id and incoming to_id, plus optional payload GIN)
        await self._execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_from" ON {table_ref} (realm, from_id);'
        )
        await self._execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_to" ON {table_ref} (realm, to_id);'
        )
        if gin_opclass == "jsonb_ops":
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_payload" ON {table_ref} USING gin (payload);'
            )
        elif gin_opclass == "jsonb_path_ops":
            await self._execute_ddl(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_payload" ON {table_ref} USING gin (payload jsonb_path_ops);'
            )

        # 4. Create trigger for updated_at
        await self._execute_ddl(
            f'DROP TRIGGER IF EXISTS "update_{table_name}_modtime" ON {table_ref};'
        )
        await self._execute_ddl(f"""
            CREATE TRIGGER "update_{table_name}_modtime"
            BEFORE UPDATE ON {table_ref}
            FOR EACH ROW
            EXECUTE FUNCTION {schema_prefix}update_modified_column();
        """)

        # 5. Create trigger for auditing. The drop runs unconditionally so
        # that re-declaring an existing table as unaudited actually stops the
        # auditing; what the table already recorded is left alone, and is
        # removed only by an explicit drop_audit_table call.
        await self._execute_ddl(
            f'DROP TRIGGER IF EXISTS "audit_{table_name}_trigger" ON {table_ref};'
        )
        if audited:
            await self._execute_ddl(f"""
                CREATE TRIGGER "audit_{table_name}_trigger"
                AFTER INSERT OR UPDATE OR DELETE ON {table_ref}
                FOR EACH ROW
                EXECUTE FUNCTION {schema_prefix}audit_trigger_func();
            """)

        # 6. Create custom cascade delete trigger if either boolean is True
        await self._execute_ddl(
            f'DROP TRIGGER IF EXISTS "cascade_delete_trigger_{table_name}" ON {table_ref};'
        )
        await self._execute_ddl(
            f'DROP FUNCTION IF EXISTS {schema_prefix}"cascade_delete_func_{table_name}"();'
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

            await self._execute_ddl(f"""
                CREATE OR REPLACE FUNCTION {schema_prefix}"cascade_delete_func_{table_name}"()
                RETURNS TRIGGER AS $$
                BEGIN
                    {from_clause}
                    {to_clause}
                    RETURN OLD;
                END;
                $$ LANGUAGE plpgsql;
            """)
            await self._execute_ddl(f"""
                CREATE TRIGGER "cascade_delete_trigger_{table_name}"
                AFTER DELETE ON {table_ref}
                FOR EACH ROW
                EXECUTE FUNCTION {schema_prefix}"cascade_delete_func_{table_name}"();
            """)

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
        """Add a new vertex. Raises TableExistsError if it already exists.

        When ``vertex_id`` is supplied and ``sync_sequence=True`` (the default),
        the table's ``id`` sequence is advanced monotonically in ``O(1)``
        against ``pg_sequence_last_value`` (without scanning the table or
        rewinding under RLS). Pass ``sync_sequence=False`` (or a 63-bit hashed
        ID above ``MAX_SEQUENCE_SYNC_ID``) to skip sequence advancement entirely.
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
            nonlocal vertex_id
            table_ref_pg = (
                f'"{realm}"."{table_name}"' if self.schema_per_realm else f'"{table_name}"'
            )
            # Every statement is inside the try, including the INSERT. The
            # handlers below translate a duplicate id and a missing table into
            # this library's own error types, and for four releases the one
            # statement that raises those -- the INSERT -- sat above the try, so
            # a duplicate vertex id escaped as a raw asyncpg UniqueViolationError
            # and the TableExistsError handler was unreachable for the case it
            # names. The SQLAlchemy client never had the bug, which is how the two
            # came to disagree about add_vertex's own documented contract.
            v_id_str = str(vertex_id) if vertex_id is not None else "(sequence)"
            try:
                if vertex_id is None:
                    seq_query = f"SELECT nextval(pg_get_serial_sequence('{table_ref_pg}', 'id'))"
                    v_id_int = await conn.fetchval(seq_query)
                else:
                    v_id_int = (
                        int(str(vertex_id).split("/")[-1])
                        if "/" in str(vertex_id)
                        else int(vertex_id)
                    )

                v_id_str = str(v_id_int)

                has_emb = False
                if vec_str:
                    has_emb = await self._table_has_embedding(conn, table_name, realm)

                if vec_str and has_emb:
                    query = f"""
                    INSERT INTO {table_ref} (realm, id, space, payload, embedding)
                    VALUES ($1, $2, $3, $4::jsonb, $5::vector)
                    RETURNING realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text, embedding::text AS embedding_text
                    """
                    row = await conn.fetchrow(
                        query, realm, v_id_int, eff_space, payload_json, vec_str
                    )
                else:
                    query = f"""
                    INSERT INTO {table_ref} (realm, id, space, payload)
                    VALUES ($1, $2, $3, $4::jsonb)
                    RETURNING realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text
                    """
                    row = await conn.fetchrow(query, realm, v_id_int, eff_space, payload_json)
                if vertex_id is not None and should_sync_sequence(v_id_int, sync_sequence):
                    await conn.execute(sequence_advance_sql(table_ref_pg, param="$1"), v_id_int)

                emb_dict = None
                if embeddings:
                    set_clauses = []
                    up_params: list = [realm, row["id"]]
                    for col_name, vec in embeddings.items():
                        self._validate_identifier(col_name)
                        up_params.append(f"[{','.join(str(x) for x in vec)}]")
                        set_clauses.append(f'"{col_name}" = ${len(up_params)}::vector')
                    if set_clauses:
                        await conn.execute(
                            f"UPDATE {table_ref} SET {', '.join(set_clauses)} WHERE realm = $1 AND id = $2",
                            *up_params,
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
            except asyncpg.UniqueViolationError as e:
                raise self._unique_error(
                    e, kind="Vertex", record_id=v_id_str, table_name=table_name, realm=realm
                ) from e
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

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

        The append an ``INSERT``-only role can run. Returns whether the row was
        written rather than returning the row, because every way of reporting
        the row needs a privilege this method exists to do without:

        * no ``RETURNING`` -- PostgreSQL requires ``SELECT`` on every column a
          ``RETURNING`` clause names, so ``add_vertex`` and ``upsert_vertex``
          both need ``SELECT`` even when the caller discards the result;
        * no conflict target -- ``ON CONFLICT (realm, id) DO NOTHING`` is
          refused to a role without ``SELECT`` because naming the arbiter reads
          the index; the untargeted ``ON CONFLICT DO NOTHING`` is not;
        * no ``setval`` -- ``add_vertex`` resynchronises the sequence from
          ``SELECT COALESCE(MAX(id), 1) FROM <table>``, which reads the table.

        So this emits exactly one statement, ``INSERT ... ON CONFLICT DO
        NOTHING``, and reads the answer out of the command tag. The caller
        needs ``INSERT`` on the table and ``USAGE`` on the schema, and nothing
        else. (An *audited* table additionally needs ``INSERT`` on
        ``<table>_audit``: the audit trigger is ``SECURITY INVOKER``, so its
        write runs as the caller.)

        That makes it the write for an append-only ledger whose idempotency is
        its primary key: derive the id from the event, and a redelivered
        message collides with the row already there and changes nothing.
        False is "already recorded", not an error -- and because the untargeted
        conflict clause absorbs *any* unique violation on the row, not only one
        on the primary key, a table with a second unique constraint will report
        False for a collision on that one too.

        ``space`` is keyword-only and has no default. The other writes default
        it to ``"default"``, which is a reasonable default for a graph the
        caller browses and a poor one for a ledger partitioned by tenant, where
        a silently defaulted space is rows written where nobody will look for
        them. Pass it.

        No embedding parameter: a vector would have to be written by a second
        statement or read back to be returned, and this method's whole contract
        is one statement and no read. Use ``add_vertex`` where that is wanted.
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
            try:
                status = await conn.execute(
                    f"INSERT INTO {table_ref} (realm, id, space, payload) "
                    f"VALUES ($1, $2, $3, $4::jsonb) "
                    f"ON CONFLICT DO NOTHING",
                    realm,
                    v_id_int,
                    space,
                    payload_json,
                )
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
            # asyncpg hands back the command tag verbatim: 'INSERT 0 1' wrote a
            # row, 'INSERT 0 0' found the id taken. Anything else means the tag
            # format changed under us, and guessing which it was would turn a
            # driver change into a silently miscounted ledger.
            tag = (status or "").strip().split()
            if len(tag) != 3 or tag[0] != "INSERT" or tag[2] not in ("0", "1"):
                raise PostGraphError(
                    f"insert_vertex could not read the row count from command tag "
                    f"{status!r} for table '{table_name}' in realm '{realm}'."
                )
            return tag[2] == "1"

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
        stored one, so keys already present and not mentioned here survive.
        That is the long-standing contract and callers depend on it: a caller
        writing a few semantic fields relies on flags written by other code
        paths (dormancy, archival, audit stamps) not being erased underneath it.

        To atomically remove named top-level keys without replacing the full
        document (preserving untouched sibling keys written by concurrent
        writers), pass ``unset_keys=[...]`` with ``replace=False``. On conflict
        PostgreSQL executes ``(table.payload - $unset::text[]) || EXCLUDED.payload``,
        so keys listed in ``unset_keys`` are removed before merging ``payload``;
        any key explicitly present in ``payload`` takes precedence on both
        insert and conflict update. Combining ``replace=True`` with non-empty
        ``unset_keys`` raises ``ValueError``.

        Pass ``replace=True`` to overwrite the payload column outright. With
        replace the supplied payload is the whole payload, so a
        read-modify-write caller must pass every key it intends to keep.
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
        base_payload_sql = (
            "EXCLUDED.payload" if replace else f"{table_ref}.payload || EXCLUDED.payload"
        )

        async def _op(conn):
            nonlocal vertex_id
            table_ref_pg = (
                f'"{realm}"."{table_name}"' if self.schema_per_realm else f'"{table_name}"'
            )
            v_id_str = str(vertex_id) if vertex_id is not None else "(sequence)"
            # Everything inside the try, including the INSERT. Until 1.14.0 the
            # statement sat above it, so a uniqueness violation escaped as the
            # driver's own exception -- the same shape of bug add_vertex carried
            # until 1.11.0, and invisible here for as long as (realm, id) was
            # the only uniqueness a table had. A unique payload index makes it
            # reachable: the conflict target absorbs the primary key, and the
            # other constraint raises.
            try:
                if vertex_id is None:
                    seq_query = f"SELECT nextval(pg_get_serial_sequence('{table_ref_pg}', 'id'))"
                    v_id_int = await conn.fetchval(seq_query)
                else:
                    v_id_int = (
                        int(str(vertex_id).split("/")[-1])
                        if "/" in str(vertex_id)
                        else int(vertex_id)
                    )
                v_id_str = str(v_id_int)

                has_emb = False
                if vec_str:
                    has_emb = await self._table_has_embedding(conn, table_name, realm)

                if vec_str and has_emb:
                    params: list = [realm, v_id_int, eff_space, payload_json, vec_str]
                    if unset_list is not None:
                        params.append(unset_list)
                        payload_sql = f"({table_ref}.payload - ${len(params)}::text[]) || EXCLUDED.payload"
                    else:
                        payload_sql = base_payload_sql
                    cas = ""
                    if expected_updated_at is not None:
                        params.append(expected_updated_at)
                        cas = f" WHERE {table_ref}.updated_at = ${len(params)}"
                    query = f"""
                    INSERT INTO {table_ref} (realm, id, space, payload, embedding)
                    VALUES ($1, $2, $3, $4::jsonb, $5::vector)
                    ON CONFLICT (realm, id) DO UPDATE
                    SET space = EXCLUDED.space,
                        payload = {payload_sql},
                        embedding = EXCLUDED.embedding,
                        updated_at = clock_timestamp(){cas}
                    RETURNING realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text, embedding::text AS embedding_text
                    """
                    row = await conn.fetchrow(query, *params)
                else:
                    params = [realm, v_id_int, eff_space, payload_json]
                    if unset_list is not None:
                        params.append(unset_list)
                        payload_sql = f"({table_ref}.payload - ${len(params)}::text[]) || EXCLUDED.payload"
                    else:
                        payload_sql = base_payload_sql
                    cas = ""
                    if expected_updated_at is not None:
                        params.append(expected_updated_at)
                        cas = f" WHERE {table_ref}.updated_at = ${len(params)}"
                    query = f"""
                    INSERT INTO {table_ref} (realm, id, space, payload)
                    VALUES ($1, $2, $3, $4::jsonb)
                    ON CONFLICT (realm, id) DO UPDATE
                    SET space = EXCLUDED.space,
                        payload = {payload_sql},
                        updated_at = clock_timestamp(){cas}
                    RETURNING realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text
                    """
                    row = await conn.fetchrow(query, *params)

                if row is None:
                    # The only way RETURNING yields nothing: the row existed,
                    # so the INSERT took the conflict path, and the DO UPDATE's
                    # WHERE rejected it. Somebody wrote between the caller's
                    # read and this statement.
                    raise ConcurrentModificationError(
                        f"Vertex '{v_id_str}' in table '{table_name}', realm "
                        f"'{realm}' was modified since updated_at="
                        f"{expected_updated_at!r}; the upsert was not applied."
                    )
                emb_dict = None
                if embeddings:
                    set_clauses = []
                    up_params: list = [realm, row["id"]]
                    for col_name, vec in embeddings.items():
                        self._validate_identifier(col_name)
                        up_params.append(f"[{','.join(str(x) for x in vec)}]")
                        set_clauses.append(f'"{col_name}" = ${len(up_params)}::vector')
                    if set_clauses:
                        await conn.execute(
                            f"UPDATE {table_ref} SET {', '.join(set_clauses)} WHERE realm = $1 AND id = $2",
                            *up_params,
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
            except asyncpg.UniqueViolationError as e:
                # Reachable only through a second uniqueness on the table: the
                # ON CONFLICT target absorbs (realm, id), so a unique payload
                # index is what raises here.
                raise self._unique_error(
                    e, kind="Vertex", record_id=v_id_str, table_name=table_name, realm=realm
                ) from e
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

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

        :meth:`upsert_vertex` is the other way to change a vertex, and it
        cannot be used by a role that holds only ``UPDATE``: its statement is
        ``INSERT ... ON CONFLICT DO UPDATE``, and PostgreSQL checks the INSERT
        privilege on that statement unconditionally -- not only when the
        insert path is taken, because the check is on the statement and not on
        the branch the data happens to take. A role granted ``SELECT, UPDATE``
        therefore gets ``InsufficientPrivilegeError`` from ``upsert_vertex``
        on a row it is perfectly entitled to change.

        That matters wherever the grant *is* the containment: a caller that
        may spend a single-use token but must not be able to mint one is
        granted ``UPDATE`` and withheld ``INSERT`` deliberately, and an upsert
        asks it to give that distinction up. This method emits

        ``UPDATE <table> SET payload = ..., updated_at = clock_timestamp()
        WHERE realm = $1 AND id = $2 RETURNING ...``

        so ``UPDATE`` is the only table privilege it needs.

        Returns the updated :class:`Vertex`, or ``None`` when no row matches
        ``(realm, vertex_id)``. It does not create the row: an unknown id
        leaves the table exactly as it was, which is the whole point of
        having this beside ``upsert_vertex`` rather than instead of it.

        Payload semantics are ``upsert_vertex``'s. ``replace=False`` (the
        default) merges the supplied payload into the stored one with ``||``,
        so keys not mentioned survive; ``replace=True`` overwrites the column
        outright, which is how a key is removed.

        ``space`` differs from ``upsert_vertex`` in one way worth knowing:
        there it defaults to ``"default"`` and is always written, because an
        upsert may be creating the row and the row needs a space. Here the
        default is ``None``, meaning *leave the space alone*. An update that
        silently relocated a row to ``"default"`` because the caller did not
        mention a space would be a surprising way to lose a tenant's data.
        Pass ``space="..."`` to move the row deliberately.

        One trap that is not this method's doing: on an **audited** table the
        shadow trigger runs ``INSERT INTO <table>_audit`` as the invoking
        role, so a ``SELECT, UPDATE`` role still fails -- with ``permission
        denied for table <table>_audit``, a different table from the one in
        the grant. The fix is two write-only grants, which do not widen the
        role's reach into the table itself::

            GRANT INSERT ON <realm>.<table>_audit TO <role>;
            GRANT USAGE ON SEQUENCE <realm>.<table>_audit_audit_id_seq TO <role>;

        The role can then append an audit record but still cannot read the
        audit table, nor insert into the audited table. The alternative is
        ``create_vertex_table(..., audited=False)``, which trades the audit
        trail away; for a security-relevant write that is usually the wrong
        trade.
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

        # Merge by default; replace only when the caller asks. Identical to
        # upsert_vertex's payload_sql, so a caller moving between the two
        # gets the same row, including the NULL propagation of `||`.
        base_payload_sql = "$3::jsonb" if replace else "payload || $3::jsonb"

        async def _op(conn):
            v_id_int = (
                int(str(vertex_id).split("/")[-1]) if "/" in str(vertex_id) else int(vertex_id)
            )

            if unset_list is None:
                params: list = [realm, v_id_int, payload_json]
                payload_sql = base_payload_sql
            elif not has_payload_merge:
                params = [realm, v_id_int, unset_list]
                payload_sql = "payload - $3::text[]"
            else:
                params = [realm, v_id_int, payload_json, unset_list]
                payload_sql = "(payload - $4::text[]) || $3::jsonb"

            set_clauses = [f"payload = {payload_sql}", "updated_at = clock_timestamp()"]

            # None means leave the space alone, unlike upsert_vertex.
            if space is not None:
                params.append(space)
                set_clauses.append(f"space = ${len(params)}")

            returning = (
                "realm, id, space, fqid, payload, created_at, updated_at, uuid::text AS uuid_text"
            )
            if vec_str and await self._table_has_embedding(conn, table_name, realm):
                params.append(vec_str)
                set_clauses.append(f"embedding = ${len(params)}::vector")
                returning += ", embedding::text AS embedding_text"

            emb_dict = None
            if embeddings:
                for col_name, vec in embeddings.items():
                    self._validate_identifier(col_name)
                    params.append(f"[{','.join(str(x) for x in vec)}]")
                    set_clauses.append(f'"{col_name}" = ${len(params)}::vector')
                emb_dict = dict(embeddings)

            cas = ""
            if expected_updated_at is not None:
                params.append(expected_updated_at)
                cas = f" AND updated_at = ${len(params)}"

            query = f"""
            UPDATE {table_ref}
            SET {", ".join(set_clauses)}
            WHERE realm = $1 AND id = $2{cas}
            RETURNING {returning}
            """
            try:
                row = await conn.fetchrow(query, *params)
            except asyncpg.UniqueViolationError as e:
                raise self._unique_error(
                    e, kind="Vertex", record_id=str(v_id_int), table_name=table_name, realm=realm
                ) from e
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
            if row is None:
                if expected_updated_at is not None:
                    # No row came back, which means either there is nothing to
                    # update or updated_at moved. Those are different answers
                    # and the caller has to be able to tell them apart: a
                    # missing row is not a lost race.
                    still_there = await conn.fetchrow(
                        f"SELECT 1 AS ok FROM {table_ref} WHERE realm = $1 AND id = $2",
                        realm,
                        v_id_int,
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
        ``relation_type``.  Optional: ``edge_id``, ``payload``, ``embedding``,
        ``space``.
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
            params: list = [realm, v_id_int]
            payload_expr = self._payload_select_expr_asyncpg(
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
            WHERE t.realm = $1 AND t.id = $2
            """
            try:
                row = await conn.fetchrow(query, *params)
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
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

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
            params: list = [realm]
            space_clause = self._space_clause_asyncpg("t", space_mode, space_val, params)

            payload_expr = self._payload_select_expr_asyncpg(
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
                params.append(limit)
                limit_clause = f" LIMIT ${len(params)}"

            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = $1{space_clause}
            ORDER BY t.id ASC{limit_clause}
            """
            try:
                rows = await conn.fetch(query, *params)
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
            except asyncpg.UndefinedTableError:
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
        """Fetch multiple vertices by integer ID or FQID in a single ``id = ANY($2::bigint[])`` query."""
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
            params: list = [realm, ids_int]
            space_clause = self._space_clause_asyncpg("t", space_mode, space_val, params)
            payload_expr = self._payload_select_expr_asyncpg(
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
            WHERE t.realm = $1 AND t.id = ANY($2::bigint[]){space_clause}
            ORDER BY t.id ASC
            """
            try:
                rows = await conn.fetch(query, *params)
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
            except asyncpg.UndefinedTableError:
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
        """Compute lightweight ``(row_count, max_id, max_updated_at)`` watermarks across tables in one query.

        Executes a single ``UNION ALL`` aggregate query without reading JSONB
        payloads, honoring row-level security (``FORCE RLS``) on every table.
        """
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
            params: list = [realm]
            space_clause = self._space_clause_asyncpg("t", space_mode, space_val, params)
            branches = []
            for tbl in table_list:
                tref = self._get_table_ref(tbl, realm)
                branches.append(
                    f"SELECT '{tbl}'::text AS _tbl, "
                    f"COUNT(*)::bigint AS row_count, "
                    f"MAX(t.id)::bigint AS max_id, "
                    f"MAX(t.updated_at) AS max_updated_at "
                    f"FROM {tref} t "
                    f"WHERE t.realm = $1{space_clause}"
                )
            query = " UNION ALL ".join(branches)
            try:
                rows = await conn.fetch(query, *params)
            except asyncpg.UndefinedTableError as e:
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
                all_params: list = []
                for r in realms:
                    tref = self._get_table_ref(table_name, r)
                    has_emb = (
                        await self._table_has_embedding(conn, table_name, r)
                        if include_embedding
                        else False
                    )
                    all_params.append(r)
                    realm_idx = len(all_params)
                    space_clause = self._space_clause_asyncpg(
                        "t", space_mode, space_val, all_params
                    )
                    payload_expr = self._payload_select_expr_asyncpg(
                        "t",
                        inc_fields,
                        exc_fields,
                        all_params,
                        raw_payload=raw_payload,
                        supports_json_table=supports_jt,
                    )
                    emb_expr = self._embedding_select_clause("t", has_emb, union_branch=True)
                    parts.append(
                        f"SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_expr} FROM {tref} t WHERE t.realm = ${realm_idx}{space_clause}"
                    )
                query = " UNION ALL ".join(parts) + " ORDER BY realm, id ASC"
                if limit:
                    all_params.append(limit)
                    query += f" LIMIT ${len(all_params)}"
                try:
                    rows = await conn.fetch(query, *all_params)
                except asyncpg.UndefinedTableError:
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
            else:
                table_ref = self._get_table_ref(table_name, realms[0])
                has_emb = (
                    await self._table_has_embedding(conn, table_name, realms[0])
                    if include_embedding
                    else False
                )
                params: list = [realms]
                space_clause = self._space_clause_asyncpg("t", space_mode, space_val, params)
                payload_expr = self._payload_select_expr_asyncpg(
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
                    params.append(limit)
                    limit_clause = f" LIMIT ${len(params)}"
                query = f"""
                SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                       t.uuid::text AS uuid_text{emb_expr}
                FROM {table_ref} t
                WHERE t.realm = ANY($1::text[]){space_clause}
                ORDER BY t.realm, t.id ASC{limit_clause}
                """
                try:
                    rows = await conn.fetch(query, *params)
                except asyncpg.UndefinedTableError:
                    raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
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

        return await self._run_read(_op, op='get_vertices_multi_realm', realm=(realms[0] if len(realms) == 1 else None))

    async def advisory_xact_lock(self, table_name: str, realm: str) -> None:
        """Serialise writers to one (realm, table) for the rest of this transaction.

        Takes ``pg_advisory_xact_lock``, which releases at COMMIT or ROLLBACK.
        There is no unlock call to forget, so a writer that died cannot block
        every later writer until its connection is reaped -- and it is the only
        kind of advisory lock that is correct behind a transaction-mode
        connection pooler, where a session-scoped lock would outlive the
        transaction and travel to whichever client got that server connection
        next.

        The key is derived from *realm* and *table_name*, so no caller invents
        an integer and two tables cannot collide by accident. It uses the
        two-argument lock space under a classid of post-graph's own, which
        PostgreSQL keeps separate from the single-bigint space, so these locks
        cannot collide with another library's however it picks its integers.

        What this buys, and why it is needed alongside ordering: a sequence
        does not order commits. Two writers can take nextval 5 and 6 and commit
        in the other order, so both can read the same newest row and record it
        as their predecessor. ``ORDER BY id DESC LIMIT 1`` is only trustworthy
        while one writer is in flight, and this is what makes that true.

        Raises rather than appearing to work in the two cases where it could
        not serialise anything:

        * on a **pool**-bound client, where the lock would be taken on some
          connection and released at the end of its own implicit transaction,
          before the caller's write;
        * on a connection-bound client that is **not inside a transaction**,
          where a transaction-scoped lock is taken and released by the same
          implicit transaction and is gone before it returns.

        Both are silent failures -- the lock call succeeds, nothing is
        serialised -- and the thing they fail to protect is usually the reason
        someone wanted a lock.
        """
        self._validate_identifier(table_name)
        if self._is_pool:
            raise PostGraphError(
                "advisory_xact_lock needs a connection-bound client: on a pool the lock "
                "would be taken on an arbitrary connection and released at the end of its "
                "own implicit transaction, before the caller's write. Acquire a connection, "
                "open a transaction on it, and construct the client over that connection."
            )
        if not self.connection.is_in_transaction():
            raise PostGraphError(
                "advisory_xact_lock must be called inside a transaction: a "
                "transaction-scoped lock taken outside one is released by the implicit "
                "transaction that took it, so it is already gone when this returns. "
                "Open a transaction on this connection first."
            )
        await self.connection.execute(
            "SELECT pg_advisory_xact_lock($1::int, $2::int)",
            ADVISORY_CLASSID,
            advisory_key(realm, table_name),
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

        A backwards walk of ``PRIMARY KEY (realm, id)``, so its cost does not
        grow with the table. Ordering is by ``id`` and not by any timestamp in
        the payload: two rows can share an instant, and clock skew between two
        writers must not be able to reorder them.

        Insert order is only the order of *commits* while writers are
        serialised. If more than one writer can append to this table, take
        :meth:`advisory_xact_lock` in the same transaction first -- otherwise
        two of them can read this same row.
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

        Matching is by JSONB containment (``payload @> filters``), which makes
        it type-sensitive: ``True`` matches JSON ``true``, and the number
        ``42`` matches ``42`` but not the string ``"42"``. Keys never enter the SQL text, so any JSON key is
        legal, and the comparison uses the payload GIN index.

        *eq_filters* adds B-tree-aligned scalar equality predicates
        (``(payload->>'k') = $N`` / ``(payload #>> ARRAY['a', 'b']) = $N`` and
        ``((...)::numeric) = $N::numeric``) matching expression indexes created
        by :meth:`create_payload_index`.

        *order_by* accepts a top-level key, dot-separated nested path
        (``"lease.until"``), or path segment sequence (``("lease", "until")``).
        Pass *order_by_numeric=True* to cast the ``ORDER BY`` expression to
        ``::numeric`` even without a numeric ``where`` predicate or cursor.

        *after_cursor* / *before_cursor* perform keyset pagination using
        ``(sort_expr, id)`` tuple comparisons (or scalar ``id`` when ordering by
        ``id``), avoiding ``OFFSET`` scans.

        *spaces* filters multiple spaces in a single ``t.space = ANY($N::text[])``
        query (mutually exclusive with *space*).

        *raw_payload=True* returns UTF-8 JSON ``bytes`` on each vertex's
        ``payload`` attribute without ``json.loads`` parsing overhead.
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
            params: list = [realm]
            clauses = self._space_clause_asyncpg("t", space_mode, space_val, params)
            containment, absent_keys = self._prepare_filters(filters)
            if containment is not None:
                params.append(containment)
                clauses += f" AND t.payload @> ${len(params)}::jsonb"
            for key in absent_keys:
                params.append(key)
                clauses += f" AND NOT jsonb_exists(t.payload, ${len(params)})"
            clauses += self._compile_eq_filters_asyncpg(
                eq_filters, params, validate_payload_key=self._validate_payload_key
            )
            where_sql, numeric_keys = self._compile_where(where, params)
            clauses += where_sql
            cursor_sql, order_clause = self._compile_order_and_cursors_asyncpg(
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
            payload_expr = self._payload_select_expr_asyncpg(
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
                params.append(limit)
                limit_clause = f" LIMIT ${len(params)}"
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = $1{clauses}
            {order_clause}{limit_clause}
            """
            try:
                rows = await conn.fetch(query, *params)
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
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

        return await self._run_read(_op, op='find_vertices', realm=realm)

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
        """COUNT(*) under the same predicates as :meth:`find_vertices`.

        A poller sizing its next batch, or a queue reporting its depth, needs
        the number and not the rows; this transfers neither rows nor payloads.
        """
        self._validate_identifier(table_name)
        space_mode, space_val = self._resolve_space_filter(space, spaces)
        if space_mode == "empty":
            return 0
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            params: list = [realm]
            clauses = self._space_clause_asyncpg("t", space_mode, space_val, params)
            containment, absent_keys = self._prepare_filters(filters)
            if containment is not None:
                params.append(containment)
                clauses += f" AND t.payload @> ${len(params)}::jsonb"
            for key in absent_keys:
                params.append(key)
                clauses += f" AND NOT jsonb_exists(t.payload, ${len(params)})"
            clauses += self._compile_eq_filters_asyncpg(
                eq_filters, params, validate_payload_key=self._validate_payload_key
            )
            where_sql, _ = self._compile_where(where, params)
            clauses += where_sql
            try:
                return await conn.fetchval(
                    f"SELECT COUNT(*) FROM {table_ref} t WHERE t.realm = $1{clauses}", *params
                )
            except asyncpg.UndefinedTableError:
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
            params: list = [realm]
            clauses = self._space_clause_asyncpg("t", space_mode, space_val, params)
            if relation_type:
                params.append(relation_type)
                clauses += f" AND t.relation_type = ${len(params)}"
            containment, absent_keys = self._prepare_filters(filters)
            if containment is not None:
                params.append(containment)
                clauses += f" AND t.payload @> ${len(params)}::jsonb"
            for key in absent_keys:
                params.append(key)
                clauses += f" AND NOT jsonb_exists(t.payload, ${len(params)})"
            clauses += self._compile_eq_filters_asyncpg(
                eq_filters, params, validate_payload_key=self._validate_payload_key
            )
            where_sql, _ = self._compile_where(where, params)
            clauses += where_sql
            try:
                return await conn.fetchval(
                    f"SELECT COUNT(*) FROM {table_ref} t WHERE t.realm = $1{clauses}", *params
                )
            except asyncpg.UndefinedTableError:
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
        """Bulk-delete vertices matching *where*; returns the rows deleted.

        Referencing edges cascade away, as with :meth:`delete_vertex`, and the
        audit triggers record each deletion.

        An empty or absent *where* is refused rather than interpreted: a
        full-table delete must be the explicit :meth:`delete_realm`, because
        "delete everything matching no conditions" is indistinguishable from a
        bug at the call site.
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
            params: list = [realm]
            clauses = self._space_clause_asyncpg("t", space_mode, space_val, params)
            where_sql, _ = self._compile_where(where, params)
            clauses += where_sql
            try:
                res = await conn.execute(
                    f"DELETE FROM {table_ref} t WHERE t.realm = $1{clauses}", *params
                )
                # asyncpg returns the command tag, e.g. 'DELETE 42'.
                return int(res.split()[-1])
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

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

        Hot predicates -- a scheduler's ``due_at``, a queue's ``done_at`` --
        otherwise scan. Idempotent (``IF NOT EXISTS``) with a name derived
        deterministically from table and key, so calling it at startup is
        safe. With ``numeric=True`` the indexed expression carries the same
        cast the numeric comparisons use; building it will fail if existing
        rows hold non-numeric text under the key, which is the correct time
        to find that out.

        ``key`` may be several keys, for a predicate over a combination --
        ``("institution_id", "slug")``. ``numeric`` applies to every key in
        the tuple, which is why it is rejected for a composite index: a mixed
        index is the thing a caller actually wants there, and silently casting
        all of them would build the wrong index rather than refuse.

        ``unique=True`` makes it a uniqueness constraint rather than an
        optimisation, and a violation arrives as
        :class:`~post_graph.errors.UniqueConstraintError` carrying this index
        name. ``scope_by_space`` decides what the uniqueness is *per*:

        * ``True`` (the default) leads with ``(realm, space, ...)``, so each
          space has its own namespace. Two tenants can each hold a
          ``"oliver"`` while a duplicate inside one tenant is refused.
        * ``False`` leads with ``(realm, ...)``, for a key that must be unique
          across every space of the realm.

        A non-unique index over a single key keeps exactly the name and shape
        earlier releases built, so an existing caller does not create a second
        index alongside the one it already has.

        ``index_name`` overrides the derived name and must fit in 63 bytes.
        PostgreSQL truncates longer identifiers silently, which would let two
        distinct indexes become one and drop a uniqueness constraint nobody
        was told about -- so this refuses instead. A derived name too long to
        fit is shortened with a hash rather than truncated.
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

        unique_sql = "UNIQUE " if unique else ""

        async def _op(conn):
            try:
                await conn.execute(
                    f'CREATE {unique_sql}INDEX IF NOT EXISTS "{final_name}" '
                    f"ON {table_ref} ({', '.join(columns)})"
                )
                return final_name
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
            except asyncpg.UniqueViolationError as e:
                # Building a UNIQUE index over rows that already contain
                # duplicates. Not a race: the data is the problem, and the
                # constraint does not exist afterwards.
                if is_concurrent_creation(e):
                    logger.debug("Payload index %r created concurrently.", final_name)
                    return final_name
                raise UniqueConstraintError(
                    f"Cannot create unique index {final_name!r} on "
                    f"'{table_name}': existing rows already hold duplicate "
                    f"values for {keys}. {e}",
                    constraint_name=getattr(e, "constraint_name", None),
                ) from e
            except Exception as e:
                # IF NOT EXISTS is check-then-create, so replicas indexing the
                # same hot key at once collide on pg_class. The index exists
                # either way, which is the whole contract.
                if not is_concurrent_creation(e):
                    raise
                logger.debug("Payload index %r created concurrently.", final_name)
                return final_name

        return await self._run_read(_op, op='create_payload_index', realm=realm)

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
            params: list = [realm, uuid_str]
            payload_expr = self._payload_select_expr_asyncpg(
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
            WHERE t.realm = $1 AND t.uuid = $2::uuid
            """
            try:
                row = await conn.fetchrow(query, *params)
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
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
            except (asyncpg.DataError, asyncpg.InvalidTextRepresentationError):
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

        *where* adds the same ``(key, op, value)`` payload predicates as
        :meth:`find_vertices`, applied inside the search rather than to its
        result. The difference is not cosmetic: post-filtering a top-k list
        can return fewer than k rows -- or none -- whenever the excluded rows
        dominate the neighbourhood. Supported for the default ``main`` scope;
        combining it with ``data``/``both`` scopes raises rather than
        silently ignoring the predicate.

        Parameters:
          - search_data_table: If True and search_scope is 'main', searches the associated data table.
          - search_scope: 'main' (search main vertex table), 'data' (search associated data table), or 'both' (search both tables).

        Distance metrics:
          - 'cosine': <=> (cosine distance)
          - 'l2': <-> (Euclidean distance)
          - 'inner_product': <#> (negative inner product)
        """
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
            fetch_args: list = [realm, vec_str, top_k]
            supports_jt = self._conn_supports_json_table(conn)

            if scope == "data":
                space_filter_d = self._space_clause_asyncpg(
                    "d", space_mode, space_val, fetch_args
                )
                has_emb = (
                    await self._table_has_column(conn, table_name, realm, column_name)
                    if include_embedding
                    else False
                )
                payload_expr = self._payload_select_expr_asyncpg(
                    "v",
                    inc_fields,
                    exc_fields,
                    fetch_args,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                emb_expr = self._embedding_select_clause("v", has_emb, column_name=column_name)
                query = f"""
                WITH best AS (
                    SELECT d.realm, d.id, MIN(d.{col} {op} $2::vector) AS distance
                    FROM {data_table_ref} d
                    WHERE d.realm = $1 AND d.{col} IS NOT NULL{space_filter_d}
                    GROUP BY d.realm, d.id
                )
                SELECT v.realm, v.id, v.space, v.fqid, {payload_expr}, v.created_at, v.updated_at,
                       v.uuid::text AS uuid_text{emb_expr},
                       b.distance
                FROM best b
                JOIN {table_ref} v ON b.realm = v.realm AND b.id = v.id
                ORDER BY b.distance ASC
                LIMIT $3
                """
            elif scope == "both":
                space_filter_combined = self._space_clause_asyncpg(
                    "", space_mode, space_val, fetch_args
                )
                payload_expr = self._payload_select_expr_asyncpg(
                    "v",
                    inc_fields,
                    exc_fields,
                    fetch_args,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                emb_expr = self._embedding_select_clause(
                    "v", include_embedding, column_name=column_name
                )
                query = f"""
                WITH combined AS (
                    SELECT realm, id, ({col} {op} $2::vector) AS distance
                    FROM {table_ref}
                    WHERE realm = $1 AND {col} IS NOT NULL{space_filter_combined}

                    UNION ALL

                    SELECT realm, id, ({col} {op} $2::vector) AS distance
                    FROM {data_table_ref}
                    WHERE realm = $1 AND {col} IS NOT NULL{space_filter_combined}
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
                LIMIT $3
                """
            else:
                space_filter = self._space_clause_asyncpg(
                    "t", space_mode, space_val, fetch_args
                )
                where_sql, _nk = self._compile_where(where, fetch_args)
                payload_expr = self._payload_select_expr_asyncpg(
                    "t",
                    inc_fields,
                    exc_fields,
                    fetch_args,
                    raw_payload=raw_payload,
                    supports_json_table=supports_jt,
                )
                emb_expr = self._embedding_select_clause(
                    "t", include_embedding, column_name=column_name
                )
                query = f"""
                SELECT t.realm, t.id, t.space, t.fqid, {payload_expr}, t.created_at, t.updated_at,
                       t.uuid::text AS uuid_text{emb_expr},
                       (t.{col} {op} $2::vector) AS distance
                FROM {table_ref} t
                WHERE t.realm = $1 AND t.{col} IS NOT NULL{space_filter}{where_sql}
                ORDER BY t.{col} {op} $2::vector ASC
                LIMIT $3
                """

            try:
                rows = await conn.fetch(query, *fetch_args)
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")
            except asyncpg.UndefinedColumnError:
                logger.warning(
                    f"Table '{table_name}' or data table does not have a vector embedding column."
                )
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
            fetch_args: List[Any] = [realm, vec_str, top_k]
            filters = self._space_clause_asyncpg("t", space_mode, space_val, fetch_args)
            if relation_type:
                fetch_args.append(relation_type)
                filters += f" AND t.relation_type = ${len(fetch_args)}"

            payload_expr = self._payload_select_expr_asyncpg(
                "t",
                inc_fields,
                exc_fields,
                fetch_args,
                raw_payload=raw_payload,
                supports_json_table=self._conn_supports_json_table(conn),
            )
            emb_expr = self._embedding_select_clause("t", include_embedding, column_name=column_name)

            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type,
                   {payload_expr}, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_expr},
                   (t.{col} {op} $2::vector) AS distance
            FROM {table_ref} t
            WHERE t.realm = $1 AND t.{col} IS NOT NULL{filters}
            ORDER BY t.{col} {op} $2::vector ASC
            LIMIT $3
            """
            try:
                rows = await conn.fetch(query, *fetch_args)
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
            except asyncpg.UndefinedColumnError:
                logger.warning(
                    f"Edge table '{table_name}' has no vector embedding column. "
                    f"Recreate it with create_edge_table(..., vector_dim=N)."
                )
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
            WHERE realm = $1 AND ((CASE WHEN $2 ~ '^[0-9]+$' THEN id = $2::bigint ELSE FALSE END) OR fqid = $2)
            """
            try:
                res = await conn.execute(query, realm, v_str)
                return res == "DELETE 1"
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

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
        """Full-text search on vertex payload fields using tsvector/tsquery.

        *fields* lists payload keys to search (default: all text values).
        *config* is the PostgreSQL text search configuration.
        """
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
            params: list = [realm, query, limit]
            space_clause = self._space_clause_asyncpg("t", space_mode, space_val, params)
            payload_expr = self._payload_select_expr_asyncpg(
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
                   ts_rank(to_tsvector('{config}', {ts_expr}), plainto_tsquery('{config}', $2)) AS rank
            FROM {table_ref} t
            WHERE t.realm = $1
              AND to_tsvector('{config}', {ts_expr}) @@ plainto_tsquery('{config}', $2){space_clause}
            ORDER BY rank DESC
            LIMIT $3
            """
            try:
                rows = await conn.fetch(sql, *params)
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
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Vertex table '{table_name}' does not exist.")

        return await self._run_read(_op, op='fulltext_search_vertices', realm=realm)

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
        """Full-text search on edge payload fields using tsvector/tsquery.

        *fields* lists payload keys to search (default: all text values).
        *config* is the PostgreSQL text search configuration.
        """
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
            params: list = [realm, query, limit]
            space_clause = self._space_clause_asyncpg("t", space_mode, space_val, params)
            payload_expr = self._payload_select_expr_asyncpg(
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
                   ts_rank(to_tsvector('{config}', {ts_expr}), plainto_tsquery('{config}', $2)) AS rank
            FROM {table_ref} t
            WHERE t.realm = $1
              AND to_tsvector('{config}', {ts_expr}) @@ plainto_tsquery('{config}', $2){space_clause}
            ORDER BY rank DESC
            LIMIT $3
            """
            try:
                rows = await conn.fetch(sql, *params)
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
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

        return await self._run_read(_op, op='fulltext_search_edges', realm=realm)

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
            schema = await self.get_edge_schema(table_name, realm=realm, conn=conn)
            from_table = schema["from_id"]
            to_table = schema["to_id"]

            table_ref_pg = (
                f'"{realm}"."{table_name}"' if self.schema_per_realm else f'"{table_name}"'
            )
            if edge_id is None:
                seq_query = f"SELECT nextval(pg_get_serial_sequence('{table_ref_pg}', 'id'))"
                e_id_int = await conn.fetchval(seq_query)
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

            has_emb = False
            if vec_str:
                has_emb = await self._table_has_embedding(conn, table_name, realm)

            if vec_str and has_emb:
                query = f"""
                INSERT INTO {table_ref} (realm, id, space, from_id, to_id, relation_type, payload, embedding)
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::vector)
                RETURNING realm, id, space, fqid, from_id, to_id, relation_type, payload, created_at, updated_at, uuid::text AS uuid_text, embedding::text AS embedding_text
                """
                args = (
                    realm,
                    e_id_int,
                    eff_space,
                    from_id_int,
                    to_id_int,
                    relation_type,
                    payload_json,
                    vec_str,
                )
            else:
                if vec_str and not has_emb:
                    logger.warning(
                        f"Edge table '{table_name}' has no embedding column; the supplied embedding was not stored. "
                        f"Recreate the table with create_edge_table(..., vector_dim=N)."
                    )
                query = f"""
                INSERT INTO {table_ref} (realm, id, space, from_id, to_id, relation_type, payload)
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                RETURNING realm, id, space, fqid, from_id, to_id, relation_type, payload, created_at, updated_at, uuid::text AS uuid_text
                """
                args = (
                    realm,
                    e_id_int,
                    eff_space,
                    from_id_int,
                    to_id_int,
                    relation_type,
                    payload_json,
                )

            try:
                row = await conn.fetchrow(query, *args)
                if edge_id is not None and should_sync_sequence(e_id_int, sync_sequence):
                    await conn.execute(sequence_advance_sql(table_ref_pg, param="$1"), e_id_int)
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
            except asyncpg.UniqueViolationError as e:
                raise self._unique_error(
                    e, kind="Edge", record_id=e_id_str, table_name=table_name, realm=realm
                ) from e
            except asyncpg.ForeignKeyViolationError as e:
                raise VertexNotFoundError(
                    f"Foreign key violation: referenced vertices do not exist. Details: {e}"
                )
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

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
        base_payload_sql = (
            "EXCLUDED.payload" if replace else f"{table_ref}.payload || EXCLUDED.payload"
        )

        async def _op(conn):
            nonlocal edge_id
            schema = await self.get_edge_schema(table_name, realm=realm, conn=conn)
            from_table = schema["from_id"]
            to_table = schema["to_id"]

            table_ref_pg = (
                f'"{realm}"."{table_name}"' if self.schema_per_realm else f'"{table_name}"'
            )
            if edge_id is None:
                seq_query = f"SELECT nextval(pg_get_serial_sequence('{table_ref_pg}', 'id'))"
                e_id_int = await conn.fetchval(seq_query)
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
                    direction="out",
                )
                if path:
                    from post_graph.errors import CyclicReferenceError

                    raise CyclicReferenceError(
                        f"Upserting edge '{e_id_str}' from '{from_id}' to '{to_id}' would create a cyclic reference. "
                        f"Existing path: {' -> '.join(path['path'])}"
                    )

            has_emb = False
            if vec_str:
                has_emb = await self._table_has_embedding(conn, table_name, realm)

            if vec_str and has_emb:
                args: list = [
                    realm,
                    e_id_int,
                    eff_space,
                    from_id_int,
                    to_id_int,
                    relation_type,
                    payload_json,
                    vec_str,
                ]
                if unset_list is not None:
                    args.append(unset_list)
                    payload_sql = f"({table_ref}.payload - ${len(args)}::text[]) || EXCLUDED.payload"
                else:
                    payload_sql = base_payload_sql
                query = f"""
                INSERT INTO {table_ref} (realm, id, space, from_id, to_id, relation_type, payload, embedding)
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::vector)
                ON CONFLICT (realm, id) DO UPDATE
                SET space = EXCLUDED.space,
                    from_id = EXCLUDED.from_id,
                    to_id = EXCLUDED.to_id,
                    relation_type = EXCLUDED.relation_type,
                    payload = {payload_sql},
                    embedding = EXCLUDED.embedding,
                    updated_at = clock_timestamp()
                RETURNING realm, id, space, fqid, from_id, to_id, relation_type, payload, created_at, updated_at, uuid::text AS uuid_text, embedding::text AS embedding_text
                """
            else:
                if vec_str and not has_emb:
                    logger.warning(
                        f"Edge table '{table_name}' has no embedding column; the supplied embedding was not stored. "
                        f"Recreate the table with create_edge_table(..., vector_dim=N)."
                    )
                args = [
                    realm,
                    e_id_int,
                    eff_space,
                    from_id_int,
                    to_id_int,
                    relation_type,
                    payload_json,
                ]
                if unset_list is not None:
                    args.append(unset_list)
                    payload_sql = f"({table_ref}.payload - ${len(args)}::text[]) || EXCLUDED.payload"
                else:
                    payload_sql = base_payload_sql
                query = f"""
                INSERT INTO {table_ref} (realm, id, space, from_id, to_id, relation_type, payload)
                VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                ON CONFLICT (realm, id) DO UPDATE
                SET space = EXCLUDED.space,
                    from_id = EXCLUDED.from_id,
                    to_id = EXCLUDED.to_id,
                    relation_type = EXCLUDED.relation_type,
                    payload = {payload_sql},
                    updated_at = clock_timestamp()
                RETURNING realm, id, space, fqid, from_id, to_id, relation_type, payload, created_at, updated_at, uuid::text AS uuid_text
                """

            try:
                row = await conn.fetchrow(query, *args)
                emb = None
                if "embedding_text" in row and row["embedding_text"]:
                    emb = [
                        float(x) for x in row["embedding_text"].strip("[]").split(",") if x.strip()
                    ]
                return Edge(
                    embedding=emb,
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
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    table_name=table_name,
                    uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                    _client=self,
                )
            except asyncpg.UniqueViolationError as e:
                raise self._unique_error(
                    e, kind="Edge", record_id=None, table_name=table_name, realm=realm
                ) from e
            except asyncpg.ForeignKeyViolationError as e:
                raise VertexNotFoundError(
                    f"Foreign key violation: referenced vertices do not exist. Details: {e}"
                )
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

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
            params: list = [realm, e_str]
            payload_expr = self._payload_select_expr_asyncpg(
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
            WHERE t.realm = $1 AND ((CASE WHEN $2 ~ '^[0-9]+$' THEN t.id = $2::bigint ELSE FALSE END) OR t.fqid = $2)
            """
            try:
                return await conn.fetchrow(query, *params)
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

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
            params: list = [realm, uuid_str]
            payload_expr = self._payload_select_expr_asyncpg(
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
            WHERE t.realm = $1 AND t.uuid = $2::uuid
            """
            try:
                row = await conn.fetchrow(query, *params)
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
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
            except (asyncpg.DataError, asyncpg.InvalidTextRepresentationError):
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
            params: list = [realm]
            filters = self._space_clause_asyncpg("t", space_mode, space_val, params)
            if relation_type:
                params.append(relation_type)
                filters += f" AND t.relation_type = ${len(params)}"

            payload_expr = self._payload_select_expr_asyncpg(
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
                params.append(limit)
                limit_clause = f" LIMIT ${len(params)}"

            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id,
                   t.relation_type, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = $1{filters}
            ORDER BY t.id ASC{limit_clause}
            """
            try:
                rows = await conn.fetch(query, *params)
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
            except asyncpg.UndefinedTableError:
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
        """Fetch multiple edges by integer ID or FQID in a single ``id = ANY($2::bigint[])`` query."""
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
            params: list = [realm, ids_int]
            filters = self._space_clause_asyncpg("t", space_mode, space_val, params)
            if relation_type:
                params.append(relation_type)
                filters += f" AND t.relation_type = ${len(params)}"
            payload_expr = self._payload_select_expr_asyncpg(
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
            WHERE t.realm = $1 AND t.id = ANY($2::bigint[]){filters}
            ORDER BY t.id ASC
            """
            try:
                rows = await conn.fetch(query, *params)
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
            except asyncpg.UndefinedTableError:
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
                all_params: list = []
                for r in realms:
                    tref = self._get_table_ref(table_name, r)
                    has_emb = (
                        await self._table_has_embedding(conn, table_name, r)
                        if include_embedding
                        else False
                    )
                    all_params.append(r)
                    realm_idx = len(all_params)
                    extra = self._space_clause_asyncpg("t", space_mode, space_val, all_params)
                    if relation_type:
                        all_params.append(relation_type)
                        extra += f" AND t.relation_type = ${len(all_params)}"
                    payload_expr = self._payload_select_expr_asyncpg(
                        "t",
                        inc_fields,
                        exc_fields,
                        all_params,
                        raw_payload=raw_payload,
                        supports_json_table=supports_jt,
                    )
                    emb_expr = self._embedding_select_clause("t", has_emb, union_branch=True)
                    parts.append(
                        f"SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type, {payload_expr}, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_expr} FROM {tref} t WHERE t.realm = ${realm_idx}{extra}"
                    )
                query = " UNION ALL ".join(parts) + " ORDER BY realm, id ASC"
                if limit:
                    all_params.append(limit)
                    query += f" LIMIT ${len(all_params)}"
                try:
                    rows = await conn.fetch(query, *all_params)
                except asyncpg.UndefinedTableError:
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
            else:
                table_ref = self._get_table_ref(table_name, realms[0])
                has_emb = (
                    await self._table_has_embedding(conn, table_name, realms[0])
                    if include_embedding
                    else False
                )
                params: list = [realms]
                extra = self._space_clause_asyncpg("t", space_mode, space_val, params)
                if relation_type:
                    params.append(relation_type)
                    extra += f" AND t.relation_type = ${len(params)}"
                payload_expr = self._payload_select_expr_asyncpg(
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
                    params.append(limit)
                    limit_clause = f" LIMIT ${len(params)}"
                query = f"""
                SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id,
                       t.relation_type, {payload_expr}, t.created_at, t.updated_at,
                       t.uuid::text AS uuid_text{emb_expr}
                FROM {table_ref} t
                WHERE t.realm = ANY($1::text[]){extra}
                ORDER BY t.realm, t.id ASC{limit_clause}
                """
                try:
                    rows = await conn.fetch(query, *params)
                except asyncpg.UndefinedTableError:
                    raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")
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

        Matching is by JSONB containment; *eq_filters*, *where*, *order_by*,
        *order_by_numeric*, *order_by_column*, *descending*, *after_cursor*,
        *before_cursor*, *spaces*, *payload_fields*, *exclude_payload_fields*,
        and *raw_payload* behave exactly as on :meth:`find_vertices`. Optional
        *relation_type* further restricts results.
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
            params: list = [realm]
            clauses = self._space_clause_asyncpg("t", space_mode, space_val, params)
            if relation_type:
                params.append(relation_type)
                clauses += f" AND t.relation_type = ${len(params)}"
            containment, absent_keys = self._prepare_filters(filters)
            if containment is not None:
                params.append(containment)
                clauses += f" AND t.payload @> ${len(params)}::jsonb"
            for key in absent_keys:
                params.append(key)
                clauses += f" AND NOT jsonb_exists(t.payload, ${len(params)})"
            clauses += self._compile_eq_filters_asyncpg(
                eq_filters, params, validate_payload_key=self._validate_payload_key
            )
            where_sql, numeric_keys = self._compile_where(where, params)
            clauses += where_sql
            cursor_sql, order_clause = self._compile_order_and_cursors_asyncpg(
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
            payload_expr = self._payload_select_expr_asyncpg(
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
                params.append(limit)
                limit_clause = f" LIMIT ${len(params)}"
            query = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id,
                   t.relation_type, {payload_expr}, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_expr}{sig_expr}
            FROM {table_ref} t
            WHERE t.realm = $1{clauses}
            {order_clause}{limit_clause}
            """
            try:
                rows = await conn.fetch(query, *params)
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
            except asyncpg.UndefinedTableError:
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
            WHERE realm = $1 AND ((CASE WHEN $2 ~ '^[0-9]+$' THEN id = $2::bigint ELSE FALSE END) OR fqid = $2)
            """
            try:
                res = await conn.execute(query, realm, e_str)
                return res == "DELETE 1"
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(f"Edge table '{table_name}' does not exist.")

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
            existed = await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", audit_table_ref)
            # Drop the trigger first. Dropping the table out from under a live
            # trigger would leave every subsequent write to the base table
            # failing on a missing audit target.
            await conn.execute(
                f'DROP TRIGGER IF EXISTS "audit_{table_name}_trigger" ON {table_ref};'
            )
            await conn.execute(f"DROP TABLE IF EXISTS {audit_table_ref};")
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
                  AND table_schema = $1
                """
                rows = await conn.fetch(query, realm)
            else:
                query = """
                SELECT DISTINCT table_name 
                FROM information_schema.columns 
                WHERE column_name = 'realm' 
                  AND table_schema = CURRENT_SCHEMA()
                """
                rows = await conn.fetch(query)

            tables = [row["table_name"] for row in rows]

            total_deleted = 0
            for table in tables:
                table_ref = self._get_table_ref(table, realm)
                delete_query = f"DELETE FROM {table_ref} WHERE realm = $1"
                res = await conn.execute(delete_query, realm)
                if res.startswith("DELETE "):
                    total_deleted += int(res.split(" ")[1])
            return total_deleted

        return await self._run_in_tx(_op, user_id, op='delete_realm', realm=realm)

    async def get_edge_schema(
        self, edge_table: str, realm: Optional[str] = None, conn=None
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
        WHERE con.conrelid = $1::regclass
          AND con.contype = 'f'
          AND a.attname IN ('from_id', 'to_id');
        """

        try:
            if conn:
                rows = await conn.fetch(query, table_ref)
            else:
                rows = await self._fetch(query, table_ref)
        except asyncpg.UndefinedTableError:
            raise TableNotFoundError(f"Edge table '{edge_table}' does not exist.")
        except Exception as e:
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

        results = []
        for edge_table in edge_tables:
            self._validate_identifier(edge_table)
            schema = await self.get_edge_schema(edge_table, realm=realm)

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
                    WHERE e.realm = $1 AND e.from_id = $2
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
                    WHERE e.realm = $1 AND e.to_id = $2
                    """,
                    )
                )

            for neighbor_table, sql in queries:
                rows = await self._fetch(sql, realm, v_id_int)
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

    async def _promoted_columns(self, table_name: str, realm: Optional[str] = None) -> set:
        """Promoted column names present on a table, cached.

        A table created before promotion existed, or created with different
        keys, simply lacks the column — callers fall back to the payload
        expression, which returns the same rows more slowly.
        """
        cache_key = (realm, table_name)
        if cache_key in self._promoted_cache:
            return self._promoted_cache[cache_key]
        schema = realm if self.schema_per_realm else "public"
        rows = await self._fetch(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = $1 AND table_name = $2 "
            "AND (column_name LIKE 'pt\\_%' OR column_name LIKE 'p\\_%')",
            schema,
            table_name,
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
        first_param: int,
        promoted_columns: Optional[set] = None,
    ) -> Tuple[str, List[Any]]:
        """Build the WHERE fragment applied to every edge step of a traversal.

        Returned as a fragment plus its parameters so both traversal directions
        share one definition; drift between them would make an 'in' walk observe
        a different graph from an 'out' walk.
        """
        clauses: List[str] = []
        params: List[Any] = []
        n = first_param

        if relation_types:
            clauses.append(f"relation_type = ANY(${n}::text[])")
            params.append(list(relation_types))
            n += 1

        if space and space != RESERVED_SPACE_ALL:
            clauses.append(f"space = ${n}")
            params.append(space)
            n += 1

        # A relation with no stated period holds at every date: silence about
        # when a fact applied means it applied throughout, not that it never did.
        if as_of:
            at = self._padded_date_sql(f"${n}::text")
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
            params.append(as_of)
            n += 1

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

        # One filter fragment is shared by every edge table in the walk, so a
        # promoted column may only be used when *all* of them have it. Mixed
        # tables fall back to the payload expression: same rows, slower.
        promoted_columns = None
        for edge_table in edge_tables:
            cols = await self._promoted_columns(edge_table, realm)
            promoted_columns = cols if promoted_columns is None else (promoted_columns & cols)

        # $1..$4 are realm, start id, start table and depth; filters follow.
        filter_sql, filter_params = self._edge_filter_sql(
            relation_types,
            as_of,
            payload_null_keys,
            space,
            valid_from_key,
            valid_to_key,
            first_param=5,
            promoted_columns=promoted_columns,
        )

        subqueries = []
        for edge_table in edge_tables:
            schema = await self.get_edge_schema(edge_table, realm=realm)
            from_ref = schema["from_id"]
            to_ref = schema["to_id"]
            edge_ref = self._get_table_ref(edge_table, realm)

            if direction in ("out", "both"):
                subqueries.append(f"""
                SELECT 
                    to_id::text AS next_id, 
                    '{to_ref}'::text AS next_table,
                    id::text AS edge_id,
                    relation_type,
                    payload,
                    '{edge_table}'::text AS edge_table
                FROM {edge_ref}
                WHERE realm = $1 AND from_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN t.current_id::bigint ELSE NULL END) AND t.current_table = '{from_ref}'{filter_sql}
                """)

            if direction in ("in", "both"):
                subqueries.append(f"""
                SELECT 
                    from_id::text AS next_id, 
                    '{from_ref}'::text AS next_table,
                    id::text AS edge_id,
                    relation_type,
                    payload,
                    '{edge_table}'::text AS edge_table
                FROM {edge_ref}
                WHERE realm = $1 AND to_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN t.current_id::bigint ELSE NULL END) AND t.current_table = '{to_ref}'{filter_sql}
                """)

        if not subqueries:
            return []

        union_all_steps = "\nUNION ALL\n".join(subqueries)

        cte_query = f"""
        WITH RECURSIVE graph_traversal AS (
            -- Anchor Member
            SELECT 
                $2::text AS current_id,
                $3::text AS current_table,
                0 AS depth,
                ARRAY[$3::text || ':' || $2::text]::text[] AS path,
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
            WHERE t.depth < $4
              AND NOT ((step.next_table || ':' || step.next_id) = ANY(t.path))
        )
        SELECT current_id, current_table, depth, path, edge_path, edge_ids FROM graph_traversal;
        """

        rows = await self._fetch(
            cte_query, realm, start_id_str, start_table, max_depth, *filter_params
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

        subqueries = []
        for edge_table in edge_tables:
            schema = await self.get_edge_schema(edge_table, realm=realm)
            from_ref = schema["from_id"]
            to_ref = schema["to_id"]
            edge_ref = self._get_table_ref(edge_table, realm)

            if direction in ("out", "both"):
                subqueries.append(f"""
                SELECT 
                    to_id::text AS next_id, 
                    '{to_ref}'::text AS next_table,
                    id::text AS edge_id,
                    relation_type,
                    '{edge_table}'::text AS edge_table
                FROM {edge_ref}
                WHERE realm = $1 AND from_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN t.current_id::bigint ELSE NULL END) AND t.current_table = '{from_ref}'
                """)

            if direction in ("in", "both"):
                subqueries.append(f"""
                SELECT 
                    from_id::text AS next_id, 
                    '{from_ref}'::text AS next_table,
                    id::text AS edge_id,
                    relation_type,
                    '{edge_table}'::text AS edge_table
                FROM {edge_ref}
                WHERE realm = $1 AND to_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN t.current_id::bigint ELSE NULL END) AND t.current_table = '{to_ref}'
                """)

        if not subqueries:
            return None

        union_all_steps = "\nUNION ALL\n".join(subqueries)

        cte_query = f"""
        WITH RECURSIVE graph_traversal AS (
            -- Anchor Member
            SELECT 
                $2::text AS current_id,
                $3::text AS current_table,
                0 AS depth,
                ARRAY[$3::text || ':' || $2::text]::text[] AS path,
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
            WHERE t.depth < $4
              AND NOT ((step.next_table || ':' || step.next_id) = ANY(t.path))
              AND NOT (t.current_id = $5 AND t.current_table = $6)
        )
        SELECT depth, path, edge_path, edge_ids
        FROM graph_traversal 
        WHERE current_id = $5 AND current_table = $6
        ORDER BY depth ASC
        LIMIT 1;
        """

        if conn:
            row = await conn.fetchrow(
                cte_query, realm, start_id_str, start_table, max_depth, target_id_str, target_table
            )
        else:
            row = await self._fetchrow(
                cte_query, realm, start_id_str, start_table, max_depth, target_id_str, target_table
            )

        if not row:
            return None

        return {
            "depth": row["depth"],
            "path": row["path"],
            "edge_path": row["edge_path"],
            "edge_ids": row["edge_ids"],
        }

    async def connected_components(
        self,
        realm: str,
        vertex_table: str,
        edge_tables: List[str],
        direction: str = "both",
    ) -> List[List[str]]:
        """Return connected components as lists of vertex IDs.

        Uses a BFS/UF approach via recursive CTE.  *direction* controls
        which edges are considered reachable ('out', 'in', or 'both').
        """
        self._validate_identifier(vertex_table)
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in', or 'both'")

        vtable_ref = self._get_table_ref(vertex_table, realm)

        subqueries: list = []
        for et in edge_tables:
            self._validate_identifier(et)
            schema = await self.get_edge_schema(et, realm=realm)
            eref = self._get_table_ref(et, realm)
            if schema["from_id"] == vertex_table:
                if direction in ("out", "both"):
                    subqueries.append(
                        f"SELECT from_id::text AS src, to_id::text AS dst FROM {eref} WHERE realm = $1"
                    )
                if direction in ("in", "both"):
                    subqueries.append(
                        f"SELECT to_id::text AS src, from_id::text AS dst FROM {eref} WHERE realm = $1"
                    )
            elif schema["to_id"] == vertex_table:
                if direction in ("out", "both"):
                    subqueries.append(
                        f"SELECT to_id::text AS src, from_id::text AS dst FROM {eref} WHERE realm = $1"
                    )
                if direction in ("in", "both"):
                    subqueries.append(
                        f"SELECT from_id::text AS src, to_id::text AS dst FROM {eref} WHERE realm = $1"
                    )

        if not subqueries:
            all_ids = await self._fetch(
                f"SELECT id::text FROM {vtable_ref} WHERE realm = $1", realm
            )
            return [[r["id"] for r in all_ids]]

        edges_union = "\nUNION ALL\n".join(subqueries)

        query = f"""
        WITH all_edges AS ({edges_union}),
        RECURSIVE flood AS (
            SELECT id::text AS vid, id::text AS component_root
            FROM {vtable_ref} WHERE realm = $1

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

        async def _op(conn):
            try:
                rows = await conn.fetch(query, realm)
                return [list(r["members"]) for r in rows]
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError("Table not found during connected_components.")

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
        """Dijkstra-style weighted shortest path using a payload field as weight.

        *weight_field* names the key inside each edge's payload that holds the
        numeric weight (defaults to ``"weight"``).  Edges without the field are
        assigned weight 1.0.

        Returns ``None`` when no path exists, otherwise a dict with keys
        ``depth``, ``path``, ``edge_path``, ``edge_ids``, and ``total_weight``.
        """
        self._validate_identifier(start_table)
        # weight_field is interpolated into the traversal subqueries.
        self._validate_identifier(weight_field)
        self._validate_identifier(target_table)
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in', or 'both'")

        start_id_str = str(start_id).split("/")[-1] if "/" in str(start_id) else str(start_id)
        target_id_str = str(target_id).split("/")[-1] if "/" in str(target_id) else str(target_id)

        subqueries: list = []
        for et in edge_tables:
            schema = await self.get_edge_schema(et, realm=realm)
            from_ref = schema["from_id"]
            to_ref = schema["to_id"]
            eref = self._get_table_ref(et, realm)

            if direction in ("out", "both"):
                subqueries.append(f"""
                SELECT to_id::text AS next_id,
                       '{to_ref}'::text AS next_table,
                       id::text AS edge_id,
                       relation_type,
                       '{et}'::text AS edge_table,
                       COALESCE((payload->>'{weight_field}')::double precision, 1.0) AS edge_weight
                FROM {eref}
                WHERE realm = $1
                  AND from_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN t.current_id::bigint ELSE NULL END)
                  AND t.current_table = '{from_ref}'
                """)

            if direction in ("in", "both"):
                subqueries.append(f"""
                SELECT from_id::text AS next_id,
                       '{from_ref}'::text AS next_table,
                       id::text AS edge_id,
                       relation_type,
                       '{et}'::text AS edge_table,
                       COALESCE((payload->>'{weight_field}')::double precision, 1.0) AS edge_weight
                FROM {eref}
                WHERE realm = $1
                  AND to_id = (CASE WHEN t.current_id ~ '^[0-9]+$' THEN t.current_id::bigint ELSE NULL END)
                  AND t.current_table = '{to_ref}'
                """)

        if not subqueries:
            return None

        union_all = "\nUNION ALL\n".join(subqueries)

        cte_query = f"""
        WITH RECURSIVE graph_traversal AS (
            SELECT
                $2::text AS current_id,
                $3::text AS current_table,
                0 AS depth,
                ARRAY[$3::text || ':' || $2::text]::text[] AS path,
                ARRAY[]::text[] AS edge_path,
                ARRAY[]::text[] AS edge_ids,
                0.0::double precision AS total_weight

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
            WHERE t.depth < $4
              AND NOT ((step.next_table || ':' || step.next_id) = ANY(t.path))
        )
        SELECT depth, path, edge_path, edge_ids, total_weight
        FROM graph_traversal
        WHERE current_id = $5 AND current_table = $6
        ORDER BY total_weight ASC
        LIMIT 1;
        """

        async def _op(conn):
            row = await conn.fetchrow(
                cte_query,
                realm,
                start_id_str,
                start_table,
                max_depth,
                target_id_str,
                target_table,
            )
            if not row:
                return None
            return {
                "depth": row["depth"],
                "path": row["path"],
                "edge_path": row["edge_path"],
                "edge_ids": row["edge_ids"],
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
                        VALUES ($1, $2, $3::jsonb, $4, $5::vector)
                        RETURNING data_id, realm, id, payload, timestamp, CAST(embedding AS TEXT) AS embedding_text
                        """
                        row = await conn.fetchrow(
                            query, realm, v_id_int, payload_json, timestamp, vec_str
                        )
                    else:
                        query = f"""
                        INSERT INTO {data_table_ref} (realm, id, payload, embedding)
                        VALUES ($1, $2, $3::jsonb, $4::vector)
                        RETURNING data_id, realm, id, payload, timestamp, CAST(embedding AS TEXT) AS embedding_text
                        """
                        row = await conn.fetchrow(query, realm, v_id_int, payload_json, vec_str)
                else:
                    if timestamp:
                        query = f"""
                        INSERT INTO {data_table_ref} (realm, id, payload, timestamp)
                        VALUES ($1, $2, $3::jsonb, $4)
                        RETURNING data_id, realm, id, payload, timestamp
                        """
                        row = await conn.fetchrow(query, realm, v_id_int, payload_json, timestamp)
                    else:
                        query = f"""
                        INSERT INTO {data_table_ref} (realm, id, payload)
                        VALUES ($1, $2, $3::jsonb)
                        RETURNING data_id, realm, id, payload, timestamp
                        """
                        row = await conn.fetchrow(query, realm, v_id_int, payload_json)
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(
                    f"Data table '{table_name}_data' does not exist "
                    f"(was '{table_name}' created with history=False?)."
                )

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
            params: list = [realm, v_id_int]
            payload_expr = self._payload_select_expr_asyncpg(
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
                params.append(limit)
                limit_clause = f"LIMIT ${len(params)}"
            query = f"""
            SELECT d.data_id, d.realm, d.id, {payload_expr}, d.timestamp{emb_expr}
            FROM {data_table_ref} d
            WHERE d.realm = $1 AND d.id = $2
            ORDER BY d.timestamp DESC, d.data_id DESC
            {limit_clause}
            """
            try:
                rows = await conn.fetch(query, *params)
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(
                    f"Data table '{table_name}_data' does not exist "
                    f"(was '{table_name}' created with history=False?)."
                )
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
            params: list = [realm, d_id_int]
            payload_expr = self._payload_select_expr_asyncpg(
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
            WHERE d.realm = $1 AND d.data_id = $2
            """
            try:
                r = await conn.fetchrow(query, *params)
            except asyncpg.UndefinedTableError:
                raise TableNotFoundError(
                    f"Data table '{table_name}_data' does not exist "
                    f"(was '{table_name}' created with history=False?)."
                )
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
