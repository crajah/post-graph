"""Shared Signals engine mixed into both AsyncPostGraph and SQLAlchemyPostGraph.

All wave propagation, atomic PostgreSQL JSONB decay+add SQL, edge-to-edge
ripples, entity property diffusion, SQL decayed ranking, and query-time
inference live here so both database clients behave identically.
"""

from __future__ import annotations

import heapq
import json
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from post_graph.errors import EdgeNotFoundError, PostGraphError, VertexNotFoundError
from post_graph.models import Edge, Vertex
from post_graph.signals import (
    DEFAULT_SIGNAL_SPEC_TABLE,
    InferredSignal,
    RipplePolicy,
    RippleReceipt,
    SignalSpec,
    apply_squash,
    compute_step_attenuation,
    decode_signals,
    evaluate_signal_channel,
    inverse_squash,
    sql_atomic_signal_jsonb_expr,
    sql_signal_value_expr,
    utc_now,
    validate_half_life,
    validate_signal_name,
    validate_squash,
)


def compile_named_to_asyncpg(sql: str, params: Dict[str, Any]) -> Tuple[str, List[Any]]:
    """Convert SQLAlchemy-style ``:name`` placeholders into asyncpg ``$1, $2, ...``.

    Respects single-quoted string literals (with ``''`` escapes) and PostgreSQL
    ``::type`` casts so colons inside literals or type casts are never touched.
    """
    out: List[str] = []
    args: List[Any] = []
    name_to_idx: Dict[str, int] = {}
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            # Consume single-quoted literal.
            start = i
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(sql[start:i])
            continue
        if ch == '"':
            # Consume double-quoted identifier.
            start = i
            i += 1
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(sql[start:i])
            continue
        if ch == ":":
            # Skip PostgreSQL type cast '::'
            if i + 1 < n and sql[i + 1] == ":":
                out.append("::")
                i += 2
                continue
            # Check for :identifier
            j = i + 1
            if j < n and (sql[j].isalpha() or sql[j] == "_"):
                while j < n and (sql[j].isalnum() or sql[j] == "_"):
                    j += 1
                pname = sql[i + 1 : j]
                if pname in params:
                    idx = name_to_idx.get(pname)
                    if idx is None:
                        args.append(params[pname])
                        idx = len(args)
                        name_to_idx[pname] = idx
                    out.append(f"${idx}")
                    i = j
                    continue
        out.append(ch)
        i += 1
    return "".join(out), args


def _parse_int_id(raw_id: Union[str, int]) -> int:
    text = str(raw_id).strip()
    return int(text.split("/")[-1]) if "/" in text else int(text)


def _parse_embedding_text(raw: Any) -> Optional[List[float]]:
    if not raw:
        return None
    if isinstance(raw, list):
        return [float(x) for x in raw]
    return [float(x) for x in str(raw).strip("[]").split(",") if x.strip()]


def _parse_payload(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return json.loads(bytes(raw).decode("utf-8"))
    if isinstance(raw, str):
        return json.loads(raw)
    return dict(raw)


def _reverse_direction(direction: str) -> str:
    if direction == "out":
        return "in"
    if direction == "in":
        return "out"
    return "both"


def _resolve_ripple_space(
    policy: RipplePolicy,
    default_space: Optional[str],
    space_override: Optional[str] = None,
) -> Optional[str]:
    """Resolve effective space boundary for a ripple or inference operation.

    Default ``policy.scope == "space"`` isolates ripples inside *default_space*.
    Setting ``policy.scope == "realm"`` (or ``space_override == "__all__"``)
    returns ``None`` to ignore space boundaries across the realm.
    """
    if space_override == "__all__":
        return None
    if space_override is not None:
        return space_override
    if policy.scope == "realm":
        return None
    return default_space or "default"


class SignalsMixin:
    """Shared signal storage, ripple propagation, and inference methods."""

    # ----------------------------------------------------- spec registry (code)

    def _signal_specs_dict(self) -> Dict[str, SignalSpec]:
        specs = getattr(self, "_signal_specs", None)
        if specs is None:
            specs = {}
            self._signal_specs = specs
        return specs

    def register_signal_spec(self, spec: SignalSpec) -> SignalSpec:
        """Register a ``SignalSpec`` in memory on this client (shared across transactions)."""
        if not isinstance(spec, SignalSpec):
            raise TypeError(f"Expected SignalSpec, got {type(spec).__name__}.")
        self._signal_specs_dict()[spec.name] = spec
        return spec

    def unregister_signal_spec(self, name: str) -> bool:
        """Remove an in-memory ``SignalSpec`` from this client."""
        validate_signal_name(name)
        return self._signal_specs_dict().pop(name, None) is not None

    def get_registered_signal_spec(self, name: str) -> Optional[SignalSpec]:
        """Return an in-memory registered ``SignalSpec``, or None."""
        validate_signal_name(name)
        return self._signal_specs_dict().get(name)

    def list_registered_signal_specs(self) -> List[SignalSpec]:
        """Return all in-memory registered ``SignalSpec`` objects."""
        return list(self._signal_specs_dict().values())

    # ---------------------------------------------- opt-in DB spec persistence

    async def create_signal_spec_table(
        self,
        realm: Optional[str] = None,
        table_name: str = DEFAULT_SIGNAL_SPEC_TABLE,
    ) -> None:
        """Create the optional database table for persisting declarative ``SignalSpec`` definitions."""
        self._validate_identifier(table_name)
        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    "realm must be specified in schema_per_realm mode when creating a signal spec table."
                )
            self._validate_identifier(realm)
            await self._sig_execute_ddl(f'CREATE SCHEMA IF NOT EXISTS "{realm}";')

        table_ref = self._get_table_ref(table_name, realm)
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {table_ref} (
            realm TEXT NOT NULL,
            name TEXT NOT NULL,
            spec JSONB NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (realm, name)
        );
        """
        await self._sig_execute_ddl(ddl)
        self._store_cached_column(realm, table_name, "spec", True)

    async def save_signal_spec(
        self,
        spec: SignalSpec,
        realm: str,
        *,
        table_name: str = DEFAULT_SIGNAL_SPEC_TABLE,
        user_id: Optional[str] = None,
    ) -> SignalSpec:
        """Persist a declarative ``SignalSpec`` in PostgreSQL (creates spec table if absent)."""
        if not isinstance(spec, SignalSpec):
            raise TypeError(f"Expected SignalSpec, got {type(spec).__name__}.")
        self._validate_identifier(table_name)
        await self.create_signal_spec_table(realm=realm, table_name=table_name)
        table_ref = self._get_table_ref(table_name, realm)
        spec_json = json.dumps(spec.to_dict())

        async def _op(conn):
            sql = f"""
            INSERT INTO {table_ref} (realm, name, spec, created_at, updated_at)
            VALUES (:realm, :name, CAST(:spec AS jsonb), CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT (realm, name) DO UPDATE
            SET spec = EXCLUDED.spec, updated_at = CURRENT_TIMESTAMP
            """
            await self._sig_execute(conn, sql, {"realm": realm, "name": spec.name, "spec": spec_json})
            return spec

        return await self._run_in_tx(_op, user_id, op="save_signal_spec", realm=realm)

    async def get_signal_spec(
        self,
        name: str,
        realm: str,
        *,
        table_name: str = DEFAULT_SIGNAL_SPEC_TABLE,
    ) -> Optional[SignalSpec]:
        """Load a persisted ``SignalSpec`` from PostgreSQL, or return None if not present."""
        validate_signal_name(name)
        self._validate_identifier(table_name)
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            if not await self._table_has_column(conn, table_name, realm, "spec"):
                return None
            row = await self._sig_fetchrow(
                conn,
                f"SELECT spec FROM {table_ref} WHERE realm = :realm AND name = :name",
                {"realm": realm, "name": name},
            )
            if not row:
                return None
            raw = _parse_payload(row["spec"])
            return SignalSpec.from_dict(raw)

        return await self._run_read(_op, op="get_signal_spec", realm=realm)

    async def list_signal_specs(
        self,
        realm: str,
        *,
        table_name: str = DEFAULT_SIGNAL_SPEC_TABLE,
    ) -> List[SignalSpec]:
        """List all persisted ``SignalSpec`` rows for *realm*."""
        self._validate_identifier(table_name)
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            if not await self._table_has_column(conn, table_name, realm, "spec"):
                return []
            rows = await self._sig_fetch(
                conn,
                f"SELECT spec FROM {table_ref} WHERE realm = :realm ORDER BY name ASC",
                {"realm": realm},
            )
            return [SignalSpec.from_dict(_parse_payload(r["spec"])) for r in rows]

        return await self._run_read(_op, op="list_signal_specs", realm=realm)

    async def delete_signal_spec(
        self,
        name: str,
        realm: str,
        *,
        table_name: str = DEFAULT_SIGNAL_SPEC_TABLE,
        user_id: Optional[str] = None,
    ) -> bool:
        """Delete a persisted ``SignalSpec`` from PostgreSQL."""
        validate_signal_name(name)
        self._validate_identifier(table_name)
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            if not await self._table_has_column(conn, table_name, realm, "spec"):
                return False
            row = await self._sig_fetchrow(
                conn,
                f"DELETE FROM {table_ref} WHERE realm = :realm AND name = :name RETURNING name",
                {"realm": realm, "name": name},
            )
            return row is not None

        return await self._run_in_tx(_op, user_id, op="delete_signal_spec", realm=realm)

    async def _resolve_signal_spec(
        self,
        conn,
        realm: str,
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        spec_table: str = DEFAULT_SIGNAL_SPEC_TABLE,
    ) -> SignalSpec:
        """Resolve effective SignalSpec: explicit Python arg > client registry > DB spec > defaults."""
        validate_signal_name(signal_name)
        base: Optional[SignalSpec] = None
        if spec is not None:
            if not isinstance(spec, SignalSpec):
                raise TypeError(f"spec must be a SignalSpec, got {type(spec).__name__}.")
            if spec.name != signal_name:
                raise ValueError(
                    f"Signal name mismatch: signal_name={signal_name!r} but spec.name={spec.name!r}."
                )
            base = spec
        else:
            base = self._signal_specs_dict().get(signal_name)
            if base is None:
                # Opt-in DB resolution: only queries if spec table exists (cached).
                if await self._table_has_column(conn, spec_table, realm, "spec"):
                    table_ref = self._get_table_ref(spec_table, realm)
                    row = await self._sig_fetchrow(
                        conn,
                        f"SELECT spec FROM {table_ref} WHERE realm = :realm AND name = :name",
                        {"realm": realm, "name": signal_name},
                    )
                    if row:
                        base = SignalSpec.from_dict(_parse_payload(row["spec"]))

        if base is None:
            base = SignalSpec(name=signal_name)

        eff_hl = half_life_seconds if half_life_seconds is not None else base.half_life_seconds
        eff_sq = squash if squash is not None else base.squash
        eff_pol = policy if policy is not None else base.policy
        return SignalSpec(
            name=signal_name,
            half_life_seconds=validate_half_life(eff_hl),
            squash=validate_squash(eff_sq),
            policy=eff_pol,
            description=base.description,
        )

    # ------------------------------------------------- internal column & graph

    async def _table_has_signals(self, conn, table_name: str, realm: Optional[str] = None) -> bool:
        return await self._table_has_column(conn, table_name, realm, "signals")

    async def _require_signals_column(self, conn, table_name: str, realm: Optional[str]) -> None:
        if not await self._table_has_signals(conn, table_name, realm):
            raise PostGraphError(
                f"Table '{table_name}' does not have a 'signals' column. "
                f"Enable signals by calling create_vertex_table(..., signals=True) "
                f"or create_edge_table(..., signals=True)."
            )

    async def _discover_incident_edge_tables(
        self, conn, vertex_table: str, realm: str
    ) -> List[Tuple[str, str, str]]:
        """Discover edge tables referencing *vertex_table* via pg_constraint.

        Returns list of ``(edge_table, from_vertex_table, to_vertex_table)``.
        """
        v_ref = self._get_table_ref(vertex_table, realm)
        sql = """
        SELECT
            ec.relname AS edge_table,
            MAX(CASE WHEN a.attname = 'from_id' THEN rc.relname END) AS from_table,
            MAX(CASE WHEN a.attname = 'to_id' THEN rc.relname END) AS to_table
        FROM pg_constraint con
        JOIN pg_class ec ON con.conrelid = ec.oid
        JOIN pg_class rc ON con.confrelid = rc.oid
        JOIN pg_attribute a ON a.attnum = ANY(con.conkey) AND a.attrelid = con.conrelid
        WHERE con.contype = 'f'
          AND a.attname IN ('from_id', 'to_id')
          AND ec.relnamespace = (SELECT relnamespace FROM pg_class WHERE oid = CAST(:v_ref AS regclass))
        GROUP BY ec.oid, ec.relname
        HAVING COUNT(DISTINCT a.attname) = 2
           AND (
               MAX(CASE WHEN a.attname = 'from_id' THEN rc.relname END) = :v_tbl
               OR MAX(CASE WHEN a.attname = 'to_id' THEN rc.relname END) = :v_tbl
           )
        ORDER BY ec.relname
        """
        rows = await self._sig_fetch(conn, sql, {"v_ref": v_ref, "v_tbl": vertex_table})
        return [
            (str(r["edge_table"]), str(r["from_table"]), str(r["to_table"]))
            for r in rows
            if r["from_table"] and r["to_table"]
        ]

    async def _resolve_edge_table_schemas(
        self,
        conn,
        vertex_table: str,
        realm: str,
        edge_tables: Optional[Sequence[str]],
    ) -> List[Tuple[str, str, str]]:
        """Return ``[(edge_table, from_table, to_table), ...]`` incident to *vertex_table*."""
        if edge_tables is None:
            return await self._discover_incident_edge_tables(conn, vertex_table, realm)
        out: List[Tuple[str, str, str]] = []
        for et in edge_tables:
            self._validate_identifier(et)
            schema = await self._sig_get_edge_schema(conn, et, realm)
            from_t = schema["from_id"]
            to_t = schema["to_id"]
            if from_t == vertex_table or to_t == vertex_table:
                out.append((et, from_t, to_t))
        return out

    async def _fetch_vertex_for_signal(
        self,
        conn,
        table_name: str,
        realm: str,
        vertex_id: int,
        *,
        for_update: bool = False,
        need_embedding: bool = False,
    ) -> Optional[Vertex]:
        table_ref = self._get_table_ref(table_name, realm)
        has_sig = await self._table_has_signals(conn, table_name, realm)
        has_emb = (
            await self._table_has_embedding(conn, table_name, realm)
            if need_embedding
            else False
        )
        sig_col = ", t.signals AS signals" if has_sig else ""
        emb_col = ", CAST(t.embedding AS TEXT) AS embedding_text" if has_emb else ""
        lock_clause = " FOR UPDATE" if for_update else ""
        sql = f"""
        SELECT t.realm, t.id, t.space, t.fqid, t.payload, t.created_at, t.updated_at,
               t.uuid::text AS uuid_text{emb_col}{sig_col}
        FROM {table_ref} t
        WHERE t.realm = :realm AND t.id = :vid{lock_clause}
        """
        row = await self._sig_fetchrow(conn, sql, {"realm": realm, "vid": vertex_id})
        if not row:
            return None
        return Vertex(
            realm=row["realm"],
            id=str(row["id"]),
            space=row.get("space") or "default",
            fqid=row["fqid"],
            payload=_parse_payload(row["payload"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            table_name=table_name,
            embedding=_parse_embedding_text(row.get("embedding_text")),
            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
            signals=decode_signals(row["signals"]) if has_sig else None,
            _client=self,
        )

    async def _fetch_edge_for_signal(
        self,
        conn,
        edge_table: str,
        realm: str,
        edge_id: int,
        *,
        for_update: bool = False,
        need_embedding: bool = False,
    ) -> Optional[Edge]:
        table_ref = self._get_table_ref(edge_table, realm)
        has_sig = await self._table_has_signals(conn, edge_table, realm)
        has_emb = (
            await self._table_has_embedding(conn, edge_table, realm)
            if need_embedding
            else False
        )
        sig_col = ", t.signals AS signals" if has_sig else ""
        emb_col = ", CAST(t.embedding AS TEXT) AS embedding_text" if has_emb else ""
        lock_clause = " FOR UPDATE" if for_update else ""
        sql = f"""
        SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type,
               t.payload, t.created_at, t.updated_at, t.uuid::text AS uuid_text{emb_col}{sig_col}
        FROM {table_ref} t
        WHERE t.realm = :realm AND t.id = :eid{lock_clause}
        """
        row = await self._sig_fetchrow(conn, sql, {"realm": realm, "eid": edge_id})
        if not row:
            return None
        return Edge(
            realm=row["realm"],
            id=str(row["id"]),
            space=row.get("space") or "default",
            fqid=row["fqid"],
            from_id=str(row["from_id"]),
            to_id=str(row["to_id"]),
            relation_type=row["relation_type"],
            payload=_parse_payload(row["payload"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            table_name=edge_table,
            embedding=_parse_embedding_text(row.get("embedding_text")),
            uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
            signals=decode_signals(row["signals"]) if has_sig else None,
            _client=self,
        )

    async def _fetch_signal_neighbors(
        self,
        conn,
        realm: str,
        vertex_table: str,
        vertex_id: int,
        *,
        edge_tables: Optional[Sequence[str]],
        direction: str,
        need_embedding: bool = False,
        space: Optional[str] = None,
    ) -> List[Tuple[Vertex, Edge]]:
        """Fetch direct neighbors with signals and optional embeddings on *conn*."""
        schemas = await self._resolve_edge_table_schemas(conn, vertex_table, realm, edge_tables)
        results: List[Tuple[Vertex, Edge]] = []
        seen_edge_dir: Set[Tuple[str, int, str, int]] = set()

        for edge_table, from_t, to_t in schemas:
            e_has_sig = await self._table_has_signals(conn, edge_table, realm)
            e_sig_col = ", e.signals AS e_signals" if e_has_sig else ""
            edge_ref = self._get_table_ref(edge_table, realm)

            branches: List[Tuple[str, str, str]] = []
            if direction in ("out", "both") and from_t == vertex_table:
                branches.append((to_t, "from_id", "to_id"))
            if direction in ("in", "both") and to_t == vertex_table:
                branches.append((from_t, "to_id", "from_id"))

            for nbr_table, match_col, join_col in branches:
                v_has_sig = await self._table_has_signals(conn, nbr_table, realm)
                v_has_emb = (
                    await self._table_has_embedding(conn, nbr_table, realm)
                    if need_embedding
                    else False
                )
                v_sig_col = ", v.signals AS v_signals" if v_has_sig else ""
                v_emb_col = ", CAST(v.embedding AS TEXT) AS v_embedding_text" if v_has_emb else ""
                nbr_ref = self._get_table_ref(nbr_table, realm)

                space_clause = ""
                params: Dict[str, Any] = {"realm": realm, "vid": vertex_id}
                if space is not None and space != "__all__":
                    space_clause = " AND e.space = :space AND v.space = :space"
                    params["space"] = space

                sql = f"""
                SELECT
                    v.id AS v_id, v.space AS v_space, v.fqid AS v_fqid,
                    v.payload AS v_payload, v.created_at AS v_created_at,
                    v.updated_at AS v_updated_at, v.uuid::text AS v_uuid_text
                    {v_emb_col}{v_sig_col},
                    e.id AS e_id, e.space AS e_space, e.fqid AS e_fqid,
                    e.from_id AS e_from, e.to_id AS e_to, e.relation_type AS e_rel,
                    e.payload AS e_payload, e.created_at AS e_created_at,
                    e.updated_at AS e_updated_at, e.uuid::text AS e_uuid_text
                    {e_sig_col}
                FROM {edge_ref} e
                JOIN {nbr_ref} v ON e.realm = v.realm AND e.{join_col} = v.id
                WHERE e.realm = :realm AND e.{match_col} = :vid{space_clause}
                ORDER BY e.id ASC
                """
                rows = await self._sig_fetch(conn, sql, params)
                for r in rows:
                    key = (edge_table, int(r["e_id"]), nbr_table, int(r["v_id"]))
                    if key in seen_edge_dir:
                        continue
                    seen_edge_dir.add(key)
                    v = Vertex(
                        realm=realm,
                        id=str(r["v_id"]),
                        space=r.get("v_space") or "default",
                        fqid=r["v_fqid"],
                        payload=_parse_payload(r["v_payload"]),
                        created_at=r["v_created_at"],
                        updated_at=r["v_updated_at"],
                        table_name=nbr_table,
                        embedding=_parse_embedding_text(r.get("v_embedding_text")),
                        uuid=str(r["v_uuid_text"]) if r.get("v_uuid_text") else None,
                        signals=decode_signals(r["v_signals"]) if v_has_sig else None,
                        _client=self,
                    )
                    e = Edge(
                        realm=realm,
                        id=str(r["e_id"]),
                        space=r.get("e_space") or "default",
                        fqid=r["e_fqid"],
                        from_id=str(r["e_from"]),
                        to_id=str(r["e_to"]),
                        relation_type=r["e_rel"],
                        payload=_parse_payload(r["e_payload"]),
                        created_at=r["e_created_at"],
                        updated_at=r["e_updated_at"],
                        table_name=edge_table,
                        uuid=str(r["e_uuid_text"]) if r.get("e_uuid_text") else None,
                        signals=decode_signals(r["e_signals"]) if e_has_sig else None,
                        _client=self,
                    )
                    results.append((v, e))
        return results

    # ---------------------------------------------- atomic SQL signal updates

    async def _atomic_apply_signal_single(
        self,
        conn,
        table_name: str,
        realm: str,
        record_id: int,
        signal_name: str,
        *,
        delta_direct: float,
        delta_propagated: float,
        ts_now: datetime,
        half_life_seconds: Optional[float],
        squash: str,
    ) -> Optional[Dict[str, Any]]:
        """Atomically decay and add deltas to a single vertex or edge row."""
        table_ref = self._get_table_ref(table_name, realm)
        expr = sql_atomic_signal_jsonb_expr(
            "signals",
            ":sig_name",
            "CAST(:delta_direct AS double precision)",
            "CAST(:delta_prop AS double precision)",
            ":now_ts",
            ":now_iso",
            ":half_life",
            ":squash",
        )
        sql = f"""
        UPDATE {table_ref}
        SET signals = {expr},
            updated_at = CAST(:now_ts AS timestamptz)
        WHERE realm = :realm AND id = :rid
        RETURNING signals
        """
        row = await self._sig_fetchrow(
            conn,
            sql,
            {
                "realm": realm,
                "rid": record_id,
                "sig_name": signal_name,
                "delta_direct": float(delta_direct),
                "delta_prop": float(delta_propagated),
                "now_ts": ts_now,
                "now_iso": ts_now.isoformat(),
                "half_life": half_life_seconds,
                "squash": squash,
            },
        )
        if not row:
            return None
        return decode_signals(row["signals"]) or {}

    async def _atomic_apply_propagated_batch(
        self,
        conn,
        realm: str,
        deltas_by_target: Dict[Tuple[str, int], float],
        signal_name: str,
        *,
        ts_now: datetime,
        half_life_seconds: Optional[float],
        squash: str,
    ) -> int:
        """Atomically add propagated_z deltas to many rows in deadlock-safe sorted order."""
        if not deltas_by_target:
            return 0
        by_table: Dict[str, List[Tuple[int, float]]] = {}
        for (tbl, rid), delta in deltas_by_target.items():
            if delta == 0.0:
                continue
            by_table.setdefault(tbl, []).append((rid, float(delta)))

        total_updated = 0
        for tbl in sorted(by_table.keys()):
            if not await self._table_has_signals(conn, tbl, realm):
                continue
            pairs = sorted(by_table[tbl], key=lambda pair: pair[0])
            ids = [p[0] for p in pairs]
            deltas = [p[1] for p in pairs]
            table_ref = self._get_table_ref(tbl, realm)

            # Lock rows in ascending id order first to prevent deadlocks under concurrent ripples.
            await self._sig_fetch(
                conn,
                f"SELECT id FROM {table_ref} WHERE realm = :realm AND id = ANY(CAST(:ids AS bigint[])) ORDER BY id FOR UPDATE",
                {"realm": realm, "ids": ids},
            )

            expr = sql_atomic_signal_jsonb_expr(
                "t.signals",
                ":sig_name",
                "0.0::double precision",
                "d.delta",
                ":now_ts",
                ":now_iso",
                ":half_life",
                ":squash",
            )
            sql = f"""
            UPDATE {table_ref} t
            SET signals = {expr},
                updated_at = CAST(:now_ts AS timestamptz)
            FROM (
                SELECT unnest(CAST(:ids AS bigint[])) AS id,
                       unnest(CAST(:deltas AS double precision[])) AS delta
            ) d
            WHERE t.realm = :realm AND t.id = d.id
            RETURNING t.id
            """
            rows = await self._sig_fetch(
                conn,
                sql,
                {
                    "realm": realm,
                    "ids": ids,
                    "deltas": deltas,
                    "sig_name": signal_name,
                    "now_ts": ts_now,
                    "now_iso": ts_now.isoformat(),
                    "half_life": half_life_seconds,
                    "squash": squash,
                },
            )
            total_updated += len(rows)
        return total_updated

    # ---------------------------------------------- wave propagation mechanics

    async def _compute_vertex_wave(
        self,
        conn,
        realm: str,
        origin_vertex: Vertex,
        initial_impulse: float,
        policy: RipplePolicy,
        *,
        ts_now: datetime,
        edge_tables_override: Optional[Sequence[str]] = None,
        direction_override: Optional[str] = None,
        forbidden_origins: Optional[Set[Tuple[str, int]]] = None,
        space: Optional[str] = None,
        collect_vertices: bool = False,
    ) -> Tuple[
        Dict[Tuple[str, int], float],
        Dict[Tuple[str, int], float],
        int,
        bool,
        Dict[Tuple[str, int], Vertex],
    ]:
        """Compute vertex wave attenuation from *origin_vertex*.

        Returns ``(vertex_impulses, incident_edge_impulses, max_hop_reached, truncated, vertex_map)``.
        Guarantees zero self-echo back to *origin_vertex* (or any node in *forbidden_origins*).
        """
        origin_key = (origin_vertex.table_name, _parse_int_id(origin_vertex.id))
        forbidden: Set[Tuple[str, int]] = {origin_key}
        if forbidden_origins:
            forbidden |= forbidden_origins

        if (
            policy.max_hops <= 0
            or policy.max_targets <= 0
            or abs(initial_impulse) < policy.min_magnitude
        ):
            return {}, {}, 0, False, {}

        eff_edge_tables = edge_tables_override if edge_tables_override is not None else policy.edge_tables
        eff_direction = direction_override if direction_override is not None else policy.direction
        eff_space = _resolve_ripple_space(policy, origin_vertex.space, space)
        need_emb = bool(policy.use_embedding_similarity or policy.metric_fn is not None)

        neighbor_cache: Dict[Tuple[str, int], List[Tuple[Vertex, Edge]]] = {}
        vertex_cache: Dict[Tuple[str, int], Vertex] = {origin_key: origin_vertex}

        async def _get_nbrs(tbl: str, vid: int) -> List[Tuple[Vertex, Edge]]:
            k = (tbl, vid)
            if k not in neighbor_cache:
                nbrs = await self._fetch_signal_neighbors(
                    conn,
                    realm,
                    tbl,
                    vid,
                    edge_tables=eff_edge_tables,
                    direction=eff_direction,
                    need_embedding=need_emb,
                    space=eff_space,
                )
                neighbor_cache[k] = nbrs
                for nv, _ in nbrs:
                    vertex_cache[(nv.table_name, _parse_int_id(nv.id))] = nv
            return neighbor_cache[k]

        vertex_impulses: Dict[Tuple[str, int], float] = {}
        edge_impulses: Dict[Tuple[str, int], float] = {}
        max_hop_reached = 0
        truncated = False

        if policy.path_aggregation == "max":
            # Strongest-path wave front (Dijkstra-style by largest |impulse|).
            # Counter breaks ties cleanly without comparing tuples of Vertex.
            counter = 0
            heap: List[Tuple[float, int, int, Tuple[str, int], float]] = [
                (-abs(initial_impulse), 0, counter, origin_key, float(initial_impulse))
            ]
            while heap:
                neg_mag, hop, _, cur_key, cur_imp = heapq.heappop(heap)
                if cur_key != origin_key:
                    best_cur = vertex_impulses.get(cur_key)
                    if best_cur is None or abs(cur_imp) < abs(best_cur):
                        continue
                if hop >= policy.max_hops:
                    continue

                cur_vertex = vertex_cache[cur_key]
                nbrs = await _get_nbrs(cur_key[0], cur_key[1])
                src_deg = len(nbrs)
                next_hop = hop + 1

                for nbr_v, edge in nbrs:
                    nbr_key = (nbr_v.table_name, _parse_int_id(nbr_v.id))
                    if nbr_key in forbidden:
                        continue
                    att = compute_step_attenuation(
                        cur_vertex,
                        edge,
                        nbr_v,
                        next_hop,
                        policy,
                        now=ts_now,
                        src_degree=src_deg,
                    )
                    next_imp = cur_imp * att
                    if abs(next_imp) < policy.min_magnitude:
                        continue

                    if policy.propagate_to_incident_edges and edge.table_name:
                        ekey = (edge.table_name, _parse_int_id(edge.id))
                        prev_e = edge_impulses.get(ekey)
                        if prev_e is None or abs(next_imp) > abs(prev_e):
                            edge_impulses[ekey] = next_imp

                    prev = vertex_impulses.get(nbr_key)
                    if prev is None or abs(next_imp) > abs(prev):
                        if prev is None and len(vertex_impulses) >= policy.max_targets:
                            truncated = True
                            continue
                        vertex_impulses[nbr_key] = next_imp
                        if next_hop > max_hop_reached:
                            max_hop_reached = next_hop
                        if next_hop < policy.max_hops:
                            counter += 1
                            heapq.heappush(
                                heap, (-abs(next_imp), next_hop, counter, nbr_key, next_imp)
                            )
        else:
            # "sum": damped multi-path diffusion over simple paths up to max_hops.
            # Track path_visited per branch so cycles and self-echo cannot occur.
            queue: List[Tuple[int, Tuple[str, int], float, frozenset]] = [
                (0, origin_key, float(initial_impulse), frozenset(forbidden))
            ]
            while queue:
                hop, cur_key, cur_imp, path_seen = queue.pop(0)
                if hop >= policy.max_hops:
                    continue
                cur_vertex = vertex_cache[cur_key]
                nbrs = await _get_nbrs(cur_key[0], cur_key[1])
                src_deg = len(nbrs)
                next_hop = hop + 1

                for nbr_v, edge in nbrs:
                    nbr_key = (nbr_v.table_name, _parse_int_id(nbr_v.id))
                    if nbr_key in path_seen:
                        continue
                    att = compute_step_attenuation(
                        cur_vertex,
                        edge,
                        nbr_v,
                        next_hop,
                        policy,
                        now=ts_now,
                        src_degree=src_deg,
                    )
                    next_imp = cur_imp * att
                    if abs(next_imp) < policy.min_magnitude:
                        continue

                    if nbr_key not in vertex_impulses and len(vertex_impulses) >= policy.max_targets:
                        truncated = True
                        continue

                    vertex_impulses[nbr_key] = vertex_impulses.get(nbr_key, 0.0) + next_imp
                    if policy.propagate_to_incident_edges and edge.table_name:
                        ekey = (edge.table_name, _parse_int_id(edge.id))
                        edge_impulses[ekey] = edge_impulses.get(ekey, 0.0) + next_imp
                    if next_hop > max_hop_reached:
                        max_hop_reached = next_hop
                    if next_hop < policy.max_hops:
                        queue.append((next_hop, nbr_key, next_imp, path_seen | {nbr_key}))

        reached_vertices = (
            {k: vertex_cache[k] for k in vertex_impulses if k in vertex_cache}
            if collect_vertices
            else {}
        )
        return vertex_impulses, edge_impulses, max_hop_reached, truncated, reached_vertices

    # ---------------------------------------------------- vertex signal writes

    async def emit_vertex_signal(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        signal_name: str,
        delta: float,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Emit an additive signal impulse on a vertex and ripple it across connected nodes."""
        self._validate_identifier(table_name)
        validate_signal_name(signal_name)
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
            raise ValueError(f"delta must be a finite number, got {delta!r}.")
        vid_int = _parse_int_id(vertex_id)
        ts_now = utc_now(now)

        async def _op(conn):
            await self._require_signals_column(conn, table_name, realm)
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                policy=policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            need_emb = bool(eff_spec.policy.use_embedding_similarity or eff_spec.policy.metric_fn is not None)
            origin = await self._fetch_vertex_for_signal(
                conn, table_name, realm, vid_int, need_embedding=need_emb
            )
            if origin is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )

            updated_signals = await self._atomic_apply_signal_single(
                conn,
                table_name,
                realm,
                vid_int,
                signal_name,
                delta_direct=float(delta),
                delta_propagated=0.0,
                ts_now=ts_now,
                half_life_seconds=eff_spec.half_life_seconds,
                squash=eff_spec.squash,
            )
            origin.signals = updated_signals
            origin_reading = evaluate_signal_channel(
                updated_signals,
                signal_name,
                now=ts_now,
                squash=eff_spec.squash,
                half_life_seconds=eff_spec.half_life_seconds,
            )

            nodes_updated = 0
            edges_updated = 0
            max_hop_reached = 0
            truncated = False

            if propagate and abs(delta) > 0.0:
                v_imp, e_imp, max_hop_reached, truncated, _ = await self._compute_vertex_wave(
                    conn,
                    realm,
                    origin,
                    float(delta),
                    eff_spec.policy,
                    ts_now=ts_now,
                    space=space,
                )
                nodes_updated = await self._atomic_apply_propagated_batch(
                    conn,
                    realm,
                    v_imp,
                    signal_name,
                    ts_now=ts_now,
                    half_life_seconds=eff_spec.half_life_seconds,
                    squash=eff_spec.squash,
                )
                if e_imp:
                    edges_updated = await self._atomic_apply_propagated_batch(
                        conn,
                        realm,
                        e_imp,
                        signal_name,
                        ts_now=ts_now,
                        half_life_seconds=eff_spec.half_life_seconds,
                        squash=eff_spec.squash,
                    )

            return RippleReceipt(
                origin_kind="vertex",
                origin_table=table_name,
                origin_id=str(vid_int),
                signal_name=signal_name,
                delta_z=float(delta),
                origin_reading=origin_reading,
                nodes_updated=nodes_updated,
                edges_updated=edges_updated,
                edges_materialized=0,
                max_hop_reached=max_hop_reached,
                truncated=truncated,
                propagated=bool(propagate),
            )

        return await self._run_in_tx(_op, user_id, op="emit_vertex_signal", realm=realm)

    async def set_vertex_signal(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        signal_name: str,
        target: float,
        *,
        target_is_latent: bool = False,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Set a vertex's direct signal to *target* and ripple the exact delta."""
        self._validate_identifier(table_name)
        validate_signal_name(signal_name)
        vid_int = _parse_int_id(vertex_id)
        ts_now = utc_now(now)

        async def _op(conn):
            await self._require_signals_column(conn, table_name, realm)
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                policy=policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            need_emb = bool(eff_spec.policy.use_embedding_similarity or eff_spec.policy.metric_fn is not None)
            origin = await self._fetch_vertex_for_signal(
                conn, table_name, realm, vid_int, for_update=True, need_embedding=need_emb
            )
            if origin is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )

            cur = evaluate_signal_channel(
                origin.signals,
                signal_name,
                now=ts_now,
                squash=eff_spec.squash,
                half_life_seconds=eff_spec.half_life_seconds,
            )
            target_z = (
                float(target)
                if target_is_latent
                else inverse_squash(target, eff_spec.squash)
            )
            delta_z = target_z - cur.direct_z

            updated_signals = await self._atomic_apply_signal_single(
                conn,
                table_name,
                realm,
                vid_int,
                signal_name,
                delta_direct=delta_z,
                delta_propagated=0.0,
                ts_now=ts_now,
                half_life_seconds=eff_spec.half_life_seconds,
                squash=eff_spec.squash,
            )
            origin.signals = updated_signals
            origin_reading = evaluate_signal_channel(
                updated_signals,
                signal_name,
                now=ts_now,
                squash=eff_spec.squash,
                half_life_seconds=eff_spec.half_life_seconds,
            )

            nodes_updated = 0
            edges_updated = 0
            max_hop_reached = 0
            truncated = False

            if propagate and abs(delta_z) > 0.0:
                v_imp, e_imp, max_hop_reached, truncated, _ = await self._compute_vertex_wave(
                    conn,
                    realm,
                    origin,
                    delta_z,
                    eff_spec.policy,
                    ts_now=ts_now,
                    space=space,
                )
                nodes_updated = await self._atomic_apply_propagated_batch(
                    conn,
                    realm,
                    v_imp,
                    signal_name,
                    ts_now=ts_now,
                    half_life_seconds=eff_spec.half_life_seconds,
                    squash=eff_spec.squash,
                )
                if e_imp:
                    edges_updated = await self._atomic_apply_propagated_batch(
                        conn,
                        realm,
                        e_imp,
                        signal_name,
                        ts_now=ts_now,
                        half_life_seconds=eff_spec.half_life_seconds,
                        squash=eff_spec.squash,
                    )

            return RippleReceipt(
                origin_kind="vertex",
                origin_table=table_name,
                origin_id=str(vid_int),
                signal_name=signal_name,
                delta_z=delta_z,
                origin_reading=origin_reading,
                nodes_updated=nodes_updated,
                edges_updated=edges_updated,
                edges_materialized=0,
                max_hop_reached=max_hop_reached,
                truncated=truncated,
                propagated=bool(propagate),
            )

        return await self._run_in_tx(_op, user_id, op="set_vertex_signal", realm=realm)

    async def clear_vertex_signal(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        space: Optional[str] = None,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Retract a vertex's direct signal to 0.0 and ripple the exact negative delta."""
        return await self.set_vertex_signal(
            table_name,
            realm,
            vertex_id,
            signal_name,
            0.0,
            target_is_latent=True,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            space=space,
            user_id=user_id,
            now=now,
        )

    # ------------------------------------------------------ edge signal writes

    async def _discover_bridge_tables(
        self,
        conn,
        realm: str,
        edge_table: str,
        from_table: str,
        to_table: str,
        bridge_edge_tables: Optional[Sequence[str]],
    ) -> Tuple[List[str], List[str]]:
        """Split bridge tables into (from_side_bridges, to_side_bridges).

        A ``from_side`` bridge links ``from_table <-> from_table`` (e.g. ``User <-> User``).
        A ``to_side`` bridge links ``to_table <-> to_table`` (e.g. ``Movie <-> Movie``).
        """
        from_bridges: List[str] = []
        to_bridges: List[str] = []

        if bridge_edge_tables is not None:
            candidates = list(bridge_edge_tables)
        else:
            seen: Set[str] = set()
            candidates = []
            for vt in (from_table, to_table):
                for et, ft, tt in await self._discover_incident_edge_tables(conn, vt, realm):
                    if et == edge_table or et in seen:
                        continue
                    if ft == tt and ft in (from_table, to_table):
                        seen.add(et)
                        candidates.append(et)

        for et in candidates:
            self._validate_identifier(et)
            schema = await self._sig_get_edge_schema(conn, et, realm)
            ft, tt = schema["from_id"], schema["to_id"]
            if ft == from_table and tt == from_table:
                from_bridges.append(et)
            if ft == to_table and tt == to_table and to_table != from_table:
                to_bridges.append(et)
        return from_bridges, to_bridges

    async def _apply_edge_to_edge_ripple(
        self,
        conn,
        realm: str,
        edge_table: str,
        origin_edge: Edge,
        delta_z: float,
        eff_spec: SignalSpec,
        *,
        ts_now: datetime,
    ) -> Tuple[int, int, int, bool]:
        """Propagate an edge signal delta to neighboring edges across bridge tables."""
        policy = eff_spec.policy
        if policy.max_hops <= 0 or policy.max_targets <= 0 or abs(delta_z) < policy.min_magnitude:
            return 0, 0, 0, False

        schema = await self._sig_get_edge_schema(conn, edge_table, realm)
        from_table = schema["from_id"]
        to_table = schema["to_id"]
        from_bridges, to_bridges = await self._discover_bridge_tables(
            conn, realm, edge_table, from_table, to_table, policy.bridge_edge_tables
        )
        if not from_bridges and not to_bridges:
            return 0, 0, 0, False

        need_emb = bool(policy.use_embedding_similarity or policy.metric_fn is not None)
        origin_from_int = _parse_int_id(origin_edge.from_id)
        origin_to_int = _parse_int_id(origin_edge.to_id)
        origin_eid_int = _parse_int_id(origin_edge.id)
        eff_space = _resolve_ripple_space(policy, origin_edge.space)
        wave_space_arg = eff_space if eff_space is not None else "__all__"

        # Target endpoint pairs: (target_from_id, target_to_id) -> impulse
        target_pairs: Dict[Tuple[int, int], float] = {}
        max_hop = 0
        truncated = False

        if from_bridges:
            origin_from_v = await self._fetch_vertex_for_signal(
                conn, from_table, realm, origin_from_int, need_embedding=need_emb
            )
            if origin_from_v is not None:
                from_imp, _, mh, trunc, _ = await self._compute_vertex_wave(
                    conn,
                    realm,
                    origin_from_v,
                    delta_z,
                    policy,
                    ts_now=ts_now,
                    edge_tables_override=from_bridges,
                    space=wave_space_arg,
                )
                max_hop = max(max_hop, mh)
                truncated = truncated or trunc
                for (vt, vid), imp in from_imp.items():
                    if vt == from_table and vid != origin_from_int:
                        pair = (vid, origin_to_int)
                        if policy.path_aggregation == "sum":
                            target_pairs[pair] = target_pairs.get(pair, 0.0) + imp
                        else:
                            prev = target_pairs.get(pair)
                            if prev is None or abs(imp) > abs(prev):
                                target_pairs[pair] = imp

        if to_bridges:
            origin_to_v = await self._fetch_vertex_for_signal(
                conn, to_table, realm, origin_to_int, need_embedding=need_emb
            )
            if origin_to_v is not None:
                to_imp, _, mh, trunc, _ = await self._compute_vertex_wave(
                    conn,
                    realm,
                    origin_to_v,
                    delta_z,
                    policy,
                    ts_now=ts_now,
                    edge_tables_override=to_bridges,
                    space=wave_space_arg,
                )
                max_hop = max(max_hop, mh)
                truncated = truncated or trunc
                for (vt, vid), imp in to_imp.items():
                    if vt == to_table and vid != origin_to_int:
                        pair = (origin_from_int, vid)
                        if policy.path_aggregation == "sum":
                            target_pairs[pair] = target_pairs.get(pair, 0.0) + imp
                        else:
                            prev = target_pairs.get(pair)
                            if prev is None or abs(imp) > abs(prev):
                                target_pairs[pair] = imp

        if not target_pairs:
            return 0, 0, max_hop, truncated

        # Enforce max_targets ordered by strongest |impulse|
        ordered_pairs = sorted(target_pairs.items(), key=lambda kv: -abs(kv[1]))
        if len(ordered_pairs) > policy.max_targets:
            ordered_pairs = ordered_pairs[: policy.max_targets]
            truncated = True

        # Find existing edges in edge_table matching these (from_id, to_id) pairs.
        edge_ref = self._get_table_ref(edge_table, realm)
        from_ids = [p[0][0] for p in ordered_pairs]
        to_ids = [p[0][1] for p in ordered_pairs]
        ex_params: Dict[str, Any] = {
            "realm": realm,
            "origin_eid": origin_eid_int,
            "from_ids": from_ids,
            "to_ids": to_ids,
        }
        ex_space_clause = ""
        if eff_space is not None:
            ex_space_clause = " AND e.space = :space"
            ex_params["space"] = eff_space
        existing_rows = await self._sig_fetch(
            conn,
            f"""
            SELECT e.id, e.from_id, e.to_id
            FROM {edge_ref} e
            JOIN (
                SELECT unnest(CAST(:from_ids AS bigint[])) AS f_id,
                       unnest(CAST(:to_ids AS bigint[])) AS t_id
            ) p ON e.from_id = p.f_id AND e.to_id = p.t_id
            WHERE e.realm = :realm{ex_space_clause} AND e.id <> :origin_eid
            """,
            ex_params,
        )

        existing_by_pair: Dict[Tuple[int, int], List[int]] = {}
        for r in existing_rows:
            existing_by_pair.setdefault((int(r["from_id"]), int(r["to_id"])), []).append(int(r["id"]))

        existing_deltas: Dict[Tuple[str, int], float] = {}
        missing_to_create: List[Tuple[int, int, float]] = []

        for (fid, tid), imp in ordered_pairs:
            eids = existing_by_pair.get((fid, tid))
            if eids:
                for eid in eids:
                    existing_deltas[(edge_table, eid)] = existing_deltas.get((edge_table, eid), 0.0) + imp
            elif policy.materialize_edges:
                missing_to_create.append((fid, tid, imp))

        edges_updated = await self._atomic_apply_propagated_batch(
            conn,
            realm,
            existing_deltas,
            eff_spec.name,
            ts_now=ts_now,
            half_life_seconds=eff_spec.half_life_seconds,
            squash=eff_spec.squash,
        )

        edges_materialized = 0
        if missing_to_create:
            eff_space = origin_edge.space or "default"
            for fid, tid, imp in missing_to_create:
                init_signals = {
                    eff_spec.name: {
                        "direct_z": 0.0,
                        "propagated_z": float(imp),
                        "updated_at": ts_now.isoformat(),
                        "half_life_seconds": eff_spec.half_life_seconds,
                        "squash": eff_spec.squash,
                    }
                }
                await self._sig_execute(
                    conn,
                    f"""
                    INSERT INTO {edge_ref} (
                        realm, space, from_id, to_id, relation_type, payload, signals, created_at, updated_at
                    )
                    VALUES (
                        :realm, :space, :from_id, :to_id, :rel_type, '{{}}'::jsonb,
                        CAST(:signals AS jsonb), CAST(:now_ts AS timestamptz), CAST(:now_ts AS timestamptz)
                    )
                    """,
                    {
                        "realm": realm,
                        "space": eff_space,
                        "from_id": fid,
                        "to_id": tid,
                        "rel_type": origin_edge.relation_type,
                        "signals": json.dumps(init_signals),
                        "now_ts": ts_now,
                    },
                )
                edges_materialized += 1

        return edges_updated, edges_materialized, max_hop, truncated

    async def emit_edge_signal(
        self,
        edge_table: str,
        realm: str,
        edge_id: Union[str, int],
        signal_name: str,
        delta: float,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Emit an additive signal impulse on an edge and ripple it to related edges."""
        self._validate_identifier(edge_table)
        validate_signal_name(signal_name)
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
            raise ValueError(f"delta must be a finite number, got {delta!r}.")
        eid_int = _parse_int_id(edge_id)
        ts_now = utc_now(now)

        async def _op(conn):
            await self._require_signals_column(conn, edge_table, realm)
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                policy=policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            origin_edge = await self._fetch_edge_for_signal(conn, edge_table, realm, eid_int)
            if origin_edge is None:
                raise EdgeNotFoundError(
                    f"Edge '{edge_id}' not found in table '{edge_table}', realm '{realm}'."
                )

            updated_signals = await self._atomic_apply_signal_single(
                conn,
                edge_table,
                realm,
                eid_int,
                signal_name,
                delta_direct=float(delta),
                delta_propagated=0.0,
                ts_now=ts_now,
                half_life_seconds=eff_spec.half_life_seconds,
                squash=eff_spec.squash,
            )
            origin_edge.signals = updated_signals
            origin_reading = evaluate_signal_channel(
                updated_signals,
                signal_name,
                now=ts_now,
                squash=eff_spec.squash,
                half_life_seconds=eff_spec.half_life_seconds,
            )

            edges_updated = 0
            edges_materialized = 0
            max_hop = 0
            truncated = False
            if propagate and abs(delta) > 0.0:
                (
                    edges_updated,
                    edges_materialized,
                    max_hop,
                    truncated,
                ) = await self._apply_edge_to_edge_ripple(
                    conn,
                    realm,
                    edge_table,
                    origin_edge,
                    float(delta),
                    eff_spec,
                    ts_now=ts_now,
                )

            return RippleReceipt(
                origin_kind="edge",
                origin_table=edge_table,
                origin_id=str(eid_int),
                signal_name=signal_name,
                delta_z=float(delta),
                origin_reading=origin_reading,
                nodes_updated=0,
                edges_updated=edges_updated,
                edges_materialized=edges_materialized,
                max_hop_reached=max_hop,
                truncated=truncated,
                propagated=bool(propagate),
            )

        return await self._run_in_tx(_op, user_id, op="emit_edge_signal", realm=realm)

    async def set_edge_signal(
        self,
        edge_table: str,
        realm: str,
        edge_id: Union[str, int],
        signal_name: str,
        target: float,
        *,
        target_is_latent: bool = False,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Set an edge's direct signal to *target* and ripple the exact correction delta."""
        self._validate_identifier(edge_table)
        validate_signal_name(signal_name)
        eid_int = _parse_int_id(edge_id)
        ts_now = utc_now(now)

        async def _op(conn):
            await self._require_signals_column(conn, edge_table, realm)
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                policy=policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            origin_edge = await self._fetch_edge_for_signal(
                conn, edge_table, realm, eid_int, for_update=True
            )
            if origin_edge is None:
                raise EdgeNotFoundError(
                    f"Edge '{edge_id}' not found in table '{edge_table}', realm '{realm}'."
                )

            cur = evaluate_signal_channel(
                origin_edge.signals,
                signal_name,
                now=ts_now,
                squash=eff_spec.squash,
                half_life_seconds=eff_spec.half_life_seconds,
            )
            target_z = (
                float(target)
                if target_is_latent
                else inverse_squash(target, eff_spec.squash)
            )
            delta_z = target_z - cur.direct_z

            updated_signals = await self._atomic_apply_signal_single(
                conn,
                edge_table,
                realm,
                eid_int,
                signal_name,
                delta_direct=delta_z,
                delta_propagated=0.0,
                ts_now=ts_now,
                half_life_seconds=eff_spec.half_life_seconds,
                squash=eff_spec.squash,
            )
            origin_edge.signals = updated_signals
            origin_reading = evaluate_signal_channel(
                updated_signals,
                signal_name,
                now=ts_now,
                squash=eff_spec.squash,
                half_life_seconds=eff_spec.half_life_seconds,
            )

            edges_updated = 0
            edges_materialized = 0
            max_hop = 0
            truncated = False
            if propagate and abs(delta_z) > 0.0:
                (
                    edges_updated,
                    edges_materialized,
                    max_hop,
                    truncated,
                ) = await self._apply_edge_to_edge_ripple(
                    conn,
                    realm,
                    edge_table,
                    origin_edge,
                    delta_z,
                    eff_spec,
                    ts_now=ts_now,
                )

            return RippleReceipt(
                origin_kind="edge",
                origin_table=edge_table,
                origin_id=str(eid_int),
                signal_name=signal_name,
                delta_z=delta_z,
                origin_reading=origin_reading,
                nodes_updated=0,
                edges_updated=edges_updated,
                edges_materialized=edges_materialized,
                max_hop_reached=max_hop,
                truncated=truncated,
                propagated=bool(propagate),
            )

        return await self._run_in_tx(_op, user_id, op="set_edge_signal", realm=realm)

    async def clear_edge_signal(
        self,
        edge_table: str,
        realm: str,
        edge_id: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        propagate: bool = True,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> RippleReceipt:
        """Retract an edge's direct signal to 0.0 and ripple the exact negative delta."""
        return await self.set_edge_signal(
            edge_table,
            realm,
            edge_id,
            signal_name,
            0.0,
            target_is_latent=True,
            spec=spec,
            policy=policy,
            half_life_seconds=half_life_seconds,
            squash=squash,
            propagate=propagate,
            user_id=user_id,
            now=now,
        )

    # ------------------------------------ topology-change property diffusion

    async def propagate_vertex_signals(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        *,
        signal_names: Optional[Sequence[str]] = None,
        policy: Optional[RipplePolicy] = None,
        space: Optional[str] = None,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[RippleReceipt]:
        """Push a vertex's existing decayed direct signals outward through the current graph."""
        self._validate_identifier(table_name)
        vid_int = _parse_int_id(vertex_id)
        ts_now = utc_now(now)

        async def _op(conn):
            await self._require_signals_column(conn, table_name, realm)
            origin = await self._fetch_vertex_for_signal(
                conn, table_name, realm, vid_int, need_embedding=True
            )
            if origin is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )
            channels = (
                list(signal_names)
                if signal_names is not None
                else list((origin.signals or {}).keys())
            )
            receipts: List[RippleReceipt] = []
            for sname in channels:
                eff_spec = await self._resolve_signal_spec(
                    conn, realm, sname, policy=policy
                )
                reading = evaluate_signal_channel(
                    origin.signals,
                    sname,
                    now=ts_now,
                    squash=eff_spec.squash,
                    half_life_seconds=eff_spec.half_life_seconds,
                )
                if abs(reading.direct_z) < eff_spec.policy.min_magnitude:
                    continue
                v_imp, e_imp, max_hop, trunc, _ = await self._compute_vertex_wave(
                    conn,
                    realm,
                    origin,
                    reading.direct_z,
                    eff_spec.policy,
                    ts_now=ts_now,
                    space=space,
                )
                nodes_updated = await self._atomic_apply_propagated_batch(
                    conn,
                    realm,
                    v_imp,
                    sname,
                    ts_now=ts_now,
                    half_life_seconds=eff_spec.half_life_seconds,
                    squash=eff_spec.squash,
                )
                edges_updated = 0
                if e_imp:
                    edges_updated = await self._atomic_apply_propagated_batch(
                        conn,
                        realm,
                        e_imp,
                        sname,
                        ts_now=ts_now,
                        half_life_seconds=eff_spec.half_life_seconds,
                        squash=eff_spec.squash,
                    )
                receipts.append(
                    RippleReceipt(
                        origin_kind="vertex",
                        origin_table=table_name,
                        origin_id=str(vid_int),
                        signal_name=sname,
                        delta_z=reading.direct_z,
                        origin_reading=reading,
                        nodes_updated=nodes_updated,
                        edges_updated=edges_updated,
                        max_hop_reached=max_hop,
                        truncated=trunc,
                        propagated=True,
                    )
                )
            return receipts

        return await self._run_in_tx(_op, user_id, op="propagate_vertex_signals", realm=realm)

    async def _propagate_across_edge_on_conn(
        self,
        conn,
        edge_table: str,
        realm: str,
        edge: Edge,
        *,
        signal_names: Optional[Sequence[str]] = None,
        policy: Optional[RipplePolicy] = None,
        direction: Optional[str] = None,
        ts_now: datetime,
    ) -> List[RippleReceipt]:
        """Push existing direct vertex signals across a specific connecting *edge*."""
        schema = await self._sig_get_edge_schema(conn, edge_table, realm)
        from_table = schema["from_id"]
        to_table = schema["to_id"]
        from_id_int = _parse_int_id(edge.from_id)
        to_id_int = _parse_int_id(edge.to_id)

        v_from = await self._fetch_vertex_for_signal(
            conn, from_table, realm, from_id_int, need_embedding=True
        )
        v_to = await self._fetch_vertex_for_signal(
            conn, to_table, realm, to_id_int, need_embedding=True
        )
        if v_from is None or v_to is None:
            return []

        eff_dir = direction if direction is not None else (policy.direction if policy else "both")
        pairs: List[Tuple[Vertex, Vertex]] = []
        if eff_dir in ("out", "both"):
            pairs.append((v_from, v_to))
        if eff_dir in ("in", "both") and (from_table, from_id_int) != (to_table, to_id_int):
            pairs.append((v_to, v_from))

        receipts: List[RippleReceipt] = []
        for src_v, dst_v in pairs:
            if not src_v.signals:
                continue
            src_key = (src_v.table_name, _parse_int_id(src_v.id))
            dst_key = (dst_v.table_name, _parse_int_id(dst_v.id))
            channels = (
                list(signal_names)
                if signal_names is not None
                else list(src_v.signals.keys())
            )
            for sname in channels:
                eff_spec = await self._resolve_signal_spec(conn, realm, sname, policy=policy)
                eff_pol = eff_spec.policy
                if eff_pol.max_hops <= 0 or eff_pol.max_targets <= 0:
                    continue
                eff_space = _resolve_ripple_space(eff_pol, edge.space)
                if eff_space is not None and (
                    (src_v.space or "default") != eff_space
                    or (dst_v.space or "default") != eff_space
                ):
                    continue
                reading = evaluate_signal_channel(
                    src_v.signals,
                    sname,
                    now=ts_now,
                    squash=eff_spec.squash,
                    half_life_seconds=eff_spec.half_life_seconds,
                )
                if abs(reading.direct_z) < eff_pol.min_magnitude:
                    continue

                src_deg = 1
                if eff_pol.degree_damping:
                    nbrs = await self._fetch_signal_neighbors(
                        conn,
                        realm,
                        src_v.table_name,
                        _parse_int_id(src_v.id),
                        edge_tables=eff_pol.edge_tables,
                        direction=eff_pol.direction,
                        space=eff_space,
                    )
                    src_deg = max(1, len(nbrs))

                att = compute_step_attenuation(
                    src_v, edge, dst_v, 1, eff_pol, now=ts_now, src_degree=src_deg
                )
                first_imp = reading.direct_z * att
                if abs(first_imp) < eff_pol.min_magnitude:
                    continue

                targets: Dict[Tuple[str, int], float] = {dst_key: first_imp}
                max_hop = 1
                trunc = False

                if eff_pol.max_hops > 1 and eff_pol.max_targets > 1:
                    rem_policy = RipplePolicy(
                        max_hops=eff_pol.max_hops - 1,
                        max_targets=eff_pol.max_targets - 1,
                        min_magnitude=eff_pol.min_magnitude,
                        hop_decay=eff_pol.hop_decay,
                        edge_signal=eff_pol.edge_signal,
                        weight_key=eff_pol.weight_key,
                        use_embedding_similarity=eff_pol.use_embedding_similarity,
                        degree_damping=eff_pol.degree_damping,
                        allow_sign_inversion=eff_pol.allow_sign_inversion,
                        path_aggregation=eff_pol.path_aggregation,
                        direction=eff_pol.direction,
                        scope=eff_pol.scope,
                        edge_tables=eff_pol.edge_tables,
                        metric_fn=eff_pol.metric_fn,
                    )
                    extra, _, extra_mh, trunc, _ = await self._compute_vertex_wave(
                        conn,
                        realm,
                        dst_v,
                        first_imp,
                        rem_policy,
                        ts_now=ts_now,
                        forbidden_origins={src_key, dst_key},
                        space=eff_space if eff_space is not None else "__all__",
                    )
                    for k, val in extra.items():
                        if eff_pol.path_aggregation == "sum":
                            targets[k] = targets.get(k, 0.0) + val
                        else:
                            prev = targets.get(k)
                            if prev is None or abs(val) > abs(prev):
                                targets[k] = val
                    if extra_mh > 0:
                        max_hop = 1 + extra_mh

                nodes_updated = await self._atomic_apply_propagated_batch(
                    conn,
                    realm,
                    targets,
                    sname,
                    ts_now=ts_now,
                    half_life_seconds=eff_spec.half_life_seconds,
                    squash=eff_spec.squash,
                )
                receipts.append(
                    RippleReceipt(
                        origin_kind="vertex",
                        origin_table=src_v.table_name,
                        origin_id=src_v.id,
                        signal_name=sname,
                        delta_z=reading.direct_z,
                        origin_reading=reading,
                        nodes_updated=nodes_updated,
                        edges_updated=0,
                        max_hop_reached=max_hop,
                        truncated=trunc,
                        propagated=True,
                    )
                )
        return receipts

    async def propagate_across_edge(
        self,
        edge_table: str,
        realm: str,
        edge_id: Union[str, int],
        *,
        signal_names: Optional[Sequence[str]] = None,
        policy: Optional[RipplePolicy] = None,
        direction: Optional[str] = None,
        user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[RippleReceipt]:
        """Push existing direct vertex signals across an edge (e.g. after linking two users)."""
        self._validate_identifier(edge_table)
        eid_int = _parse_int_id(edge_id)
        ts_now = utc_now(now)

        async def _op(conn):
            edge = await self._fetch_edge_for_signal(conn, edge_table, realm, eid_int)
            if edge is None:
                raise EdgeNotFoundError(
                    f"Edge '{edge_id}' not found in table '{edge_table}', realm '{realm}'."
                )
            return await self._propagate_across_edge_on_conn(
                conn,
                edge_table,
                realm,
                edge,
                signal_names=signal_names,
                policy=policy,
                direction=direction,
                ts_now=ts_now,
            )

        return await self._run_in_tx(_op, user_id, op="propagate_across_edge", realm=realm)

    # ---------------------------------------------- SQL decayed signal ranking

    async def get_top_vertices_by_signal(
        self,
        table_name: str,
        realm: str,
        signal_name: str,
        *,
        limit: int = 10,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        descending: bool = True,
        space: Optional[str] = None,
        spec: Optional[SignalSpec] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        include_embedding: bool = False,
        now: Optional[datetime] = None,
    ) -> List[Tuple[Vertex, float]]:
        """Rank vertices in PostgreSQL by their exact continuous-time decayed signal value."""
        self._validate_identifier(table_name)
        validate_signal_name(signal_name)
        if limit <= 0:
            return []
        ts_now = utc_now(now)
        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            await self._require_signals_column(conn, table_name, realm)
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            has_emb = (
                await self._table_has_embedding(conn, table_name, realm)
                if include_embedding
                else False
            )
            emb_col = ", CAST(t.embedding AS TEXT) AS embedding_text" if has_emb else ""
            val_expr = sql_signal_value_expr(
                "t.signals", ":sig_name", ":now_ts", ":half_life", ":squash"
            )
            where_parts = ["t.realm = :realm", "t.signals ? :sig_name"]
            params: Dict[str, Any] = {
                "realm": realm,
                "sig_name": signal_name,
                "now_ts": ts_now,
                "half_life": eff_spec.half_life_seconds,
                "squash": eff_spec.squash if (spec is not None or squash is not None) else None,
                "lim": int(limit),
            }
            if space is not None and space != "__all__":
                where_parts.append("t.space = :space")
                params["space"] = space
            if min_value is not None:
                where_parts.append(f"({val_expr}) >= CAST(:min_val AS double precision)")
                params["min_val"] = float(min_value)
            if max_value is not None:
                where_parts.append(f"({val_expr}) <= CAST(:max_val AS double precision)")
                params["max_val"] = float(max_value)

            order_dir = "DESC" if descending else "ASC"
            sql = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.payload, t.created_at, t.updated_at,
                   t.uuid::text AS uuid_text{emb_col}, t.signals AS signals,
                   ({val_expr}) AS signal_score
            FROM {table_ref} t
            WHERE {' AND '.join(where_parts)}
            ORDER BY signal_score {order_dir}, t.id ASC
            LIMIT :lim
            """
            rows = await self._sig_fetch(conn, sql, params)
            out: List[Tuple[Vertex, float]] = []
            for r in rows:
                v = Vertex(
                    realm=r["realm"],
                    id=str(r["id"]),
                    space=r.get("space") or "default",
                    fqid=r["fqid"],
                    payload=_parse_payload(r["payload"]),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    table_name=table_name,
                    embedding=_parse_embedding_text(r.get("embedding_text")),
                    uuid=str(r["uuid_text"]) if r.get("uuid_text") else None,
                    signals=decode_signals(r["signals"]),
                    _client=self,
                )
                out.append((v, float(r["signal_score"])))
            return out

        return await self._run_read(_op, op="get_top_vertices_by_signal", realm=realm)

    async def get_top_edges_by_signal(
        self,
        edge_table: str,
        realm: str,
        signal_name: str,
        *,
        limit: int = 10,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        descending: bool = True,
        from_id: Optional[Union[str, int]] = None,
        to_id: Optional[Union[str, int]] = None,
        space: Optional[str] = None,
        spec: Optional[SignalSpec] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        include_embedding: bool = False,
        now: Optional[datetime] = None,
    ) -> List[Tuple[Edge, float]]:
        """Rank edges in PostgreSQL by their exact continuous-time decayed signal value."""
        self._validate_identifier(edge_table)
        validate_signal_name(signal_name)
        if limit <= 0:
            return []
        ts_now = utc_now(now)
        table_ref = self._get_table_ref(edge_table, realm)

        async def _op(conn):
            await self._require_signals_column(conn, edge_table, realm)
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            has_emb = (
                await self._table_has_embedding(conn, edge_table, realm)
                if include_embedding
                else False
            )
            emb_col = ", CAST(t.embedding AS TEXT) AS embedding_text" if has_emb else ""
            val_expr = sql_signal_value_expr(
                "t.signals", ":sig_name", ":now_ts", ":half_life", ":squash"
            )
            where_parts = ["t.realm = :realm", "t.signals ? :sig_name"]
            params: Dict[str, Any] = {
                "realm": realm,
                "sig_name": signal_name,
                "now_ts": ts_now,
                "half_life": eff_spec.half_life_seconds,
                "squash": eff_spec.squash if (spec is not None or squash is not None) else None,
                "lim": int(limit),
            }
            if space is not None and space != "__all__":
                where_parts.append("t.space = :space")
                params["space"] = space
            if from_id is not None:
                where_parts.append("t.from_id = :from_id")
                params["from_id"] = _parse_int_id(from_id)
            if to_id is not None:
                where_parts.append("t.to_id = :to_id")
                params["to_id"] = _parse_int_id(to_id)
            if min_value is not None:
                where_parts.append(f"({val_expr}) >= CAST(:min_val AS double precision)")
                params["min_val"] = float(min_value)
            if max_value is not None:
                where_parts.append(f"({val_expr}) <= CAST(:max_val AS double precision)")
                params["max_val"] = float(max_value)

            order_dir = "DESC" if descending else "ASC"
            sql = f"""
            SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type,
                   t.payload, t.created_at, t.updated_at, t.uuid::text AS uuid_text
                   {emb_col}, t.signals AS signals,
                   ({val_expr}) AS signal_score
            FROM {table_ref} t
            WHERE {' AND '.join(where_parts)}
            ORDER BY signal_score {order_dir}, t.id ASC
            LIMIT :lim
            """
            rows = await self._sig_fetch(conn, sql, params)
            out: List[Tuple[Edge, float]] = []
            for r in rows:
                e = Edge(
                    realm=r["realm"],
                    id=str(r["id"]),
                    space=r.get("space") or "default",
                    fqid=r["fqid"],
                    from_id=str(r["from_id"]),
                    to_id=str(r["to_id"]),
                    relation_type=r["relation_type"],
                    payload=_parse_payload(r["payload"]),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    table_name=edge_table,
                    embedding=_parse_embedding_text(r.get("embedding_text")),
                    uuid=str(r["uuid_text"]) if r.get("uuid_text") else None,
                    signals=decode_signals(r["signals"]),
                    _client=self,
                )
                out.append((e, float(r["signal_score"])))
            return out

        return await self._run_read(_op, op="get_top_edges_by_signal", realm=realm)

    # ---------------------------------------- query-time vertex & edge inference

    async def infer_vertex_signal(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> InferredSignal:
        """Infer a vertex's signal on read from its direct signal plus neighborhood direct signals."""
        self._validate_identifier(table_name)
        validate_signal_name(signal_name)
        vid_int = _parse_int_id(vertex_id)
        ts_now = utc_now(now)

        async def _op(conn):
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                policy=policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            eff_pol = eff_spec.policy
            need_emb = bool(eff_pol.use_embedding_similarity or eff_pol.metric_fn is not None)
            target_v = await self._fetch_vertex_for_signal(
                conn, table_name, realm, vid_int, need_embedding=need_emb
            )
            if target_v is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )

            direct_reading = evaluate_signal_channel(
                target_v.signals,
                signal_name,
                now=ts_now,
                squash=eff_spec.squash,
                half_life_seconds=eff_spec.half_life_seconds,
            )

            # Pull from neighbors whose outgoing edges flow toward target_v.
            nbr_weights, _, _, _, nbr_vertices = await self._compute_vertex_wave(
                conn,
                realm,
                target_v,
                1.0,
                eff_pol,
                ts_now=ts_now,
                direction_override=_reverse_direction(eff_pol.direction),
                space=space,
                collect_vertices=True,
            )

            inferred_z = 0.0
            contributors = 0
            for k, att in nbr_weights.items():
                nv = nbr_vertices.get(k)
                if nv is None or not nv.signals:
                    continue
                nr = evaluate_signal_channel(
                    nv.signals,
                    signal_name,
                    now=ts_now,
                    squash=eff_spec.squash,
                    half_life_seconds=eff_spec.half_life_seconds,
                )
                if nr.direct_z != 0.0:
                    inferred_z += att * nr.direct_z
                    contributors += 1

            latent_z = direct_reading.direct_z + inferred_z
            return InferredSignal(
                signal_name=signal_name,
                value=apply_squash(latent_z, eff_spec.squash),
                latent_z=latent_z,
                direct_value=direct_reading.direct,
                direct_z=direct_reading.direct_z,
                inferred_z=inferred_z,
                contributors=contributors,
                squash=eff_spec.squash,
                as_of=ts_now,
                vertex_id=str(vid_int),
            )

        return await self._run_read(_op, op="infer_vertex_signal", realm=realm)

    async def infer_vertex_signals(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        *,
        signal_names: Optional[Sequence[str]] = None,
        policy: Optional[RipplePolicy] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, InferredSignal]:
        """Infer all (or selected) property signals for a vertex in one neighborhood traversal."""
        self._validate_identifier(table_name)
        vid_int = _parse_int_id(vertex_id)
        ts_now = utc_now(now)
        eff_pol = policy if policy is not None else RipplePolicy()

        async def _op(conn):
            need_emb = bool(eff_pol.use_embedding_similarity or eff_pol.metric_fn is not None)
            target_v = await self._fetch_vertex_for_signal(
                conn, table_name, realm, vid_int, need_embedding=need_emb
            )
            if target_v is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )

            nbr_weights, _, _, _, nbr_vertices = await self._compute_vertex_wave(
                conn,
                realm,
                target_v,
                1.0,
                eff_pol,
                ts_now=ts_now,
                direction_override=_reverse_direction(eff_pol.direction),
                space=space,
                collect_vertices=True,
            )

            if signal_names is not None:
                channels = [validate_signal_name(s) for s in signal_names]
            else:
                channel_set: Set[str] = set((target_v.signals or {}).keys())
                for nv in nbr_vertices.values():
                    if nv.signals:
                        channel_set.update(nv.signals.keys())
                channels = sorted(channel_set)

            results: Dict[str, InferredSignal] = {}
            for sname in channels:
                eff_spec = await self._resolve_signal_spec(conn, realm, sname, policy=eff_pol)
                direct_reading = evaluate_signal_channel(
                    target_v.signals,
                    sname,
                    now=ts_now,
                    squash=eff_spec.squash,
                    half_life_seconds=eff_spec.half_life_seconds,
                )
                inferred_z = 0.0
                contributors = 0
                for k, att in nbr_weights.items():
                    nv = nbr_vertices.get(k)
                    if nv is None or not nv.signals:
                        continue
                    nr = evaluate_signal_channel(
                        nv.signals,
                        sname,
                        now=ts_now,
                        squash=eff_spec.squash,
                        half_life_seconds=eff_spec.half_life_seconds,
                    )
                    if nr.direct_z != 0.0:
                        inferred_z += att * nr.direct_z
                        contributors += 1

                latent_z = direct_reading.direct_z + inferred_z
                results[sname] = InferredSignal(
                    signal_name=sname,
                    value=apply_squash(latent_z, eff_spec.squash),
                    latent_z=latent_z,
                    direct_value=direct_reading.direct,
                    direct_z=direct_reading.direct_z,
                    inferred_z=inferred_z,
                    contributors=contributors,
                    squash=eff_spec.squash,
                    as_of=ts_now,
                    vertex_id=str(vid_int),
                )
            return results

        return await self._run_read(_op, op="infer_vertex_signals", realm=realm)

    async def infer_edge_signal(
        self,
        edge_table: str,
        realm: str,
        from_id: Union[str, int],
        to_id: Union[str, int],
        signal_name: str,
        *,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> InferredSignal:
        """Infer an edge signal between *(from_id, to_id)* on read even if no edge exists.

        Pulls decayed direct signals from related ``(other_from -> to_id)`` edges
        across ``from_table`` bridge edges (and ``(from_id -> other_to)`` across
        ``to_table`` bridge edges when present).
        """
        self._validate_identifier(edge_table)
        validate_signal_name(signal_name)
        fid_int = _parse_int_id(from_id)
        tid_int = _parse_int_id(to_id)
        ts_now = utc_now(now)

        async def _op(conn):
            await self._require_signals_column(conn, edge_table, realm)
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                policy=policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            eff_pol = eff_spec.policy
            schema = await self._sig_get_edge_schema(conn, edge_table, realm)
            from_table = schema["from_id"]
            to_table = schema["to_id"]
            edge_ref = self._get_table_ref(edge_table, realm)

            need_emb = bool(eff_pol.use_embedding_similarity or eff_pol.metric_fn is not None)
            from_v = await self._fetch_vertex_for_signal(
                conn, from_table, realm, fid_int, need_embedding=need_emb
            )
            eff_space = _resolve_ripple_space(
                eff_pol, from_v.space if from_v is not None else None, space
            )
            wave_space_arg = eff_space if eff_space is not None else "__all__"

            # Check if a direct edge already exists.
            params_direct: Dict[str, Any] = {
                "realm": realm,
                "fid": fid_int,
                "tid": tid_int,
            }
            space_clause = ""
            if eff_space is not None:
                space_clause = " AND space = :space"
                params_direct["space"] = eff_space

            direct_rows = await self._sig_fetch(
                conn,
                f"SELECT signals FROM {edge_ref} WHERE realm = :realm AND from_id = :fid AND to_id = :tid{space_clause}",
                params_direct,
            )
            edge_exists = len(direct_rows) > 0
            direct_z = 0.0
            for dr in direct_rows:
                r = evaluate_signal_channel(
                    decode_signals(dr["signals"]),
                    signal_name,
                    now=ts_now,
                    squash=eff_spec.squash,
                    half_life_seconds=eff_spec.half_life_seconds,
                )
                direct_z += r.direct_z

            from_bridges, to_bridges = await self._discover_bridge_tables(
                conn, realm, edge_table, from_table, to_table, eff_pol.bridge_edge_tables
            )
            inferred_z = 0.0
            contributors = 0

            if from_bridges and from_v is not None:
                from_att, _, _, _, _ = await self._compute_vertex_wave(
                    conn,
                    realm,
                    from_v,
                    1.0,
                    eff_pol,
                    ts_now=ts_now,
                    edge_tables_override=from_bridges,
                    direction_override=_reverse_direction(eff_pol.direction),
                    space=wave_space_arg,
                )
                nbr_ids = [vid for (vt, vid) in from_att.keys() if vt == from_table and vid != fid_int]
                if nbr_ids:
                    p_q: Dict[str, Any] = {
                        "realm": realm,
                        "nbr_ids": nbr_ids,
                        "tid": tid_int,
                        "sig_name": signal_name,
                    }
                    if eff_space is not None:
                        p_q["space"] = eff_space
                    rows = await self._sig_fetch(
                        conn,
                        f"""
                        SELECT from_id, signals
                        FROM {edge_ref}
                        WHERE realm = :realm
                          AND from_id = ANY(CAST(:nbr_ids AS bigint[]))
                          AND to_id = :tid
                          AND signals ? :sig_name{space_clause}
                        """,
                        p_q,
                    )
                    for row in rows:
                        att = from_att.get((from_table, int(row["from_id"])), 0.0)
                        nr = evaluate_signal_channel(
                            decode_signals(row["signals"]),
                            signal_name,
                            now=ts_now,
                            squash=eff_spec.squash,
                            half_life_seconds=eff_spec.half_life_seconds,
                        )
                        if nr.direct_z != 0.0 and att != 0.0:
                            inferred_z += att * nr.direct_z
                            contributors += 1

            if to_bridges:
                to_v = await self._fetch_vertex_for_signal(
                    conn, to_table, realm, tid_int, need_embedding=need_emb
                )
                if to_v is not None:
                    to_att, _, _, _, _ = await self._compute_vertex_wave(
                        conn,
                        realm,
                        to_v,
                        1.0,
                        eff_pol,
                        ts_now=ts_now,
                        edge_tables_override=to_bridges,
                        direction_override=_reverse_direction(eff_pol.direction),
                        space=wave_space_arg,
                    )
                    nbr_ids = [vid for (vt, vid) in to_att.keys() if vt == to_table and vid != tid_int]
                    if nbr_ids:
                        p_q2: Dict[str, Any] = {
                            "realm": realm,
                            "fid": fid_int,
                            "nbr_ids": nbr_ids,
                            "sig_name": signal_name,
                        }
                        if eff_space is not None:
                            p_q2["space"] = eff_space
                        rows = await self._sig_fetch(
                            conn,
                            f"""
                            SELECT to_id, signals
                            FROM {edge_ref}
                            WHERE realm = :realm
                              AND from_id = :fid
                              AND to_id = ANY(CAST(:nbr_ids AS bigint[]))
                              AND signals ? :sig_name{space_clause}
                            """,
                            p_q2,
                        )
                        for row in rows:
                            att = to_att.get((to_table, int(row["to_id"])), 0.0)
                            nr = evaluate_signal_channel(
                                decode_signals(row["signals"]),
                                signal_name,
                                now=ts_now,
                                squash=eff_spec.squash,
                                half_life_seconds=eff_spec.half_life_seconds,
                            )
                            if nr.direct_z != 0.0 and att != 0.0:
                                inferred_z += att * nr.direct_z
                                contributors += 1

            latent_z = direct_z + inferred_z
            return InferredSignal(
                signal_name=signal_name,
                value=apply_squash(latent_z, eff_spec.squash),
                latent_z=latent_z,
                direct_value=apply_squash(direct_z, eff_spec.squash),
                direct_z=direct_z,
                inferred_z=inferred_z,
                contributors=contributors,
                squash=eff_spec.squash,
                as_of=ts_now,
                edge_exists=edge_exists,
                from_id=str(fid_int),
                to_id=str(tid_int),
            )

        return await self._run_read(_op, op="infer_edge_signal", realm=realm)

    async def infer_edge_signals_for_vertex(
        self,
        edge_table: str,
        realm: str,
        from_id: Union[str, int],
        signal_name: str,
        *,
        limit: int = 10,
        exclude_existing: bool = True,
        min_value: Optional[float] = None,
        spec: Optional[SignalSpec] = None,
        policy: Optional[RipplePolicy] = None,
        half_life_seconds: Optional[float] = None,
        squash: Optional[str] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[InferredSignal]:
        """Recommend top target vertices for *from_id* by inferring edge signals from similar neighbors."""
        self._validate_identifier(edge_table)
        validate_signal_name(signal_name)
        if limit <= 0:
            return []
        fid_int = _parse_int_id(from_id)
        ts_now = utc_now(now)

        async def _op(conn):
            await self._require_signals_column(conn, edge_table, realm)
            eff_spec = await self._resolve_signal_spec(
                conn,
                realm,
                signal_name,
                spec=spec,
                policy=policy,
                half_life_seconds=half_life_seconds,
                squash=squash,
            )
            eff_pol = eff_spec.policy
            schema = await self._sig_get_edge_schema(conn, edge_table, realm)
            from_table = schema["from_id"]
            to_table = schema["to_id"]
            edge_ref = self._get_table_ref(edge_table, realm)

            from_bridges, _ = await self._discover_bridge_tables(
                conn, realm, edge_table, from_table, to_table, eff_pol.bridge_edge_tables
            )
            if not from_bridges:
                return []

            need_emb = bool(eff_pol.use_embedding_similarity or eff_pol.metric_fn is not None)
            from_v = await self._fetch_vertex_for_signal(
                conn, from_table, realm, fid_int, need_embedding=need_emb
            )
            if from_v is None:
                raise VertexNotFoundError(
                    f"Vertex '{from_id}' not found in table '{from_table}', realm '{realm}'."
                )

            eff_space = _resolve_ripple_space(eff_pol, from_v.space, space)
            wave_space_arg = eff_space if eff_space is not None else "__all__"

            from_att, _, _, _, _ = await self._compute_vertex_wave(
                conn,
                realm,
                from_v,
                1.0,
                eff_pol,
                ts_now=ts_now,
                edge_tables_override=from_bridges,
                direction_override=_reverse_direction(eff_pol.direction),
                space=wave_space_arg,
            )
            nbr_ids = [vid for (vt, vid) in from_att.keys() if vt == from_table and vid != fid_int]
            if not nbr_ids:
                return []

            space_clause = ""
            p_ex: Dict[str, Any] = {"realm": realm, "fid": fid_int}
            if eff_space is not None:
                space_clause = " AND space = :space"
                p_ex["space"] = eff_space

            existing_rows = await self._sig_fetch(
                conn,
                f"SELECT to_id, signals FROM {edge_ref} WHERE realm = :realm AND from_id = :fid{space_clause}",
                p_ex,
            )
            existing_direct: Dict[int, float] = {}
            for er in existing_rows:
                tid = int(er["to_id"])
                r = evaluate_signal_channel(
                    decode_signals(er["signals"]),
                    signal_name,
                    now=ts_now,
                    squash=eff_spec.squash,
                    half_life_seconds=eff_spec.half_life_seconds,
                )
                existing_direct[tid] = existing_direct.get(tid, 0.0) + r.direct_z

            p_nbr: Dict[str, Any] = {
                "realm": realm,
                "nbr_ids": nbr_ids,
                "sig_name": signal_name,
            }
            if eff_space is not None:
                p_nbr["space"] = eff_space

            nbr_edges = await self._sig_fetch(
                conn,
                f"""
                SELECT from_id, to_id, signals
                FROM {edge_ref}
                WHERE realm = :realm
                  AND from_id = ANY(CAST(:nbr_ids AS bigint[]))
                  AND signals ? :sig_name{space_clause}
                """,
                p_nbr,
            )

            agg_z: Dict[int, float] = {}
            agg_cnt: Dict[int, int] = {}
            for row in nbr_edges:
                tid = int(row["to_id"])
                if exclude_existing and tid in existing_direct:
                    continue
                att = from_att.get((from_table, int(row["from_id"])), 0.0)
                nr = evaluate_signal_channel(
                    decode_signals(row["signals"]),
                    signal_name,
                    now=ts_now,
                    squash=eff_spec.squash,
                    half_life_seconds=eff_spec.half_life_seconds,
                )
                if nr.direct_z != 0.0 and att != 0.0:
                    agg_z[tid] = agg_z.get(tid, 0.0) + att * nr.direct_z
                    agg_cnt[tid] = agg_cnt.get(tid, 0) + 1

            results: List[InferredSignal] = []
            for tid, inf_z in agg_z.items():
                dz = existing_direct.get(tid, 0.0)
                lz = dz + inf_z
                val = apply_squash(lz, eff_spec.squash)
                if min_value is not None and val < float(min_value):
                    continue
                results.append(
                    InferredSignal(
                        signal_name=signal_name,
                        value=val,
                        latent_z=lz,
                        direct_value=apply_squash(dz, eff_spec.squash),
                        direct_z=dz,
                        inferred_z=inf_z,
                        contributors=agg_cnt[tid],
                        squash=eff_spec.squash,
                        as_of=ts_now,
                        edge_exists=tid in existing_direct,
                        from_id=str(fid_int),
                        to_id=str(tid),
                    )
                )

            results.sort(key=lambda item: (-item.value, int(item.to_id or 0)))
            return results[: int(limit)]

        return await self._run_read(_op, op="infer_edge_signals_for_vertex", realm=realm)
