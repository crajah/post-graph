"""Shared PGM persistence engine mixed into AsyncPostGraph and SQLAlchemyPostGraph.

All DDL, variable/factor CRUD, batched belief persistence, uncertainty/conflict
SQL ranking, and batch endpoint edge lookups live here so both database clients
behave identically. Strictly opt-in: when ``enable_pgm=False`` (default), zero
tables are created and zero PGM queries are executed.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from post_graph.errors import PostGraphError, ReservedSpaceError, TableNotFoundError
from post_graph.models import Edge
from post_graph.pgm import (
    DEFAULT_PGM_BELIEFS_TABLE,
    DEFAULT_PGM_FACTORS_TABLE,
    DEFAULT_PGM_VARIABLES_TABLE,
    BeliefResult,
    Factor,
    FactorGraph,
    FactorVariable,
    SolveReport,
    factor_from_dict,
    solve_factor_graph,
)
from post_graph.signals import decode_signals


def _pgm_parse_json(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return json.loads(bytes(raw).decode("utf-8"))
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _pgm_parse_int_id(raw_id: Union[str, int]) -> int:
    text = str(raw_id).strip()
    return int(text.split("/")[-1]) if "/" in text else int(text)


def _pgm_parse_embedding(raw: Any) -> Optional[List[float]]:
    if not raw:
        return None
    if isinstance(raw, list):
        return [float(x) for x in raw]
    return [float(x) for x in str(raw).strip("[]").split(",") if x.strip()]


class PGMMixin:
    """Shared opt-in Discrete Factor Graph storage and belief persistence methods."""

    # ----------------------------------------------------------- guards & space

    def _pgm_ready_set(self) -> Set[Tuple[bool, Optional[str]]]:
        ready = getattr(self, "_pgm_tables_ready", None)
        if ready is None:
            ready = set()
            self._pgm_tables_ready = ready
        return ready

    def _require_pgm_enabled(self) -> None:
        if not bool(getattr(self, "enable_pgm", False)):
            raise PostGraphError(
                "PGM persistence is disabled on this client (enable_pgm=False). "
                "Initialize the client with enable_pgm=True to persist or query "
                "Factor Graph variables, factors, and beliefs."
            )

    def _validate_pgm_realm(self, realm: str) -> str:
        if not isinstance(realm, str) or not realm.strip():
            raise ValueError("realm must be a non-empty string.")
        if self.schema_per_realm:
            self._validate_identifier(realm)
        return realm

    @staticmethod
    def _normalize_pgm_write_space(space: Optional[str]) -> str:
        if space == "__all__":
            raise ReservedSpaceError(
                "'__all__' is a reserved space name and cannot be used as a write target."
            )
        if space is None or not str(space).strip():
            return "default"
        return str(space)

    @staticmethod
    def _normalize_pgm_read_space(space: Optional[str]) -> Optional[str]:
        """Resolve read/delete space scope.

        - ``space="__all__"`` -> ``None`` (spans all spaces in the realm).
        - ``space=None`` or empty -> ``"default"`` (strict isolation from other spaces).
        - Concrete string -> that exact space.
        """
        if space == "__all__":
            return None
        if space is None or not str(space).strip():
            return "default"
        return str(space)

    async def _pgm_table_present(self, conn, table_name: str, realm: str) -> bool:
        table_ref = self._get_table_ref(table_name, realm)
        row = await self._sig_fetchrow(
            conn,
            "SELECT to_regclass(CAST(:tref AS text)) IS NOT NULL AS present",
            {"tref": table_ref},
        )
        return bool(row and row.get("present"))

    # ---------------------------------------------------------------------- DDL

    async def create_pgm_tables(self, realm: Optional[str] = None) -> None:
        """Create the opt-in ``_pg_pgm_variables``, ``_pg_pgm_factors``, and ``_pg_pgm_beliefs`` tables.

        Strictly gated behind ``enable_pgm=True``. Safe under concurrent callers
        and ``schema_per_realm=True``.
        """
        self._require_pgm_enabled()
        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    "realm must be specified in schema_per_realm mode when creating PGM tables."
                )
            self._validate_identifier(realm)

        cache_key = (bool(self.schema_per_realm), realm if self.schema_per_realm else None)
        if cache_key in self._pgm_ready_set():
            return

        if self.schema_per_realm:
            await self._sig_execute_ddl(f'CREATE SCHEMA IF NOT EXISTS "{realm}";')

        vars_ref = self._get_table_ref(DEFAULT_PGM_VARIABLES_TABLE, realm)
        factors_ref = self._get_table_ref(DEFAULT_PGM_FACTORS_TABLE, realm)
        beliefs_ref = self._get_table_ref(DEFAULT_PGM_BELIEFS_TABLE, realm)

        await self._sig_execute_ddl(
            f"""
            CREATE TABLE IF NOT EXISTS {vars_ref} (
                realm TEXT NOT NULL,
                space TEXT NOT NULL DEFAULT 'default',
                var_id TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'fact',
                domain JSONB NOT NULL,
                domain_values JSONB,
                prior_log_potentials JSONB NOT NULL,
                target_table TEXT,
                target_id TEXT,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (realm, space, var_id)
            );
            """
        )
        idx_vars_kind = self._bounded_index_name(f"idx_{DEFAULT_PGM_VARIABLES_TABLE}_kind")
        idx_vars_target = self._bounded_index_name(f"idx_{DEFAULT_PGM_VARIABLES_TABLE}_target")
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_vars_kind}" '
            f"ON {vars_ref} (realm, space, kind);"
        )
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_vars_target}" '
            f"ON {vars_ref} (realm, space, target_table, target_id);"
        )

        await self._sig_execute_ddl(
            f"""
            CREATE TABLE IF NOT EXISTS {factors_ref} (
                realm TEXT NOT NULL,
                space TEXT NOT NULL DEFAULT 'default',
                factor_id TEXT NOT NULL,
                factor_type TEXT NOT NULL,
                var_ids JSONB NOT NULL,
                spec JSONB NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (realm, space, factor_id)
            );
            """
        )
        idx_factors_type = self._bounded_index_name(f"idx_{DEFAULT_PGM_FACTORS_TABLE}_type")
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_factors_type}" '
            f"ON {factors_ref} (realm, space, factor_type);"
        )

        await self._sig_execute_ddl(
            f"""
            CREATE TABLE IF NOT EXISTS {beliefs_ref} (
                realm TEXT NOT NULL,
                space TEXT NOT NULL DEFAULT 'default',
                var_id TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'fact',
                target_table TEXT,
                target_id TEXT,
                probs JSONB NOT NULL,
                expected_value DOUBLE PRECISION,
                entropy_bits DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                conflict_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                solved_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (realm, space, var_id)
            );
            """
        )
        idx_beliefs_uncertain = self._bounded_index_name(
            f"idx_{DEFAULT_PGM_BELIEFS_TABLE}_uncertain"
        )
        idx_beliefs_conflict = self._bounded_index_name(
            f"idx_{DEFAULT_PGM_BELIEFS_TABLE}_conflict"
        )
        idx_beliefs_target = self._bounded_index_name(f"idx_{DEFAULT_PGM_BELIEFS_TABLE}_target")
        idx_beliefs_kind = self._bounded_index_name(f"idx_{DEFAULT_PGM_BELIEFS_TABLE}_kind")
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_beliefs_uncertain}" '
            f"ON {beliefs_ref} (realm, space, entropy_bits DESC, conflict_score DESC);"
        )
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_beliefs_conflict}" '
            f"ON {beliefs_ref} (realm, space, conflict_score DESC);"
        )
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_beliefs_target}" '
            f"ON {beliefs_ref} (realm, space, target_table, target_id);"
        )
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_beliefs_kind}" '
            f"ON {beliefs_ref} (realm, space, kind);"
        )

        self._pgm_ready_set().add(cache_key)

    async def ensure_pgm_tables(self, realm: Optional[str] = None) -> None:
        """Alias for :meth:`create_pgm_tables`."""
        await self.create_pgm_tables(realm=realm)

    # ------------------------------------------------------- variable CRUD

    async def upsert_pgm_variables(
        self,
        realm: str,
        variables: Sequence[FactorVariable],
        *,
        space: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> int:
        """Batch upsert ``FactorVariable`` definitions scoped by ``(realm, space)``."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_write_space(space)
        var_list = list(variables)
        if not var_list:
            return 0
        for v in var_list:
            if not isinstance(v, FactorVariable):
                raise TypeError(f"Expected FactorVariable, got {type(v).__name__}.")

        await self.create_pgm_tables(realm=realm)
        vars_ref = self._get_table_ref(DEFAULT_PGM_VARIABLES_TABLE, realm)
        rows_payload = [v.to_dict() for v in var_list]
        rows_json = json.dumps(rows_payload)

        async def _op(conn):
            await self._sig_execute(
                conn,
                f"""
                INSERT INTO {vars_ref} (
                    realm, space, var_id, kind, domain, domain_values,
                    prior_log_potentials, target_table, target_id, metadata,
                    created_at, updated_at
                )
                SELECT
                    :realm,
                    :space,
                    x.var_id,
                    COALESCE(x.kind, 'fact'),
                    x.domain,
                    x.domain_values,
                    x.prior_log_potentials,
                    x.target_table,
                    x.target_id,
                    COALESCE(x.metadata, '{{}}'::jsonb),
                    CURRENT_TIMESTAMP,
                    CURRENT_TIMESTAMP
                FROM jsonb_to_recordset(CAST(:rows_json AS jsonb)) AS x(
                    var_id TEXT,
                    kind TEXT,
                    domain JSONB,
                    domain_values JSONB,
                    prior_log_potentials JSONB,
                    target_table TEXT,
                    target_id TEXT,
                    metadata JSONB
                )
                ON CONFLICT (realm, space, var_id) DO UPDATE SET
                    kind = EXCLUDED.kind,
                    domain = EXCLUDED.domain,
                    domain_values = EXCLUDED.domain_values,
                    prior_log_potentials = EXCLUDED.prior_log_potentials,
                    target_table = EXCLUDED.target_table,
                    target_id = EXCLUDED.target_id,
                    metadata = EXCLUDED.metadata,
                    updated_at = CURRENT_TIMESTAMP
                """,
                {"realm": realm, "space": eff_space, "rows_json": rows_json},
            )
            return len(var_list)

        return await self._run_in_tx(_op, user_id, op="upsert_pgm_variables", realm=realm)

    async def get_pgm_variables(
        self,
        realm: str,
        var_ids: Optional[Sequence[str]] = None,
        *,
        space: Optional[str] = None,
        kind: Optional[str] = None,
        target_table: Optional[str] = None,
    ) -> List[FactorVariable]:
        """Fetch persisted ``FactorVariable`` rows strictly scoped by ``(realm, space)``."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_read_space(space)
        if var_ids is not None and len(var_ids) == 0:
            return []
        vars_ref = self._get_table_ref(DEFAULT_PGM_VARIABLES_TABLE, realm)

        async def _op(conn):
            if not await self._pgm_table_present(conn, DEFAULT_PGM_VARIABLES_TABLE, realm):
                return []
            where_parts = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm}
            if eff_space is not None:
                where_parts.append("space = :space")
                params["space"] = eff_space
            if var_ids is not None:
                where_parts.append(
                    "var_id IN (SELECT jsonb_array_elements_text(CAST(:var_ids_json AS jsonb)))"
                )
                params["var_ids_json"] = json.dumps([str(v) for v in var_ids])
            if kind is not None:
                where_parts.append("kind = :kind")
                params["kind"] = str(kind)
            if target_table is not None:
                where_parts.append("target_table = :target_table")
                params["target_table"] = str(target_table)

            sql = (
                f"SELECT var_id, kind, domain, domain_values, prior_log_potentials, "
                f"target_table, target_id, metadata "
                f"FROM {vars_ref} "
                f"WHERE {' AND '.join(where_parts)} "
                f"ORDER BY var_id ASC"
            )
            rows = await self._sig_fetch(conn, sql, params)
            return [
                FactorVariable.from_dict(
                    {
                        "var_id": r["var_id"],
                        "kind": r["kind"],
                        "domain": _pgm_parse_json(r["domain"]),
                        "domain_values": _pgm_parse_json(r["domain_values"]),
                        "prior_log_potentials": _pgm_parse_json(r["prior_log_potentials"]),
                        "target_table": r["target_table"],
                        "target_id": r["target_id"],
                        "metadata": _pgm_parse_json(r["metadata"]) or {},
                    }
                )
                for r in rows
            ]

        return await self._run_read(_op, op="get_pgm_variables", realm=realm)

    async def delete_pgm_variables(
        self,
        realm: str,
        var_ids: Optional[Sequence[str]] = None,
        *,
        space: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> int:
        """Delete persisted ``FactorVariable`` rows for ``(realm, space)``."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_read_space(space)
        if var_ids is not None and len(var_ids) == 0:
            return 0
        vars_ref = self._get_table_ref(DEFAULT_PGM_VARIABLES_TABLE, realm)

        async def _op(conn):
            if not await self._pgm_table_present(conn, DEFAULT_PGM_VARIABLES_TABLE, realm):
                return 0
            where_parts = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm}
            if eff_space is not None:
                where_parts.append("space = :space")
                params["space"] = eff_space
            if var_ids is not None:
                where_parts.append(
                    "var_id IN (SELECT jsonb_array_elements_text(CAST(:var_ids_json AS jsonb)))"
                )
                params["var_ids_json"] = json.dumps([str(v) for v in var_ids])
            row = await self._sig_fetchrow(
                conn,
                f"WITH deleted AS (DELETE FROM {vars_ref} WHERE {' AND '.join(where_parts)} "
                f"RETURNING 1) SELECT COUNT(*)::bigint AS cnt FROM deleted",
                params,
            )
            return int(row["cnt"]) if row else 0

        return await self._run_in_tx(_op, user_id, op="delete_pgm_variables", realm=realm)

    # --------------------------------------------------------- factor CRUD

    async def upsert_pgm_factors(
        self,
        realm: str,
        factors: Sequence[Factor],
        *,
        space: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> int:
        """Batch upsert serialized ``Factor`` definitions scoped by ``(realm, space)``."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_write_space(space)
        factor_list = list(factors)
        if not factor_list:
            return 0

        await self.create_pgm_tables(realm=realm)
        factors_ref = self._get_table_ref(DEFAULT_PGM_FACTORS_TABLE, realm)
        rows_payload: List[Dict[str, Any]] = []
        for idx, f in enumerate(factor_list, start=1):
            if not isinstance(f, Factor):
                raise TypeError(f"Expected Factor protocol implementation, got {type(f).__name__}.")
            fid = getattr(f, "factor_id", None) or f"{f.factor_type}:{idx}"
            spec_dict = f.to_dict()
            spec_dict["factor_id"] = fid
            rows_payload.append(
                {
                    "factor_id": str(fid),
                    "factor_type": str(f.factor_type),
                    "var_ids": list(f.var_ids),
                    "spec": spec_dict,
                    "metadata": dict(getattr(f, "metadata", None) or {}),
                }
            )
        rows_json = json.dumps(rows_payload)

        async def _op(conn):
            await self._sig_execute(
                conn,
                f"""
                INSERT INTO {factors_ref} (
                    realm, space, factor_id, factor_type, var_ids, spec, metadata,
                    created_at, updated_at
                )
                SELECT
                    :realm,
                    :space,
                    x.factor_id,
                    x.factor_type,
                    x.var_ids,
                    x.spec,
                    COALESCE(x.metadata, '{{}}'::jsonb),
                    CURRENT_TIMESTAMP,
                    CURRENT_TIMESTAMP
                FROM jsonb_to_recordset(CAST(:rows_json AS jsonb)) AS x(
                    factor_id TEXT,
                    factor_type TEXT,
                    var_ids JSONB,
                    spec JSONB,
                    metadata JSONB
                )
                ON CONFLICT (realm, space, factor_id) DO UPDATE SET
                    factor_type = EXCLUDED.factor_type,
                    var_ids = EXCLUDED.var_ids,
                    spec = EXCLUDED.spec,
                    metadata = EXCLUDED.metadata,
                    updated_at = CURRENT_TIMESTAMP
                """,
                {"realm": realm, "space": eff_space, "rows_json": rows_json},
            )
            return len(rows_payload)

        return await self._run_in_tx(_op, user_id, op="upsert_pgm_factors", realm=realm)

    async def get_pgm_factors(
        self,
        realm: str,
        factor_ids: Optional[Sequence[str]] = None,
        *,
        space: Optional[str] = None,
        factor_type: Optional[str] = None,
    ) -> List[Factor]:
        """Fetch persisted ``Factor`` definitions scoped by ``(realm, space)``."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_read_space(space)
        if factor_ids is not None and len(factor_ids) == 0:
            return []
        factors_ref = self._get_table_ref(DEFAULT_PGM_FACTORS_TABLE, realm)

        async def _op(conn):
            if not await self._pgm_table_present(conn, DEFAULT_PGM_FACTORS_TABLE, realm):
                return []
            where_parts = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm}
            if eff_space is not None:
                where_parts.append("space = :space")
                params["space"] = eff_space
            if factor_ids is not None:
                where_parts.append(
                    "factor_id IN (SELECT jsonb_array_elements_text(CAST(:fids_json AS jsonb)))"
                )
                params["fids_json"] = json.dumps([str(fid) for fid in factor_ids])
            if factor_type is not None:
                where_parts.append("factor_type = :factor_type")
                params["factor_type"] = str(factor_type)

            rows = await self._sig_fetch(
                conn,
                f"SELECT spec FROM {factors_ref} WHERE {' AND '.join(where_parts)} "
                f"ORDER BY factor_id ASC",
                params,
            )
            return [factor_from_dict(_pgm_parse_json(r["spec"])) for r in rows]

        return await self._run_read(_op, op="get_pgm_factors", realm=realm)

    async def delete_pgm_factors(
        self,
        realm: str,
        factor_ids: Optional[Sequence[str]] = None,
        *,
        space: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> int:
        """Delete persisted ``Factor`` definitions for ``(realm, space)``."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_read_space(space)
        if factor_ids is not None and len(factor_ids) == 0:
            return 0
        factors_ref = self._get_table_ref(DEFAULT_PGM_FACTORS_TABLE, realm)

        async def _op(conn):
            if not await self._pgm_table_present(conn, DEFAULT_PGM_FACTORS_TABLE, realm):
                return 0
            where_parts = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm}
            if eff_space is not None:
                where_parts.append("space = :space")
                params["space"] = eff_space
            if factor_ids is not None:
                where_parts.append(
                    "factor_id IN (SELECT jsonb_array_elements_text(CAST(:fids_json AS jsonb)))"
                )
                params["fids_json"] = json.dumps([str(fid) for fid in factor_ids])
            row = await self._sig_fetchrow(
                conn,
                f"WITH deleted AS (DELETE FROM {factors_ref} WHERE {' AND '.join(where_parts)} "
                f"RETURNING 1) SELECT COUNT(*)::bigint AS cnt FROM deleted",
                params,
            )
            return int(row["cnt"]) if row else 0

        return await self._run_in_tx(_op, user_id, op="delete_pgm_factors", realm=realm)

    async def load_factor_graph(
        self,
        realm: str,
        *,
        space: Optional[str] = None,
    ) -> FactorGraph:
        """Load a persisted ``FactorGraph`` for a single concrete ``(realm, space)``."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_write_space(space)
        variables = await self.get_pgm_variables(realm, space=eff_space)
        factors = await self.get_pgm_factors(realm, space=eff_space)
        return FactorGraph(variables=variables, factors=factors)

    # ---------------------------------------------- solve & persist beliefs

    async def solve_and_persist_beliefs(
        self,
        realm: str,
        factor_graph: Optional[FactorGraph] = None,
        *,
        space: Optional[str] = None,
        evidence: Optional[Mapping[str, str]] = None,
        damping: float = 0.5,
        tol: float = 1e-5,
        max_iter: int = 30,
        persist_graph: bool = True,
        replace_existing: bool = True,
        user_id: Optional[str] = None,
    ) -> SolveReport:
        """Solve *factor_graph* via BP and persist converged marginals into ``_pg_pgm_beliefs``.

        If ``factor_graph`` is ``None``, loads the persisted graph from
        ``_pg_pgm_variables`` and ``_pg_pgm_factors`` for ``(realm, space)``.
        Strictly scoped to ``(realm, space)`` with zero cross-tenant leakage.
        """
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_write_space(space)

        if factor_graph is None:
            graph = await self.load_factor_graph(realm, space=eff_space)
            should_persist_graph = False
        else:
            graph = factor_graph
            should_persist_graph = bool(persist_graph)

        report = solve_factor_graph(
            graph,
            evidence=evidence,
            damping=damping,
            tol=tol,
            max_iter=max_iter,
        )

        solved_at = datetime.now(timezone.utc)
        for b in report.beliefs.values():
            b.space = eff_space
            b.solved_at = solved_at

        await self.create_pgm_tables(realm=realm)
        vars_ref = self._get_table_ref(DEFAULT_PGM_VARIABLES_TABLE, realm)
        factors_ref = self._get_table_ref(DEFAULT_PGM_FACTORS_TABLE, realm)
        beliefs_ref = self._get_table_ref(DEFAULT_PGM_BELIEFS_TABLE, realm)

        belief_rows = [
            {
                "var_id": b.var_id,
                "kind": b.kind,
                "target_table": b.target_table,
                "target_id": b.target_id,
                "probs": b.probs,
                "expected_value": b.expected_value,
                "entropy_bits": b.entropy_bits,
                "conflict_score": b.conflict_score,
                "metadata": b.metadata,
            }
            for b in report.beliefs.values()
        ]
        beliefs_json = json.dumps(belief_rows)

        var_rows = [v.to_dict() for v in graph.variables.values()] if should_persist_graph else []
        factor_rows: List[Dict[str, Any]] = []
        if should_persist_graph:
            for idx, f in enumerate(graph.factors, start=1):
                fid = getattr(f, "factor_id", None) or f"{f.factor_type}:{idx}"
                spec_dict = f.to_dict()
                spec_dict["factor_id"] = fid
                factor_rows.append(
                    {
                        "factor_id": str(fid),
                        "factor_type": str(f.factor_type),
                        "var_ids": list(f.var_ids),
                        "spec": spec_dict,
                        "metadata": dict(getattr(f, "metadata", None) or {}),
                    }
                )
        vars_json = json.dumps(var_rows) if var_rows else "[]"
        factors_json = json.dumps(factor_rows) if factor_rows else "[]"

        async def _op(conn):
            if should_persist_graph:
                if replace_existing:
                    await self._sig_execute(
                        conn,
                        f"DELETE FROM {factors_ref} WHERE realm = :realm AND space = :space",
                        {"realm": realm, "space": eff_space},
                    )
                    await self._sig_execute(
                        conn,
                        f"DELETE FROM {vars_ref} WHERE realm = :realm AND space = :space",
                        {"realm": realm, "space": eff_space},
                    )
                if var_rows:
                    await self._sig_execute(
                        conn,
                        f"""
                        INSERT INTO {vars_ref} (
                            realm, space, var_id, kind, domain, domain_values,
                            prior_log_potentials, target_table, target_id, metadata,
                            created_at, updated_at
                        )
                        SELECT
                            :realm, :space, x.var_id, COALESCE(x.kind, 'fact'),
                            x.domain, x.domain_values, x.prior_log_potentials,
                            x.target_table, x.target_id, COALESCE(x.metadata, '{{}}'::jsonb),
                            CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                        FROM jsonb_to_recordset(CAST(:rows_json AS jsonb)) AS x(
                            var_id TEXT, kind TEXT, domain JSONB, domain_values JSONB,
                            prior_log_potentials JSONB, target_table TEXT,
                            target_id TEXT, metadata JSONB
                        )
                        ON CONFLICT (realm, space, var_id) DO UPDATE SET
                            kind = EXCLUDED.kind,
                            domain = EXCLUDED.domain,
                            domain_values = EXCLUDED.domain_values,
                            prior_log_potentials = EXCLUDED.prior_log_potentials,
                            target_table = EXCLUDED.target_table,
                            target_id = EXCLUDED.target_id,
                            metadata = EXCLUDED.metadata,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        {"realm": realm, "space": eff_space, "rows_json": vars_json},
                    )
                if factor_rows:
                    await self._sig_execute(
                        conn,
                        f"""
                        INSERT INTO {factors_ref} (
                            realm, space, factor_id, factor_type, var_ids, spec, metadata,
                            created_at, updated_at
                        )
                        SELECT
                            :realm, :space, x.factor_id, x.factor_type, x.var_ids,
                            x.spec, COALESCE(x.metadata, '{{}}'::jsonb),
                            CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
                        FROM jsonb_to_recordset(CAST(:rows_json AS jsonb)) AS x(
                            factor_id TEXT, factor_type TEXT, var_ids JSONB,
                            spec JSONB, metadata JSONB
                        )
                        ON CONFLICT (realm, space, factor_id) DO UPDATE SET
                            factor_type = EXCLUDED.factor_type,
                            var_ids = EXCLUDED.var_ids,
                            spec = EXCLUDED.spec,
                            metadata = EXCLUDED.metadata,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        {"realm": realm, "space": eff_space, "rows_json": factors_json},
                    )

            if replace_existing:
                await self._sig_execute(
                    conn,
                    f"DELETE FROM {beliefs_ref} WHERE realm = :realm AND space = :space",
                    {"realm": realm, "space": eff_space},
                )

            if belief_rows:
                await self._sig_execute(
                    conn,
                    f"""
                    INSERT INTO {beliefs_ref} (
                        realm, space, var_id, kind, target_table, target_id,
                        probs, expected_value, entropy_bits, conflict_score,
                        metadata, solved_at
                    )
                    SELECT
                        :realm,
                        :space,
                        x.var_id,
                        COALESCE(x.kind, 'fact'),
                        x.target_table,
                        x.target_id,
                        x.probs,
                        x.expected_value,
                        x.entropy_bits,
                        x.conflict_score,
                        COALESCE(x.metadata, '{{}}'::jsonb),
                        :solved_at
                    FROM jsonb_to_recordset(CAST(:rows_json AS jsonb)) AS x(
                        var_id TEXT,
                        kind TEXT,
                        target_table TEXT,
                        target_id TEXT,
                        probs JSONB,
                        expected_value DOUBLE PRECISION,
                        entropy_bits DOUBLE PRECISION,
                        conflict_score DOUBLE PRECISION,
                        metadata JSONB
                    )
                    ON CONFLICT (realm, space, var_id) DO UPDATE SET
                        kind = EXCLUDED.kind,
                        target_table = EXCLUDED.target_table,
                        target_id = EXCLUDED.target_id,
                        probs = EXCLUDED.probs,
                        expected_value = EXCLUDED.expected_value,
                        entropy_bits = EXCLUDED.entropy_bits,
                        conflict_score = EXCLUDED.conflict_score,
                        metadata = EXCLUDED.metadata,
                        solved_at = EXCLUDED.solved_at
                    """,
                    {
                        "realm": realm,
                        "space": eff_space,
                        "solved_at": solved_at,
                        "rows_json": beliefs_json,
                    },
                )

            return report

        return await self._run_in_tx(_op, user_id, op="solve_and_persist_beliefs", realm=realm)

    # ---------------------------------------------------- belief query APIs

    @staticmethod
    def _row_to_belief(row: Mapping[str, Any]) -> BeliefResult:
        raw_probs = _pgm_parse_json(row["probs"]) or {}
        probs = {str(k): float(v) for k, v in raw_probs.items()}
        exp_val = row.get("expected_value")
        return BeliefResult(
            var_id=str(row["var_id"]),
            probs=probs,
            expected_value=float(exp_val) if exp_val is not None else None,
            entropy_bits=float(row.get("entropy_bits") or 0.0),
            conflict_score=float(row.get("conflict_score") or 0.0),
            kind=str(row.get("kind") or "fact"),
            target_table=row.get("target_table"),
            target_id=str(row["target_id"]) if row.get("target_id") is not None else None,
            space=str(row.get("space") or "default"),
            solved_at=row.get("solved_at"),
            metadata=_pgm_parse_json(row.get("metadata")) or {},
        )

    async def get_beliefs(
        self,
        realm: str,
        var_ids: Optional[Sequence[str]] = None,
        *,
        space: Optional[str] = None,
        target_table: Optional[str] = None,
        kind: Optional[str] = None,
    ) -> List[BeliefResult]:
        """Fetch persisted ``BeliefResult`` rows strictly scoped by ``(realm, space)``."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_read_space(space)
        if var_ids is not None and len(var_ids) == 0:
            return []
        beliefs_ref = self._get_table_ref(DEFAULT_PGM_BELIEFS_TABLE, realm)

        async def _op(conn):
            if not await self._pgm_table_present(conn, DEFAULT_PGM_BELIEFS_TABLE, realm):
                return []
            where_parts = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm}
            if eff_space is not None:
                where_parts.append("space = :space")
                params["space"] = eff_space
            if var_ids is not None:
                where_parts.append(
                    "var_id IN (SELECT jsonb_array_elements_text(CAST(:var_ids_json AS jsonb)))"
                )
                params["var_ids_json"] = json.dumps([str(v) for v in var_ids])
            if target_table is not None:
                where_parts.append("target_table = :target_table")
                params["target_table"] = str(target_table)
            if kind is not None:
                where_parts.append("kind = :kind")
                params["kind"] = str(kind)

            rows = await self._sig_fetch(
                conn,
                f"SELECT space, var_id, kind, target_table, target_id, probs, "
                f"expected_value, entropy_bits, conflict_score, metadata, solved_at "
                f"FROM {beliefs_ref} "
                f"WHERE {' AND '.join(where_parts)} "
                f"ORDER BY var_id ASC",
                params,
            )
            return [self._row_to_belief(r) for r in rows]

        return await self._run_read(_op, op="get_beliefs", realm=realm)

    async def get_most_uncertain_variables(
        self,
        realm: str,
        *,
        space: Optional[str] = None,
        target_table: Optional[str] = None,
        kind: Optional[str] = None,
        limit: int = 20,
        min_conflict: Optional[float] = None,
    ) -> List[BeliefResult]:
        """Return highest-uncertainty and highest-conflict persisted variables in PostgreSQL."""
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_read_space(space)
        if limit <= 0:
            return []
        beliefs_ref = self._get_table_ref(DEFAULT_PGM_BELIEFS_TABLE, realm)

        async def _op(conn):
            if not await self._pgm_table_present(conn, DEFAULT_PGM_BELIEFS_TABLE, realm):
                return []
            where_parts = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm, "lim": int(limit)}
            if eff_space is not None:
                where_parts.append("space = :space")
                params["space"] = eff_space
            if target_table is not None:
                where_parts.append("target_table = :target_table")
                params["target_table"] = str(target_table)
            if kind is not None:
                where_parts.append("kind = :kind")
                params["kind"] = str(kind)
            if min_conflict is not None:
                where_parts.append("conflict_score >= CAST(:min_conflict AS double precision)")
                params["min_conflict"] = float(min_conflict)

            rows = await self._sig_fetch(
                conn,
                f"SELECT space, var_id, kind, target_table, target_id, probs, "
                f"expected_value, entropy_bits, conflict_score, metadata, solved_at "
                f"FROM {beliefs_ref} "
                f"WHERE {' AND '.join(where_parts)} "
                f"ORDER BY (entropy_bits + conflict_score) DESC, conflict_score DESC, "
                f"entropy_bits DESC, var_id ASC "
                f"LIMIT :lim",
                params,
            )
            return [self._row_to_belief(r) for r in rows]

        return await self._run_read(_op, op="get_most_uncertain_variables", realm=realm)

    async def get_top_uncertain_variables(
        self,
        realm: str,
        *,
        space: Optional[str] = None,
        target_table: Optional[str] = None,
        kind: Optional[str] = None,
        limit: int = 20,
        min_conflict: Optional[float] = None,
    ) -> List[BeliefResult]:
        """Alias for :meth:`get_most_uncertain_variables`."""
        return await self.get_most_uncertain_variables(
            realm,
            space=space,
            target_table=target_table,
            kind=kind,
            limit=limit,
            min_conflict=min_conflict,
        )

    async def clear_beliefs(
        self,
        realm: str,
        *,
        space: Optional[str] = None,
        clear_graph: bool = False,
        user_id: Optional[str] = None,
    ) -> int:
        """Delete persisted belief rows for ``(realm, space)``.

        Pass ``space="__all__"`` to clear across every space in ``realm``.
        When ``clear_graph=True``, also removes persisted variable and factor
        definitions in the same scope.
        """
        self._require_pgm_enabled()
        self._validate_pgm_realm(realm)
        eff_space = self._normalize_pgm_read_space(space)
        beliefs_ref = self._get_table_ref(DEFAULT_PGM_BELIEFS_TABLE, realm)
        vars_ref = self._get_table_ref(DEFAULT_PGM_VARIABLES_TABLE, realm)
        factors_ref = self._get_table_ref(DEFAULT_PGM_FACTORS_TABLE, realm)

        async def _op(conn):
            where_parts = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm}
            if eff_space is not None:
                where_parts.append("space = :space")
                params["space"] = eff_space
            where_sql = " AND ".join(where_parts)

            deleted_beliefs = 0
            if await self._pgm_table_present(conn, DEFAULT_PGM_BELIEFS_TABLE, realm):
                row = await self._sig_fetchrow(
                    conn,
                    f"WITH deleted AS (DELETE FROM {beliefs_ref} WHERE {where_sql} "
                    f"RETURNING 1) SELECT COUNT(*)::bigint AS cnt FROM deleted",
                    params,
                )
                deleted_beliefs = int(row["cnt"]) if row else 0

            if clear_graph:
                if await self._pgm_table_present(conn, DEFAULT_PGM_FACTORS_TABLE, realm):
                    await self._sig_execute(
                        conn,
                        f"DELETE FROM {factors_ref} WHERE {where_sql}",
                        params,
                    )
                if await self._pgm_table_present(conn, DEFAULT_PGM_VARIABLES_TABLE, realm):
                    await self._sig_execute(
                        conn,
                        f"DELETE FROM {vars_ref} WHERE {where_sql}",
                        params,
                    )
            return deleted_beliefs

        return await self._run_in_tx(_op, user_id, op="clear_beliefs", realm=realm)

    # --------------------------------------- generic batch endpoint edge read

    async def get_edges_for_vertices(
        self,
        edge_table: str,
        realm: str,
        vertex_ids: Sequence[Union[int, str]],
        *,
        direction: str = "out",
        relation_types: Optional[Sequence[str]] = None,
        space: Optional[str] = None,
        limit: Optional[int] = None,
        include_embedding: bool = False,
        include_signals: bool = True,
    ) -> List[Edge]:
        """Batch-fetch edges incident to any of *vertex_ids* in a single indexed SQL query.

        Available on both ``AsyncPostGraph`` and ``SQLAlchemyPostGraph`` regardless
        of ``enable_pgm``. ``direction`` may be ``"out"``, ``"in"``, or ``"both"``.
        """
        self._validate_identifier(edge_table)
        self._validate_pgm_realm(realm)
        if direction not in ("out", "in", "both"):
            raise ValueError(f"direction must be 'out', 'in', or 'both', got {direction!r}.")

        clean_ids: List[int] = []
        seen_ids: Set[int] = set()
        for raw_id in vertex_ids:
            try:
                iid = _pgm_parse_int_id(raw_id)
            except (TypeError, ValueError):
                continue
            if iid not in seen_ids:
                seen_ids.add(iid)
                clean_ids.append(iid)
        if not clean_ids:
            return []

        rel_list: Optional[List[str]] = None
        if relation_types is not None:
            rel_list = [str(rt) for rt in relation_types if str(rt)]
            if not rel_list:
                return []

        table_ref = self._get_table_ref(edge_table, realm)

        async def _op(conn):
            if not await self._pgm_table_present(conn, edge_table, realm):
                raise TableNotFoundError(f"Edge table '{edge_table}' does not exist.")
            has_emb = (
                await self._table_has_embedding(conn, edge_table, realm)
                if include_embedding
                else False
            )
            has_sig = (
                await self._table_has_signals(conn, edge_table, realm)
                if include_signals
                else False
            )

            where_parts = ["t.realm = :realm"]
            params: Dict[str, Any] = {
                "realm": realm,
                "vids_json": json.dumps([str(i) for i in clean_ids]),
            }
            id_subquery = (
                "(SELECT CAST(val AS bigint) FROM jsonb_array_elements_text("
                "CAST(:vids_json AS jsonb)) AS val)"
            )
            if direction == "out":
                where_parts.append(f"t.from_id IN {id_subquery}")
            elif direction == "in":
                where_parts.append(f"t.to_id IN {id_subquery}")
            else:
                where_parts.append(f"(t.from_id IN {id_subquery} OR t.to_id IN {id_subquery})")

            if space is not None and space != "__all__":
                if space == "default":
                    where_parts.append("(t.space = :space OR t.space IS NULL)")
                else:
                    where_parts.append("t.space = :space")
                params["space"] = space

            if rel_list is not None:
                where_parts.append(
                    "t.relation_type IN (SELECT jsonb_array_elements_text(CAST(:rels_json AS jsonb)))"
                )
                params["rels_json"] = json.dumps(rel_list)

            emb_col = ", CAST(t.embedding AS TEXT) AS embedding_text" if has_emb else ""
            sig_col = ", t.signals AS signals" if has_sig else ""
            lim_clause = ""
            if limit is not None:
                params["lim"] = int(limit)
                lim_clause = " LIMIT :lim"

            rows = await self._sig_fetch(
                conn,
                f"SELECT t.realm, t.id, t.space, t.fqid, t.from_id, t.to_id, "
                f"t.relation_type, t.payload, t.created_at, t.updated_at, "
                f"t.uuid::text AS uuid_text{emb_col}{sig_col} "
                f"FROM {table_ref} t "
                f"WHERE {' AND '.join(where_parts)} "
                f"ORDER BY t.id ASC{lim_clause}",
                params,
            )

            edges: List[Edge] = []
            for row in rows:
                raw_payload = row.get("payload")
                payload = _pgm_parse_json(raw_payload) if raw_payload is not None else {}
                edges.append(
                    Edge(
                        realm=row["realm"],
                        id=str(row["id"]),
                        fqid=row["fqid"],
                        from_id=str(row["from_id"]),
                        to_id=str(row["to_id"]),
                        relation_type=row["relation_type"],
                        space=row.get("space") or "default",
                        payload=payload if isinstance(payload, dict) else {},
                        created_at=row["created_at"],
                        updated_at=row["updated_at"],
                        table_name=edge_table,
                        embedding=_pgm_parse_embedding(row.get("embedding_text")) if has_emb else None,
                        uuid=str(row["uuid_text"]) if row.get("uuid_text") else None,
                        signals=decode_signals(row.get("signals")) if has_sig else None,
                        _client=self,
                    )
                )
            return edges

        return await self._run_read(_op, op="get_edges_for_vertices", realm=realm)


__all__ = ["PGMMixin"]
