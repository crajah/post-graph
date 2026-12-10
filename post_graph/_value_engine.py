"""Shared opt-in outcome ledger and value-learning engine for AsyncPostGraph and SQLAlchemyPostGraph.

Provides:
- Opt-in append-only ``outcome_events`` ledger table scoped by ``(realm, space)``
  and compatible with ``schema_per_realm=True``.
- Atomic ``record_outcome_event`` with time-decayed EWMA realized value evaluation
  and attribution-weighted prediction-error credit backpropagation over Signals
  (``propagate=False``, hub-safe ``exclude_ids``, bounded in ``[-1, 1]``).
- Read/audit/calibration APIs: ``get_realized_value``, ``get_realized_values_batch``,
  ``list_outcome_events``, ``get_outcome_history``, ``get_value_calibration_stats``.
- Generic graph/vector value helpers: ``get_signal_neighborhood`` and
  ``search_similar_with_realized_value``.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from post_graph._signals_engine import _parse_int_id, _parse_payload
from post_graph.domain_trust import DomainTransferGraph, apply_empirical_damping_on_miss
from post_graph.errors import PostGraphError, VertexNotFoundError
from post_graph.models import Edge, Vertex
from post_graph.signals import (
    RipplePolicy,
    decay_factor,
    decode_signals,
    evaluate_signal_channel,
    inverse_squash,
    sql_atomic_signal_jsonb_expr,
    utc_now,
    validate_half_life,
    validate_squash,
)
from post_graph.value import (
    DEFAULT_BASELINE_SPILLOVER,
    DEFAULT_OUTCOME_EVENTS_TABLE,
    DEFAULT_VALUE_CHANNEL,
    DEFAULT_VALUE_CREDIT_CHANNEL,
    DEFAULT_VALUE_HALF_LIFE_SECONDS,
    DEFAULT_VALUE_LEARNING_RATE,
    DEFAULT_VALUE_PRIOR_STRENGTH,
    AttributionContributor,
    CalibrationStats,
    CreditUpdate,
    OutcomeEvent,
    OutcomeReceipt,
    RealizedValue,
    coerce_attribution,
    compute_calibration_stats,
    evaluate_realized_value,
    normalize_actual_value,
    normalize_value_context,
    validate_outcome_weight,
    validate_prior_strength,
    validate_signed_value,
    value_channel_name,
    value_credit_channel_name,
)


def _normalize_target_id(target_id: Union[str, int]) -> str:
    """Normalize a target record identifier into its canonical string form."""
    if target_id is None:
        raise ValueError("target_id must not be None.")
    text = str(target_id).strip()
    if not text:
        raise ValueError("target_id must be non-empty.")
    if "/" in text:
        leaf = text.split("/")[-1].strip()
        if leaf:
            return leaf
    return text


def _try_parse_int_id(raw_id: Union[str, int]) -> Optional[int]:
    try:
        return _parse_int_id(raw_id)
    except (TypeError, ValueError):
        return None


def _parse_json_list(raw: Any) -> List[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, (bytes, bytearray, memoryview)):
        parsed = json.loads(bytes(raw).decode("utf-8"))
        return parsed if isinstance(parsed, list) else []
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    return list(raw)


def _row_to_outcome_event(row: Dict[str, Any]) -> OutcomeEvent:
    raw_attr = _parse_json_list(row.get("attribution"))
    contributors = [
        AttributionContributor.from_dict(item)
        for item in raw_attr
        if isinstance(item, dict) and "table" in item and "id" in item and "share" in item
    ]
    raw_meta = _parse_payload(row.get("metadata"))
    obs_at = row.get("observed_at")
    if isinstance(obs_at, datetime):
        ts_obs = utc_now(obs_at)
    else:
        ts_obs = utc_now()
    return OutcomeEvent(
        outcome_id=int(row["outcome_id"]),
        realm=str(row["realm"]),
        space=str(row.get("space") or "default"),
        target_table=str(row["target_table"]),
        target_id=str(row["target_id"]),
        context=normalize_value_context(row.get("context")),
        predicted_value=float(row["predicted_value"]),
        actual_value=float(row["actual_value"]),
        prediction_error=float(row["prediction_error"]),
        outcome_kind=str(row.get("outcome_kind") or "explicit"),
        weight=float(row.get("weight", 1.0)),
        attribution=contributors,
        observed_at=ts_obs,
        metadata=raw_meta,
    )


def _build_exclude_matchers(
    exclude_ids: Optional[Sequence[Union[str, int, Tuple[str, Union[str, int]]]]],
) -> Tuple[Set[str], Set[Tuple[str, str]]]:
    bare: Set[str] = set()
    pairs: Set[Tuple[str, str]] = set()
    if not exclude_ids:
        return bare, pairs
    for item in exclude_ids:
        if isinstance(item, tuple) and len(item) == 2:
            tbl = str(item[0]).strip()
            rid = _normalize_target_id(item[1])
            if tbl and rid:
                pairs.add((tbl, rid))
        else:
            raw = str(item).strip()
            if not raw:
                continue
            bare.add(raw)
            norm = _normalize_target_id(raw)
            bare.add(norm)
    return bare, pairs


class ValueMixin:
    """Shared opt-in outcome ledger, EWMA realized value, and credit backpropagation mixin."""

    # ------------------------------------------------------------ DDL / schema

    async def create_outcome_events_table(
        self,
        realm: Optional[str] = None,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> None:
        """Create the opt-in append-only ``outcome_events`` ledger table and its indexes."""
        self._validate_identifier(table_name)
        if self.schema_per_realm:
            if not realm:
                raise PostGraphError(
                    "realm must be specified in schema_per_realm mode when creating outcome_events."
                )
            self._validate_identifier(realm)
            await self._sig_execute_ddl(f'CREATE SCHEMA IF NOT EXISTS "{realm}";')

        table_ref = self._get_table_ref(table_name, realm)
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {table_ref} (
            outcome_id BIGSERIAL PRIMARY KEY,
            realm TEXT NOT NULL,
            space VARCHAR(255) NOT NULL DEFAULT 'default',
            target_table TEXT NOT NULL,
            target_id TEXT NOT NULL,
            context TEXT NULL,
            predicted_value DOUBLE PRECISION NOT NULL,
            actual_value DOUBLE PRECISION NOT NULL,
            prediction_error DOUBLE PRECISION NOT NULL,
            outcome_kind TEXT NOT NULL DEFAULT 'explicit',
            weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
            attribution JSONB NOT NULL DEFAULT '[]'::jsonb,
            observed_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
        );
        """
        await self._sig_execute_ddl(ddl)

        idx_target = self._bounded_index_name(f"idx_{table_name}_target_ctx_obs")
        idx_ctx = self._bounded_index_name(f"idx_{table_name}_ctx_obs")
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_target}" ON {table_ref} '
            f"(realm, space, target_table, target_id, context, observed_at DESC);"
        )
        await self._sig_execute_ddl(
            f'CREATE INDEX IF NOT EXISTS "{idx_ctx}" ON {table_ref} '
            f"(realm, space, context, observed_at DESC);"
        )
        self._store_cached_column(realm, table_name, "outcome_id", True)

    async def _outcome_table_exists(
        self, conn, realm: str, table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE
    ) -> bool:
        return await self._table_has_column(conn, table_name, realm, "outcome_id")

    # ------------------------------------------ space-scoped signal primitives

    async def _atomic_apply_signal_scoped(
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
        space: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Atomically decay and add signal deltas on one row, strictly scoped by ``(realm, space)``."""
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
        params: Dict[str, Any] = {
            "realm": realm,
            "rid": record_id,
            "sig_name": signal_name,
            "delta_direct": float(delta_direct),
            "delta_prop": float(delta_propagated),
            "now_ts": ts_now,
            "now_iso": ts_now.isoformat(),
            "half_life": half_life_seconds,
            "squash": squash,
        }
        space_clause = ""
        if space is not None and space != "__all__":
            space_clause = " AND space = :space"
            params["space"] = space

        sql = f"""
        UPDATE {table_ref}
        SET signals = {expr},
            updated_at = CAST(:now_ts AS timestamptz)
        WHERE realm = :realm AND id = :rid{space_clause}
        RETURNING signals
        """
        row = await self._sig_fetchrow(conn, sql, params)
        if not row:
            return None
        return decode_signals(row["signals"]) or {}

    async def _atomic_set_direct_signal_scoped(
        self,
        conn,
        table_name: str,
        realm: str,
        record_id: int,
        signal_name: str,
        target_value: float,
        *,
        ts_now: datetime,
        half_life_seconds: Optional[float],
        squash: str,
        space: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Set a row's direct signal readout to *target_value* inside ``(realm, space)``."""
        table_ref = self._get_table_ref(table_name, realm)
        params: Dict[str, Any] = {"realm": realm, "rid": record_id}
        space_clause = ""
        if space is not None and space != "__all__":
            space_clause = " AND space = :space"
            params["space"] = space
        row = await self._sig_fetchrow(
            conn,
            f"SELECT signals FROM {table_ref} WHERE realm = :realm AND id = :rid{space_clause} FOR UPDATE",
            params,
        )
        if not row:
            return None
        cur_sig = decode_signals(row["signals"])
        cur_reading = evaluate_signal_channel(
            cur_sig,
            signal_name,
            now=ts_now,
            squash=squash,
            half_life_seconds=half_life_seconds,
        )
        target_z = inverse_squash(target_value, squash)
        delta_z = target_z - cur_reading.direct_z
        return await self._atomic_apply_signal_scoped(
            conn,
            table_name,
            realm,
            record_id,
            signal_name,
            delta_direct=delta_z,
            delta_propagated=0.0,
            ts_now=ts_now,
            half_life_seconds=half_life_seconds,
            squash=squash,
            space=space,
        )

    # ---------------------------------------------- internal ledger query helper

    async def _fetch_target_outcome_events(
        self,
        conn,
        realm: str,
        space: str,
        target_table: str,
        target_ids: Sequence[str],
        *,
        context: Optional[str],
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> Dict[str, List[OutcomeEvent]]:
        """Fetch relevant outcome_events rows for *target_ids* (exact context plus baseline)."""
        clean_ids = list(dict.fromkeys(_normalize_target_id(i) for i in target_ids if i is not None))
        grouped: Dict[str, List[OutcomeEvent]] = {tid: [] for tid in clean_ids}
        if not clean_ids:
            return grouped
        table_ref = self._get_table_ref(table_name, realm)
        eff_ctx = normalize_value_context(context)
        params: Dict[str, Any] = {
            "realm": realm,
            "space": space,
            "target_table": target_table,
            "target_ids": clean_ids,
        }
        if eff_ctx is None:
            ctx_clause = "context IS NULL"
        else:
            ctx_clause = "(context = :ctx OR context IS NULL)"
            params["ctx"] = eff_ctx

        sql = f"""
        SELECT outcome_id, realm, space, target_table, target_id, context,
               predicted_value, actual_value, prediction_error, outcome_kind,
               weight, attribution, observed_at, metadata
        FROM {table_ref}
        WHERE realm = :realm
          AND space = :space
          AND target_table = :target_table
          AND target_id = ANY(CAST(:target_ids AS text[]))
          AND {ctx_clause}
        ORDER BY observed_at ASC, outcome_id ASC
        """
        rows = await self._sig_fetch(conn, sql, params)
        for row in rows:
            ev = _row_to_outcome_event(row)
            grouped.setdefault(ev.target_id, []).append(ev)
        return grouped

    # --------------------------------------------------------- write & backprop

    async def record_outcome_event(
        self,
        realm: str,
        target_table: str,
        target_id: Union[str, int],
        actual_value: float,
        *,
        predicted_value: float = 0.0,
        context: Optional[str] = None,
        outcome_kind: str = "explicit",
        weight: float = 1.0,
        attribution: Optional[Sequence[Union[AttributionContributor, Dict[str, Any]]]] = None,
        backpropagate: bool = True,
        learning_rate: float = DEFAULT_VALUE_LEARNING_RATE,
        baseline_spillover: Optional[float] = None,
        half_life_seconds: Optional[float] = DEFAULT_VALUE_HALF_LIFE_SECONDS,
        prior_strength: float = DEFAULT_VALUE_PRIOR_STRENGTH,
        squash: str = "tanh",
        exclude_ids: Optional[Sequence[Union[str, int, Tuple[str, Union[str, int]]]]] = None,
        scale: str = "signed",
        space: Optional[str] = None,
        observed_at: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
        user_id: Optional[str] = None,
        domain_transfer_graph: Optional[DomainTransferGraph] = None,
        transferred_from_domains: Optional[Sequence[str]] = None,
        empirical_damping: float = 0.5,
    ) -> OutcomeReceipt:
        """Append an immutable outcome event and optionally backpropagate credit over Signals."""
        self._validate_identifier(target_table)
        self._validate_identifier(table_name)
        norm_target_id = _normalize_target_id(target_id)
        norm_actual = normalize_actual_value(actual_value, scale=scale)
        norm_predicted = validate_signed_value(predicted_value, name="predicted_value")
        delta = norm_actual - norm_predicted
        eff_ctx = normalize_value_context(context)
        eff_weight = validate_outcome_weight(weight)
        eff_hl = validate_half_life(half_life_seconds)
        eff_prior = validate_prior_strength(prior_strength)
        eff_squash = validate_squash(squash)
        eff_space = str(space).strip() if (space is not None and str(space).strip()) else "default"
        if eff_space == "__all__":
            raise ValueError("record_outcome_event requires a concrete space, not '__all__'.")

        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
            raise ValueError(f"learning_rate must be a non-negative number, got {learning_rate!r}.")
        lr = float(learning_rate)
        if not math.isfinite(lr) or lr < 0.0:
            raise ValueError(f"learning_rate must be finite and >= 0.0, got {learning_rate!r}.")

        # When domain_transfer_graph is active, default baseline_spillover to 0.0
        # so errors update only value_credit:<target_domain> and never leak into
        # global value_credit, source domains, or baseline integrity trust.
        raw_spill = (
            (0.0 if domain_transfer_graph is not None else DEFAULT_BASELINE_SPILLOVER)
            if baseline_spillover is None
            else baseline_spillover
        )
        if isinstance(raw_spill, bool) or not isinstance(raw_spill, (int, float)):
            raise ValueError(
                f"baseline_spillover must be in [0.0, 1.0], got {baseline_spillover!r}."
            )
        spill = float(raw_spill)
        if not math.isfinite(spill) or spill < 0.0 or spill > 1.0:
            raise ValueError(
                f"baseline_spillover must be in [0.0, 1.0], got {baseline_spillover!r}."
            )

        if not isinstance(outcome_kind, str) or not outcome_kind.strip():
            raise ValueError("outcome_kind must be a non-empty string.")
        eff_kind = outcome_kind.strip()

        contributors = coerce_attribution(attribution)
        for c in contributors:
            self._validate_identifier(c.table)
        if contributors:
            total_share = sum(c.share for c in contributors)
            if total_share > 1.0 + 1e-5:
                raise ValueError(
                    f"Sum of attribution shares must be <= 1.0, got {total_share:.6f}."
                )

        ts_obs = utc_now(observed_at)
        attr_json = json.dumps([c.to_dict() for c in contributors])
        meta_json = json.dumps(dict(metadata) if metadata else {})
        excluded_bare, excluded_pairs = _build_exclude_matchers(exclude_ids)

        # Auto-provision outcome_events ONLY when the client explicitly opted in and
        # we are not inside an already-open caller transaction.
        if (
            getattr(self, "enable_value_learning", False)
            and getattr(self, "_tx_user_id", None) is None
            and self._lookup_cached_column(realm, table_name, "outcome_id") is not True
        ):
            await self.create_outcome_events_table(realm=realm, table_name=table_name)

        table_ref = self._get_table_ref(table_name, realm)

        async def _op(conn):
            if not await self._outcome_table_exists(conn, realm, table_name):
                raise PostGraphError(
                    f"Outcome ledger table '{table_name}' does not exist for realm '{realm}'. "
                    f"Call create_outcome_events_table(realm={realm!r}) or initialize the client "
                    f"with enable_value_learning=True."
                )

            inserted = await self._sig_fetchrow(
                conn,
                f"""
                INSERT INTO {table_ref} (
                    realm, space, target_table, target_id, context,
                    predicted_value, actual_value, prediction_error,
                    outcome_kind, weight, attribution, observed_at, metadata
                ) VALUES (
                    :realm, :space, :target_table, :target_id, :context,
                    :predicted_value, :actual_value, :prediction_error,
                    :outcome_kind, :weight, CAST(:attribution AS jsonb),
                    CAST(:observed_at AS timestamptz), CAST(:metadata AS jsonb)
                )
                RETURNING outcome_id, observed_at
                """,
                {
                    "realm": realm,
                    "space": eff_space,
                    "target_table": target_table,
                    "target_id": norm_target_id,
                    "context": eff_ctx,
                    "predicted_value": norm_predicted,
                    "actual_value": norm_actual,
                    "prediction_error": delta,
                    "outcome_kind": eff_kind,
                    "weight": eff_weight,
                    "attribution": attr_json,
                    "observed_at": ts_obs,
                    "metadata": meta_json,
                },
            )
            assert inserted is not None
            outcome_id = int(inserted["outcome_id"])
            stored_obs = utc_now(inserted["observed_at"]) if inserted.get("observed_at") else ts_obs

            # Recompute realized value from the immutable ledger on the same connection.
            grouped = await self._fetch_target_outcome_events(
                conn,
                realm,
                eff_space,
                target_table,
                [norm_target_id],
                context=eff_ctx,
                table_name=table_name,
            )
            realized = evaluate_realized_value(
                target_table,
                norm_target_id,
                grouped.get(norm_target_id, []),
                context=eff_ctx,
                half_life_seconds=eff_hl,
                prior_strength=eff_prior,
                now=stored_obs,
            )

            # Update target's realized value signal channel(s) if the target table has signals.
            target_int_id = _try_parse_int_id(norm_target_id)
            if (
                target_int_id is not None
                and realized.value is not None
                and await self._table_has_signals(conn, target_table, realm)
            ):
                val_ch = value_channel_name(eff_ctx, prefix=DEFAULT_VALUE_CHANNEL)
                val_spec = await self._resolve_signal_spec(
                    conn,
                    realm,
                    val_ch,
                    half_life_seconds=eff_hl,
                    squash=eff_squash,
                )
                await self._atomic_set_direct_signal_scoped(
                    conn,
                    target_table,
                    realm,
                    target_int_id,
                    val_ch,
                    realized.value,
                    ts_now=stored_obs,
                    half_life_seconds=val_spec.half_life_seconds,
                    squash=val_spec.squash,
                    space=eff_space,
                )
                if eff_ctx is not None and spill > 0.0 and abs(delta) > 0.0 and lr > 0.0:
                    base_val_ch = value_channel_name(None, prefix=DEFAULT_VALUE_CHANNEL)
                    base_val_spec = await self._resolve_signal_spec(
                        conn,
                        realm,
                        base_val_ch,
                        half_life_seconds=eff_hl,
                        squash=eff_squash,
                    )
                    spill_target_delta = spill * lr * eff_weight * delta
                    await self._atomic_apply_signal_scoped(
                        conn,
                        target_table,
                        realm,
                        target_int_id,
                        base_val_ch,
                        delta_direct=spill_target_delta,
                        delta_propagated=0.0,
                        ts_now=stored_obs,
                        half_life_seconds=base_val_spec.half_life_seconds,
                        squash=base_val_spec.squash,
                        space=eff_space,
                    )

            # Attribution-weighted prediction-error credit backpropagation (propagate=False).
            credit_updates: List[CreditUpdate] = []
            skipped_ids: List[str] = []

            if backpropagate and contributors and lr > 0.0 and abs(delta) > 0.0:
                eligible: List[Tuple[str, int, AttributionContributor]] = []
                for c in contributors:
                    norm_cid = _normalize_target_id(c.id)
                    if (
                        c.id in excluded_bare
                        or norm_cid in excluded_bare
                        or (c.table, norm_cid) in excluded_pairs
                        or (c.table, c.id) in excluded_pairs
                    ):
                        skipped_ids.append(norm_cid)
                        continue
                    if c.share <= 0.0:
                        continue
                    cid_int = _try_parse_int_id(norm_cid)
                    if cid_int is None:
                        continue
                    eligible.append((c.table, cid_int, c))

                # Sort by (table, id) for deadlock-safe row locking under concurrent writes.
                eligible.sort(key=lambda item: (item[0], item[1]))

                credit_ch = value_credit_channel_name(eff_ctx, prefix=DEFAULT_VALUE_CREDIT_CHANNEL)
                credit_spec = await self._resolve_signal_spec(
                    conn,
                    realm,
                    credit_ch,
                    half_life_seconds=eff_hl,
                    squash=eff_squash,
                )
                base_credit_ch = value_credit_channel_name(
                    None, prefix=DEFAULT_VALUE_CREDIT_CHANNEL
                )
                base_credit_spec = (
                    await self._resolve_signal_spec(
                        conn,
                        realm,
                        base_credit_ch,
                        half_life_seconds=eff_hl,
                        squash=eff_squash,
                    )
                    if (eff_ctx is not None and spill > 0.0)
                    else None
                )

                for tbl, cid_int, c in eligible:
                    if not await self._table_has_signals(conn, tbl, realm):
                        continue
                    step = lr * eff_weight * c.share * delta
                    if abs(step) == 0.0:
                        continue
                    updated_sig = await self._atomic_apply_signal_scoped(
                        conn,
                        tbl,
                        realm,
                        cid_int,
                        credit_ch,
                        delta_direct=step,
                        delta_propagated=0.0,
                        ts_now=stored_obs,
                        half_life_seconds=credit_spec.half_life_seconds,
                        squash=credit_spec.squash,
                        space=eff_space,
                    )
                    if updated_sig is None:
                        continue
                    reading = evaluate_signal_channel(
                        updated_sig,
                        credit_ch,
                        now=stored_obs,
                        squash=credit_spec.squash,
                        half_life_seconds=credit_spec.half_life_seconds,
                    )
                    credit_updates.append(
                        CreditUpdate(
                            table=tbl,
                            id=str(cid_int),
                            role=c.role,
                            share=c.share,
                            channel=credit_ch,
                            delta_z=step,
                            new_value=reading.value,
                        )
                    )
                    if base_credit_spec is not None and spill > 0.0:
                        spill_step = spill * step
                        if abs(spill_step) > 0.0:
                            updated_base = await self._atomic_apply_signal_scoped(
                                conn,
                                tbl,
                                realm,
                                cid_int,
                                base_credit_ch,
                                delta_direct=spill_step,
                                delta_propagated=0.0,
                                ts_now=stored_obs,
                                half_life_seconds=base_credit_spec.half_life_seconds,
                                squash=base_credit_spec.squash,
                                space=eff_space,
                            )
                            if updated_base is not None:
                                base_reading = evaluate_signal_channel(
                                    updated_base,
                                    base_credit_ch,
                                    now=stored_obs,
                                    squash=base_credit_spec.squash,
                                    half_life_seconds=base_credit_spec.half_life_seconds,
                                )
                                credit_updates.append(
                                    CreditUpdate(
                                        table=tbl,
                                        id=str(cid_int),
                                        role=c.role,
                                        share=c.share,
                                        channel=base_credit_ch,
                                        delta_z=spill_step,
                                        new_value=base_reading.value,
                                    )
                                )

            return OutcomeReceipt(
                outcome_id=outcome_id,
                realm=realm,
                space=eff_space,
                target_table=target_table,
                target_id=norm_target_id,
                context=eff_ctx,
                predicted_value=norm_predicted,
                actual_value=norm_actual,
                prediction_error=delta,
                outcome_kind=eff_kind,
                weight=eff_weight,
                observed_at=stored_obs,
                updated_realized_value=realized,
                credit_updates=credit_updates,
                skipped_contributor_ids=skipped_ids,
            )

        receipt = await self._run_in_tx(_op, user_id, op="record_outcome_event", realm=realm)
        if (
            domain_transfer_graph is not None
            and eff_ctx is not None
            and transferred_from_domains
        ):
            apply_empirical_damping_on_miss(
                domain_transfer_graph,
                target_domain=eff_ctx,
                source_domains=transferred_from_domains,
                predicted_value=norm_predicted,
                actual_value=norm_actual,
                damping=empirical_damping,
            )
        return receipt

    # ------------------------------------------------------ read & audit APIs

    async def get_realized_value(
        self,
        realm: str,
        target_table: str,
        target_id: Union[str, int],
        *,
        context: Optional[str] = None,
        half_life_seconds: Optional[float] = DEFAULT_VALUE_HALF_LIFE_SECONDS,
        prior_strength: float = DEFAULT_VALUE_PRIOR_STRENGTH,
        prior_mean: float = 0.0,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> RealizedValue:
        """Return time-decayed EWMA realized value for one target in ``(realm, space)``."""
        self._validate_identifier(target_table)
        self._validate_identifier(table_name)
        norm_tid = _normalize_target_id(target_id)
        eff_ctx = normalize_value_context(context)
        eff_hl = validate_half_life(half_life_seconds)
        eff_prior = validate_prior_strength(prior_strength)
        eff_pm = validate_signed_value(prior_mean, name="prior_mean")
        eff_space = str(space).strip() if (space is not None and str(space).strip()) else "default"
        ts_now = utc_now(now)

        async def _op(conn):
            if not await self._outcome_table_exists(conn, realm, table_name):
                return evaluate_realized_value(
                    target_table,
                    norm_tid,
                    [],
                    context=eff_ctx,
                    half_life_seconds=eff_hl,
                    prior_strength=eff_prior,
                    prior_mean=eff_pm,
                    now=ts_now,
                )
            grouped = await self._fetch_target_outcome_events(
                conn,
                realm,
                eff_space,
                target_table,
                [norm_tid],
                context=eff_ctx,
                table_name=table_name,
            )
            return evaluate_realized_value(
                target_table,
                norm_tid,
                grouped.get(norm_tid, []),
                context=eff_ctx,
                half_life_seconds=eff_hl,
                prior_strength=eff_prior,
                prior_mean=eff_pm,
                now=ts_now,
            )

        return await self._run_read(_op, op="get_realized_value", realm=realm)

    async def get_realized_values_batch(
        self,
        realm: str,
        target_table: str,
        target_ids: Sequence[Union[str, int]],
        *,
        context: Optional[str] = None,
        half_life_seconds: Optional[float] = DEFAULT_VALUE_HALF_LIFE_SECONDS,
        prior_strength: float = DEFAULT_VALUE_PRIOR_STRENGTH,
        prior_mean: float = 0.0,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> Dict[str, RealizedValue]:
        """Batch-evaluate realized values for many targets in one database read."""
        self._validate_identifier(target_table)
        self._validate_identifier(table_name)
        clean_ids = list(dict.fromkeys(_normalize_target_id(i) for i in target_ids if i is not None))
        if not clean_ids:
            return {}
        eff_ctx = normalize_value_context(context)
        eff_hl = validate_half_life(half_life_seconds)
        eff_prior = validate_prior_strength(prior_strength)
        eff_pm = validate_signed_value(prior_mean, name="prior_mean")
        eff_space = str(space).strip() if (space is not None and str(space).strip()) else "default"
        ts_now = utc_now(now)

        async def _op(conn):
            if not await self._outcome_table_exists(conn, realm, table_name):
                return {
                    tid: evaluate_realized_value(
                        target_table,
                        tid,
                        [],
                        context=eff_ctx,
                        half_life_seconds=eff_hl,
                        prior_strength=eff_prior,
                        prior_mean=eff_pm,
                        now=ts_now,
                    )
                    for tid in clean_ids
                }
            grouped = await self._fetch_target_outcome_events(
                conn,
                realm,
                eff_space,
                target_table,
                clean_ids,
                context=eff_ctx,
                table_name=table_name,
            )
            return {
                tid: evaluate_realized_value(
                    target_table,
                    tid,
                    grouped.get(tid, []),
                    context=eff_ctx,
                    half_life_seconds=eff_hl,
                    prior_strength=eff_prior,
                    prior_mean=eff_pm,
                    now=ts_now,
                )
                for tid in clean_ids
            }

        return await self._run_read(_op, op="get_realized_values_batch", realm=realm)

    async def get_outcome_prior_mean(
        self,
        realm: str,
        *,
        context: Optional[str] = None,
        space: Optional[str] = None,
        half_life_seconds: Optional[float] = DEFAULT_VALUE_HALF_LIFE_SECONDS,
        min_context_samples: int = 3,
        as_of: Optional[datetime] = None,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> Tuple[float, int]:
        """Compute continuous-time decayed empirical-Bayes prior mean in ``(realm, space)``.

        When *context* is provided and at least *min_context_samples* rows match
        that context in ``(realm, space)``, returns ``(context_decayed_mean, count)``.
        Otherwise falls back to the space-wide decayed mean across all outcome rows
        in ``(realm, space)``. Returns ``(0.0, 0)`` when no rows exist or the
        outcome ledger table has not been provisioned.
        """
        self._validate_identifier(table_name)
        eff_ctx = normalize_value_context(context)
        eff_hl = validate_half_life(half_life_seconds)
        if (
            isinstance(min_context_samples, bool)
            or not isinstance(min_context_samples, int)
            or min_context_samples < 1
        ):
            raise ValueError(
                f"min_context_samples must be an integer >= 1, got {min_context_samples!r}."
            )
        eff_space = str(space).strip() if (space is not None and str(space).strip()) else "default"
        ts_now = utc_now(as_of)

        def _decayed_mean(sub_rows: Sequence[Dict[str, Any]]) -> Tuple[float, int]:
            w_sum = 0.0
            wy_sum = 0.0
            for r in sub_rows:
                raw_obs = r.get("observed_at")
                obs_ts = utc_now(raw_obs) if isinstance(raw_obs, datetime) else ts_now
                d = decay_factor(obs_ts, ts_now, eff_hl)
                w_eff = float(r.get("weight", 1.0)) * d
                if w_eff > 0.0:
                    w_sum += w_eff
                    wy_sum += w_eff * float(r["actual_value"])
            if w_sum <= 0.0:
                return 0.0, 0
            mean_val = max(-1.0, min(1.0, wy_sum / w_sum))
            return mean_val, len(sub_rows)

        async def _op(conn):
            if not await self._outcome_table_exists(conn, realm, table_name):
                return 0.0, 0
            table_ref = self._get_table_ref(table_name, realm)
            clauses = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm}
            if eff_space != "__all__":
                clauses.append("space = :space")
                params["space"] = eff_space
            if as_of is not None:
                clauses.append("observed_at <= CAST(:as_of AS timestamptz)")
                params["as_of"] = ts_now

            sql = f"""
            SELECT context, actual_value, weight, observed_at
            FROM {table_ref}
            WHERE {' AND '.join(clauses)}
            """
            rows = await self._sig_fetch(conn, sql, params)
            if not rows:
                return 0.0, 0

            if eff_ctx is not None:
                ctx_rows = [
                    r for r in rows if normalize_value_context(r.get("context")) == eff_ctx
                ]
                if len(ctx_rows) >= min_context_samples:
                    return _decayed_mean(ctx_rows)

            return _decayed_mean(rows)

        return await self._run_read(_op, op="get_outcome_prior_mean", realm=realm)

    async def list_outcome_events(
        self,
        realm: str,
        target_table: Optional[str] = None,
        target_id: Optional[Union[str, int]] = None,
        *,
        context: Optional[str] = None,
        baseline_only: bool = False,
        space: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> List[OutcomeEvent]:
        """List append-only outcome ledger rows scoped to ``(realm, space)`` (newest first)."""
        self._validate_identifier(table_name)
        if target_table is not None:
            self._validate_identifier(target_table)
        eff_ctx = normalize_value_context(context)
        eff_space = str(space).strip() if (space is not None and str(space).strip()) else "default"
        eff_limit = max(1, int(limit))
        eff_offset = max(0, int(offset))

        async def _op(conn):
            if not await self._outcome_table_exists(conn, realm, table_name):
                return []
            table_ref = self._get_table_ref(table_name, realm)
            clauses = ["realm = :realm"]
            params: Dict[str, Any] = {
                "realm": realm,
                "limit": eff_limit,
                "offset": eff_offset,
            }
            if eff_space != "__all__":
                clauses.append("space = :space")
                params["space"] = eff_space
            if target_table is not None:
                clauses.append("target_table = :target_table")
                params["target_table"] = target_table
            if target_id is not None:
                clauses.append("target_id = :target_id")
                params["target_id"] = _normalize_target_id(target_id)
            if eff_ctx is not None:
                clauses.append("context = :ctx")
                params["ctx"] = eff_ctx
            elif baseline_only:
                clauses.append("context IS NULL")

            sql = f"""
            SELECT outcome_id, realm, space, target_table, target_id, context,
                   predicted_value, actual_value, prediction_error, outcome_kind,
                   weight, attribution, observed_at, metadata
            FROM {table_ref}
            WHERE {' AND '.join(clauses)}
            ORDER BY observed_at DESC, outcome_id DESC
            LIMIT :limit OFFSET :offset
            """
            rows = await self._sig_fetch(conn, sql, params)
            return [_row_to_outcome_event(r) for r in rows]

        return await self._run_read(_op, op="list_outcome_events", realm=realm)

    async def get_outcome_history(
        self,
        realm: str,
        target_table: str,
        target_id: Union[str, int],
        *,
        context: Optional[str] = None,
        baseline_only: bool = False,
        space: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> List[OutcomeEvent]:
        """Return immutable outcome history for one target (newest first)."""
        return await self.list_outcome_events(
            realm,
            target_table=target_table,
            target_id=target_id,
            context=context,
            baseline_only=baseline_only,
            space=space,
            limit=limit,
            offset=offset,
            table_name=table_name,
        )

    async def get_value_calibration_stats(
        self,
        realm: str,
        *,
        context: Optional[str] = None,
        baseline_only: bool = False,
        target_table: Optional[str] = None,
        space: Optional[str] = None,
        window_days: Optional[float] = None,
        now: Optional[datetime] = None,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> CalibrationStats:
        """Compute MAE, RMSE, mean bias, and early-vs-late MAE over recorded outcomes."""
        self._validate_identifier(table_name)
        if target_table is not None:
            self._validate_identifier(target_table)
        eff_ctx = normalize_value_context(context)
        eff_space = str(space).strip() if (space is not None and str(space).strip()) else "default"
        ts_now = utc_now(now)
        if window_days is not None:
            if isinstance(window_days, bool) or not isinstance(window_days, (int, float)):
                raise ValueError(f"window_days must be a positive number, got {window_days!r}.")
            if not math.isfinite(window_days) or float(window_days) <= 0.0:
                raise ValueError(f"window_days must be > 0.0, got {window_days!r}.")

        async def _op(conn):
            if not await self._outcome_table_exists(conn, realm, table_name):
                return compute_calibration_stats(
                    [],
                    context=eff_ctx,
                    space=eff_space,
                    window_days=window_days,
                    now=ts_now,
                )
            table_ref = self._get_table_ref(table_name, realm)
            clauses = ["realm = :realm"]
            params: Dict[str, Any] = {"realm": realm}
            if eff_space != "__all__":
                clauses.append("space = :space")
                params["space"] = eff_space
            if target_table is not None:
                clauses.append("target_table = :target_table")
                params["target_table"] = target_table
            if eff_ctx is not None:
                clauses.append("context = :ctx")
                params["ctx"] = eff_ctx
            elif baseline_only:
                clauses.append("context IS NULL")
            if window_days is not None:
                cutoff = ts_now - timedelta(days=float(window_days))
                clauses.append("observed_at >= CAST(:cutoff AS timestamptz)")
                params["cutoff"] = cutoff

            sql = f"""
            SELECT outcome_id, realm, space, target_table, target_id, context,
                   predicted_value, actual_value, prediction_error, outcome_kind,
                   weight, attribution, observed_at, metadata
            FROM {table_ref}
            WHERE {' AND '.join(clauses)}
            ORDER BY observed_at ASC, outcome_id ASC
            """
            rows = await self._sig_fetch(conn, sql, params)
            events = [_row_to_outcome_event(r) for r in rows]
            return compute_calibration_stats(
                events,
                context=eff_ctx,
                space=eff_space,
                window_days=window_days,
                now=ts_now,
            )

        return await self._run_read(_op, op="get_value_calibration_stats", realm=realm)

    # ------------------------------------------ generic neighborhood & kNN APIs

    async def get_signal_neighborhood(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        *,
        policy: Optional[RipplePolicy] = None,
        direction_override: Optional[str] = None,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> List[Tuple[Vertex, float]]:
        """Collect 1-to-N-hop active neighbors and attenuation weights in one read transaction.

        Returns ``[(Vertex, attenuation_weight), ...]`` sorted by ``abs(weight)`` descending.
        Each returned ``Vertex`` includes its ``signals`` dict when the neighbor table has signals.
        """
        self._validate_identifier(table_name)
        vid_int = _parse_int_id(vertex_id)
        ts_now = utc_now(now)
        eff_pol = policy if policy is not None else RipplePolicy()

        async def _op(conn):
            need_emb = bool(eff_pol.use_embedding_similarity or eff_pol.metric_fn is not None)
            origin = await self._fetch_vertex_for_signal(
                conn, table_name, realm, vid_int, need_embedding=need_emb
            )
            if origin is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )
            weights, _, _, _, vmap = await self._compute_vertex_wave(
                conn,
                realm,
                origin,
                1.0,
                eff_pol,
                ts_now=ts_now,
                direction_override=direction_override,
                space=space,
                collect_vertices=True,
            )
            out: List[Tuple[Vertex, float]] = []
            for key, weight in weights.items():
                nv = vmap.get(key)
                if nv is not None:
                    out.append((nv, float(weight)))
            out.sort(key=lambda pair: (-abs(pair[1]), pair[0].table_name or "", str(pair[0].id)))
            return out

        return await self._run_read(_op, op="get_signal_neighborhood", realm=realm)

    async def search_similar_with_realized_value(
        self,
        target_table: str,
        realm: str,
        query_vector: Sequence[float],
        *,
        top_k: int = 5,
        context: Optional[str] = None,
        exclude_target_ids: Optional[Sequence[Union[str, int]]] = None,
        half_life_seconds: Optional[float] = DEFAULT_VALUE_HALF_LIFE_SECONDS,
        prior_strength: float = DEFAULT_VALUE_PRIOR_STRENGTH,
        space: Optional[str] = None,
        distance_metric: str = "cosine",
        column_name: str = "embedding",
        is_edge: bool = False,
        where: Optional[List[tuple]] = None,
        now: Optional[datetime] = None,
        table_name: str = DEFAULT_OUTCOME_EVENTS_TABLE,
    ) -> List[Tuple[Union[Vertex, Edge], float, RealizedValue]]:
        """Find top-k vector-similar records that already have recorded outcomes in ``(realm, space)``.

        Uses pgvector distance search restricted via ``EXISTS`` against ``outcome_events``
        so only experienced items are returned, then evaluates exact time-decayed EWMA
        realized values for each match within the same read transaction.
        """
        self._validate_identifier(target_table)
        self._validate_identifier(column_name)
        self._validate_identifier(table_name)
        if not query_vector or top_k <= 0:
            return []
        eff_ctx = normalize_value_context(context)
        eff_hl = validate_half_life(half_life_seconds)
        eff_prior = validate_prior_strength(prior_strength)
        eff_space = str(space).strip() if (space is not None and str(space).strip()) else "default"
        ts_now = utc_now(now)

        op = "<=>"
        if distance_metric == "l2":
            op = "<->"
        elif distance_metric == "inner_product":
            op = "<#>"
        elif distance_metric != "cosine":
            raise ValueError(
                f"Invalid distance_metric {distance_metric!r}. Expected 'cosine', 'l2', or 'inner_product'."
            )

        vec_str = f"[{','.join(str(float(x)) for x in query_vector)}]"
        excl_ints: List[int] = []
        if exclude_target_ids:
            for raw_id in exclude_target_ids:
                parsed = _try_parse_int_id(raw_id)
                if parsed is not None:
                    excl_ints.append(parsed)

        async def _op(conn):
            if not await self._outcome_table_exists(conn, realm, table_name):
                return []
            if not await self._table_has_column(conn, target_table, realm, column_name):
                return []

            t_ref = self._get_table_ref(target_table, realm)
            oe_ref = self._get_table_ref(table_name, realm)
            has_sig = await self._table_has_signals(conn, target_table, realm)
            sig_col = ", t.signals AS signals" if has_sig else ""

            params: Dict[str, Any] = {
                "realm": realm,
                "target_table": target_table,
                "qvec": vec_str,
                "top_k": int(top_k),
            }
            clauses = [
                "t.realm = :realm",
                f't."{column_name}" IS NOT NULL',
            ]
            oe_clauses = [
                "oe.realm = t.realm",
                "oe.target_table = :target_table",
                "oe.target_id = t.id::text",
            ]
            if eff_space != "__all__":
                clauses.append("t.space = :space")
                oe_clauses.append("oe.space = :space")
                params["space"] = eff_space
            else:
                oe_clauses.append("oe.space = t.space")

            if eff_ctx is None:
                oe_clauses.append("oe.context IS NULL")
            else:
                oe_clauses.append("(oe.context = :ctx OR oe.context IS NULL)")
                params["ctx"] = eff_ctx

            if excl_ints:
                clauses.append("NOT (t.id = ANY(CAST(:excl_ids AS bigint[])))")
                params["excl_ids"] = excl_ints

            if where:
                for idx, pred in enumerate(where):
                    if not isinstance(pred, tuple) or len(pred) != 3:
                        raise ValueError(f"where predicates must be 3-tuples, got {pred!r}.")
                    key, wop, wval = pred
                    self._validate_payload_key(key)
                    p_expr = f"t.payload->>'{key}'"
                    wop_low = str(wop).lower()
                    if wop_low == "is_null":
                        clauses.append(f"({p_expr}) IS NULL")
                    elif wop_low == "is_not_null":
                        clauses.append(f"({p_expr}) IS NOT NULL")
                    elif wop_low in ("=", "=="):
                        pname = f"_w_{idx}"
                        params[pname] = str(wval)
                        clauses.append(f"({p_expr}) = :{pname}")
                    elif wop_low in ("!=", "<>"):
                        pname = f"_w_{idx}"
                        params[pname] = str(wval)
                        clauses.append(f"({p_expr}) <> :{pname}")
                    else:
                        raise ValueError(
                            f"Unsupported where operator {wop!r} in search_similar_with_realized_value."
                        )

            clauses.append(f"EXISTS (SELECT 1 FROM {oe_ref} oe WHERE {' AND '.join(oe_clauses)})")

            if is_edge:
                select_cols = (
                    f"t.id, t.space, t.fqid, t.from_id, t.to_id, t.relation_type, "
                    f"t.payload, t.created_at, t.updated_at, t.uuid::text AS uuid_text{sig_col}"
                )
            else:
                select_cols = (
                    f"t.id, t.space, t.fqid, t.payload, t.created_at, t.updated_at, "
                    f"t.uuid::text AS uuid_text{sig_col}"
                )

            sql = f"""
            SELECT {select_cols},
                   (t."{column_name}" {op} CAST(:qvec AS vector)) AS distance
            FROM {t_ref} t
            WHERE {' AND '.join(clauses)}
            ORDER BY distance ASC, t.id ASC
            LIMIT :top_k
            """
            rows = await self._sig_fetch(conn, sql, params)
            if not rows:
                return []

            matched_ids = [str(r["id"]) for r in rows]
            if eff_space == "__all__":
                # Group by each row's space when querying across all spaces.
                events_by_id: Dict[str, List[OutcomeEvent]] = {}
                by_space: Dict[str, List[str]] = {}
                for r in rows:
                    sp = str(r.get("space") or "default")
                    by_space.setdefault(sp, []).append(str(r["id"]))
                for sp, sids in by_space.items():
                    part = await self._fetch_target_outcome_events(
                        conn,
                        realm,
                        sp,
                        target_table,
                        sids,
                        context=eff_ctx,
                        table_name=table_name,
                    )
                    events_by_id.update(part)
            else:
                events_by_id = await self._fetch_target_outcome_events(
                    conn,
                    realm,
                    eff_space,
                    target_table,
                    matched_ids,
                    context=eff_ctx,
                    table_name=table_name,
                )

            out: List[Tuple[Union[Vertex, Edge], float, RealizedValue]] = []
            for r in rows:
                rid = str(r["id"])
                rv = evaluate_realized_value(
                    target_table,
                    rid,
                    events_by_id.get(rid, []),
                    context=eff_ctx,
                    half_life_seconds=eff_hl,
                    prior_strength=eff_prior,
                    now=ts_now,
                )
                if rv.value is None:
                    continue
                if is_edge:
                    obj: Union[Vertex, Edge] = Edge(
                        realm=realm,
                        id=rid,
                        space=r.get("space") or "default",
                        fqid=r["fqid"],
                        from_id=str(r["from_id"]),
                        to_id=str(r["to_id"]),
                        relation_type=r["relation_type"],
                        payload=_parse_payload(r["payload"]),
                        created_at=r["created_at"],
                        updated_at=r["updated_at"],
                        table_name=target_table,
                        uuid=str(r["uuid_text"]) if r.get("uuid_text") else None,
                        signals=decode_signals(r["signals"]) if has_sig else None,
                        _client=self,
                    )
                else:
                    obj = Vertex(
                        realm=realm,
                        id=rid,
                        space=r.get("space") or "default",
                        fqid=r["fqid"],
                        payload=_parse_payload(r["payload"]),
                        created_at=r["created_at"],
                        updated_at=r["updated_at"],
                        table_name=target_table,
                        uuid=str(r["uuid_text"]) if r.get("uuid_text") else None,
                        signals=decode_signals(r["signals"]) if has_sig else None,
                        _client=self,
                    )
                out.append((obj, float(r["distance"]), rv))
            return out

        return await self._run_read(_op, op="search_similar_with_realized_value", realm=realm)


__all__ = ["ValueMixin"]
