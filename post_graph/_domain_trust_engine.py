"""Shared read-time Domain-Scoped Transferable Trust mixin for AsyncPostGraph and SQLAlchemyPostGraph.

Provides ``infer_domain_trust`` with full backend parity, zero new database
tables, zero write amplification, and strict asymmetric negative clamping on
multi-hop interpersonal endorsement walks.
"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime
from typing import Any, Dict, Optional, Sequence, Set, Tuple, Union

from post_graph._signals_engine import _parse_int_id
from post_graph.domain_trust import (
    DEFAULT_ENDORSEMENT_PREDICATES,
    DEFAULT_INTEGRITY_CHANNEL,
    DomainTransferGraph,
    DomainTrustReading,
    MultihopContribution,
    _channel_precision,
    _transferred_precision,
    evaluate_domain_trust,
)
from post_graph.errors import VertexNotFoundError
from post_graph.signals import evaluate_signal_channel, utc_now
from post_graph.value import DEFAULT_VALUE_CREDIT_CHANNEL


def _try_parse_int_id(raw_id: Union[str, int]) -> Optional[int]:
    try:
        return _parse_int_id(raw_id)
    except (TypeError, ValueError):
        return None


def _is_active_payload(payload: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(payload, dict):
        return True
    if payload.get("superseded_by") or payload.get("t_expired") or payload.get("dormant_since"):
        return False
    if payload.get("negated"):
        return False
    return True


def _extract_edge_endorsement_weight(
    edge: Any,
    *,
    integrity_channel: str,
    ts_now: datetime,
) -> float:
    """Resolve signed endorsement weight in ``[-1.0, 1.0]`` from edge signals or payload."""
    signals = getattr(edge, "signals", None)
    if isinstance(signals, dict) and integrity_channel in signals:
        r = evaluate_signal_channel(signals, integrity_channel, now=ts_now)
        if r.updated_at is not None and abs(r.direct_z + r.propagated_z) > 1e-9:
            return max(-1.0, min(1.0, float(r.value)))

    payload = getattr(edge, "payload", None)
    if isinstance(payload, dict):
        for key in ("weight", "confidence"):
            raw = payload.get(key)
            if raw is None or isinstance(raw, bool):
                continue
            if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                return max(-1.0, min(1.0, float(raw)))
    return 1.0


class DomainTrustMixin:
    """Shared read-time Domain-Scoped Transferable Trust inference mixin."""

    async def infer_domain_trust(
        self,
        table_name: str,
        realm: str,
        vertex_id: Union[str, int],
        domain: str,
        *,
        transfer_graph: Optional[DomainTransferGraph] = None,
        edge_tables: Optional[Sequence[str]] = None,
        endorsement_predicates: Sequence[str] = DEFAULT_ENDORSEMENT_PREDICATES,
        max_hops: int = 2,
        hop_decay: float = 0.5,
        space: Optional[str] = None,
        now: Optional[datetime] = None,
        integrity_channel: str = DEFAULT_INTEGRITY_CHANNEL,
        credit_prefix: str = DEFAULT_VALUE_CREDIT_CHANNEL,
        multihop_direct_threshold: float = 2.0,
    ) -> DomainTrustReading:
        """Infer orthogonal integrity and domain-scoped competence trust at read time.

        1. Reads the vertex's own ``signals`` (``trust`` + ``value_credit:<d>``)
           and computes direct plus cross-domain transferred competence lazily
           against *transfer_graph* (zero write amplification).
        2. When *edge_tables* is provided and direct domain evidence is absent or
           sparse, runs a read-time interpersonal endorsement BFS up to
           ``max_hops`` strictly along *endorsement_predicates*, honoring
           optional ``edge.payload["domain"]`` via ``transfer_graph.affinity``
           and clamping intermediate forwarding trust to ``max(0.0, ...)`` so
           distrust never double-negates into positive trust.
        """
        self._validate_identifier(table_name)
        vid_int = _parse_int_id(vertex_id)
        if isinstance(max_hops, bool) or not isinstance(max_hops, int) or max_hops < 0:
            raise ValueError(f"max_hops must be an integer >= 0, got {max_hops!r}.")
        if (
            isinstance(hop_decay, bool)
            or not isinstance(hop_decay, (int, float))
            or not math.isfinite(float(hop_decay))
            or float(hop_decay) <= 0.0
            or float(hop_decay) > 1.0
        ):
            raise ValueError(f"hop_decay must be in (0.0, 1.0], got {hop_decay!r}.")
        eff_hop_decay = float(hop_decay)

        dtg = transfer_graph if transfer_graph is not None else DomainTransferGraph()
        norm_domain = dtg.resolve_domain(domain)
        ts_now = utc_now(now)

        eff_edge_tables: Optional[Tuple[str, ...]] = None
        if edge_tables is not None:
            cleaned_et = tuple(str(et) for et in edge_tables if et)
            for et in cleaned_et:
                self._validate_identifier(et)
            eff_edge_tables = cleaned_et

        allowed_preds: Set[str] = {
            str(p).strip().lower()
            for p in (endorsement_predicates or ())
            if p and str(p).strip()
        }

        async def _op(conn):
            origin = await self._fetch_vertex_for_signal(
                conn,
                table_name,
                realm,
                vid_int,
                need_embedding=False,
            )
            if origin is None:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in table '{table_name}', realm '{realm}'."
                )
            if space is not None and space != "__all__" and origin.space != space:
                raise VertexNotFoundError(
                    f"Vertex '{vertex_id}' not found in space '{space}' of table '{table_name}'."
                )

            base_reading = evaluate_domain_trust(
                origin.signals,
                norm_domain,
                dtg,
                now=ts_now,
                integrity_channel=integrity_channel,
                credit_prefix=credit_prefix,
                target_table=table_name,
                target_id=str(origin.id),
            )

            need_multihop = (
                eff_edge_tables is not None
                and len(eff_edge_tables) > 0
                and max_hops > 0
                and bool(allowed_preds)
                and (
                    not base_reading.has_direct_evidence
                    or base_reading.direct_precision < float(multihop_direct_threshold)
                )
            )
            if not need_multihop:
                return base_reading

            eff_space = origin.space if space is None else space
            origin_key = (table_name, str(origin.id))
            best_forward: Dict[Tuple[str, str], float] = {origin_key: 1.0}
            best_contrib: Dict[Tuple[str, str], MultihopContribution] = {}
            queue: deque[Tuple[str, int, int, float]] = deque(
                [(table_name, vid_int, 0, 1.0)]
            )

            while queue:
                cur_table, cur_id_int, cur_hop, cur_path_att = queue.popleft()
                if cur_hop >= max_hops:
                    continue

                neighbors = await self._fetch_signal_neighbors(
                    conn,
                    realm,
                    cur_table,
                    cur_id_int,
                    edge_tables=eff_edge_tables,
                    direction="both",
                    need_embedding=False,
                    space=eff_space,
                )
                cur_id_str = str(cur_id_int)

                for nbr_v, edge in neighbors:
                    if not _is_active_payload(edge.payload):
                        continue
                    if isinstance(nbr_v.payload, dict) and nbr_v.payload.get("dormant_since"):
                        continue

                    rel = str(edge.relation_type or "").strip().lower()
                    if rel not in allowed_preds:
                        continue

                    # Passive predicates (e.g. recommended_by, endorsed_by) point target -> endorser;
                    # active predicates (e.g. trusts, endorsed, vouched_for) point endorser -> target.
                    if rel.endswith("_by"):
                        if str(edge.from_id) != cur_id_str or str(edge.to_id) != str(nbr_v.id):
                            continue
                    else:
                        if str(edge.to_id) != cur_id_str or str(edge.from_id) != str(nbr_v.id):
                            continue

                    nbr_table = nbr_v.table_name or table_name
                    nbr_id_str = str(nbr_v.id)
                    nbr_key = (nbr_table, nbr_id_str)
                    if nbr_key == origin_key:
                        continue

                    # Honor optional edge-level domain scoping via transfer_graph.affinity.
                    edge_payload = edge.payload if isinstance(edge.payload, dict) else {}
                    raw_edge_domain = edge_payload.get("domain")
                    edge_dom_canon: Optional[str] = None
                    edge_aff = 1.0
                    if isinstance(raw_edge_domain, str) and raw_edge_domain.strip():
                        aff_res = dtg.affinity(raw_edge_domain, norm_domain)
                        edge_aff = aff_res.affinity
                        edge_dom_canon = aff_res.source_domain
                        if edge_aff <= 0.0:
                            continue

                    edge_w = _extract_edge_endorsement_weight(
                        edge, integrity_channel=integrity_channel, ts_now=ts_now
                    )
                    if abs(edge_w) <= 1e-9:
                        continue

                    u_eval = evaluate_domain_trust(
                        nbr_v.signals,
                        norm_domain,
                        dtg,
                        now=ts_now,
                        integrity_channel=integrity_channel,
                        credit_prefix=credit_prefix,
                        target_table=nbr_table,
                        target_id=nbr_id_str,
                    )
                    u_has_comp = u_eval.has_direct_evidence or u_eval.has_transferred_evidence
                    u_comp = u_eval.competence_trust
                    u_prec = u_eval.direct_precision + u_eval.transferred_precision
                    u_integ = u_eval.integrity_trust

                    nxt_hop = cur_hop + 1
                    step_scale = cur_path_att * eff_hop_decay * edge_aff
                    nbr_label = str(
                        (nbr_v.payload or {}).get("name")
                        or (nbr_v.payload or {}).get("label")
                        or nbr_id_str
                    )
                    src_doms = tuple(
                        sorted(
                            {
                                str(d["source_domain"])
                                for d in u_eval.evidence_details
                                if d.get("source_domain")
                            }
                        )
                    )

                    # Contribution under the Asymmetric Negative Rule:
                    # - Positive endorsement from a positively competent endorser confers attenuated positive trust.
                    # - Negative endorsement from a positively credible endorser confers attenuated negative trust.
                    # - Distrusted endorsers (competence <= 0 or negative integrity) are clamped to 0.0
                    #   and NEVER double-negate (-0.8 * -0.8 never becomes +0.64).
                    cand_contrib: Optional[MultihopContribution] = None
                    if edge_w > 0.0:
                        if u_has_comp and u_comp > 0.0:
                            integ_gate = 1.0 if u_integ >= 0.0 else max(0.0, 1.0 + u_integ)
                            eff_scale = step_scale * edge_w * integ_gate
                            if eff_scale > 1e-6:
                                c_val = max(-1.0, min(1.0, eff_scale * u_comp))
                                c_prec = _transferred_precision(eff_scale, u_prec)
                                if c_prec > 0.0:
                                    cand_contrib = MultihopContribution(
                                        table=nbr_table,
                                        vertex_id=nbr_id_str,
                                        label=nbr_label,
                                        hop=nxt_hop,
                                        predicate=rel,
                                        value=c_val,
                                        precision=c_prec,
                                        path_attenuation=eff_scale,
                                        edge_domain=edge_dom_canon,
                                        edge_affinity=edge_aff,
                                        source_domains=src_doms,
                                    )
                    else:
                        u_cred = max(0.0, u_comp) if u_has_comp else max(0.0, u_integ)
                        if u_cred > 0.0:
                            eff_scale = step_scale * u_cred
                            if eff_scale > 1e-6:
                                c_val = max(-1.0, min(1.0, eff_scale * edge_w))
                                base_p = u_prec if u_has_comp else _channel_precision(abs(u_integ))
                                c_prec = _transferred_precision(eff_scale * abs(edge_w), base_p)
                                if c_prec > 0.0:
                                    cand_contrib = MultihopContribution(
                                        table=nbr_table,
                                        vertex_id=nbr_id_str,
                                        label=nbr_label,
                                        hop=nxt_hop,
                                        predicate=rel,
                                        value=c_val,
                                        precision=c_prec,
                                        path_attenuation=eff_scale * abs(edge_w),
                                        edge_domain=edge_dom_canon,
                                        edge_affinity=edge_aff,
                                        source_domains=src_doms,
                                    )

                    if cand_contrib is not None:
                        prev = best_contrib.get(nbr_key)
                        if prev is None or (
                            cand_contrib.precision > prev.precision
                            or (
                                cand_contrib.precision == prev.precision
                                and abs(cand_contrib.value) > abs(prev.value)
                            )
                        ):
                            best_contrib[nbr_key] = cand_contrib

                    # Strict asymmetric negative clamp on intermediate forwarding trust.
                    if nxt_hop < max_hops and edge_w > 0.0:
                        if u_integ < 0.0:
                            u_fwd = 0.0
                        elif u_has_comp:
                            u_fwd = max(0.0, u_comp)
                        elif u_eval.has_integrity_evidence:
                            u_fwd = max(0.0, u_integ)
                        else:
                            # Unscored neutral relay vertex (e.g. Me -> Alice -> Bob),
                            # still attenuated by hop_decay and edge domain affinity.
                            u_fwd = 1.0

                        next_path_att = step_scale * edge_w * u_fwd
                        if next_path_att > 1e-6 and next_path_att > best_forward.get(nbr_key, 0.0):
                            best_forward[nbr_key] = next_path_att
                            nbr_int_id = _try_parse_int_id(nbr_id_str)
                            if nbr_int_id is not None:
                                queue.append((nbr_table, nbr_int_id, nxt_hop, next_path_att))

            if not best_contrib:
                return base_reading

            return evaluate_domain_trust(
                origin.signals,
                norm_domain,
                dtg,
                now=ts_now,
                integrity_channel=integrity_channel,
                credit_prefix=credit_prefix,
                target_table=table_name,
                target_id=str(origin.id),
                multihop_contributions=list(best_contrib.values()),
            )

        return await self._run_read(_op, op="infer_domain_trust", realm=realm)


__all__ = ["DomainTrustMixin"]
