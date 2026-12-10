"""Standalone DomainTransferGraph and read-time Domain-Scoped Transferable Trust.

Pure-Python domain affinity model and orthogonal trust inference built on top of
``post-graph`` Signals and Value Learning primitives. Zero database driver,
NumPy, LLM, or RAG dependencies live here so the math is fast, deterministic,
and independently usable by any ``post-graph`` application.

Key guarantees:
- Baseline integrity trust (``signals["trust"]``) stays strictly orthogonal to
  domain competence (``signals["value_credit:<domain>"]``).
- Layered affinity resolution strictly enforces hard ``disjoint_with`` barriers
  (with automatic descendant propagation along ``is_a`` / ``part_of``) before
  any explicit overlap, hierarchy similarity, or embedding fallback.
- Cross-domain transfer and multi-hop endorsement walks run lazily at read time
  with zero write amplification and zero new database tables.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from post_graph.signals import cosine_similarity, evaluate_signal_channel, utc_now
from post_graph.value import (
    DEFAULT_VALUE_CREDIT_CHANNEL,
    AttributionContributor,
    normalize_attribution,
)

#: Valid stakes levels governing how integrity and unverified competence combine.
VALID_DOMAIN_STAKES = frozenset({"low", "medium", "high"})

#: Ordering for inheriting the strictest stakes from ancestor domains.
_STAKES_RANK: Dict[str, int] = {"low": 0, "medium": 1, "high": 2}

#: Supported directed parent-child hierarchy relations in DomainTransferGraph.
VALID_HIERARCHY_RELATIONS = frozenset({"is_a", "part_of"})

#: Conservative default cosine similarity threshold for embedding fallback.
DEFAULT_EMBEDDING_THRESHOLD: float = 0.65

#: Default per-step attenuation along hierarchy (is_a / part_of) edges.
DEFAULT_HIERARCHY_DECAY: float = 0.6

#: Default maximum upward depth when traversing domain hierarchy ancestors.
DEFAULT_MAX_HIERARCHY_DEPTH: int = 8

#: Default signal channel name for orthogonal baseline integrity trust.
DEFAULT_INTEGRITY_CHANNEL: str = "trust"

#: Default explicit endorsement predicates eligible for multi-hop trust walks.
DEFAULT_ENDORSEMENT_PREDICATES: Tuple[str, ...] = (
    "trusts",
    "endorsed",
    "vouched_for",
    "recommended_by",
)

#: Minimum latent magnitude required to treat a signal channel as informed.
_MIN_INFORMED_Z: float = 1e-9

#: Maximum precision assigned to a single observed signal channel.
_MAX_CHANNEL_PRECISION: float = 6.0

#: Maximum combined multi-hop precision so indirect endorsements never outweigh rich direct history.
_MAX_MULTIHOP_PRECISION: float = 1.5


def normalize_domain_name(domain: str) -> str:
    """Validate and canonicalize a domain label (trimmed, lowercased)."""
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError(f"domain must be a non-empty string, got {domain!r}.")
    if "\x00" in domain:
        raise ValueError("domain must not contain null bytes.")
    return domain.strip().lower()


def _validate_unit_float(value: Any, *, name: str, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}.")
    v = float(value)
    if not math.isfinite(v) or v > 1.0 or (v < 0.0 if allow_zero else v <= 0.0):
        bound = "[0.0, 1.0]" if allow_zero else "(0.0, 1.0]"
        raise ValueError(f"{name} must be in {bound}, got {value!r}.")
    return v


def _canonical_pair(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _channel_precision(z_magnitude: float) -> float:
    """Map decayed latent signal magnitude |z| into bounded Bayesian precision."""
    return min(_MAX_CHANNEL_PRECISION, 0.5 + max(0.0, float(z_magnitude)))


def _transferred_precision(affinity: float, source_precision: float) -> float:
    """Gaussian conditional precision for transferring an observation across correlation *affinity*."""
    a = max(0.0, min(1.0, float(affinity)))
    if a <= 0.0 or source_precision <= 0.0:
        return 0.0
    a2 = a * a
    return (a2 * source_precision) / (1.0 + (1.0 - a2) * source_precision)


@dataclass(frozen=True)
class DomainAffinityResult:
    """Explainable affinity lookup result between a source and target domain."""

    source_domain: str
    target_domain: str
    affinity: float
    mechanism: str
    path: Tuple[str, ...] = ()
    base_affinity: float = 0.0
    empirical_factor: Optional[float] = None
    blocked_by_disjoint: Optional[Tuple[str, str]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "source_domain": self.source_domain,
            "target_domain": self.target_domain,
            "affinity": self.affinity,
            "mechanism": self.mechanism,
            "path": list(self.path),
            "base_affinity": self.base_affinity,
            "empirical_factor": self.empirical_factor,
            "blocked_by_disjoint": (
                list(self.blocked_by_disjoint) if self.blocked_by_disjoint is not None else None
            ),
        }


@dataclass(frozen=True)
class MultihopContribution:
    """Single attenuated interpersonal endorser contribution collected during a read-time walk."""

    table: str
    vertex_id: str
    label: str
    hop: int
    predicate: str
    value: float
    precision: float
    path_attenuation: float
    edge_domain: Optional[str] = None
    edge_affinity: float = 1.0
    source_domains: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "table": self.table,
            "vertex_id": self.vertex_id,
            "label": self.label,
            "hop": self.hop,
            "predicate": self.predicate,
            "value": self.value,
            "precision": self.precision,
            "path_attenuation": self.path_attenuation,
            "edge_domain": self.edge_domain,
            "edge_affinity": self.edge_affinity,
            "source_domains": list(self.source_domains),
        }


@dataclass(frozen=True)
class DomainTrustReading:
    """Orthogonal read-time trust evaluation separating integrity from domain competence."""

    domain: str
    integrity_trust: float
    competence_trust: float
    effective_trust: float
    uncertainty: float
    high_stakes_unverified: bool
    direct_competence: Optional[float] = None
    transferred_competence: Optional[float] = None
    multihop_competence: Optional[float] = None
    stakes: str = "medium"
    direct_precision: float = 0.0
    transferred_precision: float = 0.0
    multihop_precision: float = 0.0
    has_integrity_evidence: bool = False
    has_direct_evidence: bool = False
    has_transferred_evidence: bool = False
    has_multihop_evidence: bool = False
    attribution: List[AttributionContributor] = field(default_factory=list)
    evidence_details: List[Dict[str, Any]] = field(default_factory=list)
    as_of: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "domain": self.domain,
            "integrity_trust": self.integrity_trust,
            "competence_trust": self.competence_trust,
            "effective_trust": self.effective_trust,
            "uncertainty": self.uncertainty,
            "high_stakes_unverified": self.high_stakes_unverified,
            "direct_competence": self.direct_competence,
            "transferred_competence": self.transferred_competence,
            "multihop_competence": self.multihop_competence,
            "stakes": self.stakes,
            "direct_precision": self.direct_precision,
            "transferred_precision": self.transferred_precision,
            "multihop_precision": self.multihop_precision,
            "has_integrity_evidence": self.has_integrity_evidence,
            "has_direct_evidence": self.has_direct_evidence,
            "has_transferred_evidence": self.has_transferred_evidence,
            "has_multihop_evidence": self.has_multihop_evidence,
            "attribution": [c.to_dict() for c in self.attribution],
            "evidence_details": [dict(item) for item in self.evidence_details],
            "as_of": self.as_of.isoformat() if self.as_of else None,
        }


class DomainTransferGraph:
    """Standalone pure-Python domain affinity model with hard disjoint barriers.

    Layered affinity resolution between ``source_domain`` and ``target_domain``:
    0. Identity: returns ``1.0`` (``"identity"``).
    1. Hard disjoint barrier (including ancestor propagation along ``is_a`` /
       ``part_of``): returns ``0.0`` unconditionally (``"disjoint_barrier"``).
    2. Explicit lateral overlaps (direct or ancestor-mediated) and hierarchy
       common-ancestor similarity: strongest valid path wins.
    3. Conservative thresholded cosine fallback over optional domain embeddings:
       ``max(0.0, (cos(e1, e2) - tau) / (1.0 - tau))`` (still blocked by layer 1).
    4. Optional empirical correlation modulation (set or damped after misses).
    """

    def __init__(
        self,
        *,
        embedding_threshold: float = DEFAULT_EMBEDDING_THRESHOLD,
        hierarchy_decay: float = DEFAULT_HIERARCHY_DECAY,
        max_hierarchy_depth: int = DEFAULT_MAX_HIERARCHY_DEPTH,
    ) -> None:
        tau = _validate_unit_float(embedding_threshold, name="embedding_threshold", allow_zero=True)
        if tau >= 1.0:
            raise ValueError(
                f"embedding_threshold must be strictly < 1.0, got {embedding_threshold!r}."
            )
        h_decay = _validate_unit_float(hierarchy_decay, name="hierarchy_decay", allow_zero=False)
        if (
            isinstance(max_hierarchy_depth, bool)
            or not isinstance(max_hierarchy_depth, int)
            or max_hierarchy_depth < 1
        ):
            raise ValueError(
                f"max_hierarchy_depth must be an integer >= 1, got {max_hierarchy_depth!r}."
            )

        self.embedding_threshold: float = tau
        self.hierarchy_decay: float = h_decay
        self.max_hierarchy_depth: int = max_hierarchy_depth

        self._aliases: Dict[str, str] = {}
        self._parents: Dict[str, Dict[str, Tuple[str, float]]] = {}
        self._overlaps: Dict[Tuple[str, str], float] = {}
        self._disjoint_pairs: Set[Tuple[str, str]] = set()
        self._embeddings: Dict[str, Tuple[float, ...]] = {}
        self._stakes: Dict[str, str] = {}
        self._empirical_factors: Dict[Tuple[str, str], float] = {}

    def add_alias(self, alias: str, canonical: str) -> "DomainTransferGraph":
        """Map *alias* to *canonical* domain name so lookups resolve consistently."""
        a = normalize_domain_name(alias)
        c = normalize_domain_name(canonical)
        if a != c:
            self._aliases[a] = c
        return self

    def resolve_domain(self, domain: str) -> str:
        """Canonicalize *domain* and follow registered aliases safely (cycle-guarded)."""
        cur = normalize_domain_name(domain)
        seen: Set[str] = {cur}
        while cur in self._aliases:
            nxt = self._aliases[cur]
            if nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        return cur

    def add_parent(
        self,
        child: str,
        parent: str,
        *,
        relation_type: str = "is_a",
        weight: float = 1.0,
    ) -> "DomainTransferGraph":
        """Register a directed hierarchy edge ``child -> parent`` (``is_a`` or ``part_of``)."""
        c = self.resolve_domain(child)
        p = self.resolve_domain(parent)
        if c == p:
            raise ValueError(f"Domain {c!r} cannot be its own parent.")
        rel = str(relation_type or "").strip().lower()
        if rel not in VALID_HIERARCHY_RELATIONS:
            raise ValueError(
                f"Invalid hierarchy relation {relation_type!r}. "
                f"Expected one of {sorted(VALID_HIERARCHY_RELATIONS)}."
            )
        w = _validate_unit_float(weight, name="weight", allow_zero=False)
        self._parents.setdefault(c, {})[p] = (rel, w)
        return self

    def add_overlap(
        self,
        domain_a: str,
        domain_b: str,
        weight: float,
        *,
        symmetric: bool = True,
    ) -> "DomainTransferGraph":
        """Register an explicit lateral overlap affinity weight in ``[0.0, 1.0]``."""
        a = self.resolve_domain(domain_a)
        b = self.resolve_domain(domain_b)
        if a == b:
            return self
        w = _validate_unit_float(weight, name="weight", allow_zero=True)
        if w <= 0.0:
            self._overlaps.pop((a, b), None)
            if symmetric:
                self._overlaps.pop((b, a), None)
            return self
        self._overlaps[(a, b)] = w
        if symmetric:
            self._overlaps[(b, a)] = w
        return self

    def add_disjoint(self, domain_a: str, domain_b: str) -> "DomainTransferGraph":
        """Register a hard zero-transfer disjoint barrier (propagates to all descendants)."""
        a = self.resolve_domain(domain_a)
        b = self.resolve_domain(domain_b)
        if a == b:
            raise ValueError(f"Domain {a!r} cannot be disjoint with itself.")
        self._disjoint_pairs.add(_canonical_pair(a, b))
        return self

    def set_embedding(
        self, domain: str, vector: Sequence[float]
    ) -> "DomainTransferGraph":
        """Attach an optional numeric embedding vector for conservative cosine fallback."""
        d = self.resolve_domain(domain)
        if not vector:
            raise ValueError(f"Embedding for domain {d!r} must be non-empty.")
        cleaned: List[float] = []
        for x in vector:
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise ValueError(f"Embedding values must be finite numbers, got {x!r}.")
            xf = float(x)
            if not math.isfinite(xf):
                raise ValueError(f"Embedding values must be finite numbers, got {x!r}.")
            cleaned.append(xf)
        self._embeddings[d] = tuple(cleaned)
        return self

    def set_stakes(self, domain: str, stakes: str) -> "DomainTransferGraph":
        """Set stakes tier (``'low'``, ``'medium'``, or ``'high'``) for *domain*."""
        d = self.resolve_domain(domain)
        st = str(stakes or "").strip().lower()
        if st not in VALID_DOMAIN_STAKES:
            raise ValueError(
                f"Invalid stakes {stakes!r}. Expected one of {sorted(VALID_DOMAIN_STAKES)}."
            )
        self._stakes[d] = st
        return self

    def get_stakes(self, domain: str) -> str:
        """Resolve effective stakes for *domain* (inherits strictest ancestor stakes if unset)."""
        d = self.resolve_domain(domain)
        if d in self._stakes:
            return self._stakes[d]
        anc = self.ancestors(d)
        best: Optional[str] = None
        for anc_dom in anc:
            st = self._stakes.get(anc_dom)
            if st is None:
                continue
            if best is None or _STAKES_RANK[st] > _STAKES_RANK[best]:
                best = st
        return best or "medium"

    def set_empirical_affinity(
        self,
        source_domain: str,
        target_domain: str,
        factor: float,
        *,
        symmetric: bool = False,
    ) -> "DomainTransferGraph":
        """Set an empirical modulation multiplier in ``[0.0, 1.0]`` for transferring ``src -> tgt``."""
        src = self.resolve_domain(source_domain)
        tgt = self.resolve_domain(target_domain)
        f = _validate_unit_float(factor, name="factor", allow_zero=True)
        self._empirical_factors[(src, tgt)] = f
        if symmetric:
            self._empirical_factors[(tgt, src)] = f
        return self

    def damp_empirical_affinity(
        self,
        source_domain: str,
        target_domain: str,
        *,
        damping: float = 0.5,
        min_factor: float = 0.0,
        symmetric: bool = False,
    ) -> float:
        """Multiplicatively damp empirical transfer affinity after a missed transferred outcome."""
        src = self.resolve_domain(source_domain)
        tgt = self.resolve_domain(target_domain)
        damp = _validate_unit_float(damping, name="damping", allow_zero=True)
        floor = _validate_unit_float(min_factor, name="min_factor", allow_zero=True)
        cur = self._empirical_factors.get((src, tgt), 1.0)
        new_f = max(floor, min(1.0, cur * damp))
        self._empirical_factors[(src, tgt)] = new_f
        if symmetric:
            cur_rev = self._empirical_factors.get((tgt, src), 1.0)
            self._empirical_factors[(tgt, src)] = max(floor, min(1.0, cur_rev * damp))
        return new_f

    def ancestors(self, domain: str) -> Dict[str, Tuple[int, float, Tuple[str, ...]]]:
        """Return ``{ancestor: (depth, cumulative_decay, path)}`` including *domain* at depth 0."""
        root = self.resolve_domain(domain)
        best: Dict[str, Tuple[int, float, Tuple[str, ...]]] = {root: (0, 1.0, (root,))}
        queue: deque[Tuple[str, int, float, Tuple[str, ...]]] = deque([(root, 0, 1.0, (root,))])

        while queue:
            cur, depth, decay, path = queue.popleft()
            if depth >= self.max_hierarchy_depth:
                continue
            for parent, (_rel, edge_w) in self._parents.get(cur, {}).items():
                if parent in path:
                    continue
                nxt_depth = depth + 1
                nxt_decay = decay * self.hierarchy_decay * edge_w
                nxt_path = path + (parent,)
                prev = best.get(parent)
                if prev is None or nxt_decay > prev[1]:
                    best[parent] = (nxt_depth, nxt_decay, nxt_path)
                    queue.append((parent, nxt_depth, nxt_decay, nxt_path))
        return best

    def is_disjoint(
        self, domain_a: str, domain_b: str
    ) -> Optional[Tuple[str, str]]:
        """Return the blocking disjoint pair ``(x, y)`` if *domain_a* and *domain_b* are disjoint."""
        a = self.resolve_domain(domain_a)
        b = self.resolve_domain(domain_b)
        if a == b or not self._disjoint_pairs:
            return None
        anc_a = set(self.ancestors(a).keys())
        anc_b = set(self.ancestors(b).keys())
        for x, y in sorted(self._disjoint_pairs):
            if (x in anc_a and y in anc_b) or (y in anc_a and x in anc_b):
                return (x, y)
        return None

    def affinity(self, source_domain: str, target_domain: str) -> DomainAffinityResult:
        """Compute explainable transfer affinity in ``[0.0, 1.0]`` from *source_domain* to *target_domain*."""
        src = self.resolve_domain(source_domain)
        tgt = self.resolve_domain(target_domain)

        # Layer 0: Identity.
        if src == tgt:
            return DomainAffinityResult(
                source_domain=src,
                target_domain=tgt,
                affinity=1.0,
                mechanism="identity",
                path=(src,),
                base_affinity=1.0,
            )

        # Layer 1: Hard disjoint barrier (including descendant propagation).
        blocking = self.is_disjoint(src, tgt)
        if blocking is not None:
            return DomainAffinityResult(
                source_domain=src,
                target_domain=tgt,
                affinity=0.0,
                mechanism="disjoint_barrier",
                path=(src, tgt),
                base_affinity=0.0,
                blocked_by_disjoint=blocking,
            )

        best_base = 0.0
        best_mech = "none"
        best_path: Tuple[str, ...] = ()

        # Layer 2a: Direct explicit overlap.
        direct_ov = self._overlaps.get((src, tgt))
        if direct_ov is not None and direct_ov > best_base:
            best_base = direct_ov
            best_mech = "explicit_overlap"
            best_path = (src, tgt)

        # Layer 2b + Layer 3: Hierarchy common ancestors and ancestor-mediated overlaps.
        anc_src = self.ancestors(src)
        anc_tgt = self.ancestors(tgt)

        # Common ancestors (covers parent-child, child-parent, and sibling/cousin sharing).
        for common in sorted(set(anc_src.keys()) & set(anc_tgt.keys())):
            _ds, dec_s, path_s = anc_src[common]
            _dt, dec_t, path_t = anc_tgt[common]
            cand = dec_s * dec_t
            if cand > best_base:
                best_base = cand
                best_mech = "hierarchy_ancestor"
                best_path = path_s + tuple(reversed(path_t[:-1]))

        # Ancestor-mediated explicit overlaps (e.g. italian_restaurant -> restaurant ~ movie <- indie_film).
        if self._overlaps:
            for a_s, (_ds, dec_s, path_s) in anc_src.items():
                for a_t, (_dt, dec_t, path_t) in anc_tgt.items():
                    if a_s == src and a_t == tgt:
                        continue
                    ov = self._overlaps.get((a_s, a_t))
                    if ov is None or ov <= 0.0:
                        continue
                    cand = dec_s * ov * dec_t
                    if cand > best_base:
                        best_base = cand
                        best_mech = "explicit_overlap"
                        best_path = path_s + tuple(reversed(path_t))

        # Layer 4: Conservative thresholded cosine fallback on embeddings.
        if best_base <= 0.0:
            emb_s = self._embeddings.get(src)
            emb_t = self._embeddings.get(tgt)
            if emb_s is not None and emb_t is not None:
                cos = cosine_similarity(emb_s, emb_t)
                if cos is not None and cos > self.embedding_threshold:
                    scaled = (cos - self.embedding_threshold) / (1.0 - self.embedding_threshold)
                    best_base = max(0.0, min(1.0, scaled))
                    if best_base > 0.0:
                        best_mech = "embedding_fallback"
                        best_path = (src, tgt)

        # Layer 5: Optional empirical correlation modulation.
        emp = self._empirical_factors.get((src, tgt))
        if best_base > 0.0 and emp is not None:
            final_aff = max(0.0, min(1.0, best_base * emp))
        else:
            final_aff = max(0.0, min(1.0, best_base))

        return DomainAffinityResult(
            source_domain=src,
            target_domain=tgt,
            affinity=final_aff,
            mechanism=best_mech if best_base > 0.0 else "none",
            path=best_path,
            base_affinity=best_base,
            empirical_factor=emp,
        )

    def domains(self) -> Set[str]:
        """Return all canonical domain names referenced in this graph."""
        out: Set[str] = set(self._embeddings.keys()) | set(self._stakes.keys())
        for child, parents in self._parents.items():
            out.add(child)
            out.update(parents.keys())
        for a, b in self._overlaps:
            out.add(a)
            out.add(b)
        for a, b in self._disjoint_pairs:
            out.add(a)
            out.add(b)
        for a, b in self._empirical_factors:
            out.add(a)
            out.add(b)
        return out

    def to_dict(self) -> Dict[str, Any]:
        """Serialize graph structure to a JSON-safe dictionary."""
        parents_list: List[Dict[str, Any]] = []
        for child, pmap in sorted(self._parents.items()):
            for parent, (rel, w) in sorted(pmap.items()):
                parents_list.append(
                    {"child": child, "parent": parent, "relation_type": rel, "weight": w}
                )
        overlaps_list = [
            {"source": a, "target": b, "weight": w}
            for (a, b), w in sorted(self._overlaps.items())
        ]
        empirical_list = [
            {"source": a, "target": b, "factor": f}
            for (a, b), f in sorted(self._empirical_factors.items())
        ]
        return {
            "embedding_threshold": self.embedding_threshold,
            "hierarchy_decay": self.hierarchy_decay,
            "max_hierarchy_depth": self.max_hierarchy_depth,
            "aliases": dict(sorted(self._aliases.items())),
            "parents": parents_list,
            "overlaps": overlaps_list,
            "disjoint_pairs": [list(p) for p in sorted(self._disjoint_pairs)],
            "stakes": dict(sorted(self._stakes.items())),
            "embeddings": {k: list(v) for k, v in sorted(self._embeddings.items())},
            "empirical_factors": empirical_list,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DomainTransferGraph":
        """Reconstruct a ``DomainTransferGraph`` from a serialized dictionary."""
        dtg = cls(
            embedding_threshold=float(data.get("embedding_threshold", DEFAULT_EMBEDDING_THRESHOLD)),
            hierarchy_decay=float(data.get("hierarchy_decay", DEFAULT_HIERARCHY_DECAY)),
            max_hierarchy_depth=int(data.get("max_hierarchy_depth", DEFAULT_MAX_HIERARCHY_DEPTH)),
        )
        for alias, canon in (data.get("aliases") or {}).items():
            dtg.add_alias(str(alias), str(canon))
        for item in data.get("parents") or ():
            dtg.add_parent(
                str(item["child"]),
                str(item["parent"]),
                relation_type=str(item.get("relation_type", "is_a")),
                weight=float(item.get("weight", 1.0)),
            )
        for item in data.get("overlaps") or ():
            dtg.add_overlap(
                str(item["source"]),
                str(item["target"]),
                float(item["weight"]),
                symmetric=False,
            )
        for pair in data.get("disjoint_pairs") or ():
            if len(pair) == 2:
                dtg.add_disjoint(str(pair[0]), str(pair[1]))
        for dom, st in (data.get("stakes") or {}).items():
            dtg.set_stakes(str(dom), str(st))
        for dom, vec in (data.get("embeddings") or {}).items():
            dtg.set_embedding(str(dom), vec)
        for item in data.get("empirical_factors") or ():
            dtg.set_empirical_affinity(
                str(item["source"]),
                str(item["target"]),
                float(item["factor"]),
                symmetric=False,
            )
        return dtg


def extract_domain_credit_readings(
    signals: Optional[Mapping[str, Any]],
    *,
    now: Optional[datetime] = None,
    credit_prefix: str = DEFAULT_VALUE_CREDIT_CHANNEL,
    transfer_graph: Optional[DomainTransferGraph] = None,
) -> Dict[str, Tuple[float, float, str]]:
    """Extract all informed ``value_credit:<domain>`` channels from *signals*.

    Returns ``{canonical_domain: (value_in_[-1,1], z_magnitude, raw_channel_name)}``.
    Intentionally ignores bare global ``value_credit`` so flat spillover can never
    bypass domain-scoped disjoint barriers.
    """
    if not isinstance(signals, Mapping) or not signals:
        return {}
    ts_now = utc_now(now)
    prefix_colon = f"{credit_prefix}:"
    out: Dict[str, Tuple[float, float, str]] = {}

    for raw_key in sorted(signals.keys()):
        if not isinstance(raw_key, str) or not raw_key.startswith(prefix_colon):
            continue
        suffix = raw_key[len(prefix_colon) :].strip()
        if not suffix:
            continue
        reading = evaluate_signal_channel(dict(signals), raw_key, now=ts_now)
        z_mag = abs(reading.direct_z + reading.propagated_z)
        if reading.updated_at is None or z_mag <= _MIN_INFORMED_Z:
            continue
        canon = (
            transfer_graph.resolve_domain(suffix)
            if transfer_graph is not None
            else normalize_domain_name(suffix)
        )
        prev = out.get(canon)
        if prev is None or z_mag > prev[1]:
            out[canon] = (reading.value, z_mag, raw_key)
    return out


def _compute_effective_trust(
    *,
    integrity_trust: float,
    has_integrity: bool,
    competence_trust: float,
    has_competence: bool,
    stakes: str,
    high_stakes_unverified: bool,
) -> float:
    """Compute stakes-aware effective trust from orthogonal integrity and competence axes."""
    if has_competence:
        if stakes == "low":
            w_comp, w_int = 0.75, 0.25
        elif stakes == "high":
            w_comp, w_int = 0.90, 0.10
        else:
            w_comp, w_int = 0.80, 0.20

        eff = (w_comp * competence_trust + w_int * integrity_trust) if has_integrity else competence_trust

        # Dishonest baseline integrity attenuates positive competence trust.
        if integrity_trust < 0.0 and eff > 0.0:
            eff *= max(0.0, 1.0 + integrity_trust)

        # Unverified high-stakes (no direct domain track record) remains conservative.
        if high_stakes_unverified and eff > 0.0:
            eff = min(eff, 0.5 * max(0.0, competence_trust))
    else:
        if stakes == "high":
            # Positive integrity alone cannot spoof competence on an unseen high-stakes domain.
            eff = min(0.0, 0.50 * integrity_trust)
        elif stakes == "low":
            eff = 0.35 * integrity_trust if integrity_trust >= 0.0 else 0.50 * integrity_trust
        else:
            eff = 0.20 * integrity_trust if integrity_trust >= 0.0 else 0.50 * integrity_trust

    return max(-1.0, min(1.0, float(eff)))


def evaluate_domain_trust(
    signals: Optional[Mapping[str, Any]],
    domain: str,
    transfer_graph: Optional[DomainTransferGraph] = None,
    *,
    now: Optional[datetime] = None,
    integrity_channel: str = DEFAULT_INTEGRITY_CHANNEL,
    credit_prefix: str = DEFAULT_VALUE_CREDIT_CHANNEL,
    target_table: str = "domain",
    target_id: Optional[str] = None,
    multihop_contributions: Optional[Sequence[MultihopContribution]] = None,
) -> DomainTrustReading:
    """Pure-Python read-time evaluation of orthogonal integrity and domain competence trust.

    Blends:
    1. Direct domain credit (``signals["value_credit:<domain>"]``),
    2. Cross-domain transferred credit from overlapping observed domains (strictly
       respecting hard ``disjoint_with`` barriers in *transfer_graph*), and
    3. Optional multi-hop interpersonal endorser contributions.
    """
    ts_now = utc_now(now)
    dtg = transfer_graph if transfer_graph is not None else DomainTransferGraph()
    norm_domain = dtg.resolve_domain(domain)
    stakes = dtg.get_stakes(norm_domain)
    sig_dict = dict(signals) if isinstance(signals, Mapping) else {}

    # 1. Orthogonal baseline integrity trust from signals["trust"].
    int_reading = evaluate_signal_channel(sig_dict, integrity_channel, now=ts_now)
    int_z_mag = abs(int_reading.direct_z + int_reading.propagated_z)
    has_integrity = int_reading.updated_at is not None and int_z_mag > _MIN_INFORMED_Z
    integrity_trust = int_reading.value if has_integrity else 0.0

    # 2. Extract domain-scoped value_credit:<d> channels (never bare global value_credit).
    observed = extract_domain_credit_readings(
        sig_dict,
        now=ts_now,
        credit_prefix=credit_prefix,
        transfer_graph=dtg,
    )

    # 2a. Direct domain competence.
    direct_competence: Optional[float] = None
    direct_precision = 0.0
    has_direct = False
    raw_attr: List[AttributionContributor] = []
    details: List[Dict[str, Any]] = []

    if norm_domain in observed:
        d_val, d_z, d_ch = observed[norm_domain]
        direct_competence = d_val
        direct_precision = _channel_precision(d_z)
        has_direct = True
        raw_attr.append(
            AttributionContributor(
                table=target_table,
                id=str(target_id) if target_id is not None else norm_domain,
                role="direct_domain",
                share=direct_precision,
                label=f"{norm_domain} (direct)",
                predicted_signal=d_val,
            )
        )
        details.append(
            {
                "kind": "direct_domain",
                "source_domain": norm_domain,
                "target_domain": norm_domain,
                "channel": d_ch,
                "affinity": 1.0,
                "mechanism": "identity",
                "path": [norm_domain],
                "signal_value": d_val,
                "attenuated_value": d_val,
                "precision": direct_precision,
            }
        )

    # 2b. Cross-domain transferred competence.
    trans_items: List[Tuple[str, float, float, float, DomainAffinityResult, str]] = []
    for obs_d, (obs_val, obs_z, obs_ch) in observed.items():
        if obs_d == norm_domain:
            continue
        aff_res = dtg.affinity(obs_d, norm_domain)
        if aff_res.affinity <= 0.0:
            continue
        obs_prec = _channel_precision(obs_z)
        t_prec = _transferred_precision(aff_res.affinity, obs_prec)
        if t_prec <= 0.0:
            continue
        t_val = max(-1.0, min(1.0, aff_res.affinity * obs_val))
        trans_items.append((obs_d, obs_val, t_val, t_prec, aff_res, obs_ch))

    transferred_competence: Optional[float] = None
    transferred_precision = 0.0
    has_transferred = False

    if trans_items:
        raw_t_prec = sum(item[3] for item in trans_items)
        max_aff = max(item[4].affinity for item in trans_items)
        # Bound combined transferred precision so multiple correlated domains cannot
        # artificially erase cross-domain epistemic uncertainty.
        if max_aff < 0.999:
            max_cap = (max_aff * max_aff) / (1.0 - max_aff * max_aff)
            scale = min(1.0, max_cap / raw_t_prec) if raw_t_prec > 0.0 else 1.0
        else:
            scale = 1.0

        transferred_precision = raw_t_prec * scale
        transferred_competence = max(
            -1.0,
            min(
                1.0,
                sum(item[3] * item[2] for item in trans_items) / raw_t_prec,
            ),
        )
        has_transferred = True
        for obs_d, obs_val, t_val, t_prec, aff_res, obs_ch in trans_items:
            scaled_p = t_prec * scale
            cid = f"{target_id}:{obs_d}" if target_id is not None else obs_d
            raw_attr.append(
                AttributionContributor(
                    table=target_table,
                    id=cid,
                    role="transferred_domain",
                    share=scaled_p,
                    label=f"{obs_d}->{norm_domain} (aff={aff_res.affinity:.2f}, {aff_res.mechanism})",
                    predicted_signal=t_val,
                )
            )
            details.append(
                {
                    "kind": "transferred_domain",
                    "source_domain": obs_d,
                    "target_domain": norm_domain,
                    "channel": obs_ch,
                    "affinity": aff_res.affinity,
                    "mechanism": aff_res.mechanism,
                    "path": list(aff_res.path),
                    "signal_value": obs_val,
                    "attenuated_value": t_val,
                    "precision": scaled_p,
                }
            )

    # 2c. Optional multi-hop interpersonal endorser contributions.
    multihop_competence: Optional[float] = None
    multihop_precision = 0.0
    has_multihop = False
    valid_mh = [c for c in (multihop_contributions or ()) if c.precision > 0.0]

    if valid_mh:
        raw_mh_prec = sum(c.precision for c in valid_mh)
        mh_scale = min(1.0, _MAX_MULTIHOP_PRECISION / raw_mh_prec) if raw_mh_prec > 0.0 else 1.0
        multihop_precision = raw_mh_prec * mh_scale
        multihop_competence = max(
            -1.0,
            min(1.0, sum(c.precision * c.value for c in valid_mh) / raw_mh_prec),
        )
        has_multihop = True
        for c in valid_mh:
            scaled_p = c.precision * mh_scale
            raw_attr.append(
                AttributionContributor(
                    table=c.table,
                    id=c.vertex_id,
                    role=f"endorser_hop_{c.hop}",
                    share=scaled_p,
                    label=f"{c.label} via {c.predicate} (hop={c.hop})",
                    predicted_signal=max(-1.0, min(1.0, c.value)),
                )
            )
            details.append(
                {
                    "kind": "multihop_endorser",
                    "endorser_table": c.table,
                    "endorser_id": c.vertex_id,
                    "endorser_label": c.label,
                    "hop": c.hop,
                    "predicate": c.predicate,
                    "edge_domain": c.edge_domain,
                    "edge_affinity": c.edge_affinity,
                    "path_attenuation": c.path_attenuation,
                    "source_domains": list(c.source_domains),
                    "attenuated_value": c.value,
                    "precision": scaled_p,
                }
            )

    # 3. Bayesian precision-weighted blend across direct, transferred, and multi-hop evidence.
    total_prec = direct_precision + transferred_precision + multihop_precision
    has_competence = total_prec > 0.0

    if has_competence:
        weighted_sum = (
            direct_precision * (direct_competence or 0.0)
            + transferred_precision * (transferred_competence or 0.0)
            + multihop_precision * (multihop_competence or 0.0)
        )
        competence_trust = max(-1.0, min(1.0, weighted_sum / total_prec))

        components: List[Tuple[float, float]] = []
        if has_direct and direct_competence is not None:
            components.append((direct_precision, direct_competence))
        if has_transferred and transferred_competence is not None:
            components.append((transferred_precision, transferred_competence))
        if has_multihop and multihop_competence is not None:
            components.append((multihop_precision, multihop_competence))

        var = sum(p * ((v - competence_trust) ** 2) for p, v in components) / total_prec
        std = min(1.0, math.sqrt(max(0.0, var)))
        u_base = 1.0 / (1.0 + total_prec)
        uncertainty = max(0.0, min(1.0, u_base + (1.0 - u_base) * 0.35 * std))
    else:
        competence_trust = 0.0
        uncertainty = 1.0

    high_stakes_unverified = stakes == "high" and not has_direct
    effective_trust = _compute_effective_trust(
        integrity_trust=integrity_trust,
        has_integrity=has_integrity,
        competence_trust=competence_trust,
        has_competence=has_competence,
        stakes=stakes,
        high_stakes_unverified=high_stakes_unverified,
    )

    norm_attr = normalize_attribution(raw_attr)
    norm_attr.sort(key=lambda c: (-c.share, c.role, c.table, c.id))

    if total_prec > 0.0:
        for item in details:
            item["share"] = float(item.get("precision", 0.0)) / total_prec

    return DomainTrustReading(
        domain=norm_domain,
        integrity_trust=integrity_trust,
        competence_trust=competence_trust,
        effective_trust=effective_trust,
        uncertainty=uncertainty,
        high_stakes_unverified=high_stakes_unverified,
        direct_competence=direct_competence,
        transferred_competence=transferred_competence,
        multihop_competence=multihop_competence,
        stakes=stakes,
        direct_precision=direct_precision,
        transferred_precision=transferred_precision,
        multihop_precision=multihop_precision,
        has_integrity_evidence=has_integrity,
        has_direct_evidence=has_direct,
        has_transferred_evidence=has_transferred,
        has_multihop_evidence=has_multihop,
        attribution=norm_attr,
        evidence_details=details,
        as_of=ts_now,
    )


def apply_empirical_damping_on_miss(
    transfer_graph: DomainTransferGraph,
    *,
    target_domain: str,
    source_domains: Iterable[str],
    predicted_value: float,
    actual_value: float,
    damping: float = 0.5,
    min_factor: float = 0.0,
    symmetric: bool = True,
) -> Dict[str, float]:
    """Damp empirical transfer affinity when a transferred prediction misses significantly.

    Returns ``{canonical_source_domain: new_empirical_factor}`` for every damped pair.
    Triggers when prediction and actual outcome disagree in sign or when a positive
    prediction undershoots by at least ``0.25``.
    """
    norm_tgt = transfer_graph.resolve_domain(target_domain)
    delta = float(actual_value) - float(predicted_value)
    missed = (float(predicted_value) * float(actual_value) < 0.0) or (
        float(predicted_value) > 0.0 and delta <= -0.25
    )
    if not missed:
        return {}
    updated: Dict[str, float] = {}
    for raw_src in source_domains:
        if not raw_src or not str(raw_src).strip():
            continue
        norm_src = transfer_graph.resolve_domain(str(raw_src))
        if norm_src == norm_tgt:
            continue
        aff_before = transfer_graph.affinity(norm_src, norm_tgt)
        if aff_before.affinity <= 0.0:
            continue
        updated[norm_src] = transfer_graph.damp_empirical_affinity(
            norm_src,
            norm_tgt,
            damping=damping,
            min_factor=min_factor,
            symmetric=symmetric,
        )
    return updated


__all__ = [
    "DEFAULT_EMBEDDING_THRESHOLD",
    "DEFAULT_ENDORSEMENT_PREDICATES",
    "DEFAULT_HIERARCHY_DECAY",
    "DEFAULT_INTEGRITY_CHANNEL",
    "DEFAULT_MAX_HIERARCHY_DEPTH",
    "VALID_DOMAIN_STAKES",
    "VALID_HIERARCHY_RELATIONS",
    "DomainAffinityResult",
    "DomainTransferGraph",
    "DomainTrustReading",
    "MultihopContribution",
    "apply_empirical_damping_on_miss",
    "evaluate_domain_trust",
    "extract_domain_credit_readings",
    "normalize_domain_name",
]
