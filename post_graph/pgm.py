"""Generic Discrete Factor Graph substrate and damped Loopy Belief Propagation solver.

Provides a strictly opt-in, domain-agnostic probabilistic graphical model layer
for ``post-graph``. Supports finite discrete random variables (binary, discretized
continuous bins with numeric ``domain_values``, and arbitrary K-state categorical
domains), a pluggable ``Factor`` protocol, exact linear-time ``O(m)`` message
passing for high-cardinality mutex and Noisy-OR factors, an exact 2-pass tree
fast-path on acyclic connected components, damped log-space Sum-Product Loopy
Belief Propagation on cyclic components, and counterfactual evidence clamping.

Uses pure Python by default with optional NumPy acceleration when installed.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _np = None

DEFAULT_PGM_VARIABLES_TABLE = "_pg_pgm_variables"
DEFAULT_PGM_FACTORS_TABLE = "_pg_pgm_factors"
DEFAULT_PGM_BELIEFS_TABLE = "_pg_pgm_beliefs"

_NEG_INF = float("-inf")
_PROB_CLAMP_EPS = 1e-9
_NEG_INF_SENTINEL = "-inf"


def _encode_log_float(val: float) -> Any:
    """JSON-safe encoding for log-space floats (PostgreSQL JSONB rejects -Infinity)."""
    v = float(val)
    if v == _NEG_INF:
        return _NEG_INF_SENTINEL
    if not math.isfinite(v):
        raise ValueError(f"Log potential must be finite or -inf, got {val!r}.")
    return v


def _decode_log_float(raw: Any) -> float:
    """Decode JSON-encoded log-space float back to Python float."""
    if raw is None or raw == _NEG_INF_SENTINEL:
        return _NEG_INF
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("-inf", "-infinity"):
            return _NEG_INF
    v = float(raw)
    if math.isnan(v) or v == float("inf"):
        raise ValueError(f"Invalid log potential value: {raw!r}.")
    return v


def _safe_log(prob: float) -> float:
    """Return log(prob), returning -inf cleanly for prob <= 0."""
    if prob <= 0.0:
        return _NEG_INF
    return math.log(prob)


def _logaddexp(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b)) supporting -inf without NaN."""
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _logsumexp(vals: Sequence[float]) -> float:
    """Numerically stable log(sum(exp(v))) supporting -inf without NaN."""
    if not vals:
        return _NEG_INF
    m = max(vals)
    if m == _NEG_INF:
        return _NEG_INF
    acc = 0.0
    for v in vals:
        if v != _NEG_INF:
            acc += math.exp(v - m)
    if acc <= 0.0:
        return _NEG_INF
    return m + math.log(acc)


def log_normalize(log_vals: Sequence[float]) -> Tuple[float, ...]:
    """Normalize log-potentials so exp(out) sums to 1.0.

    Falls back to a uniform log-distribution if every entry is -inf so that
    contradictory hard constraints never produce NaN.
    """
    k = len(log_vals)
    if k == 0:
        return ()
    z = _logsumexp(log_vals)
    if z == _NEG_INF or not math.isfinite(z):
        u = -math.log(k)
        return (u,) * k
    return tuple((_NEG_INF if v == _NEG_INF else v - z) for v in log_vals)


def _log_to_probs(log_vals: Sequence[float]) -> Tuple[float, ...]:
    """Convert normalized or unnormalized log-potentials into a probability tuple summing to 1."""
    norm = log_normalize(log_vals)
    raw = [0.0 if v == _NEG_INF else math.exp(v) for v in norm]
    total = sum(raw)
    if total <= 0.0 or not math.isfinite(total):
        k = len(norm)
        return (1.0 / k,) * k if k else ()
    return tuple(p / total for p in raw)


def _entropy_bits(probs: Sequence[float]) -> float:
    """Compute Shannon entropy in bits: H(X) = -sum p * log2(p)."""
    h = 0.0
    for p in probs:
        if p > 0.0:
            h -= p * math.log2(p)
    return 0.0 if h < 0.0 else h


def _add_log_vecs(a: Sequence[float], b: Sequence[float]) -> Tuple[float, ...]:
    """Element-wise sum of two log-space vectors preserving -inf."""
    return tuple(
        (_NEG_INF if (x == _NEG_INF or y == _NEG_INF) else (x + y))
        for x, y in zip(a, b)
    )


def _damp_log_message(
    old_log: Sequence[float],
    new_log: Sequence[float],
    damping: float,
) -> Tuple[Tuple[float, ...], float]:
    """Apply damped log-space message update with full -inf safety.

    Returns ``(damped_normalized_log, max_prob_delta)`` where ``max_prob_delta``
    is measured in probability space so convergence tolerances map directly to
    marginal probability precision and hard zeros never produce NaN.
    """
    if damping <= 0.0:
        out = log_normalize(new_log)
    else:
        one_minus_d = 1.0 - damping
        blended: List[float] = []
        for o, n in zip(old_log, new_log):
            if n == _NEG_INF:
                blended.append(_NEG_INF)
            elif o == _NEG_INF:
                blended.append(n)
            else:
                blended.append(one_minus_d * n + damping * o)
        out = log_normalize(blended)

    old_p = _log_to_probs(old_log)
    new_p = _log_to_probs(out)
    max_delta = max((abs(np - op) for np, op in zip(new_p, old_p)), default=0.0)
    return out, max_delta


def _compute_conflict_score_probs(
    prior_prob: Sequence[float],
    incoming_probs: Sequence[Sequence[float]],
) -> float:
    """Compute normalized disagreement mass in ``[0.0, 1.0]`` directly from probability vectors."""
    k = len(prior_prob)
    if k < 2:
        return 0.0
    max_h = math.log2(k)
    if max_h <= 0.0:
        return 0.0

    dists: List[Tuple[float, Sequence[float], float]] = []
    # Check informative prior first.
    hp = _entropy_bits(prior_prob)
    info_p = 1.0 - (hp / max_h)
    if info_p > 1e-9:
        dists.append((info_p, prior_prob, hp))
    for p in incoming_probs:
        if len(p) != k:
            continue
        h = _entropy_bits(p)
        info = 1.0 - (h / max_h)
        if info > 1e-9:
            dists.append((info, p, h))

    if len(dists) < 2:
        return 0.0

    total_w = 0.0
    for w, _, _ in dists:
        total_w += w
    if total_w <= 1e-12:
        return 0.0

    mix = [0.0] * k
    weighted_h = 0.0
    inv_tw = 1.0 / total_w
    for w, p, h in dists:
        wn = w * inv_tw
        weighted_h += wn * h
        for idx in range(k):
            mix[idx] += wn * p[idx]

    h_mix = _entropy_bits(mix)
    jsd_norm = (h_mix - weighted_h) / max_h
    if jsd_norm <= 0.0:
        return 0.0
    if jsd_norm >= 1.0:
        return 1.0
    return math.sqrt(jsd_norm)


def _compute_conflict_score(
    prior_log: Sequence[float],
    incoming_logs: Sequence[Sequence[float]],
) -> float:
    """Compute normalized disagreement mass in ``[0.0, 1.0]`` across evidence sources."""
    return _compute_conflict_score_probs(
        _log_to_probs(prior_log),
        [_log_to_probs(vec) for vec in incoming_logs],
    )


def _validate_var_id(var_id: str) -> str:
    if not isinstance(var_id, str) or not var_id.strip():
        raise ValueError("var_id must be a non-empty string.")
    if "\x00" in var_id:
        raise ValueError("var_id must not contain null bytes.")
    return var_id


@dataclass
class FactorVariable:
    """Finite discrete random variable in a FactorGraph.

    Supports binary domains ``("false", "true")``, discretized continuous bins
    (e.g., ``("0.1", "0.3", "0.5", "0.7", "0.9")`` with numeric ``domain_values``),
    and arbitrary K-state categorical variables.
    """

    var_id: str
    domain: Tuple[str, ...] = ("false", "true")
    prior_log_potentials: Optional[Tuple[float, ...]] = None
    domain_values: Optional[Tuple[float, ...]] = None
    kind: str = "fact"
    target_table: Optional[str] = None
    target_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.var_id = _validate_var_id(self.var_id)
        self.domain = tuple(str(s) for s in self.domain)
        if len(self.domain) < 2:
            raise ValueError(
                f"FactorVariable '{self.var_id}' domain must have at least 2 states, "
                f"got {self.domain!r}."
            )
        if len(set(self.domain)) != len(self.domain):
            raise ValueError(
                f"FactorVariable '{self.var_id}' domain states must be unique, got {self.domain!r}."
            )
        if self.prior_log_potentials is None:
            self.prior_log_potentials = (0.0,) * len(self.domain)
        else:
            priors = tuple(_decode_log_float(v) for v in self.prior_log_potentials)
            if len(priors) != len(self.domain):
                raise ValueError(
                    f"prior_log_potentials length ({len(priors)}) must match domain length "
                    f"({len(self.domain)}) for variable '{self.var_id}'."
                )
            self.prior_log_potentials = priors
        if self.domain_values is not None:
            vals = tuple(float(v) for v in self.domain_values)
            if len(vals) != len(self.domain):
                raise ValueError(
                    f"domain_values length ({len(vals)}) must match domain length "
                    f"({len(self.domain)}) for variable '{self.var_id}'."
                )
            for v in vals:
                if not math.isfinite(v):
                    raise ValueError(
                        f"domain_values must contain finite floats for variable '{self.var_id}'."
                    )
            self.domain_values = vals
        self.kind = str(self.kind or "fact")
        if self.metadata is None:
            self.metadata = {}

    @property
    def cardinality(self) -> int:
        return len(self.domain)

    def state_index(self, state: str) -> int:
        try:
            return self.domain.index(state)
        except ValueError:
            raise ValueError(
                f"State {state!r} is not in domain {self.domain!r} of variable '{self.var_id}'."
            )

    def numeric_domain_values(self) -> Tuple[float, ...]:
        """Return numeric values for each domain state (from ``domain_values`` or parsed labels)."""
        if self.domain_values is not None:
            return self.domain_values
        parsed: List[float] = []
        for label in self.domain:
            try:
                v = float(label)
            except ValueError:
                raise ValueError(
                    f"Variable '{self.var_id}' requires numeric domain_values or numeric domain "
                    f"labels, got {self.domain!r}."
                )
            if not math.isfinite(v):
                raise ValueError(f"Non-finite domain label {label!r} on variable '{self.var_id}'.")
            parsed.append(v)
        return tuple(parsed)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "var_id": self.var_id,
            "domain": list(self.domain),
            "prior_log_potentials": [_encode_log_float(v) for v in (self.prior_log_potentials or ())],
            "domain_values": list(self.domain_values) if self.domain_values is not None else None,
            "kind": self.kind,
            "target_table": self.target_table,
            "target_id": self.target_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FactorVariable":
        raw_priors = data.get("prior_log_potentials")
        priors = tuple(_decode_log_float(v) for v in raw_priors) if raw_priors is not None else None
        raw_vals = data.get("domain_values")
        vals = tuple(float(v) for v in raw_vals) if raw_vals is not None else None
        return cls(
            var_id=str(data["var_id"]),
            domain=tuple(str(s) for s in data.get("domain", ("false", "true"))),
            prior_log_potentials=priors,
            domain_values=vals,
            kind=str(data.get("kind") or "fact"),
            target_table=data.get("target_table"),
            target_id=str(data["target_id"]) if data.get("target_id") is not None else None,
            metadata=dict(data.get("metadata") or {}),
        )


@runtime_checkable
class Factor(Protocol):
    """Pluggable Factor protocol for discrete (and future v2 hybrid continuous) factors."""

    factor_type: str
    factor_id: Optional[str]
    metadata: Dict[str, Any]

    @property
    def var_ids(self) -> Tuple[str, ...]:
        ...

    def compute_log_messages(
        self,
        incoming: Mapping[str, Sequence[float]],
        variables: Mapping[str, FactorVariable],
    ) -> Dict[str, Tuple[float, ...]]:
        ...

    def to_dict(self) -> Dict[str, Any]:
        ...


@dataclass
class UnaryPotentialFactor:
    """Injects calibrated log-potentials / log-odds onto a single variable."""

    var_id: str
    log_potentials: Tuple[float, ...]
    factor_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    factor_type: str = field(default="unary", init=False)

    def __post_init__(self) -> None:
        self.var_id = _validate_var_id(self.var_id)
        self.log_potentials = tuple(_decode_log_float(v) for v in self.log_potentials)
        if len(self.log_potentials) < 2:
            raise ValueError("UnaryPotentialFactor log_potentials must have length >= 2.")
        if self.metadata is None:
            self.metadata = {}

    @property
    def var_ids(self) -> Tuple[str, ...]:
        return (self.var_id,)

    @classmethod
    def from_log_odds(
        cls,
        var_id: str,
        log_odds: float,
        *,
        factor_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "UnaryPotentialFactor":
        """Create a binary unary factor with log(P(true) / P(false)) = log_odds."""
        lo = float(log_odds)
        if not math.isfinite(lo):
            raise ValueError(f"log_odds must be finite, got {log_odds!r}.")
        return cls(
            var_id=var_id,
            log_potentials=(-0.5 * lo, 0.5 * lo),
            factor_id=factor_id,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_probability(
        cls,
        var_id: str,
        prob_true: float,
        *,
        eps: float = _PROB_CLAMP_EPS,
        factor_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "UnaryPotentialFactor":
        """Create a binary unary factor from a calibrated probability in [0, 1]."""
        p = float(prob_true)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"prob_true must be within [0.0, 1.0], got {prob_true!r}.")
        pc = max(eps, min(1.0 - eps, p))
        return cls.from_log_odds(
            var_id,
            math.log(pc / (1.0 - pc)),
            factor_id=factor_id,
            metadata=metadata,
        )

    def compute_log_messages(
        self,
        incoming: Mapping[str, Sequence[float]],
        variables: Mapping[str, FactorVariable],
    ) -> Dict[str, Tuple[float, ...]]:
        var = variables[self.var_id]
        if len(self.log_potentials) != var.cardinality:
            raise ValueError(
                f"UnaryPotentialFactor length ({len(self.log_potentials)}) does not match "
                f"variable '{self.var_id}' cardinality ({var.cardinality})."
            )
        return {self.var_id: log_normalize(self.log_potentials)}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor_type": self.factor_type,
            "factor_id": self.factor_id,
            "var_id": self.var_id,
            "log_potentials": [_encode_log_float(v) for v in self.log_potentials],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UnaryPotentialFactor":
        return cls(
            var_id=str(data["var_id"]),
            log_potentials=tuple(_decode_log_float(v) for v in data["log_potentials"]),
            factor_id=data.get("factor_id"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class PairwiseFactor:
    """Arbitrary ``K_i x K_j`` pairwise log-potential factor.

    Supports exclusive predicate groups, ontology disjointness, soft ``is_a``
    implications, opposite-polarity equivalence, and general discrete pairwise
    Markov Random Field potentials.
    """

    var_i: str
    var_j: str
    log_table: Tuple[Tuple[float, ...], ...]
    factor_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    factor_type: str = field(default="pairwise", init=False)

    def __post_init__(self) -> None:
        self.var_i = _validate_var_id(self.var_i)
        self.var_j = _validate_var_id(self.var_j)
        if self.var_i == self.var_j:
            raise ValueError(f"PairwiseFactor variables must be distinct, got '{self.var_i}'.")
        rows = tuple(tuple(_decode_log_float(v) for v in row) for row in self.log_table)
        if len(rows) < 2 or len(rows[0]) < 2:
            raise ValueError("PairwiseFactor log_table must be at least 2x2.")
        col_len = len(rows[0])
        if any(len(r) != col_len for r in rows):
            raise ValueError("PairwiseFactor log_table must be rectangular.")
        self.log_table = rows
        if self.metadata is None:
            self.metadata = {}

    @property
    def var_ids(self) -> Tuple[str, ...]:
        return (self.var_i, self.var_j)

    @classmethod
    def soft_mutex(
        cls,
        var_i: str,
        var_j: str,
        *,
        epsilon: float = 0.01,
        factor_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "PairwiseFactor":
        """Soft (or hard when ``epsilon=0.0``) mutual exclusion on two binary variables."""
        eps = float(epsilon)
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"epsilon must be finite and >= 0.0, got {epsilon!r}.")
        penalty = _safe_log(eps)
        return cls(
            var_i=var_i,
            var_j=var_j,
            log_table=((0.0, 0.0), (0.0, penalty)),
            factor_id=factor_id,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def soft_implication(
        cls,
        antecedent_var: str,
        consequent_var: str,
        *,
        epsilon: float = 0.05,
        factor_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "PairwiseFactor":
        """Soft logical implication ``antecedent -> consequent`` penalizing ``(true, false)``."""
        eps = float(epsilon)
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"epsilon must be finite and >= 0.0, got {epsilon!r}.")
        penalty = _safe_log(eps)
        return cls(
            var_i=antecedent_var,
            var_j=consequent_var,
            log_table=((0.0, 0.0), (penalty, 0.0)),
            factor_id=factor_id,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def soft_equivalence(
        cls,
        var_i: str,
        var_j: str,
        *,
        epsilon: float = 0.01,
        factor_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "PairwiseFactor":
        """Soft logical equivalence ``var_i <-> var_j`` penalizing disagreeing states."""
        eps = float(epsilon)
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"epsilon must be finite and >= 0.0, got {epsilon!r}.")
        penalty = _safe_log(eps)
        return cls(
            var_i=var_i,
            var_j=var_j,
            log_table=((0.0, penalty), (penalty, 0.0)),
            factor_id=factor_id,
            metadata=dict(metadata or {}),
        )

    def compute_log_messages(
        self,
        incoming: Mapping[str, Sequence[float]],
        variables: Mapping[str, FactorVariable],
    ) -> Dict[str, Tuple[float, ...]]:
        ki = len(self.log_table)
        kj = len(self.log_table[0])
        mi = incoming[self.var_i]
        mj = incoming[self.var_j]
        if len(mi) != ki or len(mj) != kj:
            raise ValueError(
                f"PairwiseFactor shape ({ki}x{kj}) does not match incoming message lengths "
                f"({len(mi)}, {len(mj)})."
            )

        if _np is not None and ki * kj > 36:
            tbl = _np.asarray(self.log_table, dtype=_np.float64)
            vi = _np.asarray(mi, dtype=_np.float64)
            vj = _np.asarray(mj, dtype=_np.float64)
            with _np.errstate(invalid="ignore"):
                sum_i = tbl + vj[None, :]
                max_i = _np.max(sum_i, axis=1)
                out_i = [
                    _NEG_INF
                    if not math.isfinite(float(max_i[a]))
                    else float(max_i[a] + math.log(float(_np.sum(_np.exp(sum_i[a] - max_i[a])))))
                    for a in range(ki)
                ]
                sum_j = tbl + vi[:, None]
                max_j = _np.max(sum_j, axis=0)
                out_j = [
                    _NEG_INF
                    if not math.isfinite(float(max_j[b]))
                    else float(max_j[b] + math.log(float(_np.sum(_np.exp(sum_j[:, b] - max_j[b])))))
                    for b in range(kj)
                ]
            return {
                self.var_i: log_normalize(out_i),
                self.var_j: log_normalize(out_j),
            }

        out_i = [
            _logsumexp(
                [
                    (_NEG_INF if (row[b] == _NEG_INF or mj[b] == _NEG_INF) else (row[b] + mj[b]))
                    for b in range(kj)
                ]
            )
            for row in self.log_table
        ]
        out_j = [
            _logsumexp(
                [
                    (
                        _NEG_INF
                        if (self.log_table[a][b] == _NEG_INF or mi[a] == _NEG_INF)
                        else (self.log_table[a][b] + mi[a])
                    )
                    for a in range(ki)
                ]
            )
            for b in range(kj)
        ]
        return {
            self.var_i: log_normalize(out_i),
            self.var_j: log_normalize(out_j),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor_type": self.factor_type,
            "factor_id": self.factor_id,
            "var_i": self.var_i,
            "var_j": self.var_j,
            "log_table": [[_encode_log_float(v) for v in row] for row in self.log_table],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PairwiseFactor":
        return cls(
            var_i=str(data["var_i"]),
            var_j=str(data["var_j"]),
            log_table=tuple(
                tuple(_decode_log_float(v) for v in row) for row in data["log_table"]
            ),
            factor_id=data.get("factor_id"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class AtMostOneMutexFactor:
    """Linear-time ``O(m)`` exact at-most-one mutex factor over ``m`` binary variables.

    Exact factor potential:
    - ``psi(x) = 1.0`` when at most one variable is in state ``1`` (``true``).
    - ``psi(x) = epsilon`` when two or more variables are in state ``1``.

    Uses a division-free, subtraction-free log-space prefix/suffix dynamic
    program so high-cardinality mutex cliques (e.g. ``m = 10..1000``) compute
    exact sum-product messages in ``O(m)`` without ``2^m`` blowup, division by
    zero, or numerical underflow.
    """

    _var_ids: Tuple[str, ...]
    epsilon: float = 0.01
    factor_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    factor_type: str = field(default="at_most_one_mutex", init=False)

    def __init__(
        self,
        var_ids: Sequence[str],
        *,
        epsilon: float = 0.01,
        factor_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        ids = tuple(_validate_var_id(v) for v in var_ids)
        if len(ids) < 2:
            raise ValueError("AtMostOneMutexFactor requires at least 2 variables.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"AtMostOneMutexFactor var_ids must be distinct, got {ids!r}.")
        eps = float(epsilon)
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"epsilon must be finite and >= 0.0, got {epsilon!r}.")
        self._var_ids = ids
        self.epsilon = eps
        self.factor_id = factor_id
        self.metadata = dict(metadata or {})
        self.factor_type = "at_most_one_mutex"

    @property
    def var_ids(self) -> Tuple[str, ...]:
        return self._var_ids

    def compute_log_messages(
        self,
        incoming: Mapping[str, Sequence[float]],
        variables: Mapping[str, FactorVariable],
    ) -> Dict[str, Tuple[float, ...]]:
        m = len(self._var_ids)
        log_q: List[float] = []
        log_r: List[float] = []
        for vid in self._var_ids:
            msg = log_normalize(incoming[vid])
            if len(msg) != 2:
                raise ValueError(
                    f"AtMostOneMutexFactor requires binary variables, got cardinality "
                    f"{len(msg)} for '{vid}'."
                )
            log_q.append(msg[0])
            log_r.append(msg[1])

        # Prefix DP over [0, i): probability of 0, exactly 1, and >=2 true variables.
        p0 = [0.0] * m
        p1 = [_NEG_INF] * m
        p2 = [_NEG_INF] * m
        for i in range(m - 1):
            lq = log_q[i]
            lr = log_r[i]
            p0[i + 1] = _NEG_INF if (p0[i] == _NEG_INF or lq == _NEG_INF) else (p0[i] + lq)
            t_keep1 = _NEG_INF if (p1[i] == _NEG_INF or lq == _NEG_INF) else (p1[i] + lq)
            t_new1 = _NEG_INF if (p0[i] == _NEG_INF or lr == _NEG_INF) else (p0[i] + lr)
            p1[i + 1] = _logaddexp(t_keep1, t_new1)
            t_new2 = _NEG_INF if (p1[i] == _NEG_INF or lr == _NEG_INF) else (p1[i] + lr)
            p2[i + 1] = _logaddexp(p2[i], t_new2)

        # Suffix DP over (i, m): probability of 0, exactly 1, and >=2 true variables.
        s0 = [0.0] * m
        s1 = [_NEG_INF] * m
        s2 = [_NEG_INF] * m
        for i in range(m - 1, 0, -1):
            lq = log_q[i]
            lr = log_r[i]
            s0[i - 1] = _NEG_INF if (s0[i] == _NEG_INF or lq == _NEG_INF) else (s0[i] + lq)
            t_keep1 = _NEG_INF if (s1[i] == _NEG_INF or lq == _NEG_INF) else (s1[i] + lq)
            t_new1 = _NEG_INF if (s0[i] == _NEG_INF or lr == _NEG_INF) else (s0[i] + lr)
            s1[i - 1] = _logaddexp(t_keep1, t_new1)
            t_new2 = _NEG_INF if (s1[i] == _NEG_INF or lr == _NEG_INF) else (s1[i] + lr)
            s2[i - 1] = _logaddexp(s2[i], t_new2)

        log_eps = _safe_log(self.epsilon)
        out: Dict[str, Tuple[float, ...]] = {}
        for i, vid in enumerate(self._var_ids):
            # Partition S_{-i} into exact disjoint events: 0, 1, and >=2.
            c0 = _NEG_INF if (p0[i] == _NEG_INF or s0[i] == _NEG_INF) else (p0[i] + s0[i])
            c1_a = _NEG_INF if (p1[i] == _NEG_INF or s0[i] == _NEG_INF) else (p1[i] + s0[i])
            c1_b = _NEG_INF if (p0[i] == _NEG_INF or s1[i] == _NEG_INF) else (p0[i] + s1[i])
            c1 = _logaddexp(c1_a, c1_b)

            s_ge1 = _logaddexp(s1[i], s2[i])
            c2_a = p2[i]
            c2_b = _NEG_INF if (p1[i] == _NEG_INF or s_ge1 == _NEG_INF) else (p1[i] + s_ge1)
            c2_c = _NEG_INF if (p0[i] == _NEG_INF or s2[i] == _NEG_INF) else (p0[i] + s2[i])
            c2 = _logaddexp(_logaddexp(c2_a, c2_b), c2_c)

            # x_i = 0: allowed when S_{-i} in {0, 1}; penalized by epsilon when S_{-i} >= 2.
            pen_c2 = _NEG_INF if (log_eps == _NEG_INF or c2 == _NEG_INF) else (log_eps + c2)
            z0 = _logaddexp(_logaddexp(c0, c1), pen_c2)

            # x_i = 1: allowed when S_{-i} == 0; penalized by epsilon when S_{-i} >= 1.
            c_ge1 = _logaddexp(c1, c2)
            pen_ge1 = _NEG_INF if (log_eps == _NEG_INF or c_ge1 == _NEG_INF) else (log_eps + c_ge1)
            z1 = _logaddexp(c0, pen_ge1)

            out[vid] = log_normalize((z0, z1))
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor_type": self.factor_type,
            "factor_id": self.factor_id,
            "var_ids": list(self._var_ids),
            "epsilon": self.epsilon,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AtMostOneMutexFactor":
        return cls(
            var_ids=data["var_ids"],
            epsilon=float(data.get("epsilon", 0.01)),
            factor_id=data.get("factor_id"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class SourceReliabilityFactor:
    """Couples a K-bin latent source reliability variable ``R_d`` with a binary fact ``X_r``.

    Uses a calibrated row-normalized Dawid-Skene noisy-channel likelihood:
        r_eff = 0.5 + confidence * (r_k - 0.5)
        p_agree(r_k) = r_eff^w / (r_eff^w + (1 - r_eff)^w)
    For ``negated=False``, ``psi(r_k, true) = p_agree(r_k)`` and
    ``psi(r_k, false) = 1 - p_agree(r_k)``. For ``negated=True``, the two
    columns swap so a reliable source asserting a negated claim pushes ``X_r``
    toward ``false``. Row-normalization guarantees that an uninformative fact
    (50/50) induces zero spurious bias on ``R_d`` regardless of ``weight``.
    """

    source_var_id: str
    fact_var_id: str
    confidence: float = 1.0
    weight: float = 1.0
    negated: bool = False
    factor_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    factor_type: str = field(default="source_reliability", init=False)

    def __post_init__(self) -> None:
        self.source_var_id = _validate_var_id(self.source_var_id)
        self.fact_var_id = _validate_var_id(self.fact_var_id)
        if self.source_var_id == self.fact_var_id:
            raise ValueError("source_var_id and fact_var_id must be distinct.")
        c = float(self.confidence)
        if not math.isfinite(c) or c < 0.0 or c > 1.0:
            raise ValueError(f"confidence must be within [0.0, 1.0], got {self.confidence!r}.")
        w = float(self.weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"weight must be finite and >= 0.0, got {self.weight!r}.")
        self.confidence = c
        self.weight = w
        self.negated = bool(self.negated)
        if self.metadata is None:
            self.metadata = {}

    @property
    def var_ids(self) -> Tuple[str, ...]:
        return (self.source_var_id, self.fact_var_id)

    def _log_table_for(self, source_var: FactorVariable) -> Tuple[Tuple[float, float], ...]:
        r_vals = source_var.numeric_domain_values()
        rows: List[Tuple[float, float]] = []
        c = self.confidence
        w = self.weight
        for r_raw in r_vals:
            r_clamped = max(1e-6, min(1.0 - 1e-6, float(r_raw)))
            r_eff = max(1e-6, min(1.0 - 1e-6, 0.5 + c * (r_clamped - 0.5)))
            if w == 1.0:
                p_agree = r_eff
            elif w == 0.0:
                p_agree = 0.5
            else:
                lo = w * math.log(r_eff / (1.0 - r_eff))
                if lo >= 0.0:
                    p_agree = 1.0 / (1.0 + math.exp(-lo))
                else:
                    ez = math.exp(lo)
                    p_agree = ez / (1.0 + ez)
            p_agree = max(1e-9, min(1.0 - 1e-9, p_agree))
            p_disagree = 1.0 - p_agree
            if self.negated:
                rows.append((math.log(p_agree), math.log(p_disagree)))
            else:
                rows.append((math.log(p_disagree), math.log(p_agree)))
        return tuple(rows)

    def compute_log_messages(
        self,
        incoming: Mapping[str, Sequence[float]],
        variables: Mapping[str, FactorVariable],
    ) -> Dict[str, Tuple[float, ...]]:
        src_var = variables[self.source_var_id]
        fact_var = variables[self.fact_var_id]
        if fact_var.cardinality != 2:
            raise ValueError(
                f"SourceReliabilityFactor requires binary fact variable, got cardinality "
                f"{fact_var.cardinality} for '{self.fact_var_id}'."
            )
        log_table = self._log_table_for(src_var)
        ms = incoming[self.source_var_id]
        mf = incoming[self.fact_var_id]

        out_src = [
            _logaddexp(
                _NEG_INF if (row[0] == _NEG_INF or mf[0] == _NEG_INF) else (row[0] + mf[0]),
                _NEG_INF if (row[1] == _NEG_INF or mf[1] == _NEG_INF) else (row[1] + mf[1]),
            )
            for row in log_table
        ]
        out_f0 = _logsumexp(
            [
                _NEG_INF if (log_table[k][0] == _NEG_INF or ms[k] == _NEG_INF) else (log_table[k][0] + ms[k])
                for k in range(len(log_table))
            ]
        )
        out_f1 = _logsumexp(
            [
                _NEG_INF if (log_table[k][1] == _NEG_INF or ms[k] == _NEG_INF) else (log_table[k][1] + ms[k])
                for k in range(len(log_table))
            ]
        )
        return {
            self.source_var_id: log_normalize(out_src),
            self.fact_var_id: log_normalize((out_f0, out_f1)),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor_type": self.factor_type,
            "factor_id": self.factor_id,
            "source_var_id": self.source_var_id,
            "fact_var_id": self.fact_var_id,
            "confidence": self.confidence,
            "weight": self.weight,
            "negated": self.negated,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SourceReliabilityFactor":
        return cls(
            source_var_id=str(data["source_var_id"]),
            fact_var_id=str(data["fact_var_id"]),
            confidence=float(data.get("confidence", 1.0)),
            weight=float(data.get("weight", 1.0)),
            negated=bool(data.get("negated", False)),
            factor_id=data.get("factor_id"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class NoisyOrFactor:
    """Linear-time ``O(m * K)`` exact Noisy-OR factor over ``m`` independent sources.

    Combines ``m`` independent supporting parent variables (either binary causes
    ``("false", "true")`` or K-bin numeric reliability variables with
    ``domain_values`` in ``[0, 1]``) into a binary target variable without
    log-potential double-counting explosion:

        P(Y = inactive | C_1..C_m) = (1 - leak_prob) * prod_j (1 - a_{j, C_j})
        P(Y = active   | C_1..C_m) = 1 - P(Y = inactive | C_1..C_m)

    When ``inverted_target=False`` (default), ``active`` is state ``1`` (``true``).
    When ``inverted_target=True``, ``active`` is state ``0`` (``false``), which
    handles corroborated negated assertions cleanly.
    """

    source_var_ids: Tuple[str, ...]
    target_var_id: str
    cause_probs: Tuple[float, ...]
    leak_prob: float = 0.01
    inverted_target: bool = False
    factor_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    factor_type: str = field(default="noisy_or", init=False)

    def __post_init__(self) -> None:
        self.source_var_ids = tuple(_validate_var_id(v) for v in self.source_var_ids)
        self.target_var_id = _validate_var_id(self.target_var_id)
        if not self.source_var_ids:
            raise ValueError("NoisyOrFactor requires at least 1 source variable.")
        if len(set(self.source_var_ids)) != len(self.source_var_ids):
            raise ValueError("NoisyOrFactor source_var_ids must be distinct.")
        if self.target_var_id in self.source_var_ids:
            raise ValueError("NoisyOrFactor target_var_id cannot also be in source_var_ids.")
        probs = tuple(float(p) for p in self.cause_probs)
        if len(probs) != len(self.source_var_ids):
            raise ValueError(
                f"cause_probs length ({len(probs)}) must match source_var_ids length "
                f"({len(self.source_var_ids)})."
            )
        for p in probs:
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                raise ValueError(f"Each cause_prob must be in [0.0, 1.0], got {p!r}.")
        lp = float(self.leak_prob)
        if not math.isfinite(lp) or lp < 0.0 or lp >= 1.0:
            raise ValueError(f"leak_prob must be in [0.0, 1.0), got {self.leak_prob!r}.")
        self.cause_probs = probs
        self.leak_prob = lp
        self.inverted_target = bool(self.inverted_target)
        if self.metadata is None:
            self.metadata = {}

    @property
    def var_ids(self) -> Tuple[str, ...]:
        return (*self.source_var_ids, self.target_var_id)

    @staticmethod
    def _inhibitions_for_source(var: FactorVariable, cause_prob: float) -> Tuple[float, ...]:
        if var.domain_values is not None:
            return tuple(
                max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, cause_prob * float(v)))))
                for v in var.domain_values
            )
        if var.cardinality == 2:
            return (1.0, max(0.0, min(1.0, 1.0 - cause_prob)))
        vals = var.numeric_domain_values()
        return tuple(
            max(0.0, min(1.0, 1.0 - max(0.0, min(1.0, cause_prob * float(v)))))
            for v in vals
        )

    def compute_log_messages(
        self,
        incoming: Mapping[str, Sequence[float]],
        variables: Mapping[str, FactorVariable],
    ) -> Dict[str, Tuple[float, ...]]:
        target_var = variables[self.target_var_id]
        if target_var.cardinality != 2:
            raise ValueError(
                f"NoisyOrFactor requires binary target variable, got cardinality "
                f"{target_var.cardinality} for '{self.target_var_id}'."
            )
        m = len(self.source_var_ids)
        target_probs = _log_to_probs(incoming[self.target_var_id])
        if self.inverted_target:
            w_inactive = target_probs[1]
            w_active = target_probs[0]
        else:
            w_inactive = target_probs[0]
            w_active = target_probs[1]

        eta0 = 1.0 - self.leak_prob
        log_eta0 = _safe_log(eta0)

        inhibitions: List[Tuple[float, ...]] = []
        log_expected_e: List[float] = []
        for idx, sid in enumerate(self.source_var_ids):
            svar = variables[sid]
            etas = self._inhibitions_for_source(svar, self.cause_probs[idx])
            inhibitions.append(etas)
            u = _log_to_probs(incoming[sid])
            ej = sum(uk * ek for uk, ek in zip(u, etas))
            ej = max(0.0, min(1.0, ej))
            log_expected_e.append(_safe_log(ej))

        # Prefix and suffix products of expected inhibitions in log-space (no division by zero).
        pref = [0.0] * m
        for i in range(m - 1):
            pref[i + 1] = (
                _NEG_INF
                if (pref[i] == _NEG_INF or log_expected_e[i] == _NEG_INF)
                else (pref[i] + log_expected_e[i])
            )
        suff = [0.0] * m
        for i in range(m - 1, 0, -1):
            suff[i - 1] = (
                _NEG_INF
                if (suff[i] == _NEG_INF or log_expected_e[i] == _NEG_INF)
                else (suff[i] + log_expected_e[i])
            )

        # Exact outgoing message to target variable Y.
        total_log_e = (
            _NEG_INF
            if (pref[m - 1] == _NEG_INF or log_expected_e[m - 1] == _NEG_INF)
            else (pref[m - 1] + log_expected_e[m - 1])
        )
        log_z_inactive = (
            _NEG_INF if (log_eta0 == _NEG_INF or total_log_e == _NEG_INF) else (log_eta0 + total_log_e)
        )
        p_inactive = 0.0 if log_z_inactive == _NEG_INF else min(1.0, math.exp(log_z_inactive))
        p_active = max(0.0, 1.0 - p_inactive)
        if self.inverted_target:
            target_out = log_normalize((_safe_log(p_active), _safe_log(p_inactive)))
        else:
            target_out = log_normalize((_safe_log(p_inactive), _safe_log(p_active)))

        out: Dict[str, Tuple[float, ...]] = {self.target_var_id: target_out}

        # Exact outgoing message to each source variable C_i.
        for i, sid in enumerate(self.source_var_ids):
            if log_eta0 == _NEG_INF or pref[i] == _NEG_INF or suff[i] == _NEG_INF:
                e_minus_i = 0.0
            else:
                e_minus_i = min(1.0, math.exp(log_eta0 + pref[i] + suff[i]))
            etas = inhibitions[i]
            src_logs: List[float] = []
            for eta_ik in etas:
                prod_inactive = max(0.0, min(1.0, eta_ik * e_minus_i))
                z_k = w_inactive * prod_inactive + w_active * (1.0 - prod_inactive)
                src_logs.append(_safe_log(max(0.0, z_k)))
            out[sid] = log_normalize(src_logs)

        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor_type": self.factor_type,
            "factor_id": self.factor_id,
            "source_var_ids": list(self.source_var_ids),
            "target_var_id": self.target_var_id,
            "cause_probs": list(self.cause_probs),
            "leak_prob": self.leak_prob,
            "inverted_target": self.inverted_target,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NoisyOrFactor":
        return cls(
            source_var_ids=tuple(str(v) for v in data["source_var_ids"]),
            target_var_id=str(data["target_var_id"]),
            cause_probs=tuple(float(p) for p in data["cause_probs"]),
            leak_prob=float(data.get("leak_prob", 0.01)),
            inverted_target=bool(data.get("inverted_target", False)),
            factor_id=data.get("factor_id"),
            metadata=dict(data.get("metadata") or {}),
        )


_FACTOR_REGISTRY: Dict[str, Callable[[Mapping[str, Any]], Factor]] = {
    "unary": UnaryPotentialFactor.from_dict,
    "pairwise": PairwiseFactor.from_dict,
    "at_most_one_mutex": AtMostOneMutexFactor.from_dict,
    "source_reliability": SourceReliabilityFactor.from_dict,
    "noisy_or": NoisyOrFactor.from_dict,
}


def register_factor_type(
    factor_type: str,
    loader: Callable[[Mapping[str, Any]], Factor],
) -> None:
    """Register a custom Factor deserializer (enables v2 hybrid continuous factors cleanly)."""
    if not isinstance(factor_type, str) or not factor_type.strip():
        raise ValueError("factor_type must be a non-empty string.")
    _FACTOR_REGISTRY[factor_type] = loader


def factor_from_dict(data: Mapping[str, Any]) -> Factor:
    """Deserialize a Factor from its JSON-compatible dict representation."""
    ftype = str(data.get("factor_type") or "")
    loader = _FACTOR_REGISTRY.get(ftype)
    if loader is None:
        raise ValueError(
            f"Unknown factor_type {ftype!r}. Registered types: {sorted(_FACTOR_REGISTRY)}."
        )
    return loader(data)


@dataclass
class BeliefResult:
    """Converged posterior marginal and uncertainty diagnostics for one variable."""

    var_id: str
    probs: Dict[str, float]
    expected_value: Optional[float] = None
    entropy_bits: float = 0.0
    conflict_score: float = 0.0
    kind: str = "fact"
    target_table: Optional[str] = None
    target_id: Optional[str] = None
    space: str = "default"
    solved_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def p_true(self) -> Optional[float]:
        """Convenience accessor for binary ``('false', 'true')`` fact variables."""
        if "true" in self.probs:
            return float(self.probs["true"])
        return None

    @property
    def map_state(self) -> str:
        """Return the highest-probability state label."""
        return max(self.probs.items(), key=lambda kv: kv[1])[0]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "var_id": self.var_id,
            "probs": dict(self.probs),
            "expected_value": self.expected_value,
            "entropy_bits": self.entropy_bits,
            "conflict_score": self.conflict_score,
            "kind": self.kind,
            "target_table": self.target_table,
            "target_id": self.target_id,
            "space": self.space,
            "solved_at": self.solved_at.isoformat() if self.solved_at else None,
            "metadata": dict(self.metadata),
        }


@dataclass
class SolveReport:
    """Summary returned by ``solve_factor_graph`` and ``solve_and_persist_beliefs``."""

    beliefs: Dict[str, BeliefResult]
    converged: bool
    iterations: int
    max_delta: float
    elapsed_ms: float
    num_variables: int = 0
    num_factors: int = 0
    exact_components: int = 0
    loopy_components: int = 0

    def __post_init__(self) -> None:
        if self.num_variables == 0 and self.beliefs:
            self.num_variables = len(self.beliefs)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "converged": self.converged,
            "iterations": self.iterations,
            "max_delta": self.max_delta,
            "elapsed_ms": self.elapsed_ms,
            "num_variables": self.num_variables,
            "num_factors": self.num_factors,
            "exact_components": self.exact_components,
            "loopy_components": self.loopy_components,
            "beliefs": {vid: b.to_dict() for vid, b in self.beliefs.items()},
        }


class FactorGraph:
    """In-memory bipartite Factor Graph container (variables + pluggable factors)."""

    def __init__(
        self,
        variables: Optional[Iterable[FactorVariable]] = None,
        factors: Optional[Iterable[Factor]] = None,
    ) -> None:
        self.variables: Dict[str, FactorVariable] = {}
        self.factors: List[Factor] = []
        self._factor_seq: int = 0
        if variables is not None:
            for v in variables:
                self.add_variable(v)
        if factors is not None:
            for f in factors:
                self.add_factor(f)

    def add_variable(self, variable: FactorVariable) -> FactorVariable:
        if not isinstance(variable, FactorVariable):
            raise TypeError(f"Expected FactorVariable, got {type(variable).__name__}.")
        self.variables[variable.var_id] = variable
        return variable

    def get_variable(self, var_id: str) -> Optional[FactorVariable]:
        return self.variables.get(var_id)

    def add_factor(self, factor: Factor) -> Factor:
        if not isinstance(factor, Factor):
            raise TypeError(f"Factor does not satisfy Factor protocol: {type(factor).__name__}.")
        scope = tuple(factor.var_ids)
        if not scope:
            raise ValueError("Factor must reference at least one variable.")
        if len(set(scope)) != len(scope):
            raise ValueError(f"Factor scope must contain distinct variables, got {scope!r}.")
        for vid in scope:
            if vid not in self.variables:
                raise ValueError(
                    f"Factor references unknown variable '{vid}'. Add it via add_variable() first."
                )
        if not getattr(factor, "factor_id", None):
            self._factor_seq += 1
            factor.factor_id = f"{factor.factor_type}:{self._factor_seq}"
        self.factors.append(factor)
        return factor

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variables": [v.to_dict() for v in self.variables.values()],
            "factors": [f.to_dict() for f in self.factors],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FactorGraph":
        fg = cls()
        for raw_v in data.get("variables", ()):
            fg.add_variable(FactorVariable.from_dict(raw_v))
        for raw_f in data.get("factors", ()):
            fg.add_factor(factor_from_dict(raw_f))
        return fg


def _log_normalize_2(a: float, b: float) -> Tuple[float, float]:
    """Fast exact 2-state log-normalization with -inf safety."""
    if a == _NEG_INF:
        if b == _NEG_INF:
            u = -math.log(2.0)
            return (u, u)
        return (_NEG_INF, 0.0)
    if b == _NEG_INF:
        return (0.0, _NEG_INF)
    if a >= b:
        z = a + math.log1p(math.exp(b - a))
    else:
        z = b + math.log1p(math.exp(a - b))
    return (a - z, b - z)


def _damp_log_message_norm(
    old_log: Tuple[float, ...],
    new_log: Tuple[float, ...],
    damping: float,
) -> Tuple[Tuple[float, ...], float]:
    """Fast damped update assuming ``old_log`` and ``new_log`` are already log-normalized."""
    k = len(old_log)
    if k == 2:
        o0, o1 = old_log
        n0, n1 = new_log
        if damping <= 0.0:
            r0, r1 = n0, n1
        else:
            omd = 1.0 - damping
            b0 = _NEG_INF if n0 == _NEG_INF else (n0 if o0 == _NEG_INF else (omd * n0 + damping * o0))
            b1 = _NEG_INF if n1 == _NEG_INF else (n1 if o1 == _NEG_INF else (omd * n1 + damping * o1))
            r0, r1 = _log_normalize_2(b0, b1)
        p_o0 = 0.0 if o0 == _NEG_INF else math.exp(o0)
        p_r0 = 0.0 if r0 == _NEG_INF else math.exp(r0)
        p_o1 = 0.0 if o1 == _NEG_INF else math.exp(o1)
        p_r1 = 0.0 if r1 == _NEG_INF else math.exp(r1)
        d0 = abs(p_r0 - p_o0)
        d1 = abs(p_r1 - p_o1)
        return (r0, r1), (d0 if d0 >= d1 else d1)

    if damping <= 0.0:
        out = new_log
    else:
        omd = 1.0 - damping
        blended = [
            _NEG_INF if n == _NEG_INF else (n if o == _NEG_INF else (omd * n + damping * o))
            for o, n in zip(old_log, new_log)
        ]
        out = log_normalize(blended)

    max_delta = 0.0
    for o, r in zip(old_log, out):
        po = 0.0 if o == _NEG_INF else math.exp(o)
        pr = 0.0 if r == _NEG_INF else math.exp(r)
        diff = abs(pr - po)
        if diff > max_delta:
            max_delta = diff
    return out, max_delta


def _compute_outgoing_v2f_for_var(
    base_log: Tuple[float, ...],
    incident_factors: Sequence[int],
    f2v_msgs: Sequence[Tuple[float, ...]],
) -> List[Tuple[float, ...]]:
    """Compute all variable-to-factor messages for one variable in O(deg * K) without subtraction."""
    deg = len(incident_factors)
    if deg == 0:
        return []
    if deg == 1:
        return [base_log]
    k = len(base_log)
    if k == 2:
        b0, b1 = base_log
        if deg == 2:
            m00, m01 = f2v_msgs[0]
            m10, m11 = f2v_msgs[1]
            r00 = _NEG_INF if (b0 == _NEG_INF or m10 == _NEG_INF) else (b0 + m10)
            r01 = _NEG_INF if (b1 == _NEG_INF or m11 == _NEG_INF) else (b1 + m11)
            r10 = _NEG_INF if (b0 == _NEG_INF or m00 == _NEG_INF) else (b0 + m00)
            r11 = _NEG_INF if (b1 == _NEG_INF or m01 == _NEG_INF) else (b1 + m01)
            return [_log_normalize_2(r00, r01), _log_normalize_2(r10, r11)]

        p0 = [b0] * deg
        p1 = [b1] * deg
        for i in range(deg - 1):
            m0, m1 = f2v_msgs[i]
            pi0 = p0[i]
            pi1 = p1[i]
            p0[i + 1] = _NEG_INF if (pi0 == _NEG_INF or m0 == _NEG_INF) else (pi0 + m0)
            p1[i + 1] = _NEG_INF if (pi1 == _NEG_INF or m1 == _NEG_INF) else (pi1 + m1)
        s0 = [0.0] * deg
        s1 = [0.0] * deg
        for i in range(deg - 1, 0, -1):
            m0, m1 = f2v_msgs[i]
            si0 = s0[i]
            si1 = s1[i]
            s0[i - 1] = _NEG_INF if (si0 == _NEG_INF or m0 == _NEG_INF) else (si0 + m0)
            s1[i - 1] = _NEG_INF if (si1 == _NEG_INF or m1 == _NEG_INF) else (si1 + m1)
        out2: List[Tuple[float, ...]] = []
        for i in range(deg):
            a0 = _NEG_INF if (p0[i] == _NEG_INF or s0[i] == _NEG_INF) else (p0[i] + s0[i])
            a1 = _NEG_INF if (p1[i] == _NEG_INF or s1[i] == _NEG_INF) else (p1[i] + s1[i])
            out2.append(_log_normalize_2(a0, a1))
        return out2

    if deg == 2:
        return [
            log_normalize(_add_log_vecs(base_log, f2v_msgs[1])),
            log_normalize(_add_log_vecs(base_log, f2v_msgs[0])),
        ]

    pref: List[Tuple[float, ...]] = [base_log] * deg
    for i in range(deg - 1):
        pref[i + 1] = _add_log_vecs(pref[i], f2v_msgs[i])

    zeros = (0.0,) * k
    suff: List[Tuple[float, ...]] = [zeros] * deg
    for i in range(deg - 1, 0, -1):
        suff[i - 1] = _add_log_vecs(suff[i], f2v_msgs[i])

    return [log_normalize(_add_log_vecs(pref[i], suff[i])) for i in range(deg)]


def _compile_prob_factor_kernel(
    factor: Factor,
    edge_indices: Tuple[int, ...],
    variables: Mapping[str, FactorVariable],
) -> Callable[[List[Tuple[float, ...]]], Tuple[Tuple[float, ...], ...]]:
    """Precompile a fast normalized probability-space sum-product kernel for built-in factors.

    Every intermediate message stays normalized (summing to 1.0) so underflow is
    avoided without paying ``math.exp`` / ``math.log`` overhead inside the inner
    BP loop. High-cardinality cliques (``m > 64``) or extreme underflow cases
    transparently fall back to exact log-space computation. Custom third-party
    ``Factor`` implementations fall back transparently to ``compute_log_messages``.
    """
    if isinstance(factor, SourceReliabilityFactor):
        src_var = variables[factor.source_var_id]
        log_tbl = factor._log_table_for(src_var)
        tbl_p = tuple((math.exp(r0), math.exp(r1)) for r0, r1 in log_tbl)
        k_src = len(tbl_p)
        u_src = 1.0 / k_src
        e_src, e_fact = edge_indices

        def _src_rel_prob_kernel(v2f: List[Tuple[float, ...]]) -> Tuple[Tuple[float, ...], ...]:
            ms = v2f[e_src]
            mf0, mf1 = v2f[e_fact]
            out_s = [0.0] * k_src
            sum_s = 0.0
            f0 = 0.0
            f1 = 0.0
            for k in range(k_src):
                r0, r1 = tbl_p[k]
                sv = r0 * mf0 + r1 * mf1
                out_s[k] = sv
                sum_s += sv
                msk = ms[k]
                f0 += r0 * msk
                f1 += r1 * msk
            if sum_s > 0.0:
                inv_s = 1.0 / sum_s
                norm_s = tuple(v * inv_s for v in out_s)
            else:
                norm_s = (u_src,) * k_src
            sum_f = f0 + f1
            norm_f = (f0 / sum_f, f1 / sum_f) if sum_f > 0.0 else (0.5, 0.5)
            return (norm_s, norm_f)

        return _src_rel_prob_kernel

    if isinstance(factor, PairwiseFactor):
        log_tbl = factor.log_table
        ki = len(log_tbl)
        kj = len(log_tbl[0])
        max_v = max(
            (v for row in log_tbl for v in row if v != _NEG_INF),
            default=0.0,
        )
        psi = tuple(
            tuple(0.0 if v == _NEG_INF else math.exp(v - max_v) for v in row)
            for row in log_tbl
        )
        e_i, e_j = edge_indices
        if ki == 2 and kj == 2:
            t00, t01 = psi[0]
            t10, t11 = psi[1]

            def _pw2_prob_kernel(v2f: List[Tuple[float, ...]]) -> Tuple[Tuple[float, ...], ...]:
                mi0, mi1 = v2f[e_i]
                mj0, mj1 = v2f[e_j]
                oi0 = t00 * mj0 + t01 * mj1
                oi1 = t10 * mj0 + t11 * mj1
                si = oi0 + oi1
                oj0 = t00 * mi0 + t10 * mi1
                oj1 = t01 * mi0 + t11 * mi1
                sj = oj0 + oj1
                return (
                    (oi0 / si, oi1 / si) if si > 0.0 else (0.5, 0.5),
                    (oj0 / sj, oj1 / sj) if sj > 0.0 else (0.5, 0.5),
                )

            return _pw2_prob_kernel

        if ki * kj <= 64:
            u_i = 1.0 / ki
            u_j = 1.0 / kj

            def _pw_prob_kernel(v2f: List[Tuple[float, ...]]) -> Tuple[Tuple[float, ...], ...]:
                mi = v2f[e_i]
                mj = v2f[e_j]
                oi = [0.0] * ki
                si = 0.0
                for a in range(ki):
                    row = psi[a]
                    acc = 0.0
                    for b in range(kj):
                        acc += row[b] * mj[b]
                    oi[a] = acc
                    si += acc
                oj = [0.0] * kj
                sj = 0.0
                for b in range(kj):
                    acc = 0.0
                    for a in range(ki):
                        acc += psi[a][b] * mi[a]
                    oj[b] = acc
                    sj += acc
                return (
                    tuple(v / si for v in oi) if si > 0.0 else (u_i,) * ki,
                    tuple(v / sj for v in oj) if sj > 0.0 else (u_j,) * kj,
                )

            return _pw_prob_kernel

    if isinstance(factor, AtMostOneMutexFactor):
        m = len(edge_indices)
        eps = factor.epsilon
        if m <= 64:

            def _mutex_prob_kernel(v2f: List[Tuple[float, ...]]) -> Tuple[Tuple[float, ...], ...]:
                p0 = [1.0] * m
                p1 = [0.0] * m
                p2 = [0.0] * m
                for i in range(m - 1):
                    q, r = v2f[edge_indices[i]]
                    pi0, pi1 = p0[i], p1[i]
                    p0[i + 1] = pi0 * q
                    p1[i + 1] = pi1 * q + pi0 * r
                    p2[i + 1] = p2[i] + pi1 * r

                s0 = [1.0] * m
                s1 = [0.0] * m
                s2 = [0.0] * m
                for i in range(m - 1, 0, -1):
                    q, r = v2f[edge_indices[i]]
                    si0, si1 = s0[i], s1[i]
                    s0[i - 1] = si0 * q
                    s1[i - 1] = si1 * q + si0 * r
                    s2[i - 1] = s2[i] + si1 * r

                res: List[Tuple[float, ...]] = [None] * m  # type: ignore[list-item]
                for i in range(m):
                    pi0, pi1, pi2 = p0[i], p1[i], p2[i]
                    si0, si1, si2 = s0[i], s1[i], s2[i]
                    c0 = pi0 * si0
                    c1 = pi1 * si0 + pi0 * si1
                    c2 = pi2 + pi1 * (si1 + si2) + pi0 * si2
                    z0 = c0 + c1 + eps * c2
                    z1 = c0 + eps * (c1 + c2)
                    tot = z0 + z1
                    res[i] = (z0 / tot, z1 / tot) if tot > 0.0 else (0.5, 0.5)
                return tuple(res)

            return _mutex_prob_kernel

    if isinstance(factor, NoisyOrFactor):
        m = len(factor.source_var_ids)
        src_edges = edge_indices[:m]
        tgt_edge = edge_indices[m]
        inhibitions = tuple(
            factor._inhibitions_for_source(variables[sid], factor.cause_probs[idx])
            for idx, sid in enumerate(factor.source_var_ids)
        )
        eta0 = 1.0 - factor.leak_prob
        inverted = factor.inverted_target
        if m <= 64:

            def _noisy_or_prob_kernel(v2f: List[Tuple[float, ...]]) -> Tuple[Tuple[float, ...], ...]:
                pt0, pt1 = v2f[tgt_edge]
                if inverted:
                    w_inactive, w_active = pt1, pt0
                else:
                    w_inactive, w_active = pt0, pt1
                w_diff = w_inactive - w_active

                e_vals = [0.0] * m
                for i in range(m):
                    msg = v2f[src_edges[i]]
                    etas = inhibitions[i]
                    ej = 0.0
                    for uk, ek in zip(msg, etas):
                        ej += uk * ek
                    e_vals[i] = 0.0 if ej < 0.0 else (1.0 if ej > 1.0 else ej)

                pref = [1.0] * m
                for i in range(m - 1):
                    pref[i + 1] = pref[i] * e_vals[i]
                suff = [1.0] * m
                for i in range(m - 1, 0, -1):
                    suff[i - 1] = suff[i] * e_vals[i]

                p_inact = eta0 * pref[m - 1] * e_vals[m - 1]
                if p_inact < 0.0:
                    p_inact = 0.0
                elif p_inact > 1.0:
                    p_inact = 1.0
                p_act = 1.0 - p_inact
                tgt_out = (p_act, p_inact) if inverted else (p_inact, p_act)

                out_list: List[Tuple[float, ...]] = [None] * (m + 1)  # type: ignore[list-item]
                for i in range(m):
                    e_mi = eta0 * pref[i] * suff[i]
                    etas = inhibitions[i]
                    k_i = len(etas)
                    zs = [0.0] * k_i
                    tot = 0.0
                    for k in range(k_i):
                        zk = w_active + w_diff * (etas[k] * e_mi)
                        if zk < 0.0:
                            zk = 0.0
                        zs[k] = zk
                        tot += zk
                    if tot > 0.0:
                        inv_t = 1.0 / tot
                        out_list[i] = tuple(z * inv_t for z in zs)
                    else:
                        u = 1.0 / k_i
                        out_list[i] = (u,) * k_i
                out_list[m] = tgt_out
                return tuple(out_list)

            return _noisy_or_prob_kernel

    # Generic fallback (custom third-party Factors, very large cliques m > 64, large tables).
    scope = factor.var_ids

    def _generic_prob_kernel(v2f: List[Tuple[float, ...]]) -> Tuple[Tuple[float, ...], ...]:
        incoming = {
            vid: tuple(_safe_log(p) for p in v2f[e_idx])
            for vid, e_idx in zip(scope, edge_indices)
        }
        msgs = factor.compute_log_messages(incoming, variables)
        return tuple(_log_to_probs(msgs[vid]) for vid in scope)

    return _generic_prob_kernel


def _compute_outgoing_v2f_prob(
    base_prob: Tuple[float, ...],
    e_list: Sequence[int],
    f2v_prob: List[Tuple[float, ...]],
    v2f_prob: List[Tuple[float, ...]],
) -> None:
    """Compute normalized probability-space variable-to-factor messages in O(deg * K).

    Renormalizes at each prefix/suffix step so underflow is mathematically
    impossible at any node degree without using ``math.log`` or ``math.exp``.
    """
    deg = len(e_list)
    if deg == 1:
        v2f_prob[e_list[0]] = base_prob
        return
    k = len(base_prob)
    if k == 2:
        b0, b1 = base_prob
        if deg == 2:
            e0, e1 = e_list[0], e_list[1]
            m00, m01 = f2v_prob[e0]
            m10, m11 = f2v_prob[e1]
            a0 = b0 * m10
            a1 = b1 * m11
            s = a0 + a1
            v2f_prob[e0] = (a0 / s, a1 / s) if s > 0.0 else (0.5, 0.5)
            c0 = b0 * m00
            c1 = b1 * m01
            s2 = c0 + c1
            v2f_prob[e1] = (c0 / s2, c1 / s2) if s2 > 0.0 else (0.5, 0.5)
            return

        p0 = [b0] * deg
        p1 = [b1] * deg
        for i in range(deg - 1):
            m0, m1 = f2v_prob[e_list[i]]
            x0 = p0[i] * m0
            x1 = p1[i] * m1
            s = x0 + x1
            if s > 0.0:
                p0[i + 1] = x0 / s
                p1[i + 1] = x1 / s
            else:
                p0[i + 1] = 0.5
                p1[i + 1] = 0.5
        s0 = [1.0] * deg
        s1 = [1.0] * deg
        for i in range(deg - 1, 0, -1):
            m0, m1 = f2v_prob[e_list[i]]
            x0 = s0[i] * m0
            x1 = s1[i] * m1
            s = x0 + x1
            if s > 0.0:
                s0[i - 1] = x0 / s
                s1[i - 1] = x1 / s
            else:
                s0[i - 1] = 0.5
                s1[i - 1] = 0.5
        for i in range(deg):
            x0 = p0[i] * s0[i]
            x1 = p1[i] * s1[i]
            s = x0 + x1
            v2f_prob[e_list[i]] = (x0 / s, x1 / s) if s > 0.0 else (0.5, 0.5)
        return

    u = 1.0 / k
    if deg == 2:
        e0, e1 = e_list[0], e_list[1]
        m0 = f2v_prob[e0]
        m1 = f2v_prob[e1]
        a = [base_prob[j] * m1[j] for j in range(k)]
        sa = sum(a)
        v2f_prob[e0] = tuple(v / sa for v in a) if sa > 0.0 else (u,) * k
        c = [base_prob[j] * m0[j] for j in range(k)]
        sc = sum(c)
        v2f_prob[e1] = tuple(v / sc for v in c) if sc > 0.0 else (u,) * k
        return

    pref: List[Tuple[float, ...]] = [base_prob] * deg
    for i in range(deg - 1):
        mi = f2v_prob[e_list[i]]
        pi = pref[i]
        prod = [pi[j] * mi[j] for j in range(k)]
        sp = sum(prod)
        pref[i + 1] = tuple(v / sp for v in prod) if sp > 0.0 else (u,) * k

    ones = (1.0,) * k
    suff: List[Tuple[float, ...]] = [ones] * deg
    for i in range(deg - 1, 0, -1):
        mi = f2v_prob[e_list[i]]
        si = suff[i]
        prod = [si[j] * mi[j] for j in range(k)]
        sp = sum(prod)
        suff[i - 1] = tuple(v / sp for v in prod) if sp > 0.0 else (u,) * k

    for i in range(deg):
        pi = pref[i]
        si = suff[i]
        prod = [pi[j] * si[j] for j in range(k)]
        sp = sum(prod)
        v2f_prob[e_list[i]] = tuple(v / sp for v in prod) if sp > 0.0 else (u,) * k


def _solve_tree_component(
    comp_vars: Sequence[str],
    comp_factors: Sequence[int],
    variables: Mapping[str, FactorVariable],
    factors: Sequence[Factor],
    var_to_factors: Mapping[str, Sequence[int]],
    base_logs: Mapping[str, Tuple[float, ...]],
    f2v: Dict[Tuple[int, str], Tuple[float, ...]],
) -> None:
    """Exact 2-pass (upward / downward) sum-product belief propagation on an acyclic component."""
    if not comp_factors:
        return

    # Bipartite node encoding: ("v", var_id) or ("f", factor_idx)
    root: Tuple[str, Any] = ("v", comp_vars[0])
    parent: Dict[Tuple[str, Any], Optional[Tuple[str, Any]]] = {root: None}
    children: Dict[Tuple[str, Any], List[Tuple[str, Any]]] = {root: []}
    order: List[Tuple[str, Any]] = [root]

    head = 0
    while head < len(order):
        node = order[head]
        head += 1
        kind, ident = node
        if kind == "v":
            neighbors = [("f", f_idx) for f_idx in var_to_factors[ident]]
        else:
            neighbors = [("v", vid) for vid in factors[ident].var_ids]
        for nb in neighbors:
            if nb not in parent:
                parent[nb] = node
                children[nb] = []
                children[node].append(nb)
                order.append(nb)

    v2f: Dict[Tuple[str, int], Tuple[float, ...]] = {}

    # Pass 1: Upward (leaves -> root)
    for node in reversed(order[1:]):
        p_node = parent[node]
        assert p_node is not None
        kind, ident = node
        if kind == "v":
            p_fidx = p_node[1]
            acc = base_logs[ident]
            for _, c_fidx in children[node]:
                acc = _add_log_vecs(acc, f2v[(c_fidx, ident)])
            v2f[(ident, p_fidx)] = log_normalize(acc)
        else:
            f = factors[ident]
            p_vid = p_node[1]
            incoming: Dict[str, Sequence[float]] = {}
            for vid in f.var_ids:
                if vid == p_vid:
                    k = variables[vid].cardinality
                    incoming[vid] = (-math.log(k),) * k
                else:
                    incoming[vid] = v2f[(vid, ident)]
            msgs = f.compute_log_messages(incoming, variables)
            f2v[(ident, p_vid)] = log_normalize(msgs[p_vid])

    # Pass 2: Downward (root -> leaves)
    for node in order:
        kind, ident = node
        if kind == "v":
            inc_f = var_to_factors[ident]
            inc_msgs = [f2v[(f_idx, ident)] for f_idx in inc_f]
            out_v2f = _compute_outgoing_v2f_for_var(base_logs[ident], inc_f, inc_msgs)
            child_f_set = {c_fidx for _, c_fidx in children[node]}
            for f_idx, msg in zip(inc_f, out_v2f):
                if f_idx in child_f_set:
                    v2f[(ident, f_idx)] = msg
        else:
            child_vars = [c_vid for _, c_vid in children[node]]
            if not child_vars:
                continue
            f = factors[ident]
            incoming = {vid: v2f[(vid, ident)] for vid in f.var_ids}
            msgs = f.compute_log_messages(incoming, variables)
            for c_vid in child_vars:
                f2v[(ident, c_vid)] = log_normalize(msgs[c_vid])


def _solve_loopy_component(
    comp_vars: Sequence[str],
    comp_factors: Sequence[int],
    variables: Mapping[str, FactorVariable],
    factors: Sequence[Factor],
    var_to_factors: Mapping[str, Sequence[int]],
    base_logs: Mapping[str, Tuple[float, ...]],
    f2v_probs_out: Dict[Tuple[int, str], Sequence[float]],
    *,
    damping: float,
    tol: float,
    max_iter: int,
) -> Tuple[bool, int, float]:
    """Damped Sum-Product Loopy BP with Gauss-Seidel updates and zero-generator inner loops."""
    eff_base: Dict[str, Tuple[float, ...]] = {vid: base_logs[vid] for vid in comp_vars}
    non_unary_factors: List[int] = []
    for f_idx in comp_factors:
        f = factors[f_idx]
        if len(f.var_ids) == 1:
            vid = f.var_ids[0]
            k = variables[vid].cardinality
            msgs = f.compute_log_messages({vid: (-math.log(k),) * k}, variables)
            u_msg = log_normalize(msgs[vid])
            f2v_probs_out[(f_idx, vid)] = _log_to_probs(u_msg)
            eff_base[vid] = log_normalize(_add_log_vecs(eff_base[vid], u_msg))
        else:
            non_unary_factors.append(f_idx)

    if not non_unary_factors:
        return True, 1, 0.0

    vid_to_idx: Dict[str, int] = {vid: i for i, vid in enumerate(comp_vars)}
    n_vars = len(comp_vars)
    n_factors = len(non_unary_factors)
    var_base_prob: List[Tuple[float, ...]] = [_log_to_probs(eff_base[vid]) for vid in comp_vars]
    var_card: List[int] = [len(bp) for bp in var_base_prob]
    var_edges: List[List[int]] = [[] for _ in range(n_vars)]
    var_factors: List[List[int]] = [[] for _ in range(n_vars)]

    edge_pairs: List[Tuple[int, str]] = []
    edge_var: List[int] = []
    factor_edges: List[Tuple[int, ...]] = []
    f2v_prob: List[Any] = []
    v2f_prob: List[Any] = []

    for lf_idx, f_idx in enumerate(non_unary_factors):
        f = factors[f_idx]
        e_idxs: List[int] = []
        for vid in f.var_ids:
            v_idx = vid_to_idx[vid]
            e_idx = len(edge_pairs)
            edge_pairs.append((f_idx, vid))
            edge_var.append(v_idx)
            e_idxs.append(e_idx)
            var_edges[v_idx].append(e_idx)
            var_factors[v_idx].append(lf_idx)
            k = var_card[v_idx]
            uni = [1.0 / k] * k
            f2v_prob.append(uni)
            v2f_prob.append(uni)
        factor_edges.append(tuple(e_idxs))

    edge_siblings: List[Tuple[int, ...]] = [
        tuple(oe for oe in var_edges[edge_var[e_idx]] if oe != e_idx)
        for e_idx in range(len(edge_pairs))
    ]
    var_edges_tuple: List[Tuple[int, ...]] = [tuple(es) for es in var_edges]
    var_factors_tuple: List[Tuple[int, ...]] = [tuple(fs) for fs in var_factors]
    high_deg_flags: List[bool] = [len(es) > 12 for es in var_edges_tuple]
    high_deg_list: List[int] = [v for v, is_hd in enumerate(high_deg_flags) if is_hd]

    # Precompile factor descriptors for zero-closure, zero-generator inline execution.
    # Kind codes: 0=src_rel, 1=pw2, 2=mutex_fast, 3=noisy_or_fast, 4=generic
    factor_plans: List[Tuple[int, Tuple[int, ...], Tuple[Tuple[int, int, int, Tuple[int, ...], bool], ...], Any]] = []
    for lf_idx, f_idx in enumerate(non_unary_factors):
        f = factors[f_idx]
        e_idxs = factor_edges[lf_idx]
        e_meta = tuple(
            (e_idx, edge_var[e_idx], var_card[edge_var[e_idx]], edge_siblings[e_idx], high_deg_flags[edge_var[e_idx]])
            for e_idx in e_idxs
        )
        if isinstance(f, SourceReliabilityFactor):
            src_var = variables[f.source_var_id]
            log_tbl = f._log_table_for(src_var)
            tbl_p = tuple((math.exp(r0), math.exp(r1)) for r0, r1 in log_tbl)
            factor_plans.append((0, e_idxs, e_meta, (tbl_p, len(tbl_p), [1.0 / len(tbl_p)] * len(tbl_p))))
        elif isinstance(f, PairwiseFactor) and len(f.log_table) == 2 and len(f.log_table[0]) == 2:
            lt = f.log_table
            mv = max((v for row in lt for v in row if v != _NEG_INF), default=0.0)
            t00 = 0.0 if lt[0][0] == _NEG_INF else math.exp(lt[0][0] - mv)
            t01 = 0.0 if lt[0][1] == _NEG_INF else math.exp(lt[0][1] - mv)
            t10 = 0.0 if lt[1][0] == _NEG_INF else math.exp(lt[1][0] - mv)
            t11 = 0.0 if lt[1][1] == _NEG_INF else math.exp(lt[1][1] - mv)
            factor_plans.append((1, e_idxs, e_meta, (t00, t01, t10, t11)))
        elif isinstance(f, AtMostOneMutexFactor) and len(e_idxs) <= 64:
            factor_plans.append((2, e_idxs, e_meta, (len(e_idxs), f.epsilon)))
        elif isinstance(f, NoisyOrFactor) and len(f.source_var_ids) <= 64:
            m_src = len(f.source_var_ids)
            inhibs = tuple(
                f._inhibitions_for_source(variables[sid], f.cause_probs[idx])
                for idx, sid in enumerate(f.source_var_ids)
            )
            factor_plans.append((3, e_idxs, e_meta, (m_src, inhibs, 1.0 - f.leak_prob, f.inverted_target)))
        else:
            factor_plans.append((4, e_idxs, e_meta, _compile_prob_factor_kernel(f, e_idxs, variables)))

    converged = False
    iters_run = 0
    last_max_delta = 0.0
    omd = 1.0 - damping
    has_damping = damping > 0.0
    dirty_eps = tol * 0.05

    active_factors = [True] * n_factors
    next_active = [False] * n_factors

    for it in range(1, max_iter + 1):
        iters_run = it
        iter_delta = 0.0
        # On iteration 1, f2v_prob only holds the uniform dummy initializer; apply
        # damping from iteration 2 onward so first-pass evidence propagates immediately.
        use_damping = has_damping and it > 1

        for v_idx in high_deg_list:
            _compute_outgoing_v2f_prob(var_base_prob[v_idx], var_edges_tuple[v_idx], f2v_prob, v2f_prob)

        for lf_idx in range(n_factors):
            if not active_factors[lf_idx]:
                continue
            kind, e_idxs, e_meta, data = factor_plans[lf_idx]

            # Refresh incoming v2f messages in place for non-hub variables.
            for e_idx, v_idx, k, sibs, is_hd in e_meta:
                if is_hd:
                    continue
                if not sibs:
                    v2f_prob[e_idx] = var_base_prob[v_idx]
                elif k == 2:
                    p0, p1 = var_base_prob[v_idx]
                    for oe in sibs:
                        m = f2v_prob[oe]
                        p0 *= m[0]
                        p1 *= m[1]
                    s = p0 + p1
                    v2f_prob[e_idx] = (p0 / s, p1 / s) if s > 0.0 else (0.5, 0.5)
                elif k == 5:
                    b0, b1, b2, b3, b4 = var_base_prob[v_idx]
                    for oe in sibs:
                        m = f2v_prob[oe]
                        b0 *= m[0]
                        b1 *= m[1]
                        b2 *= m[2]
                        b3 *= m[3]
                        b4 *= m[4]
                    s = b0 + b1 + b2 + b3 + b4
                    if s > 0.0:
                        inv_s = 1.0 / s
                        v2f_prob[e_idx] = (b0 * inv_s, b1 * inv_s, b2 * inv_s, b3 * inv_s, b4 * inv_s)
                    else:
                        v2f_prob[e_idx] = (0.2, 0.2, 0.2, 0.2, 0.2)
                else:
                    acc = list(var_base_prob[v_idx])
                    for oe in sibs:
                        m = f2v_prob[oe]
                        for j in range(k):
                            acc[j] *= m[j]
                    s = sum(acc)
                    if s > 0.0:
                        inv_s = 1.0 / s
                        v2f_prob[e_idx] = [v * inv_s for v in acc]
                    else:
                        v2f_prob[e_idx] = [1.0 / k] * k

            # Inline factor message computation.
            if kind == 0:
                tbl_p, k_src, uni_src = data
                e_src, e_fact = e_idxs
                ms = v2f_prob[e_src]
                mf0, mf1 = v2f_prob[e_fact]
                if k_src == 5:
                    r00, r01 = tbl_p[0]
                    r10, r11 = tbl_p[1]
                    r20, r21 = tbl_p[2]
                    r30, r31 = tbl_p[3]
                    r40, r41 = tbl_p[4]
                    s0 = r00 * mf0 + r01 * mf1
                    s1 = r10 * mf0 + r11 * mf1
                    s2 = r20 * mf0 + r21 * mf1
                    s3 = r30 * mf0 + r31 * mf1
                    s4 = r40 * mf0 + r41 * mf1
                    sum_s = s0 + s1 + s2 + s3 + s4
                    if sum_s > 0.0:
                        inv_s = 1.0 / sum_s
                        ns: Any = (s0 * inv_s, s1 * inv_s, s2 * inv_s, s3 * inv_s, s4 * inv_s)
                    else:
                        ns = (0.2, 0.2, 0.2, 0.2, 0.2)
                    f0 = r00 * ms[0] + r10 * ms[1] + r20 * ms[2] + r30 * ms[3] + r40 * ms[4]
                    f1 = r01 * ms[0] + r11 * ms[1] + r21 * ms[2] + r31 * ms[3] + r41 * ms[4]
                else:
                    out_s = [0.0] * k_src
                    sum_s = 0.0
                    f0 = 0.0
                    f1 = 0.0
                    for k in range(k_src):
                        r0, r1 = tbl_p[k]
                        sv = r0 * mf0 + r1 * mf1
                        out_s[k] = sv
                        sum_s += sv
                        msk = ms[k]
                        f0 += r0 * msk
                        f1 += r1 * msk
                    if sum_s > 0.0:
                        inv_s = 1.0 / sum_s
                        ns = [v * inv_s for v in out_s]
                    else:
                        ns = uni_src
                sf = f0 + f1
                nf = (f0 / sf, f1 / sf) if sf > 0.0 else (0.5, 0.5)
                new_msgs: Any = (ns, nf)
            elif kind == 1:
                t00, t01, t10, t11 = data
                e_i, e_j = e_idxs
                mi0, mi1 = v2f_prob[e_i]
                mj0, mj1 = v2f_prob[e_j]
                oi0 = t00 * mj0 + t01 * mj1
                oi1 = t10 * mj0 + t11 * mj1
                si = oi0 + oi1
                oj0 = t00 * mi0 + t10 * mi1
                oj1 = t01 * mi0 + t11 * mi1
                sj = oj0 + oj1
                new_msgs = (
                    (oi0 / si, oi1 / si) if si > 0.0 else (0.5, 0.5),
                    (oj0 / sj, oj1 / sj) if sj > 0.0 else (0.5, 0.5),
                )
            elif kind == 2:
                m, eps = data
                p0_a = [1.0] * m
                p1_a = [0.0] * m
                p2_a = [0.0] * m
                for i in range(m - 1):
                    q, r = v2f_prob[e_idxs[i]]
                    pi0, pi1 = p0_a[i], p1_a[i]
                    p0_a[i + 1] = pi0 * q
                    p1_a[i + 1] = pi1 * q + pi0 * r
                    p2_a[i + 1] = p2_a[i] + pi1 * r
                s0_a = [1.0] * m
                s1_a = [0.0] * m
                s2_a = [0.0] * m
                for i in range(m - 1, 0, -1):
                    q, r = v2f_prob[e_idxs[i]]
                    si0, si1 = s0_a[i], s1_a[i]
                    s0_a[i - 1] = si0 * q
                    s1_a[i - 1] = si1 * q + si0 * r
                    s2_a[i - 1] = s2_a[i] + si1 * r
                res_m: List[Any] = [None] * m
                for i in range(m):
                    pi0, pi1, pi2 = p0_a[i], p1_a[i], p2_a[i]
                    si0, si1, si2 = s0_a[i], s1_a[i], s2_a[i]
                    c0 = pi0 * si0
                    c1 = pi1 * si0 + pi0 * si1
                    c2 = pi2 + pi1 * (si1 + si2) + pi0 * si2
                    z0 = c0 + c1 + eps * c2
                    z1 = c0 + eps * (c1 + c2)
                    tot = z0 + z1
                    res_m[i] = (z0 / tot, z1 / tot) if tot > 0.0 else (0.5, 0.5)
                new_msgs = res_m
            elif kind == 3:
                m_src, inhibs, eta0, inverted = data
                pt0, pt1 = v2f_prob[e_idxs[m_src]]
                if inverted:
                    w_inact, w_act = pt1, pt0
                else:
                    w_inact, w_act = pt0, pt1
                w_diff = w_inact - w_act
                if m_src == 2 and len(inhibs[0]) == 5 and len(inhibs[1]) == 5:
                    m0 = v2f_prob[e_idxs[0]]
                    m1 = v2f_prob[e_idxs[1]]
                    et0 = inhibs[0]
                    et1 = inhibs[1]
                    e0 = (
                        m0[0] * et0[0]
                        + m0[1] * et0[1]
                        + m0[2] * et0[2]
                        + m0[3] * et0[3]
                        + m0[4] * et0[4]
                    )
                    e1 = (
                        m1[0] * et1[0]
                        + m1[1] * et1[1]
                        + m1[2] * et1[2]
                        + m1[3] * et1[3]
                        + m1[4] * et1[4]
                    )
                    e0 = 0.0 if e0 < 0.0 else (1.0 if e0 > 1.0 else e0)
                    e1 = 0.0 if e1 < 0.0 else (1.0 if e1 > 1.0 else e1)
                    p_inact = eta0 * e0 * e1
                    p_inact = 0.0 if p_inact < 0.0 else (1.0 if p_inact > 1.0 else p_inact)
                    p_act = 1.0 - p_inact

                    em0 = eta0 * e1
                    a0 = max(0.0, w_act + w_diff * (et0[0] * em0))
                    a1 = max(0.0, w_act + w_diff * (et0[1] * em0))
                    a2 = max(0.0, w_act + w_diff * (et0[2] * em0))
                    a3 = max(0.0, w_act + w_diff * (et0[3] * em0))
                    a4 = max(0.0, w_act + w_diff * (et0[4] * em0))
                    sa = a0 + a1 + a2 + a3 + a4
                    if sa > 0.0:
                        ia = 1.0 / sa
                        o_s0 = (a0 * ia, a1 * ia, a2 * ia, a3 * ia, a4 * ia)
                    else:
                        o_s0 = (0.2, 0.2, 0.2, 0.2, 0.2)

                    em1 = eta0 * e0
                    b0 = max(0.0, w_act + w_diff * (et1[0] * em1))
                    b1 = max(0.0, w_act + w_diff * (et1[1] * em1))
                    b2 = max(0.0, w_act + w_diff * (et1[2] * em1))
                    b3 = max(0.0, w_act + w_diff * (et1[3] * em1))
                    b4 = max(0.0, w_act + w_diff * (et1[4] * em1))
                    sb = b0 + b1 + b2 + b3 + b4
                    if sb > 0.0:
                        ib = 1.0 / sb
                        o_s1 = (b0 * ib, b1 * ib, b2 * ib, b3 * ib, b4 * ib)
                    else:
                        o_s1 = (0.2, 0.2, 0.2, 0.2, 0.2)

                    new_msgs = (o_s0, o_s1, (p_act, p_inact) if inverted else (p_inact, p_act))
                else:
                    e_vals = [0.0] * m_src
                    for i in range(m_src):
                        msg = v2f_prob[e_idxs[i]]
                        etas = inhibs[i]
                        ej = 0.0
                        for j in range(len(etas)):
                            ej += msg[j] * etas[j]
                        e_vals[i] = 0.0 if ej < 0.0 else (1.0 if ej > 1.0 else ej)
                    pref = [1.0] * m_src
                    for i in range(m_src - 1):
                        pref[i + 1] = pref[i] * e_vals[i]
                    suff = [1.0] * m_src
                    for i in range(m_src - 1, 0, -1):
                        suff[i - 1] = suff[i] * e_vals[i]
                    p_inact = eta0 * pref[m_src - 1] * e_vals[m_src - 1]
                    p_inact = 0.0 if p_inact < 0.0 else (1.0 if p_inact > 1.0 else p_inact)
                    p_act = 1.0 - p_inact
                    out_no: List[Any] = [None] * (m_src + 1)
                    for i in range(m_src):
                        e_mi = eta0 * pref[i] * suff[i]
                        etas = inhibs[i]
                        ki = len(etas)
                        zs = [0.0] * ki
                        tot = 0.0
                        for j in range(ki):
                            zk = w_act + w_diff * (etas[j] * e_mi)
                            if zk < 0.0:
                                zk = 0.0
                            zs[j] = zk
                            tot += zk
                        if tot > 0.0:
                            inv_t = 1.0 / tot
                            out_no[i] = [z * inv_t for z in zs]
                        else:
                            out_no[i] = [1.0 / ki] * ki
                    out_no[m_src] = (p_act, p_inact) if inverted else (p_inact, p_act)
                    new_msgs = out_no
            else:
                new_msgs = data(v2f_prob)

            # Damped write-back + mark neighbor factors dirty when message changes.
            for idx_in_f in range(len(e_idxs)):
                e_idx = e_idxs[idx_in_f]
                n_msg = new_msgs[idx_in_f]
                o_msg = f2v_prob[e_idx]
                k = len(o_msg)
                edge_delta = 0.0
                if k == 2:
                    o0, o1 = o_msg
                    n0, n1 = n_msg
                    if use_damping:
                        d0 = omd * n0 + damping * o0
                        d1 = omd * n1 + damping * o1
                    else:
                        d0, d1 = n0, n1
                    edge_delta = abs(d0 - o0)
                    f2v_prob[e_idx] = (d0, d1)
                elif k == 5:
                    o0, o1, o2, o3, o4 = o_msg
                    n0, n1, n2, n3, n4 = n_msg
                    if use_damping:
                        d0 = omd * n0 + damping * o0
                        d1 = omd * n1 + damping * o1
                        d2 = omd * n2 + damping * o2
                        d3 = omd * n3 + damping * o3
                        d4 = omd * n4 + damping * o4
                        f2v_prob[e_idx] = (d0, d1, d2, d3, d4)
                    else:
                        d0, d1, d2, d3, d4 = n0, n1, n2, n3, n4
                        f2v_prob[e_idx] = (n0, n1, n2, n3, n4)
                    edge_delta = max(abs(d0 - o0), abs(d1 - o1), abs(d2 - o2), abs(d3 - o3), abs(d4 - o4))
                else:
                    if use_damping:
                        d_list = [omd * n_msg[j] + damping * o_msg[j] for j in range(k)]
                    else:
                        d_list = list(n_msg)
                    for j in range(k):
                        diff = abs(d_list[j] - o_msg[j])
                        if diff > edge_delta:
                            edge_delta = diff
                    f2v_prob[e_idx] = d_list

                if edge_delta > iter_delta:
                    iter_delta = edge_delta
                if edge_delta > dirty_eps:
                    v_idx = edge_var[e_idx]
                    for nb_lf in var_factors_tuple[v_idx]:
                        next_active[nb_lf] = True

        last_max_delta = iter_delta
        if iter_delta < tol:
            converged = True
            break
        active_factors = next_active
        next_active = [False] * n_factors

    for e_idx, key in enumerate(edge_pairs):
        f2v_probs_out[key] = f2v_prob[e_idx]

    return converged, iters_run, last_max_delta


def solve_factor_graph(
    graph: FactorGraph,
    *,
    evidence: Optional[Mapping[str, str]] = None,
    damping: float = 0.5,
    tol: float = 1e-5,
    max_iter: int = 30,
) -> SolveReport:
    """Run Sum-Product Belief Propagation over *graph* and return a ``SolveReport``.

    - Decomposes the bipartite factor graph into connected components.
    - Acyclic components (trees / chains) take the exact 2-pass fast path.
    - Cyclic components run damped log-space Loopy BP up to ``max_iter``.
    - Optional ``evidence`` clamps observed variables to fixed states to compute
      exact or approximate conditional posteriors ``P(Y | X = x)``.
    """
    t0 = time.perf_counter()

    d = float(damping)
    if not math.isfinite(d) or d < 0.0 or d >= 1.0:
        raise ValueError(f"damping must be in [0.0, 1.0), got {damping!r}.")
    t_tol = float(tol)
    if not math.isfinite(t_tol) or t_tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
    m_iter = int(max_iter)
    if m_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}.")

    variables = graph.variables
    factors = graph.factors
    clamped: Dict[str, int] = {}
    if evidence:
        for vid, state in evidence.items():
            var = variables.get(vid)
            if var is None:
                raise ValueError(f"Evidence references unknown variable '{vid}'.")
            clamped[vid] = var.state_index(str(state))

    if not variables:
        return SolveReport(
            beliefs={},
            converged=True,
            iterations=0,
            max_delta=0.0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            num_variables=0,
            num_factors=len(factors),
            exact_components=0,
            loopy_components=0,
        )

    # Build variable <-> factor adjacency lists and base unary log-potentials.
    var_to_factors: Dict[str, List[int]] = {vid: [] for vid in variables}
    for f_idx, f in enumerate(factors):
        for vid in f.var_ids:
            var_to_factors[vid].append(f_idx)

    prior_logs: Dict[str, Tuple[float, ...]] = {}
    base_logs: Dict[str, Tuple[float, ...]] = {}
    for vid, var in variables.items():
        p_log = log_normalize(var.prior_log_potentials or ((0.0,) * var.cardinality))
        prior_logs[vid] = p_log
        if vid in clamped:
            c_idx = clamped[vid]
            base_logs[vid] = tuple(0.0 if idx == c_idx else _NEG_INF for idx in range(var.cardinality))
        else:
            base_logs[vid] = p_log

    # Connected component decomposition on bipartite graph.
    visited_vars = set()
    visited_factors = set()
    f2v_log: Dict[Tuple[int, str], Tuple[float, ...]] = {}
    f2v_prob_map: Dict[Tuple[int, str], Sequence[float]] = {}

    all_converged = True
    max_iters_seen = 0
    overall_max_delta = 0.0
    exact_components = 0
    loopy_components = 0

    for start_vid in variables:
        if start_vid in visited_vars:
            continue
        comp_vars: List[str] = []
        comp_factors: List[int] = []
        queue: List[Tuple[str, Any]] = [("v", start_vid)]
        visited_vars.add(start_vid)

        q_head = 0
        while q_head < len(queue):
            kind, ident = queue[q_head]
            q_head += 1
            if kind == "v":
                comp_vars.append(ident)
                for f_idx in var_to_factors[ident]:
                    if f_idx not in visited_factors:
                        visited_factors.add(f_idx)
                        queue.append(("f", f_idx))
            else:
                comp_factors.append(ident)
                for vid in factors[ident].var_ids:
                    if vid not in visited_vars:
                        visited_vars.add(vid)
                        queue.append(("v", vid))

        num_edges = sum(len(factors[f_idx].var_ids) for f_idx in comp_factors)
        is_tree = num_edges == (len(comp_vars) + len(comp_factors) - 1)

        if is_tree:
            exact_components += 1
            _solve_tree_component(
                comp_vars,
                comp_factors,
                variables,
                factors,
                var_to_factors,
                base_logs,
                f2v_log,
            )
            if comp_factors:
                max_iters_seen = max(max_iters_seen, 2)
        else:
            loopy_components += 1
            comp_conv, comp_iters, comp_delta = _solve_loopy_component(
                comp_vars,
                comp_factors,
                variables,
                factors,
                var_to_factors,
                base_logs,
                f2v_prob_map,
                damping=d,
                tol=t_tol,
                max_iter=m_iter,
            )
            if not comp_conv:
                all_converged = False
            max_iters_seen = max(max_iters_seen, comp_iters)
            if comp_delta > overall_max_delta:
                overall_max_delta = comp_delta

    # Assemble final normalized marginals, expected values, entropy, and conflict scores.
    beliefs: Dict[str, BeliefResult] = {}
    for vid, var in variables.items():
        inc_f = var_to_factors[vid]
        k = var.cardinality
        if inc_f and (inc_f[0], vid) in f2v_prob_map:
            inc_probs = [f2v_prob_map[(f_idx, vid)] for f_idx in inc_f]
            prior_p = _log_to_probs(prior_logs[vid])
            if vid in clamped:
                c_idx = clamped[vid]
                probs_vec = tuple(1.0 if idx == c_idx else 0.0 for idx in range(k))
                entropy = 0.0
                conflict = _compute_conflict_score_probs(probs_vec, inc_probs)
            else:
                acc = list(prior_p)
                for mp in inc_probs:
                    for j in range(k):
                        acc[j] *= mp[j]
                    s = sum(acc)
                    if s > 0.0:
                        inv_s = 1.0 / s
                        for j in range(k):
                            acc[j] *= inv_s
                    else:
                        u = 1.0 / k
                        acc = [u] * k
                probs_vec = tuple(acc)
                entropy = _entropy_bits(probs_vec)
                conflict = _compute_conflict_score_probs(prior_p, inc_probs)
        else:
            incoming_msgs = [f2v_log[(f_idx, vid)] for f_idx in inc_f]
            if vid in clamped:
                c_idx = clamped[vid]
                probs_vec = tuple(1.0 if idx == c_idx else 0.0 for idx in range(k))
                entropy = 0.0
                conflict = _compute_conflict_score(base_logs[vid], incoming_msgs)
            else:
                total_log = base_logs[vid]
                for msg in incoming_msgs:
                    total_log = _add_log_vecs(total_log, msg)
                probs_vec = _log_to_probs(total_log)
                entropy = _entropy_bits(probs_vec)
                conflict = _compute_conflict_score(prior_logs[vid], incoming_msgs)

        probs_dict = {state: probs_vec[idx] for idx, state in enumerate(var.domain)}
        exp_val: Optional[float] = None
        if var.domain_values is not None:
            exp_val = sum(p * val for p, val in zip(probs_vec, var.domain_values))

        beliefs[vid] = BeliefResult(
            var_id=vid,
            probs=probs_dict,
            expected_value=exp_val,
            entropy_bits=entropy,
            conflict_score=conflict,
            kind=var.kind,
            target_table=var.target_table,
            target_id=var.target_id,
            metadata=dict(var.metadata),
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SolveReport(
        beliefs=beliefs,
        converged=all_converged,
        iterations=max_iters_seen,
        max_delta=overall_max_delta,
        elapsed_ms=elapsed_ms,
        num_variables=len(variables),
        num_factors=len(factors),
        exact_components=exact_components,
        loopy_components=loopy_components,
    )


__all__ = [
    "DEFAULT_PGM_BELIEFS_TABLE",
    "DEFAULT_PGM_FACTORS_TABLE",
    "DEFAULT_PGM_VARIABLES_TABLE",
    "AtMostOneMutexFactor",
    "BeliefResult",
    "Factor",
    "FactorGraph",
    "FactorVariable",
    "NoisyOrFactor",
    "PairwiseFactor",
    "SolveReport",
    "SourceReliabilityFactor",
    "UnaryPotentialFactor",
    "factor_from_dict",
    "log_normalize",
    "register_factor_type",
    "solve_factor_graph",
]
