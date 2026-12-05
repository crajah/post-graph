"""First-class Signals primitive: continuous-time decay, bounded squash, and ripple policies.

A signal is a named real-valued channel bounded in ``[-1, 1]`` sitting beside
``payload`` on vertices and edges. Internally each channel stores latent
unbounded accumulators (``direct_z`` and ``propagated_z``) plus a timestamp
(``updated_at``) and self-describing ``half_life_seconds`` and ``squash``
metadata:

    z(t) = z(t0) * 2^(-(t - t0) / H) + delta
    value(t) = squash(direct_z(t) + propagated_z(t))

Keeping the accumulators unbounded preserves exact commutativity, cancellation,
and O(1) storage per channel while separating direct assertions from rippled
influence.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

VALID_SQUASH_FUNCTIONS = frozenset({"tanh", "softsign", "clamp"})
VALID_PATH_AGGREGATIONS = frozenset({"max", "sum"})
VALID_DIRECTIONS = frozenset({"both", "out", "in"})
VALID_RIPPLE_SCOPES = frozenset({"space", "realm"})

#: Maximum magnitude before inverse squash saturates, keeping latent z finite.
_INVERSE_SATURATION_EPS = 1e-6

#: Default signal specification metadata table name when DB persistence is used.
DEFAULT_SIGNAL_SPEC_TABLE = "_pg_signal_specs"


def utc_now(now: Optional[datetime] = None) -> datetime:
    """Return a timezone-aware UTC datetime."""
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def parse_timestamp(value: Any) -> Optional[datetime]:
    """Parse an ISO-8601 string or datetime into a timezone-aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return utc_now(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return utc_now(datetime.fromisoformat(text))
    raise ValueError(f"Invalid signal timestamp: {value!r}")


def validate_signal_name(name: str) -> str:
    """Ensure a signal channel name is a non-empty string."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Signal name must be a non-empty string.")
    if "\x00" in name:
        raise ValueError("Signal name must not contain null bytes.")
    return name


def validate_squash(squash: str) -> str:
    """Validate a squash function name."""
    if not isinstance(squash, str) or squash not in VALID_SQUASH_FUNCTIONS:
        raise ValueError(
            f"Invalid squash function: {squash!r}. "
            f"Expected one of {sorted(VALID_SQUASH_FUNCTIONS)}."
        )
    return squash


def validate_half_life(half_life_seconds: Optional[float]) -> Optional[float]:
    """Validate optional half-life in seconds."""
    if half_life_seconds is None:
        return None
    if isinstance(half_life_seconds, bool) or not isinstance(half_life_seconds, (int, float)):
        raise ValueError(f"half_life_seconds must be a positive number or None, got {half_life_seconds!r}.")
    val = float(half_life_seconds)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"half_life_seconds must be finite and > 0, got {half_life_seconds!r}.")
    return val


def decay_factor(
    updated_at: Optional[datetime],
    now: datetime,
    half_life_seconds: Optional[float],
) -> float:
    """Compute exact continuous-time exponential decay factor 2^(-(t - t0)/H)."""
    if half_life_seconds is None or updated_at is None:
        return 1.0
    hl = validate_half_life(half_life_seconds)
    assert hl is not None
    dt = (utc_now(now) - utc_now(updated_at)).total_seconds()
    if dt <= 0.0:
        return 1.0
    exponent = dt / hl
    if exponent >= 1000.0:
        return 0.0
    return 2.0 ** (-exponent)


def decay_latent(
    z: float,
    updated_at: Optional[datetime],
    now: datetime,
    half_life_seconds: Optional[float],
) -> float:
    """Decay a latent accumulator *z* from *updated_at* to *now*."""
    if z == 0.0:
        return 0.0
    return float(z) * decay_factor(updated_at, now, half_life_seconds)


def apply_squash(z: float, squash: str = "tanh") -> float:
    """Map an unbounded latent value *z* into ``[-1.0, 1.0]``."""
    fn = validate_squash(squash)
    zf = float(z)
    if not math.isfinite(zf):
        return 1.0 if zf > 0 else (-1.0 if zf < 0 else 0.0)
    if fn == "tanh":
        return math.tanh(zf)
    if fn == "softsign":
        return zf / (1.0 + abs(zf))
    # clamp
    if zf > 1.0:
        return 1.0
    if zf < -1.0:
        return -1.0
    return zf


def inverse_squash(target: float, squash: str = "tanh") -> float:
    """Map a bounded readout target in ``[-1.0, 1.0]`` back to latent space *z*.

    Exact endpoints ``+1.0`` and ``-1.0`` for smooth squashes (``tanh``,
    ``softsign``) are clamped to ``+/-(1 - 1e-6)`` so latent values stay finite.
    """
    fn = validate_squash(squash)
    if isinstance(target, bool) or not isinstance(target, (int, float)):
        raise ValueError(f"Signal target must be a number in [-1, 1], got {target!r}.")
    t = float(target)
    if not math.isfinite(t) or t < -1.0 or t > 1.0:
        raise ValueError(f"Signal target must be within [-1.0, 1.0], got {target!r}.")
    if fn == "clamp":
        return t
    limit = 1.0 - _INVERSE_SATURATION_EPS
    tc = max(-limit, min(limit, t))
    if fn == "tanh":
        return math.atanh(tc)
    # softsign: t = z / (1 + |z|) => z = t / (1 - |t|)
    return tc / (1.0 - abs(tc))


def cosine_similarity(
    a: Optional[Sequence[float]], b: Optional[Sequence[float]]
) -> Optional[float]:
    """Compute cosine similarity in ``[-1.0, 1.0]`` between two numeric vectors."""
    if not a or not b or len(a) != len(b):
        return None
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        xf = float(x)
        yf = float(y)
        dot += xf * yf
        na += xf * xf
        nb += yf * yf
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    cos = dot / math.sqrt(na * nb)
    return max(-1.0, min(1.0, cos))


def decode_signals(raw: Any) -> Optional[Dict[str, Any]]:
    """Normalize a PostgreSQL JSONB signals column value into a Python dict or None."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return json.loads(bytes(raw).decode("utf-8"))
    if isinstance(raw, str):
        return json.loads(raw)
    return dict(raw)


@dataclass(frozen=True)
class SignalReading:
    """Evaluated reading of a single signal channel at a point in time."""

    name: str
    value: float
    direct: float
    propagated: float
    direct_z: float
    propagated_z: float
    updated_at: Optional[datetime] = None
    half_life_seconds: Optional[float] = None
    squash: str = "tanh"
    as_of: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "name": self.name,
            "value": self.value,
            "direct": self.direct,
            "propagated": self.propagated,
            "direct_z": self.direct_z,
            "propagated_z": self.propagated_z,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "half_life_seconds": self.half_life_seconds,
            "squash": self.squash,
            "as_of": self.as_of.isoformat() if self.as_of else None,
        }


def evaluate_signal_channel(
    signals: Optional[Dict[str, Any]],
    name: str,
    *,
    now: Optional[datetime] = None,
    squash: Optional[str] = None,
    half_life_seconds: Optional[float] = None,
) -> SignalReading:
    """Evaluate a named channel from a raw ``signals`` JSONB dict at *now*."""
    validate_signal_name(name)
    ts_now = utc_now(now)
    entry = signals.get(name) if isinstance(signals, dict) else None
    if not isinstance(entry, dict):
        sq = validate_squash(squash or "tanh")
        hl = validate_half_life(half_life_seconds)
        return SignalReading(
            name=name,
            value=0.0,
            direct=0.0,
            propagated=0.0,
            direct_z=0.0,
            propagated_z=0.0,
            updated_at=None,
            half_life_seconds=hl,
            squash=sq,
            as_of=ts_now,
        )

    eff_squash = validate_squash(squash or entry.get("squash") or "tanh")
    raw_hl = half_life_seconds if half_life_seconds is not None else entry.get("half_life_seconds")
    eff_hl = validate_half_life(raw_hl) if raw_hl is not None else None
    updated_at = parse_timestamp(entry.get("updated_at"))

    dz = decay_latent(float(entry.get("direct_z", 0.0)), updated_at, ts_now, eff_hl)
    pz = decay_latent(float(entry.get("propagated_z", 0.0)), updated_at, ts_now, eff_hl)
    return SignalReading(
        name=name,
        value=apply_squash(dz + pz, eff_squash),
        direct=apply_squash(dz, eff_squash),
        propagated=apply_squash(pz, eff_squash),
        direct_z=dz,
        propagated_z=pz,
        updated_at=updated_at,
        half_life_seconds=eff_hl,
        squash=eff_squash,
        as_of=ts_now,
    )


@dataclass(frozen=True)
class RipplePolicy:
    """Declarative attenuation, traversal, and wave-aggregation policy for ripples.

    Combines built-in graph distance and similarity factors with an optional
    Python ``metric_fn(src, edge, dst, hop) -> float`` override.
    """

    max_hops: int = 2
    max_targets: int = 500
    min_magnitude: float = 0.01
    hop_decay: float = 0.5
    edge_signal: Optional[str] = None
    weight_key: Optional[str] = None
    use_embedding_similarity: bool = False
    degree_damping: bool = False
    allow_sign_inversion: bool = True
    path_aggregation: str = "max"
    direction: str = "both"
    scope: str = "space"
    edge_tables: Optional[Tuple[str, ...]] = None
    bridge_edge_tables: Optional[Tuple[str, ...]] = None
    materialize_edges: bool = False
    propagate_to_incident_edges: bool = False
    metric_fn: Optional[Callable[[Any, Any, Any, int], float]] = field(
        default=None, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.max_hops, bool) or not isinstance(self.max_hops, int) or self.max_hops < 0:
            raise ValueError(f"max_hops must be an int >= 0, got {self.max_hops!r}.")
        if isinstance(self.max_targets, bool) or not isinstance(self.max_targets, int) or self.max_targets < 0:
            raise ValueError(f"max_targets must be an int >= 0, got {self.max_targets!r}.")
        if isinstance(self.min_magnitude, bool) or not isinstance(self.min_magnitude, (int, float)) or self.min_magnitude < 0.0:
            raise ValueError(f"min_magnitude must be >= 0.0, got {self.min_magnitude!r}.")
        if (
            isinstance(self.hop_decay, bool)
            or not isinstance(self.hop_decay, (int, float))
            or not math.isfinite(self.hop_decay)
            or self.hop_decay <= 0.0
            or self.hop_decay > 1.0
        ):
            raise ValueError(f"hop_decay must be in (0.0, 1.0], got {self.hop_decay!r}.")
        if self.path_aggregation not in VALID_PATH_AGGREGATIONS:
            raise ValueError(
                f"path_aggregation must be one of {sorted(VALID_PATH_AGGREGATIONS)}, "
                f"got {self.path_aggregation!r}."
            )
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(
                f"direction must be one of {sorted(VALID_DIRECTIONS)}, got {self.direction!r}."
            )
        if self.scope not in VALID_RIPPLE_SCOPES:
            raise ValueError(
                f"scope must be one of {sorted(VALID_RIPPLE_SCOPES)}, got {self.scope!r}."
            )
        if self.edge_signal is not None:
            validate_signal_name(self.edge_signal)
        if self.edge_tables is not None and not isinstance(self.edge_tables, tuple):
            object.__setattr__(self, "edge_tables", tuple(self.edge_tables))
        if self.bridge_edge_tables is not None and not isinstance(self.bridge_edge_tables, tuple):
            object.__setattr__(self, "bridge_edge_tables", tuple(self.bridge_edge_tables))
        if self.metric_fn is not None and not callable(self.metric_fn):
            raise TypeError("metric_fn must be callable when provided.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize declarative fields to a JSON-safe dictionary (excludes ``metric_fn``)."""
        return {
            "max_hops": self.max_hops,
            "max_targets": self.max_targets,
            "min_magnitude": self.min_magnitude,
            "hop_decay": self.hop_decay,
            "edge_signal": self.edge_signal,
            "weight_key": self.weight_key,
            "use_embedding_similarity": self.use_embedding_similarity,
            "degree_damping": self.degree_damping,
            "allow_sign_inversion": self.allow_sign_inversion,
            "path_aggregation": self.path_aggregation,
            "direction": self.direction,
            "scope": self.scope,
            "edge_tables": list(self.edge_tables) if self.edge_tables is not None else None,
            "bridge_edge_tables": (
                list(self.bridge_edge_tables) if self.bridge_edge_tables is not None else None
            ),
            "materialize_edges": self.materialize_edges,
            "propagate_to_incident_edges": self.propagate_to_incident_edges,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "RipplePolicy":
        """Reconstruct a declarative ``RipplePolicy`` from a dictionary."""
        if not data:
            return cls()
        return cls(
            max_hops=int(data.get("max_hops", 2)),
            max_targets=int(data.get("max_targets", 500)),
            min_magnitude=float(data.get("min_magnitude", 0.01)),
            hop_decay=float(data.get("hop_decay", 0.5)),
            edge_signal=data.get("edge_signal"),
            weight_key=data.get("weight_key"),
            use_embedding_similarity=bool(data.get("use_embedding_similarity", False)),
            degree_damping=bool(data.get("degree_damping", False)),
            allow_sign_inversion=bool(data.get("allow_sign_inversion", True)),
            path_aggregation=str(data.get("path_aggregation", "max")),
            direction=str(data.get("direction", "both")),
            scope=str(data.get("scope", "space")),
            edge_tables=tuple(data["edge_tables"]) if data.get("edge_tables") is not None else None,
            bridge_edge_tables=(
                tuple(data["bridge_edge_tables"])
                if data.get("bridge_edge_tables") is not None
                else None
            ),
            materialize_edges=bool(data.get("materialize_edges", False)),
            propagate_to_incident_edges=bool(data.get("propagate_to_incident_edges", False)),
        )


@dataclass(frozen=True)
class SignalSpec:
    """Declarative specification for a named signal channel."""

    name: str
    half_life_seconds: Optional[float] = None
    squash: str = "tanh"
    policy: RipplePolicy = field(default_factory=RipplePolicy)
    description: Optional[str] = None

    def __post_init__(self) -> None:
        validate_signal_name(self.name)
        validate_half_life(self.half_life_seconds)
        validate_squash(self.squash)
        if not isinstance(self.policy, RipplePolicy):
            raise TypeError(f"policy must be a RipplePolicy, got {type(self.policy).__name__}.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "name": self.name,
            "half_life_seconds": self.half_life_seconds,
            "squash": self.squash,
            "policy": self.policy.to_dict(),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SignalSpec":
        """Reconstruct a ``SignalSpec`` from a dictionary."""
        return cls(
            name=str(data["name"]),
            half_life_seconds=(
                float(data["half_life_seconds"])
                if data.get("half_life_seconds") is not None
                else None
            ),
            squash=str(data.get("squash", "tanh")),
            policy=RipplePolicy.from_dict(data.get("policy")),
            description=data.get("description"),
        )


@dataclass(frozen=True)
class RippleReceipt:
    """Summary returned by every signal write or explicit propagation call."""

    origin_kind: str
    origin_table: str
    origin_id: str
    signal_name: str
    delta_z: float
    origin_reading: SignalReading
    nodes_updated: int = 0
    edges_updated: int = 0
    edges_materialized: int = 0
    max_hop_reached: int = 0
    truncated: bool = False
    propagated: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "origin_kind": self.origin_kind,
            "origin_table": self.origin_table,
            "origin_id": self.origin_id,
            "signal_name": self.signal_name,
            "delta_z": self.delta_z,
            "origin_reading": self.origin_reading.to_dict(),
            "nodes_updated": self.nodes_updated,
            "edges_updated": self.edges_updated,
            "edges_materialized": self.edges_materialized,
            "max_hop_reached": self.max_hop_reached,
            "truncated": self.truncated,
            "propagated": self.propagated,
        }


@dataclass(frozen=True)
class InferredSignal:
    """Query-time inferred signal score combining direct and neighborhood evidence."""

    signal_name: str
    value: float
    latent_z: float
    direct_value: float
    direct_z: float
    inferred_z: float
    contributors: int
    squash: str = "tanh"
    as_of: Optional[datetime] = None
    edge_exists: Optional[bool] = None
    from_id: Optional[str] = None
    to_id: Optional[str] = None
    vertex_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "signal_name": self.signal_name,
            "value": self.value,
            "latent_z": self.latent_z,
            "direct_value": self.direct_value,
            "direct_z": self.direct_z,
            "inferred_z": self.inferred_z,
            "contributors": self.contributors,
            "squash": self.squash,
            "as_of": self.as_of.isoformat() if self.as_of else None,
            "edge_exists": self.edge_exists,
            "from_id": self.from_id,
            "to_id": self.to_id,
            "vertex_id": self.vertex_id,
        }


def compute_step_attenuation(
    src: Any,
    edge: Any,
    dst: Any,
    hop: int,
    policy: RipplePolicy,
    *,
    now: datetime,
    src_degree: int = 1,
) -> float:
    """Compute the signed attenuation factor for traversing *edge* from *src* to *dst*.

    If ``policy.metric_fn`` is provided, it overrides the declarative factors.
    Returns ``0.0`` when the edge blocks propagation (zero affinity or disallowed
    negative sign).
    """
    if policy.metric_fn is not None:
        raw = float(policy.metric_fn(src, edge, dst, hop))
        if not math.isfinite(raw):
            raise ValueError(f"metric_fn returned non-finite attenuation: {raw!r}")
        if raw < 0.0 and not policy.allow_sign_inversion:
            return 0.0
        return raw

    factor = float(policy.hop_decay)

    if policy.edge_signal is not None:
        w = edge.signal_value(policy.edge_signal, now=now)
        factor *= w
    elif policy.weight_key is not None:
        payload = edge.payload if isinstance(edge.payload, dict) else {}
        raw_w = payload.get(policy.weight_key)
        if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
            return 0.0
        factor *= float(raw_w)

    if policy.use_embedding_similarity:
        cos = cosine_similarity(getattr(src, "embedding", None), getattr(dst, "embedding", None))
        if cos is None:
            return 0.0
        factor *= cos

    if policy.degree_damping and src_degree > 0:
        factor /= math.sqrt(float(src_degree))

    if factor < 0.0 and not policy.allow_sign_inversion:
        return 0.0

    return factor


def sql_decay_factor_expr(
    col_expr: str,
    sig_param: str,
    now_param: str,
    hl_param: str,
) -> str:
    """SQL expression for continuous-time exponential decay factor of a JSONB signal entry.

    Uses a guard against extreme negative exponents so PostgreSQL ``power()``
    never raises an underflow error.
    """
    eff_hl = f"COALESCE(CAST({hl_param} AS double precision), ({col_expr}->{sig_param}->>'half_life_seconds')::double precision)"
    dt_expr = f"GREATEST(0.0::double precision, EXTRACT(EPOCH FROM (CAST({now_param} AS timestamptz) - ({col_expr}->{sig_param}->>'updated_at')::timestamptz)))"
    return (
        f"CASE "
        f"WHEN ({eff_hl}) IS NULL OR ({col_expr}->{sig_param}->>'updated_at') IS NULL THEN 1.0::double precision "
        f"WHEN ({dt_expr}) / ({eff_hl}) >= 1000.0::double precision THEN 0.0::double precision "
        f"ELSE power(2.0::double precision, -({dt_expr}) / ({eff_hl})) "
        f"END"
    )


def sql_atomic_signal_jsonb_expr(
    col_expr: str,
    sig_param: str,
    delta_direct_expr: str,
    delta_prop_expr: str,
    now_param: str,
    now_iso_param: str,
    hl_param: str,
    squash_param: str,
) -> str:
    """SQL expression atomically decaying and adding deltas into ``signals`` JSONB."""
    decay_sql = sql_decay_factor_expr(col_expr, sig_param, now_param, hl_param)
    eff_hl = f"COALESCE(CAST({hl_param} AS double precision), ({col_expr}->{sig_param}->>'half_life_seconds')::double precision)"
    eff_squash = f"COALESCE(CAST({squash_param} AS text), {col_expr}->{sig_param}->>'squash', 'tanh')"
    cur_dz = f"COALESCE(({col_expr}->{sig_param}->>'direct_z')::double precision, 0.0::double precision)"
    cur_pz = f"COALESCE(({col_expr}->{sig_param}->>'propagated_z')::double precision, 0.0::double precision)"
    return (
        f"jsonb_set("
        f"COALESCE({col_expr}, '{{}}'::jsonb), "
        f"ARRAY[CAST({sig_param} AS text)], "
        f"jsonb_build_object("
        f"'direct_z', ({cur_dz}) * ({decay_sql}) + ({delta_direct_expr}), "
        f"'propagated_z', ({cur_pz}) * ({decay_sql}) + ({delta_prop_expr}), "
        f"'updated_at', CAST({now_iso_param} AS text), "
        f"'half_life_seconds', {eff_hl}, "
        f"'squash', {eff_squash}"
        f"), true)"
    )


def sql_signal_value_expr(
    col_expr: str,
    sig_param: str,
    now_param: str,
    hl_param: str,
    squash_param: str,
) -> str:
    """SQL expression evaluating the bounded decayed signal readout in ``[-1, 1]``."""
    decay_sql = sql_decay_factor_expr(col_expr, sig_param, now_param, hl_param)
    z_expr = (
        f"(COALESCE(({col_expr}->{sig_param}->>'direct_z')::double precision, 0.0::double precision) "
        f"+ COALESCE(({col_expr}->{sig_param}->>'propagated_z')::double precision, 0.0::double precision)) "
        f"* ({decay_sql})"
    )
    eff_squash = f"COALESCE(CAST({squash_param} AS text), {col_expr}->{sig_param}->>'squash', 'tanh')"
    # Evaluate tanh via clamped exp(2*z) so it works across all PostgreSQL versions without overflow.
    return (
        f"CASE ({eff_squash}) "
        f"WHEN 'softsign' THEN ({z_expr}) / (1.0::double precision + abs({z_expr})) "
        f"WHEN 'clamp' THEN GREATEST(-1.0::double precision, LEAST(1.0::double precision, ({z_expr}))) "
        f"ELSE CASE "
        f"  WHEN ({z_expr}) > 20.0::double precision THEN 1.0::double precision "
        f"  WHEN ({z_expr}) < -20.0::double precision THEN -1.0::double precision "
        f"  ELSE (exp(2.0::double precision * ({z_expr})) - 1.0::double precision) "
        f"       / (exp(2.0::double precision * ({z_expr})) + 1.0::double precision) "
        f"END "
        f"END"
    )


__all__ = [
    "DEFAULT_SIGNAL_SPEC_TABLE",
    "VALID_DIRECTIONS",
    "VALID_PATH_AGGREGATIONS",
    "VALID_RIPPLE_SCOPES",
    "VALID_SQUASH_FUNCTIONS",
    "InferredSignal",
    "RipplePolicy",
    "RippleReceipt",
    "SignalReading",
    "SignalSpec",
    "apply_squash",
    "compute_step_attenuation",
    "cosine_similarity",
    "decay_factor",
    "decay_latent",
    "decode_signals",
    "evaluate_signal_channel",
    "inverse_squash",
    "parse_timestamp",
    "sql_atomic_signal_jsonb_expr",
    "sql_decay_factor_expr",
    "sql_signal_value_expr",
    "utc_now",
    "validate_half_life",
    "validate_signal_name",
    "validate_squash",
]
