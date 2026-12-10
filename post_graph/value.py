"""Opt-in outcome ledger types, time-decayed EWMA realized value, and calibration math.

Pure-Python value models and evaluators built on top of ``post-graph`` Signals.
No database driver imports live here so the math is fast, deterministic, and
independently testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from post_graph.signals import (
    decay_factor,
    parse_timestamp,
    utc_now,
    validate_half_life,
    validate_signal_name,
)

#: Default PostgreSQL table name for the append-only outcome ledger.
DEFAULT_OUTCOME_EVENTS_TABLE = "outcome_events"

#: Default realized-value EWMA half-life (180 days in seconds).
DEFAULT_VALUE_HALF_LIFE_SECONDS: float = 180.0 * 86400.0

#: Default hierarchical context smoothing prior strength toward space baseline.
DEFAULT_VALUE_PRIOR_STRENGTH: float = 2.0

#: Default learning rate for prediction-error credit backpropagation.
DEFAULT_VALUE_LEARNING_RATE: float = 0.35

#: Default spillover factor onto baseline channels when recording a contextual outcome.
DEFAULT_BASELINE_SPILLOVER: float = 0.25

#: Default base signal channel name for target realized value.
DEFAULT_VALUE_CHANNEL = "value"

#: Default base signal channel name for contributor earned credit.
DEFAULT_VALUE_CREDIT_CHANNEL = "value_credit"

#: Supported input scales for normalizing raw user feedback into [-1.0, 1.0].
VALID_VALUE_SCALES = frozenset({"signed", "unit", "stars5"})

_BOUND_EPS = 1e-9


def normalize_value_context(context: Optional[str]) -> Optional[str]:
    """Normalize an optional value context string (blank or None becomes None)."""
    if context is None:
        return None
    if not isinstance(context, str):
        raise ValueError(f"context must be a string or None, got {type(context).__name__}.")
    if "\x00" in context:
        raise ValueError("context must not contain null bytes.")
    cleaned = context.strip()
    return cleaned if cleaned else None


def value_channel_name(
    context: Optional[str] = None,
    *,
    prefix: str = DEFAULT_VALUE_CHANNEL,
) -> str:
    """Return the Signals channel name for a target's realized value."""
    validate_signal_name(prefix)
    ctx = normalize_value_context(context)
    return f"{prefix}:{ctx}" if ctx is not None else prefix


def value_credit_channel_name(
    context: Optional[str] = None,
    *,
    prefix: str = DEFAULT_VALUE_CREDIT_CHANNEL,
) -> str:
    """Return the Signals channel name for a contributor's earned value credit."""
    validate_signal_name(prefix)
    ctx = normalize_value_context(context)
    return f"{prefix}:{ctx}" if ctx is not None else prefix


def _require_finite_number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def validate_signed_value(value: Any, *, name: str = "value") -> float:
    """Validate and return a bounded signed utility value in ``[-1.0, 1.0]``."""
    v = _require_finite_number(value, name=name)
    if v < -1.0 - _BOUND_EPS or v > 1.0 + _BOUND_EPS:
        raise ValueError(f"{name} must be in [-1.0, 1.0], got {value!r}.")
    return max(-1.0, min(1.0, v))


def normalize_actual_value(raw_value: Any, scale: str = "signed") -> float:
    """Convert raw utility feedback into signed ``[-1.0, 1.0]``.

    Supported scales:
    - ``"signed"``: native ``[-1.0, 1.0]``
    - ``"unit"``: ``[0.0, 1.0]`` mapped via ``2 * x - 1``
    - ``"stars5"``: ``[1.0, 5.0]`` mapped via ``(x - 3) / 2``
    """
    if not isinstance(scale, str) or scale not in VALID_VALUE_SCALES:
        raise ValueError(
            f"Invalid value scale {scale!r}. Expected one of {sorted(VALID_VALUE_SCALES)}."
        )
    x = _require_finite_number(raw_value, name="actual_value")
    if scale == "signed":
        return validate_signed_value(x, name="actual_value")
    if scale == "unit":
        if x < -_BOUND_EPS or x > 1.0 + _BOUND_EPS:
            raise ValueError(f"actual_value for scale='unit' must be in [0.0, 1.0], got {raw_value!r}.")
        clamped = max(0.0, min(1.0, x))
        return max(-1.0, min(1.0, 2.0 * clamped - 1.0))
    # stars5
    if x < 1.0 - _BOUND_EPS or x > 5.0 + _BOUND_EPS:
        raise ValueError(
            f"actual_value for scale='stars5' must be in [1.0, 5.0], got {raw_value!r}."
        )
    clamped = max(1.0, min(5.0, x))
    return max(-1.0, min(1.0, (clamped - 3.0) / 2.0))


def validate_outcome_weight(weight: Any) -> float:
    """Validate that an observation weight is strictly positive and finite."""
    w = _require_finite_number(weight, name="weight")
    if w <= 0.0:
        raise ValueError(f"weight must be > 0.0, got {weight!r}.")
    return w


def validate_prior_strength(prior_strength: Any) -> float:
    """Validate hierarchical context smoothing prior strength (>= 0.0)."""
    ps = _require_finite_number(prior_strength, name="prior_strength")
    if ps < 0.0:
        raise ValueError(f"prior_strength must be >= 0.0, got {prior_strength!r}.")
    return ps


@dataclass(frozen=True)
class AttributionContributor:
    """Single upstream contributor to a value prediction."""

    table: str
    id: str
    role: str
    share: float
    label: Optional[str] = None
    predicted_signal: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.table, str) or not self.table.strip():
            raise ValueError("AttributionContributor.table must be a non-empty string.")
        if self.id is None or not str(self.id).strip():
            raise ValueError("AttributionContributor.id must be non-empty.")
        object.__setattr__(self, "id", str(self.id).strip())
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("AttributionContributor.role must be a non-empty string.")
        sh = _require_finite_number(self.share, name="share")
        if sh < 0.0:
            raise ValueError(f"AttributionContributor.share must be >= 0.0, got {self.share!r}.")
        object.__setattr__(self, "share", sh)
        if self.predicted_signal is not None:
            ps = validate_signed_value(self.predicted_signal, name="predicted_signal")
            object.__setattr__(self, "predicted_signal", ps)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        out: Dict[str, Any] = {
            "table": self.table,
            "id": self.id,
            "role": self.role,
            "share": self.share,
        }
        if self.label is not None:
            out["label"] = self.label
        if self.predicted_signal is not None:
            out["predicted_signal"] = self.predicted_signal
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttributionContributor":
        """Reconstruct from a dictionary."""
        return cls(
            table=str(data["table"]),
            id=str(data["id"]),
            role=str(data.get("role", "contributor")),
            share=float(data["share"]),
            label=data.get("label"),
            predicted_signal=(
                float(data["predicted_signal"])
                if data.get("predicted_signal") is not None
                else None
            ),
        )


def coerce_attribution(
    items: Optional[Sequence[Union[AttributionContributor, Dict[str, Any]]]],
) -> List[AttributionContributor]:
    """Coerce a sequence of dicts or AttributionContributor objects into typed instances."""
    if not items:
        return []
    out: List[AttributionContributor] = []
    for item in items:
        if isinstance(item, AttributionContributor):
            out.append(item)
        elif isinstance(item, dict):
            out.append(AttributionContributor.from_dict(item))
        else:
            raise TypeError(
                f"Attribution entries must be AttributionContributor or dict, got {type(item).__name__}."
            )
    return out


def normalize_attribution(
    contributors: Sequence[AttributionContributor],
) -> List[AttributionContributor]:
    """Return contributors with positive shares normalized to sum to 1.0."""
    positive = [c for c in contributors if c.share > 0.0]
    total = sum(c.share for c in positive)
    if total <= 0.0:
        return []
    return [
        AttributionContributor(
            table=c.table,
            id=c.id,
            role=c.role,
            share=c.share / total,
            label=c.label,
            predicted_signal=c.predicted_signal,
        )
        for c in positive
    ]


@dataclass(frozen=True)
class CreditUpdate:
    """Single contributor signal credit update emitted during backpropagation."""

    table: str
    id: str
    role: str
    share: float
    channel: str
    delta_z: float
    new_value: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "table": self.table,
            "id": self.id,
            "role": self.role,
            "share": self.share,
            "channel": self.channel,
            "delta_z": self.delta_z,
            "new_value": self.new_value,
        }


@dataclass(frozen=True)
class OutcomeEvent:
    """Immutable append-only observation row from ``outcome_events``."""

    outcome_id: int
    realm: str
    space: str
    target_table: str
    target_id: str
    context: Optional[str]
    predicted_value: float
    actual_value: float
    prediction_error: float
    outcome_kind: str
    weight: float
    attribution: List[AttributionContributor] = field(default_factory=list)
    observed_at: datetime = field(default_factory=utc_now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "outcome_id": self.outcome_id,
            "realm": self.realm,
            "space": self.space,
            "target_table": self.target_table,
            "target_id": self.target_id,
            "context": self.context,
            "predicted_value": self.predicted_value,
            "actual_value": self.actual_value,
            "prediction_error": self.prediction_error,
            "outcome_kind": self.outcome_kind,
            "weight": self.weight,
            "attribution": [c.to_dict() for c in self.attribution],
            "observed_at": self.observed_at.isoformat() if self.observed_at else None,
            "metadata": dict(self.metadata) if self.metadata else {},
        }


@dataclass(frozen=True)
class RealizedValue:
    """Time-decayed EWMA realized value reading with hierarchical context smoothing."""

    target_table: str
    target_id: str
    context: Optional[str]
    value: Optional[float]
    raw_context_value: Optional[float] = None
    baseline_value: Optional[float] = None
    observation_count: int = 0
    baseline_observation_count: int = 0
    effective_sample_size: float = 0.0
    baseline_effective_sample_size: float = 0.0
    weighted_variance: float = 0.0
    uncertainty: float = 1.0
    half_life_seconds: Optional[float] = DEFAULT_VALUE_HALF_LIFE_SECONDS
    prior_strength: float = DEFAULT_VALUE_PRIOR_STRENGTH
    as_of: Optional[datetime] = None
    last_observed_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "target_table": self.target_table,
            "target_id": self.target_id,
            "context": self.context,
            "value": self.value,
            "raw_context_value": self.raw_context_value,
            "baseline_value": self.baseline_value,
            "observation_count": self.observation_count,
            "baseline_observation_count": self.baseline_observation_count,
            "effective_sample_size": self.effective_sample_size,
            "baseline_effective_sample_size": self.baseline_effective_sample_size,
            "weighted_variance": self.weighted_variance,
            "uncertainty": self.uncertainty,
            "half_life_seconds": self.half_life_seconds,
            "prior_strength": self.prior_strength,
            "as_of": self.as_of.isoformat() if self.as_of else None,
            "last_observed_at": (
                self.last_observed_at.isoformat() if self.last_observed_at else None
            ),
        }


#: Alias preserved for compatibility with Issue #15 naming.
RealizedValueReading = RealizedValue


@dataclass(frozen=True)
class OutcomeReceipt:
    """Receipt returned by ``record_outcome_event``."""

    outcome_id: int
    realm: str
    space: str
    target_table: str
    target_id: str
    context: Optional[str]
    predicted_value: float
    actual_value: float
    prediction_error: float
    outcome_kind: str
    weight: float
    observed_at: datetime
    updated_realized_value: RealizedValue
    credit_updates: List[CreditUpdate] = field(default_factory=list)
    skipped_contributor_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "outcome_id": self.outcome_id,
            "realm": self.realm,
            "space": self.space,
            "target_table": self.target_table,
            "target_id": self.target_id,
            "context": self.context,
            "predicted_value": self.predicted_value,
            "actual_value": self.actual_value,
            "prediction_error": self.prediction_error,
            "outcome_kind": self.outcome_kind,
            "weight": self.weight,
            "observed_at": self.observed_at.isoformat() if self.observed_at else None,
            "updated_realized_value": self.updated_realized_value.to_dict(),
            "credit_updates": [u.to_dict() for u in self.credit_updates],
            "skipped_contributor_ids": list(self.skipped_contributor_ids),
        }


@dataclass(frozen=True)
class CalibrationStats:
    """Calibration metrics across recorded outcome events."""

    count: int
    mae: Optional[float]
    rmse: Optional[float]
    mean_bias: Optional[float]
    early_mae: Optional[float]
    late_mae: Optional[float]
    mae_improvement: Optional[float]
    early_count: int = 0
    late_count: int = 0
    context: Optional[str] = None
    space: Optional[str] = None
    window_days: Optional[float] = None
    as_of: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "count": self.count,
            "mae": self.mae,
            "rmse": self.rmse,
            "mean_bias": self.mean_bias,
            "early_mae": self.early_mae,
            "late_mae": self.late_mae,
            "mae_improvement": self.mae_improvement,
            "early_count": self.early_count,
            "late_count": self.late_count,
            "context": self.context,
            "space": self.space,
            "window_days": self.window_days,
            "as_of": self.as_of.isoformat() if self.as_of else None,
        }


def _compute_uncertainty(effective_sample_size: float, weighted_variance: float) -> float:
    """Combine sample-size uncertainty and outcome dispersion into ``[0.0, 1.0]``."""
    n_eff = max(0.0, float(effective_sample_size))
    if n_eff <= 0.0:
        return 1.0
    u_sample = 1.0 / (1.0 + n_eff)
    std = min(1.0, math.sqrt(max(0.0, float(weighted_variance))))
    u = u_sample + (1.0 - u_sample) * 0.5 * std
    return max(0.0, min(1.0, u))


def evaluate_ewma(
    events: Sequence[OutcomeEvent],
    *,
    half_life_seconds: Optional[float] = DEFAULT_VALUE_HALF_LIFE_SECONDS,
    now: Optional[datetime] = None,
    prior_mean: float = 0.0,
    prior_strength: Optional[float] = None,
) -> Tuple[Optional[float], float, float, int, Optional[datetime]]:
    """Compute exact time-decayed EWMA over *events* at *now*.

    Returns ``(mean_value, effective_sample_size, weighted_variance, count, last_observed_at)``.

    When *prior_mean* is non-zero (or *prior_strength* is explicitly positive),
    applies empirical-Bayes shrinkage toward *prior_mean*:
    ``(prior_strength * prior_mean + weighted_sum) / (prior_strength + total_weight)``.
    With default ``prior_mean=0.0`` and ``prior_strength=None``, no shrinkage is
    applied so existing callers observe bit-for-bit identical results.
    """
    eff_hl = validate_half_life(half_life_seconds)
    eff_pm = validate_signed_value(prior_mean, name="prior_mean")
    if prior_strength is not None:
        eff_ps = validate_prior_strength(prior_strength)
    elif eff_pm != 0.0:
        eff_ps = DEFAULT_VALUE_PRIOR_STRENGTH
    else:
        eff_ps = 0.0

    ts_now = utc_now(now)
    if not events:
        return None, 0.0, 0.0, 0, None

    weights_eff: List[float] = []
    values: List[float] = []
    last_obs: Optional[datetime] = None
    count = 0

    for ev in events:
        obs_ts = parse_timestamp(ev.observed_at) or ts_now
        if last_obs is None or obs_ts > last_obs:
            last_obs = obs_ts
        count += 1
        d = decay_factor(obs_ts, ts_now, eff_hl)
        w_eff = float(ev.weight) * d
        if w_eff > 0.0:
            weights_eff.append(w_eff)
            values.append(float(ev.actual_value))

    n_eff = sum(weights_eff)
    if n_eff <= 0.0:
        return None, 0.0, 0.0, count, last_obs

    weighted_sum = sum(w * y for w, y in zip(weights_eff, values))
    if eff_ps > 0.0:
        mean_val = (eff_ps * eff_pm + weighted_sum) / (eff_ps + n_eff)
    else:
        mean_val = weighted_sum / n_eff
    mean_val = max(-1.0, min(1.0, mean_val))
    var = sum(w * ((y - mean_val) ** 2) for w, y in zip(weights_eff, values)) / n_eff
    var = max(0.0, min(1.0, var))
    return mean_val, n_eff, var, count, last_obs


def evaluate_realized_value(
    target_table: str,
    target_id: str,
    events: Sequence[OutcomeEvent],
    *,
    context: Optional[str] = None,
    half_life_seconds: Optional[float] = DEFAULT_VALUE_HALF_LIFE_SECONDS,
    prior_strength: float = DEFAULT_VALUE_PRIOR_STRENGTH,
    prior_mean: float = 0.0,
    now: Optional[datetime] = None,
) -> RealizedValue:
    """Evaluate realized value from *events* with optional hierarchical context smoothing.

    When *context* is ``None``, computes the exact time-decayed EWMA over baseline
    events (``event.context is None``).
    When *context* is set, computes EWMA over exact context events and smoothly
    shrinks toward the space baseline (``event.context is None``) when baseline
    observations exist, proportional to ``n_eff / (n_eff + prior_strength)``.
    When *prior_mean* is non-zero, shrinks sparse EWMA estimates toward the
    empirical-Bayes *prior_mean* using *prior_strength*.
    """
    eff_ctx = normalize_value_context(context)
    eff_hl = validate_half_life(half_life_seconds)
    eff_prior = validate_prior_strength(prior_strength)
    eff_pm = validate_signed_value(prior_mean, name="prior_mean")
    ts_now = utc_now(now)

    ewma_ps = eff_prior if eff_pm != 0.0 else 0.0
    baseline_events = [e for e in events if normalize_value_context(e.context) is None]
    base_val, base_neff, base_var, base_cnt, base_last = evaluate_ewma(
        baseline_events,
        half_life_seconds=eff_hl,
        now=ts_now,
        prior_mean=eff_pm,
        prior_strength=ewma_ps,
    )

    if eff_ctx is None:
        unc = _compute_uncertainty(base_neff, base_var)
        return RealizedValue(
            target_table=target_table,
            target_id=str(target_id),
            context=None,
            value=base_val,
            raw_context_value=base_val,
            baseline_value=base_val,
            observation_count=base_cnt,
            baseline_observation_count=base_cnt,
            effective_sample_size=base_neff,
            baseline_effective_sample_size=base_neff,
            weighted_variance=base_var,
            uncertainty=unc,
            half_life_seconds=eff_hl,
            prior_strength=eff_prior,
            as_of=ts_now,
            last_observed_at=base_last,
        )

    ctx_events = [e for e in events if normalize_value_context(e.context) == eff_ctx]
    ctx_val, ctx_neff, ctx_var, ctx_cnt, ctx_last = evaluate_ewma(
        ctx_events,
        half_life_seconds=eff_hl,
        now=ts_now,
        prior_mean=0.0,
        prior_strength=0.0,
    )

    last_obs = ctx_last
    if base_last is not None and (last_obs is None or base_last > last_obs):
        last_obs = base_last

    if ctx_val is not None and base_val is not None:
        if eff_prior <= 0.0:
            alpha = 1.0
        else:
            alpha = ctx_neff / (ctx_neff + eff_prior)
        smoothed = max(-1.0, min(1.0, alpha * ctx_val + (1.0 - alpha) * base_val))
        combined_var = alpha * ctx_var + (1.0 - alpha) * base_var
        eff_n_for_unc = ctx_neff + (1.0 - alpha) * min(base_neff, eff_prior)
        unc = _compute_uncertainty(eff_n_for_unc, combined_var)
        return RealizedValue(
            target_table=target_table,
            target_id=str(target_id),
            context=eff_ctx,
            value=smoothed,
            raw_context_value=ctx_val,
            baseline_value=base_val,
            observation_count=ctx_cnt,
            baseline_observation_count=base_cnt,
            effective_sample_size=ctx_neff,
            baseline_effective_sample_size=base_neff,
            weighted_variance=combined_var,
            uncertainty=unc,
            half_life_seconds=eff_hl,
            prior_strength=eff_prior,
            as_of=ts_now,
            last_observed_at=last_obs,
        )

    if ctx_val is not None:
        if eff_pm != 0.0 and eff_prior > 0.0:
            alpha_pm = ctx_neff / (ctx_neff + eff_prior)
            shrunk_ctx = max(-1.0, min(1.0, alpha_pm * ctx_val + (1.0 - alpha_pm) * eff_pm))
        else:
            shrunk_ctx = ctx_val
        unc = _compute_uncertainty(ctx_neff, ctx_var)
        return RealizedValue(
            target_table=target_table,
            target_id=str(target_id),
            context=eff_ctx,
            value=shrunk_ctx,
            raw_context_value=ctx_val,
            baseline_value=None,
            observation_count=ctx_cnt,
            baseline_observation_count=base_cnt,
            effective_sample_size=ctx_neff,
            baseline_effective_sample_size=base_neff,
            weighted_variance=ctx_var,
            uncertainty=unc,
            half_life_seconds=eff_hl,
            prior_strength=eff_prior,
            as_of=ts_now,
            last_observed_at=ctx_last,
        )

    if base_val is not None:
        # No context-specific rows yet; fall back to space baseline with higher uncertainty.
        discounted_neff = min(base_neff, eff_prior) * 0.5 if eff_prior > 0.0 else 0.0
        unc = _compute_uncertainty(discounted_neff, base_var)
        return RealizedValue(
            target_table=target_table,
            target_id=str(target_id),
            context=eff_ctx,
            value=base_val,
            raw_context_value=None,
            baseline_value=base_val,
            observation_count=0,
            baseline_observation_count=base_cnt,
            effective_sample_size=0.0,
            baseline_effective_sample_size=base_neff,
            weighted_variance=base_var,
            uncertainty=unc,
            half_life_seconds=eff_hl,
            prior_strength=eff_prior,
            as_of=ts_now,
            last_observed_at=base_last,
        )

    return RealizedValue(
        target_table=target_table,
        target_id=str(target_id),
        context=eff_ctx,
        value=None,
        raw_context_value=None,
        baseline_value=None,
        observation_count=0,
        baseline_observation_count=0,
        effective_sample_size=0.0,
        baseline_effective_sample_size=0.0,
        weighted_variance=0.0,
        uncertainty=1.0,
        half_life_seconds=eff_hl,
        prior_strength=eff_prior,
        as_of=ts_now,
        last_observed_at=None,
    )


def compute_calibration_stats(
    events: Sequence[OutcomeEvent],
    *,
    context: Optional[str] = None,
    space: Optional[str] = None,
    window_days: Optional[float] = None,
    now: Optional[datetime] = None,
) -> CalibrationStats:
    """Compute MAE, RMSE, mean bias, and early-vs-late MAE from *events*."""
    ts_now = utc_now(now)
    filtered = list(events)
    if window_days is not None:
        wd = _require_finite_number(window_days, name="window_days")
        if wd <= 0.0:
            raise ValueError(f"window_days must be > 0.0, got {window_days!r}.")
        cutoff = ts_now - timedelta(days=wd)
        filtered = [
            e for e in filtered if (parse_timestamp(e.observed_at) or ts_now) >= cutoff
        ]

    # Sort chronologically so early-vs-late window split reflects learning over time.
    filtered.sort(key=lambda e: (parse_timestamp(e.observed_at) or ts_now, e.outcome_id))

    n = len(filtered)
    if n == 0:
        return CalibrationStats(
            count=0,
            mae=None,
            rmse=None,
            mean_bias=None,
            early_mae=None,
            late_mae=None,
            mae_improvement=None,
            early_count=0,
            late_count=0,
            context=normalize_value_context(context),
            space=space,
            window_days=window_days,
            as_of=ts_now,
        )

    errors = [float(e.actual_value) - float(e.predicted_value) for e in filtered]
    abs_errors = [abs(err) for err in errors]
    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(err * err for err in errors) / n)
    mean_bias = sum(errors) / n

    if n >= 2:
        mid = n // 2
        early_slice = abs_errors[:mid]
        late_slice = abs_errors[mid:]
        early_mae = sum(early_slice) / len(early_slice)
        late_mae = sum(late_slice) / len(late_slice)
        improvement = early_mae - late_mae
        early_count = len(early_slice)
        late_count = len(late_slice)
    else:
        early_mae = None
        late_mae = None
        improvement = None
        early_count = 0
        late_count = 0

    return CalibrationStats(
        count=n,
        mae=mae,
        rmse=rmse,
        mean_bias=mean_bias,
        early_mae=early_mae,
        late_mae=late_mae,
        mae_improvement=improvement,
        early_count=early_count,
        late_count=late_count,
        context=normalize_value_context(context),
        space=space,
        window_days=window_days,
        as_of=ts_now,
    )


__all__ = [
    "DEFAULT_BASELINE_SPILLOVER",
    "DEFAULT_OUTCOME_EVENTS_TABLE",
    "DEFAULT_VALUE_CHANNEL",
    "DEFAULT_VALUE_CREDIT_CHANNEL",
    "DEFAULT_VALUE_HALF_LIFE_SECONDS",
    "DEFAULT_VALUE_LEARNING_RATE",
    "DEFAULT_VALUE_PRIOR_STRENGTH",
    "VALID_VALUE_SCALES",
    "AttributionContributor",
    "CalibrationStats",
    "CreditUpdate",
    "OutcomeEvent",
    "OutcomeReceipt",
    "RealizedValue",
    "RealizedValueReading",
    "coerce_attribution",
    "compute_calibration_stats",
    "evaluate_ewma",
    "evaluate_realized_value",
    "normalize_actual_value",
    "normalize_attribution",
    "normalize_value_context",
    "validate_outcome_weight",
    "validate_prior_strength",
    "validate_signed_value",
    "value_channel_name",
    "value_credit_channel_name",
]
