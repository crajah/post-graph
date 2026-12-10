"""Standalone pure-Python Bayesian Decision Theory, EVPI, and Value of Information (VoI).

Pure-Python closed-form expected utility and active-verification math built on top of
``post-graph`` primitives. Zero NumPy, database driver, LLM, or RAG dependencies live
here so the policy layer is fast, deterministic, and independently usable by any
``post-graph`` application.

Key guarantees:
- Exact closed-form expected utility ``EU(ACT)`` combining factual belief ``p``,
  predicted utility ``V``, conflict penalty, and high-stakes unverified penalty.
- Exact closed-form Expected Value of Perfect Information (``EVPI``) via the
  truncated-normal positive expectation ``E[max(0, V_true)] = mu * Phi(z) + sigma * phi(z)``,
  guaranteeing non-negativity (by Jensen's inequality), exact zero under certainty,
  and a strict peak at the decision boundary ``EU(ACT) == 0``.
- Bayes-optimal three-way action selection (``ACT`` / ``VERIFY`` / ``ABSTAIN``)
  and budget-constrained ``plan_verifications()`` ranking by net Value of Information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from post_graph.domain_trust import VALID_DOMAIN_STAKES, normalize_domain_name

#: Supported Bayes-optimal decision actions.
VALID_DECISION_ACTIONS = frozenset({"ACT", "VERIFY", "ABSTAIN"})

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SIGMA_EPS = 1e-12
_BOUND_EPS = 1e-9


def _require_nonneg_finite(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0.0, got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0.0, got {value!r}.")
    return out


def _require_unit_interval(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out < -_BOUND_EPS or out > 1.0 + _BOUND_EPS:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}.")
    return max(0.0, min(1.0, out))


def _require_signed_unit(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [-1.0, 1.0], got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out < -1.0 - _BOUND_EPS or out > 1.0 + _BOUND_EPS:
        raise ValueError(f"{name} must be in [-1.0, 1.0], got {value!r}.")
    return max(-1.0, min(1.0, out))


@dataclass(frozen=True)
class StakesLossMatrix:
    """Asymmetric loss penalties and verification cost for a stakes tier."""

    lambda_false: float
    lambda_conflict: float
    lambda_unverified: float
    verify_cost: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "lambda_false",
            _require_nonneg_finite(self.lambda_false, name="lambda_false"),
        )
        object.__setattr__(
            self,
            "lambda_conflict",
            _require_nonneg_finite(self.lambda_conflict, name="lambda_conflict"),
        )
        object.__setattr__(
            self,
            "lambda_unverified",
            _require_nonneg_finite(self.lambda_unverified, name="lambda_unverified"),
        )
        object.__setattr__(
            self,
            "verify_cost",
            _require_nonneg_finite(self.verify_cost, name="verify_cost"),
        )

    def to_dict(self) -> Dict[str, float]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "lambda_false": self.lambda_false,
            "lambda_conflict": self.lambda_conflict,
            "lambda_unverified": self.lambda_unverified,
            "verify_cost": self.verify_cost,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StakesLossMatrix":
        """Reconstruct a ``StakesLossMatrix`` from a mapping."""
        return cls(
            lambda_false=data["lambda_false"],
            lambda_conflict=data["lambda_conflict"],
            lambda_unverified=data["lambda_unverified"],
            verify_cost=data["verify_cost"],
        )


#: Default stakes-aware loss matrices for low, medium, and high risk tiers.
DEFAULT_STAKES_LOSS_MATRICES: Dict[str, StakesLossMatrix] = {
    "low": StakesLossMatrix(
        lambda_false=0.25,
        lambda_conflict=0.15,
        lambda_unverified=0.0,
        verify_cost=0.12,
    ),
    "medium": StakesLossMatrix(
        lambda_false=0.75,
        lambda_conflict=0.50,
        lambda_unverified=0.25,
        verify_cost=0.08,
    ),
    "high": StakesLossMatrix(
        lambda_false=2.00,
        lambda_conflict=1.50,
        lambda_unverified=1.50,
        verify_cost=0.05,
    ),
}


@dataclass(frozen=True)
class DecisionInput:
    """Typed belief, utility, and domain-trust summary for one decision candidate."""

    item_id: str
    label: str = ""
    domain: Optional[str] = None
    stakes: str = "low"
    posterior_prob: float = 1.0
    entropy_bits: float = 0.0
    conflict_score: float = 0.0
    predicted_value: float = 0.0
    value_uncertainty: float = 0.0
    competence_trust: Optional[float] = None
    integrity_trust: Optional[float] = None
    high_stakes_unverified: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError(f"item_id must be a non-empty string, got {self.item_id!r}.")
        object.__setattr__(self, "item_id", self.item_id.strip())

        if not isinstance(self.label, str):
            raise ValueError(f"label must be a string, got {type(self.label).__name__}.")

        if self.domain is not None:
            if not isinstance(self.domain, str):
                raise ValueError(
                    f"domain must be a string or None, got {type(self.domain).__name__}."
                )
            cleaned_domain = self.domain.strip()
            object.__setattr__(
                self,
                "domain",
                normalize_domain_name(cleaned_domain) if cleaned_domain else None,
            )

        if not isinstance(self.stakes, str):
            raise ValueError(
                f"Invalid stakes {self.stakes!r}. Expected one of {sorted(VALID_DOMAIN_STAKES)}."
            )
        norm_stakes = self.stakes.strip().lower()
        if norm_stakes not in VALID_DOMAIN_STAKES:
            raise ValueError(
                f"Invalid stakes {self.stakes!r}. Expected one of {sorted(VALID_DOMAIN_STAKES)}."
            )
        object.__setattr__(self, "stakes", norm_stakes)

        object.__setattr__(
            self,
            "posterior_prob",
            _require_unit_interval(self.posterior_prob, name="posterior_prob"),
        )
        object.__setattr__(
            self,
            "entropy_bits",
            _require_nonneg_finite(self.entropy_bits, name="entropy_bits"),
        )
        object.__setattr__(
            self,
            "conflict_score",
            _require_unit_interval(self.conflict_score, name="conflict_score"),
        )
        object.__setattr__(
            self,
            "predicted_value",
            _require_signed_unit(self.predicted_value, name="predicted_value"),
        )
        object.__setattr__(
            self,
            "value_uncertainty",
            _require_nonneg_finite(self.value_uncertainty, name="value_uncertainty"),
        )
        if self.competence_trust is not None:
            object.__setattr__(
                self,
                "competence_trust",
                _require_signed_unit(self.competence_trust, name="competence_trust"),
            )
        if self.integrity_trust is not None:
            object.__setattr__(
                self,
                "integrity_trust",
                _require_signed_unit(self.integrity_trust, name="integrity_trust"),
            )
        if not isinstance(self.high_stakes_unverified, bool):
            raise ValueError(
                f"high_stakes_unverified must be a bool, got {self.high_stakes_unverified!r}."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "item_id": self.item_id,
            "label": self.label,
            "domain": self.domain,
            "stakes": self.stakes,
            "posterior_prob": self.posterior_prob,
            "entropy_bits": self.entropy_bits,
            "conflict_score": self.conflict_score,
            "predicted_value": self.predicted_value,
            "value_uncertainty": self.value_uncertainty,
            "competence_trust": self.competence_trust,
            "integrity_trust": self.integrity_trust,
            "high_stakes_unverified": self.high_stakes_unverified,
        }


@dataclass(frozen=True)
class DecisionVerdict:
    """Explainable Bayes-optimal verdict with expected utility, EVPI, and net VoI."""

    item_id: str
    label: str
    action: str
    expected_utility_act: float
    expected_utility_abstain: float
    evpi: float
    net_voi: float
    dominant_risk_factor: str
    stakes: str
    domain: Optional[str]
    rationale: str
    inputs: Dict[str, Any]

    def __post_init__(self) -> None:
        if self.action not in VALID_DECISION_ACTIONS:
            raise ValueError(
                f"Invalid action {self.action!r}. Expected one of {sorted(VALID_DECISION_ACTIONS)}."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "item_id": self.item_id,
            "label": self.label,
            "action": self.action,
            "expected_utility_act": self.expected_utility_act,
            "expected_utility_abstain": self.expected_utility_abstain,
            "evpi": self.evpi,
            "net_voi": self.net_voi,
            "dominant_risk_factor": self.dominant_risk_factor,
            "stakes": self.stakes,
            "domain": self.domain,
            "rationale": self.rationale,
            "inputs": dict(self.inputs),
        }


def _resolve_loss_matrix(
    stakes: str,
    loss_matrices: Optional[Mapping[str, StakesLossMatrix]] = None,
) -> StakesLossMatrix:
    norm = str(stakes or "").strip().lower()
    if norm not in VALID_DOMAIN_STAKES:
        raise ValueError(
            f"Invalid stakes {stakes!r}. Expected one of {sorted(VALID_DOMAIN_STAKES)}."
        )
    if loss_matrices is not None and norm in loss_matrices:
        mat = loss_matrices[norm]
        if not isinstance(mat, StakesLossMatrix):
            raise TypeError(
                f"loss_matrices[{norm!r}] must be a StakesLossMatrix, got {type(mat).__name__}."
            )
        return mat
    return DEFAULT_STAKES_LOSS_MATRICES[norm]


def expected_utility_act(inp: DecisionInput, loss: StakesLossMatrix) -> float:
    """Compute exact closed-form expected utility of acting on *inp* under *loss*.

    ``EU(ACT) = p * V - lambda_false * (1 - p) - lambda_conflict * conflict``
    ``          - lambda_unverified * I[high_stakes_unverified]``
    """
    p = inp.posterior_prob
    unverified_term = loss.lambda_unverified if inp.high_stakes_unverified else 0.0
    return (
        p * inp.predicted_value
        - loss.lambda_false * (1.0 - p)
        - loss.lambda_conflict * inp.conflict_score
        - unverified_term
    )


def _truncated_normal_positive_expectation(mu: float, sigma: float) -> float:
    """Exact closed-form ``E[max(0, X)]`` for ``X ~ Normal(mu, sigma^2)``.

    Uses ``mu * Phi(mu / sigma) + sigma * phi(mu / sigma)`` with ``math.erfc``
    and ``math.exp`` for full numerical stability across both tails. Returns
    ``max(0.0, mu)`` when ``sigma <= 1e-12``.
    """
    if sigma <= _SIGMA_EPS:
        return max(0.0, mu)
    z = mu / sigma
    # Phi(z) = 0.5 * erfc(-z / sqrt(2)) avoids cancellation in the left tail
    # while matching 0.5 * (1 + erf(z / sqrt(2))) identically.
    cdf = 0.5 * math.erfc(-z / _SQRT_2)
    pdf = math.exp(-0.5 * z * z) * _INV_SQRT_2PI
    val = mu * cdf + sigma * pdf
    return max(0.0, val)


def compute_evpi(inp: DecisionInput, loss: StakesLossMatrix) -> float:
    """Compute exact closed-form Expected Value of Perfect Information (EVPI).

    ``EVPI = max(0, p * E[max(0, V_true)] - max(0, EU(ACT)))``

    Guaranteed properties:
    - Strictly ``>= 0.0`` by Jensen's inequality.
    - Identically ``0.0`` when ``p in {0, 1}``, ``value_uncertainty == 0``,
      ``conflict_score == 0``, and ``high_stakes_unverified is False``.
    - Strictly peaks at the decision boundary ``EU(ACT) == 0``.
    """
    eu_act = expected_utility_act(inp, loss)
    pos_v = _truncated_normal_positive_expectation(inp.predicted_value, inp.value_uncertainty)
    raw = inp.posterior_prob * pos_v - max(0.0, eu_act)
    return max(0.0, raw)


def _select_dominant_risk_factor(
    inp: DecisionInput,
    loss: StakesLossMatrix,
    action: str,
) -> str:
    unverified_pen = loss.lambda_unverified if inp.high_stakes_unverified else 0.0
    conflict_pen = loss.lambda_conflict * inp.conflict_score
    false_pen = loss.lambda_false * (1.0 - inp.posterior_prob)
    neg_util_pen = inp.posterior_prob * max(0.0, -inp.predicted_value)

    risks = [
        ("high_stakes_unverified", unverified_pen),
        ("active_conflict", conflict_pen),
        ("low_posterior", false_pen),
        ("negative_utility", neg_util_pen),
    ]
    top_name, top_val = max(risks, key=lambda pair: pair[1])
    if top_val <= 1e-9:
        return "none"
    if action == "ACT" and top_val < 0.05:
        return "none"
    return top_name


def evaluate_decision(
    inp: DecisionInput,
    *,
    loss_matrices: Optional[Mapping[str, StakesLossMatrix]] = None,
) -> DecisionVerdict:
    """Evaluate a single ``DecisionInput`` and return a Bayes-optimal ``DecisionVerdict``."""
    loss = _resolve_loss_matrix(inp.stakes, loss_matrices)
    eu_act = expected_utility_act(inp, loss)
    eu_abstain = 0.0
    evpi = compute_evpi(inp, loss)
    net_voi = evpi - loss.verify_cost

    if net_voi > 0.0:
        action = "VERIFY"
    elif eu_act > 0.0:
        action = "ACT"
    else:
        action = "ABSTAIN"

    dominant_risk = _select_dominant_risk_factor(inp, loss, action)
    target_desc = inp.label or inp.item_id
    if action == "VERIFY":
        rationale = (
            f"VERIFY '{target_desc}' ({inp.stakes} stakes): "
            f"net VoI={net_voi:+.3f} (EVPI={evpi:.3f} > verify_cost={loss.verify_cost:.3f}), "
            f"EU(ACT)={eu_act:+.3f}, dominant risk={dominant_risk}."
        )
    elif action == "ACT":
        rationale = (
            f"ACT on '{target_desc}' ({inp.stakes} stakes): "
            f"EU(ACT)={eu_act:+.3f} > 0 and net VoI={net_voi:+.3f} <= 0 "
            f"(EVPI={evpi:.3f}, verify_cost={loss.verify_cost:.3f}), dominant risk={dominant_risk}."
        )
    else:
        rationale = (
            f"ABSTAIN on '{target_desc}' ({inp.stakes} stakes): "
            f"EU(ACT)={eu_act:+.3f} <= 0 and net VoI={net_voi:+.3f} <= 0 "
            f"(EVPI={evpi:.3f}, verify_cost={loss.verify_cost:.3f}), dominant risk={dominant_risk}."
        )

    return DecisionVerdict(
        item_id=inp.item_id,
        label=inp.label,
        action=action,
        expected_utility_act=eu_act,
        expected_utility_abstain=eu_abstain,
        evpi=evpi,
        net_voi=net_voi,
        dominant_risk_factor=dominant_risk,
        stakes=inp.stakes,
        domain=inp.domain,
        rationale=rationale,
        inputs=inp.to_dict(),
    )


def rank_by_expected_utility(
    inputs: Sequence[DecisionInput],
    *,
    loss_matrices: Optional[Mapping[str, StakesLossMatrix]] = None,
) -> List[DecisionVerdict]:
    """Evaluate all *inputs* and sort descending by ``(expected_utility_act, -evpi)``."""
    verdicts = [evaluate_decision(inp, loss_matrices=loss_matrices) for inp in inputs]
    verdicts.sort(key=lambda v: (-v.expected_utility_act, v.evpi, v.item_id))
    return verdicts


def plan_verifications(
    inputs: Sequence[DecisionInput],
    *,
    budget: int = 5,
    loss_matrices: Optional[Mapping[str, StakesLossMatrix]] = None,
    include_zero_voi: bool = False,
) -> List[DecisionVerdict]:
    """Return up to *budget* verification verdicts ordered by ``net_voi`` descending.

    By default only items with strictly positive net Value of Information
    (``net_voi > 0.0``) are included; set ``include_zero_voi=True`` to retain
    non-positive VoI items in descending order up to *budget*.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError(f"budget must be an integer >= 0, got {budget!r}.")
    if budget == 0 or not inputs:
        return []
    verdicts = [evaluate_decision(inp, loss_matrices=loss_matrices) for inp in inputs]
    if not include_zero_voi:
        verdicts = [v for v in verdicts if v.net_voi > 0.0]
    verdicts.sort(key=lambda v: (-v.net_voi, -v.evpi, v.item_id))
    return verdicts[:budget]


__all__ = [
    "DEFAULT_STAKES_LOSS_MATRICES",
    "VALID_DECISION_ACTIONS",
    "DecisionInput",
    "DecisionVerdict",
    "StakesLossMatrix",
    "compute_evpi",
    "evaluate_decision",
    "expected_utility_act",
    "plan_verifications",
    "rank_by_expected_utility",
]
