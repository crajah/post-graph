---
layout: default
title: "Bayesian Decision Layer & EVPI/VoI in post-graph"
description: "Standalone pure-Python Bayesian Expected Utility, exact closed-form EVPI/VoI active verification planning, and empirical-Bayes outcome prior shrinkage in post-graph v1.24.0."
---

# Bayesian Decision Layer & Active Verification (`v1.24.0`)

`post-graph>=1.24.0` adds a standalone, zero-dependency **Bayesian Decision Layer** (`post_graph.decision`) plus **Empirical-Bayes outcome prior estimation** (`get_outcome_prior_mean()` and `prior_mean` shrinkage on the Outcome Value Ledger). Together they turn factual posteriors, conflict scores, outcome utility predictions, and domain-trust guards into Bayes-optimal **`ACT`**, **`VERIFY`**, or **`ABSTAIN`** decisions and budget-constrained active verification plans.

Zero NumPy, zero database driver dependencies inside `post_graph.decision`, zero new database tables, and full parity across `AsyncPostGraph` and `SQLAlchemyPostGraph`.

**[Back to `post-graph` Overview](index.html)** · **[GitHub](https://github.com/crajah/post-graph)** · **[PyPI](https://pypi.org/project/post-graph/)**

---

## Core Mathematical Guarantees

1. **Stakes-Aware Expected Utility (`expected_utility_act`):**
   Given a `DecisionInput` (factual belief `p`, predicted utility `V` in `[-1, 1]`, uncertainty `sigma`, `conflict_score`, and `high_stakes_unverified`) and a `StakesLossMatrix` (`low`, `medium`, `high`, or custom):

   ```text
   EU(ACT) = p * V
           - lambda_false * (1 - p)
           - lambda_conflict * conflict_score
           - lambda_unverified * I[high_stakes_unverified]
   ```

2. **Exact Closed-Form EVPI (`compute_evpi`):**
   Computes the exact Expected Value of Perfect Information via the truncated-normal positive expectation `E[max(0, V_true)] = mu * Phi(mu / sigma) + sigma * phi(mu / sigma)` using pure-Python `math.erfc` and `math.exp`:

   ```text
   EVPI = max(0, p * E[max(0, V_true)] - max(0, EU(ACT)))
   ```

   This guarantees `EVPI >= 0` by Jensen's inequality, exact `0.0` under certainty, and a strict peak at the decision boundary `EU(ACT) == 0`.

3. **Three-Way Bayes-Optimal Policy (`evaluate_decision` & `plan_verifications`):**
   - **`VERIFY`** when `net_voi = EVPI - verify_cost > 0`
   - **`ACT`** when `net_voi <= 0` and `EU(ACT) > 0`
   - **`ABSTAIN`** when `net_voi <= 0` and `EU(ACT) <= 0`

   `plan_verifications(inputs, budget=k)` returns up to `k` candidates ordered by descending `net_voi` so verification effort goes to high-stakes, high-value boundary items instead of low-stakes noise.

4. **Empirical-Bayes Outcome Prior Shrinkage (`get_outcome_prior_mean`):**
   `client.get_outcome_prior_mean(realm, context=..., space=..., half_life_seconds=...)` computes the continuous-time decayed empirical mean outcome in `(realm, space)` (falling back from context mean to space mean when sparse). Passing `prior_mean` to `evaluate_ewma()`, `evaluate_realized_value()`, `get_realized_value()`, or `get_realized_values_batch()` shrinks sparse items toward the empirical population mean instead of `0.0`, while keeping default `prior_mean=0.0` bit-for-bit backward-compatible.

---

## Quick Start

```python
from post_graph import (
    DEFAULT_STAKES_LOSS_MATRICES,
    DecisionInput,
    evaluate_decision,
    plan_verifications,
)

candidates = [
    DecisionInput(
        item_id="clinic_a",
        label="Pediatrician recommendation",
        domain="medical",
        stakes="high",
        posterior_prob=0.65,
        conflict_score=0.35,
        predicted_value=0.75,
        value_uncertainty=0.40,
        high_stakes_unverified=True,
    ),
    DecisionInput(
        item_id="bistro_nori",
        label="Bistro Nori dinner spot",
        domain="restaurants",
        stakes="low",
        posterior_prob=0.92,
        conflict_score=0.0,
        predicted_value=0.80,
        value_uncertainty=0.10,
    ),
]

for inp in candidates:
    verdict = evaluate_decision(inp)
    print(verdict.item_id, verdict.action, round(verdict.expected_utility_act, 3), round(verdict.net_voi, 3))

# Budget-constrained active verification queue (highest net VoI first)
queue = plan_verifications(candidates, budget=1)
print("Verify first:", [(v.item_id, round(v.net_voi, 3), v.dominant_risk_factor) for v in queue])
```

## Public API Reference

- **Data types:** `StakesLossMatrix`, `DEFAULT_STAKES_LOSS_MATRICES`, `VALID_DECISION_ACTIONS`, `DecisionInput`, `DecisionVerdict`
- **Functions:** `expected_utility_act()`, `compute_evpi()`, `evaluate_decision()`, `rank_by_expected_utility()`, `plan_verifications()`
- **Value Ledger Empirical-Bayes prior:** `get_outcome_prior_mean()` on `AsyncPostGraph` and `SQLAlchemyPostGraph`, plus `prior_mean` parameter on `evaluate_ewma()`, `evaluate_realized_value()`, `get_realized_value()`, and `get_realized_values_batch()`
