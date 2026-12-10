"""Unit and live-PostgreSQL tests for post_graph.decision and empirical-Bayes outcome priors."""

from __future__ import annotations

import ast
import math
import pathlib
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from post_graph import (
    DEFAULT_STAKES_LOSS_MATRICES,
    VALID_DECISION_ACTIONS,
    AsyncPostGraph,
    DecisionInput,
    DecisionVerdict,
    OutcomeEvent,
    SQLAlchemyPostGraph,
    StakesLossMatrix,
    compute_evpi,
    evaluate_decision,
    evaluate_ewma,
    evaluate_realized_value,
    expected_utility_act,
    plan_verifications,
    rank_by_expected_utility,
)
from post_graph.decision import _truncated_normal_positive_expectation
from tests.conftest import requires_pg


def _dec_realm(tag: str = "d") -> str:
    return f"test_dec_{tag}_{uuid.uuid4().hex[:8]}"


async def _cleanup_spr_realm(client: AsyncPostGraph, realm: str) -> None:
    try:
        await client.delete_realm(realm)
    except Exception:
        pass
    try:
        await client._execute(f'DROP SCHEMA IF EXISTS "{realm}" CASCADE')
    except Exception:
        pass


# ===========================================================================
# 1. Pure-Python unit tests: validation, closed-form math, EVPI, VoI, ranking
# ===========================================================================


class TestDecisionLayerUnit:
    def test_zero_numpy_and_zero_db_dependencies(self):
        """post_graph/decision.py must be pure Python with zero NumPy, DB, or RAG imports."""
        mod_path = pathlib.Path(__file__).resolve().parent.parent / "post_graph" / "decision.py"
        src = mod_path.read_text(encoding="utf-8")
        assert "\u2014" not in src, "Found Unicode em dash in post_graph/decision.py"
        tree = ast.parse(src)
        forbidden = {"numpy", "asyncpg", "sqlalchemy", "psycopg", "post_graph_rag", "openai"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden

    def test_stakes_loss_matrix_validation_and_serialization(self):
        assert set(DEFAULT_STAKES_LOSS_MATRICES.keys()) == {"low", "medium", "high"}
        assert VALID_DECISION_ACTIONS == frozenset({"ACT", "VERIFY", "ABSTAIN"})

        low = DEFAULT_STAKES_LOSS_MATRICES["low"]
        med = DEFAULT_STAKES_LOSS_MATRICES["medium"]
        high = DEFAULT_STAKES_LOSS_MATRICES["high"]
        assert low.lambda_false < med.lambda_false < high.lambda_false
        assert low.lambda_conflict < med.lambda_conflict < high.lambda_conflict
        assert low.lambda_unverified < med.lambda_unverified < high.lambda_unverified
        assert low.verify_cost > med.verify_cost > high.verify_cost

        roundtrip = StakesLossMatrix.from_dict(high.to_dict())
        assert roundtrip == high

        for bad in (-0.01, float("nan"), float("inf"), True, "0.5"):
            with pytest.raises(ValueError):
                StakesLossMatrix(bad, 0.1, 0.1, 0.1)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                StakesLossMatrix(0.1, bad, 0.1, 0.1)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                StakesLossMatrix(0.1, 0.1, bad, 0.1)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                StakesLossMatrix(0.1, 0.1, 0.1, bad)  # type: ignore[arg-type]

    def test_decision_input_validation(self):
        ok = DecisionInput(
            item_id="  item_1 ",
            label="Candidate A",
            domain="  Healthcare ",
            stakes="HIGH",
            posterior_prob=0.85,
            entropy_bits=0.61,
            conflict_score=0.1,
            predicted_value=0.75,
            value_uncertainty=0.25,
            competence_trust=0.6,
            integrity_trust=0.9,
            high_stakes_unverified=False,
        )
        assert ok.item_id == "item_1"
        assert ok.domain == "healthcare"
        assert ok.stakes == "high"

        with pytest.raises(ValueError):
            DecisionInput(item_id="   ")
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", stakes="extreme")
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", posterior_prob=-0.1)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", posterior_prob=1.2)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", conflict_score=-0.01)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", conflict_score=1.1)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", predicted_value=-1.5)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", predicted_value=1.5)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", value_uncertainty=-0.1)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", entropy_bits=-0.01)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", competence_trust=1.5)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", integrity_trust=-1.5)
        with pytest.raises(ValueError):
            DecisionInput(item_id="x", posterior_prob=True)  # type: ignore[arg-type]

    def test_truncated_normal_positive_expectation_accuracy(self):
        assert _truncated_normal_positive_expectation(0.7, 0.0) == pytest.approx(0.7)
        assert _truncated_normal_positive_expectation(-0.7, 0.0) == pytest.approx(0.0)
        assert _truncated_normal_positive_expectation(0.0, 1.0) == pytest.approx(
            1.0 / math.sqrt(2.0 * math.pi), abs=1e-12
        )
        # Extreme left tail stays finite and >= 0.0 without NaN or underflow artefacts.
        tail = _truncated_normal_positive_expectation(-10.0, 0.1)
        assert math.isfinite(tail) and tail >= 0.0

        # Jensen inequality E[max(0, X)] >= max(0, mu), strictly > when |mu/sigma| <= 4.
        for mu in (-0.8, -0.2, 0.0, 0.2, 0.8):
            for sigma in (0.1, 0.5, 1.0):
                val = _truncated_normal_positive_expectation(mu, sigma)
                assert val >= max(0.0, mu)
                if abs(mu / sigma) <= 4.0:
                    assert val > max(0.0, mu)

    def test_evpi_mathematical_boundary_properties(self):
        # 1. Non-negativity across a dense grid.
        for stakes, loss in DEFAULT_STAKES_LOSS_MATRICES.items():
            for p in (0.0, 0.1, 0.5, 0.8, 1.0):
                for v in (-0.9, -0.2, 0.0, 0.3, 0.9):
                    for sigma in (0.0, 0.2, 0.6):
                        for conflict in (0.0, 0.5, 1.0):
                            for unv in (False, True):
                                inp = DecisionInput(
                                    item_id="g",
                                    stakes=stakes,
                                    posterior_prob=p,
                                    predicted_value=v,
                                    value_uncertainty=sigma,
                                    conflict_score=conflict,
                                    high_stakes_unverified=unv,
                                )
                                evpi = compute_evpi(inp, loss)
                                assert evpi >= 0.0
                                assert math.isfinite(evpi)

        # 2. Identically zero under complete certainty.
        for stakes, loss in DEFAULT_STAKES_LOSS_MATRICES.items():
            for p in (0.0, 1.0):
                for v in (-0.8, 0.0, 0.8):
                    certain = DecisionInput(
                        item_id="cert",
                        stakes=stakes,
                        posterior_prob=p,
                        predicted_value=v,
                        value_uncertainty=0.0,
                        conflict_score=0.0,
                        high_stakes_unverified=False,
                    )
                    assert compute_evpi(certain, loss) == 0.0

        # 3. Strictly peaks at the decision boundary EU(ACT) == 0.
        loss_med = DEFAULT_STAKES_LOSS_MATRICES["medium"]
        # Fix p=0.6, conflict=0.2, unverified=False, sigma=0.3:
        # EU(ACT) = 0.6 * V - 0.75 * 0.4 - 0.50 * 0.2 = 0.6 * V - 0.40 -> boundary at V* = 2/3.
        v_star = 0.40 / 0.60
        evpi_at_boundary = compute_evpi(
            DecisionInput(
                item_id="b",
                stakes="medium",
                posterior_prob=0.6,
                predicted_value=v_star,
                value_uncertainty=0.3,
                conflict_score=0.2,
            ),
            loss_med,
        )
        assert expected_utility_act(
            DecisionInput(
                item_id="b",
                stakes="medium",
                posterior_prob=0.6,
                predicted_value=v_star,
                value_uncertainty=0.3,
                conflict_score=0.2,
            ),
            loss_med,
        ) == pytest.approx(0.0, abs=1e-12)

        for delta in (-0.4, -0.15, -0.05, 0.05, 0.15, 0.3):
            evpi_off = compute_evpi(
                DecisionInput(
                    item_id="b",
                    stakes="medium",
                    posterior_prob=0.6,
                    predicted_value=v_star + delta,
                    value_uncertainty=0.3,
                    conflict_score=0.2,
                ),
                loss_med,
            )
            assert evpi_off < evpi_at_boundary

        # 4. Monotonic growth with conflict_score, high_stakes_unverified, and value_uncertainty.
        loss_hi = DEFAULT_STAKES_LOSS_MATRICES["high"]
        c_low = compute_evpi(
            DecisionInput(item_id="m", stakes="high", posterior_prob=0.95, predicted_value=0.9, conflict_score=0.0),
            loss_hi,
        )
        c_mid = compute_evpi(
            DecisionInput(item_id="m", stakes="high", posterior_prob=0.95, predicted_value=0.9, conflict_score=0.2),
            loss_hi,
        )
        c_hi = compute_evpi(
            DecisionInput(item_id="m", stakes="high", posterior_prob=0.95, predicted_value=0.9, conflict_score=0.6),
            loss_hi,
        )
        assert c_low < c_mid < c_hi

        u_ver = compute_evpi(
            DecisionInput(
                item_id="u", stakes="high", posterior_prob=0.95, predicted_value=0.9, high_stakes_unverified=False
            ),
            loss_hi,
        )
        u_unv = compute_evpi(
            DecisionInput(
                item_id="u", stakes="high", posterior_prob=0.95, predicted_value=0.9, high_stakes_unverified=True
            ),
            loss_hi,
        )
        assert u_ver < u_unv

        s0 = compute_evpi(
            DecisionInput(item_id="s", stakes="low", posterior_prob=0.8, predicted_value=0.4, value_uncertainty=0.0),
            DEFAULT_STAKES_LOSS_MATRICES["low"],
        )
        s1 = compute_evpi(
            DecisionInput(item_id="s", stakes="low", posterior_prob=0.8, predicted_value=0.4, value_uncertainty=0.4),
            DEFAULT_STAKES_LOSS_MATRICES["low"],
        )
        s2 = compute_evpi(
            DecisionInput(item_id="s", stakes="low", posterior_prob=0.8, predicted_value=0.4, value_uncertainty=0.9),
            DEFAULT_STAKES_LOSS_MATRICES["low"],
        )
        assert s0 < s1 < s2

    def test_stakes_action_flips_and_dominant_risk_factors(self):
        # High-confidence positive utility under low stakes -> ACT.
        low_verdict = evaluate_decision(
            DecisionInput(
                item_id="rest_1",
                label="Osteria",
                domain="restaurant",
                stakes="low",
                posterior_prob=0.95,
                predicted_value=0.80,
                value_uncertainty=0.10,
                conflict_score=0.0,
            )
        )
        assert isinstance(low_verdict, DecisionVerdict)
        assert low_verdict.action == "ACT"
        assert low_verdict.expected_utility_act > 0.7
        assert low_verdict.expected_utility_abstain == 0.0
        assert low_verdict.net_voi <= 0.0
        assert low_verdict.dominant_risk_factor == "none"
        payload = low_verdict.to_dict()
        assert payload["action"] == "ACT"
        assert payload["inputs"]["item_id"] == "rest_1"

        # Same candidate under high stakes with unverified domain -> flips to VERIFY!
        high_unverified = evaluate_decision(
            DecisionInput(
                item_id="doc_1",
                label="DrSmith",
                domain="doctor",
                stakes="high",
                posterior_prob=0.95,
                predicted_value=0.80,
                value_uncertainty=0.10,
                conflict_score=0.0,
                high_stakes_unverified=True,
            )
        )
        assert high_unverified.action == "VERIFY"
        assert high_unverified.expected_utility_act < 0.0
        assert high_unverified.net_voi > 0.0
        assert high_unverified.dominant_risk_factor == "high_stakes_unverified"

        # Active conflict -> VERIFY with dominant_risk_factor="active_conflict".
        conflicted = evaluate_decision(
            DecisionInput(
                item_id="fact_1",
                label="AuthService uses_auth BetterAuth",
                stakes="medium",
                posterior_prob=0.60,
                predicted_value=0.90,
                value_uncertainty=0.0,
                conflict_score=0.85,
            )
        )
        assert conflicted.action == "VERIFY"
        assert conflicted.dominant_risk_factor == "active_conflict"

        # Clearly negative expected utility with low uncertainty -> ABSTAIN.
        bad_item = evaluate_decision(
            DecisionInput(
                item_id="bad_1",
                label="TerriblePlace",
                stakes="low",
                posterior_prob=0.95,
                predicted_value=-0.80,
                value_uncertainty=0.15,
                conflict_score=0.0,
            )
        )
        assert bad_item.action == "ABSTAIN"
        assert bad_item.expected_utility_act < -0.7
        assert bad_item.net_voi <= 0.0
        assert bad_item.dominant_risk_factor == "negative_utility"

        # Nearly false fact -> ABSTAIN with dominant_risk_factor="low_posterior".
        false_fact = evaluate_decision(
            DecisionInput(
                item_id="false_1",
                label="FalseClaim",
                stakes="medium",
                posterior_prob=0.05,
                predicted_value=0.80,
                value_uncertainty=0.0,
                conflict_score=0.0,
            )
        )
        assert false_fact.action == "ABSTAIN"
        assert false_fact.dominant_risk_factor == "low_posterior"

        # Custom loss_matrices override: prohibitively high verify_cost flips VERIFY -> ABSTAIN.
        expensive = {
            "high": StakesLossMatrix(
                lambda_false=2.0,
                lambda_conflict=1.5,
                lambda_unverified=1.5,
                verify_cost=5.0,
            )
        }
        flipped_abstain = evaluate_decision(
            DecisionInput(
                item_id="doc_1",
                label="DrSmith",
                domain="doctor",
                stakes="high",
                posterior_prob=0.95,
                predicted_value=0.80,
                high_stakes_unverified=True,
            ),
            loss_matrices=expensive,
        )
        assert flipped_abstain.action == "ABSTAIN"

    def test_rank_by_expected_utility_and_plan_verifications(self):
        candidates = [
            DecisionInput(
                item_id="certain_good",
                label="CertainGood",
                stakes="low",
                posterior_prob=0.98,
                predicted_value=0.90,
                value_uncertainty=0.05,
            ),
            DecisionInput(
                item_id="high_voi_conflict",
                label="HighVoIConflict",
                stakes="high",
                posterior_prob=0.75,
                predicted_value=0.95,
                value_uncertainty=0.20,
                conflict_score=0.80,
            ),
            DecisionInput(
                item_id="med_voi_uncertain",
                label="MedVoIUncertain",
                stakes="medium",
                posterior_prob=0.55,
                predicted_value=0.70,
                value_uncertainty=0.35,
                conflict_score=0.30,
            ),
            DecisionInput(
                item_id="certain_bad",
                label="CertainBad",
                stakes="low",
                posterior_prob=0.98,
                predicted_value=-0.85,
                value_uncertainty=0.05,
            ),
        ]

        ranked = rank_by_expected_utility(candidates)
        assert ranked[0].item_id == "certain_good"
        # Blindly acting on a high-stakes conflict has the lowest EU(ACT), even below certain_bad,
        # yet ranks #1 for active verification because its EVPI/VoI is highest.
        assert ranked[-1].item_id == "high_voi_conflict"
        for i in range(len(ranked) - 1):
            assert ranked[i].expected_utility_act >= ranked[i + 1].expected_utility_act

        # Default plan_verifications returns only net_voi > 0, sorted by net_voi descending.
        plan = plan_verifications(candidates, budget=5)
        assert len(plan) == 2
        assert plan[0].item_id == "high_voi_conflict"
        assert plan[1].item_id == "med_voi_uncertain"
        assert plan[0].net_voi > plan[1].net_voi > 0.0

        # Strict budget enforcement.
        top1 = plan_verifications(candidates, budget=1)
        assert len(top1) == 1
        assert top1[0].item_id == "high_voi_conflict"
        assert plan_verifications(candidates, budget=0) == []

        # include_zero_voi=True retains all items sorted by net_voi descending.
        all_plan = plan_verifications(candidates, budget=10, include_zero_voi=True)
        assert len(all_plan) == 4
        for i in range(len(all_plan) - 1):
            assert all_plan[i].net_voi >= all_plan[i + 1].net_voi

    def test_empirical_bayes_prior_mean_in_ewma_and_realized_value(self):
        now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        ev_single = [
            OutcomeEvent(
                outcome_id=1,
                realm="r",
                space="s",
                target_table="items",
                target_id="1",
                context=None,
                predicted_value=0.0,
                actual_value=-0.2,
                prediction_error=-0.2,
                outcome_kind="explicit",
                weight=1.0,
                observed_at=now,
            )
        ]

        # Default prior_mean=0.0 produces exact unshrunk EWMA (zero behavior change).
        mean0, n0, _, _, _ = evaluate_ewma(ev_single, now=now)
        assert mean0 == pytest.approx(-0.2, abs=1e-12)
        assert n0 == pytest.approx(1.0, abs=1e-12)

        # Explicit empirical-Bayes prior_mean=0.7 with prior_strength=2.0:
        # (2.0 * 0.7 + 1.0 * (-0.2)) / (2.0 + 1.0) = 1.2 / 3.0 = 0.4.
        mean_eb, n_eb, _, _, _ = evaluate_ewma(
            ev_single, now=now, prior_mean=0.7, prior_strength=2.0
        )
        assert mean_eb == pytest.approx(0.4, abs=1e-12)
        assert n_eb == pytest.approx(1.0, abs=1e-12)

        # evaluate_realized_value with prior_mean=0.0 preserves exact baseline.
        rv0 = evaluate_realized_value("items", "1", ev_single, prior_strength=2.0, now=now)
        assert rv0.value == pytest.approx(-0.2, abs=1e-12)

        # evaluate_realized_value with prior_mean=0.7 shrinks toward prior_mean.
        rv_eb = evaluate_realized_value(
            "items", "1", ev_single, prior_strength=2.0, prior_mean=0.7, now=now
        )
        assert rv_eb.value == pytest.approx(0.4, abs=1e-12)

        # Context-only sparse event shrinks toward prior_mean when baseline is absent.
        ctx_ev = [
            OutcomeEvent(
                outcome_id=2,
                realm="r",
                space="s",
                target_table="items",
                target_id="2",
                context="dining",
                predicted_value=0.0,
                actual_value=-0.2,
                prediction_error=-0.2,
                outcome_kind="explicit",
                weight=1.0,
                observed_at=now,
            )
        ]
        rv_ctx_eb = evaluate_realized_value(
            "items",
            "2",
            ctx_ev,
            context="dining",
            prior_strength=2.0,
            prior_mean=0.7,
            now=now,
        )
        assert rv_ctx_eb.raw_context_value == pytest.approx(-0.2, abs=1e-12)
        assert rv_ctx_eb.value == pytest.approx(0.4, abs=1e-12)


# ===========================================================================
# 2. Live PostgreSQL tests: get_outcome_prior_mean (AsyncPostGraph + SQLAlchemy parity)
# ===========================================================================


@requires_pg
@pytest.mark.asyncio
async def test_get_outcome_prior_mean_empty_and_no_table_overhead(pg_client_spr):
    """When outcome_events does not exist or has zero rows, returns (0.0, 0) without creating tables."""
    realm = _dec_realm("empty")
    try:
        pm, cnt = await pg_client_spr.get_outcome_prior_mean(realm, context="dining", space="s1")
        assert pm == 0.0
        assert cnt == 0

        # Verify outcome_events table was NOT created on read.
        row = await pg_client_spr._fetchrow(
            "SELECT to_regclass($1) IS NOT NULL AS exists",
            f'"{realm}"."outcome_events"',
        )
        assert row["exists"] is False

        # Provision empty table and verify still (0.0, 0).
        await pg_client_spr.create_outcome_events_table(realm=realm)
        pm2, cnt2 = await pg_client_spr.get_outcome_prior_mean(realm, context="dining", space="s1")
        assert pm2 == 0.0
        assert cnt2 == 0
    finally:
        await _cleanup_spr_realm(pg_client_spr, realm)


@requires_pg
@pytest.mark.asyncio
async def test_get_outcome_prior_mean_decay_fallback_isolation_and_sa_parity(
    pg_client_spr, sa_client_spr
):
    """Verify decayed mean, context fallback, space isolation, as_of, and SQLAlchemy parity."""
    realm = _dec_realm("parity")
    try:
        await pg_client_spr.create_vertex_table("items", realm=realm, signals=True)
        await pg_client_spr.create_outcome_events_table(realm=realm)

        v1 = await pg_client_spr.add_vertex("items", realm=realm, space="alpha", payload={"name": "A"})
        v2 = await pg_client_spr.add_vertex("items", realm=realm, space="beta", payload={"name": "B"})

        t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        hl_days = 100.0
        hl_sec = hl_days * 86400.0
        t1 = t0 + timedelta(days=100)  # exactly 1 half-life later
        t_future = t1 + timedelta(days=10)

        # Space 'alpha', context 'dining': 3 events (>= min_context_samples=3).
        # At t1: t0 has decay=0.5, t1 has decay=1.0.
        await pg_client_spr.record_outcome_event(
            realm, "items", v1.id, 0.4, context="dining", space="alpha", observed_at=t0
        )
        await pg_client_spr.record_outcome_event(
            realm, "items", v1.id, 0.8, context="dining", space="alpha", observed_at=t1
        )
        await pg_client_spr.record_outcome_event(
            realm, "items", v1.id, 1.0, context="dining", space="alpha", observed_at=t1
        )

        # Space 'alpha', context 'sparse_ctx': only 2 events (< min_context_samples=3).
        await pg_client_spr.record_outcome_event(
            realm, "items", v1.id, -0.8, context="sparse_ctx", space="alpha", observed_at=t1
        )
        await pg_client_spr.record_outcome_event(
            realm, "items", v1.id, -0.6, context="sparse_ctx", space="alpha", observed_at=t1
        )

        # Future event in 'dining' after t1 (must be excluded when as_of=t1).
        await pg_client_spr.record_outcome_event(
            realm, "items", v1.id, -1.0, context="dining", space="alpha", observed_at=t_future
        )

        # Isolated space 'beta' with completely different outcomes.
        for _ in range(3):
            await pg_client_spr.record_outcome_event(
                realm, "items", v2.id, -0.9, context="dining", space="beta", observed_at=t1
            )

        # Analytical decayed mean for alpha/dining at as_of=t1:
        # weights: [0.5, 1.0, 1.0], values: [0.4, 0.8, 1.0] -> (0.2 + 0.8 + 1.0) / 2.5 = 0.80
        expected_dining = (0.5 * 0.4 + 1.0 * 0.8 + 1.0 * 1.0) / 2.5
        # Analytical space-wide decayed mean for alpha at as_of=t1 (all 5 events <= t1):
        # weights: [0.5, 1.0, 1.0, 1.0, 1.0], values: [0.4, 0.8, 1.0, -0.8, -0.6]
        expected_space = (0.5 * 0.4 + 0.8 + 1.0 - 0.8 - 0.6) / 4.5

        for client in (pg_client_spr, sa_client_spr):
            # 1. Context with >= 3 samples uses exact decayed context mean.
            pm_din, cnt_din = await client.get_outcome_prior_mean(
                realm,
                context="dining",
                space="alpha",
                half_life_seconds=hl_sec,
                min_context_samples=3,
                as_of=t1,
            )
            assert cnt_din == 3
            assert pm_din == pytest.approx(expected_dining, abs=1e-9)

            # 2. Context with < 3 samples falls back to space-wide decayed mean.
            pm_sp, cnt_sp = await client.get_outcome_prior_mean(
                realm,
                context="sparse_ctx",
                space="alpha",
                half_life_seconds=hl_sec,
                min_context_samples=3,
                as_of=t1,
            )
            assert cnt_sp == 5
            assert pm_sp == pytest.approx(expected_space, abs=1e-9)

            # 3. Unseen context also falls back to space-wide decayed mean.
            pm_unseen, cnt_unseen = await client.get_outcome_prior_mean(
                realm,
                context="never_seen",
                space="alpha",
                half_life_seconds=hl_sec,
                min_context_samples=3,
                as_of=t1,
            )
            assert cnt_unseen == 5
            assert pm_unseen == pytest.approx(expected_space, abs=1e-9)

            # 4. Space isolation: space 'beta' sees only beta's -0.9 outcomes.
            pm_beta, cnt_beta = await client.get_outcome_prior_mean(
                realm,
                context="dining",
                space="beta",
                half_life_seconds=hl_sec,
                min_context_samples=3,
                as_of=t1,
            )
            assert cnt_beta == 3
            assert pm_beta == pytest.approx(-0.9, abs=1e-9)

            # 5. Advancing as_of to t_future includes the future -1.0 event.
            pm_fut, cnt_fut = await client.get_outcome_prior_mean(
                realm,
                context="dining",
                space="alpha",
                half_life_seconds=hl_sec,
                min_context_samples=3,
                as_of=t_future,
            )
            assert cnt_fut == 4
            assert pm_fut < expected_dining

        assert SQLAlchemyPostGraph is not None
    finally:
        await _cleanup_spr_realm(pg_client_spr, realm)
