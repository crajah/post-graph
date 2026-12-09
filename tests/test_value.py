"""Unit, live-PostgreSQL, multi-tenant, and SQLAlchemy-parity tests for post-graph Value Ledger."""

from __future__ import annotations

import ast
import pathlib
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from post_graph import (
    AsyncPostGraph,
    AttributionContributor,
    CalibrationStats,
    OutcomeEvent,
    PostGraphError,
    RealizedValue,
    RealizedValueReading,
    RipplePolicy,
    SQLAlchemyPostGraph,
    compute_calibration_stats,
    evaluate_ewma,
    evaluate_realized_value,
    normalize_actual_value,
    normalize_attribution,
    value_channel_name,
    value_credit_channel_name,
)
from post_graph.signals import evaluate_signal_channel
from tests.conftest import DSN, RecordingConnection, requires_pg


def _val_realm(tag: str = "g") -> str:
    return f"test_val_{tag}_{uuid.uuid4().hex[:8]}"


async def _cleanup_shared_realm(client: AsyncPostGraph, realm: str) -> None:
    try:
        await client.delete_realm(realm)
    except Exception:
        pass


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
# 1. Pure-Python unit tests (math, scales, EWMA, smoothing, calibration)
# ===========================================================================


class TestValueMathUnit:
    def test_input_scale_adapters(self):
        assert normalize_actual_value(-1.0, "signed") == pytest.approx(-1.0)
        assert normalize_actual_value(0.25, "signed") == pytest.approx(0.25)
        assert normalize_actual_value(1.0, "signed") == pytest.approx(1.0)

        assert normalize_actual_value(0.0, "unit") == pytest.approx(-1.0)
        assert normalize_actual_value(0.5, "unit") == pytest.approx(0.0)
        assert normalize_actual_value(1.0, "unit") == pytest.approx(1.0)

        assert normalize_actual_value(1, "stars5") == pytest.approx(-1.0)
        assert normalize_actual_value(2, "stars5") == pytest.approx(-0.5)
        assert normalize_actual_value(3, "stars5") == pytest.approx(0.0)
        assert normalize_actual_value(4, "stars5") == pytest.approx(0.5)
        assert normalize_actual_value(5, "stars5") == pytest.approx(1.0)

        with pytest.raises(ValueError):
            normalize_actual_value(1.5, "signed")
        with pytest.raises(ValueError):
            normalize_actual_value(-0.1, "unit")
        with pytest.raises(ValueError):
            normalize_actual_value(0, "stars5")
        with pytest.raises(ValueError):
            normalize_actual_value(6, "stars5")
        with pytest.raises(ValueError):
            normalize_actual_value(True, "signed")
        with pytest.raises(ValueError):
            normalize_actual_value(float("nan"), "signed")
        with pytest.raises(ValueError):
            normalize_actual_value(0.5, "unknown")

    def test_channel_names_and_alias(self):
        assert RealizedValueReading is RealizedValue
        assert value_channel_name(None) == "value"
        assert value_channel_name("   ") == "value"
        assert value_channel_name("date_night") == "value:date_night"
        assert value_credit_channel_name(None) == "value_credit"
        assert value_credit_channel_name("systems_research") == "value_credit:systems_research"

    def test_normalize_attribution(self):
        raw = [
            AttributionContributor(table="docs", id="1", role="source", share=0.9),
            AttributionContributor(table="concepts", id="2", role="concept", share=0.6),
            AttributionContributor(table="items", id="3", role="knn", share=0.0),
        ]
        norm = normalize_attribution(raw)
        assert len(norm) == 2
        assert sum(c.share for c in norm) == pytest.approx(1.0, abs=1e-12)
        assert norm[0].share == pytest.approx(0.6, abs=1e-12)
        assert norm[1].share == pytest.approx(0.4, abs=1e-12)

    def test_exact_ewma_decay_and_multi_visit_weighting(self):
        t0 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        hl_days = 180.0
        hl_sec = hl_days * 86400.0
        t1 = t0 + timedelta(days=180)
        t2 = t0 + timedelta(days=360)

        events = [
            OutcomeEvent(
                outcome_id=1, realm="r", space="s", target_table="items", target_id="1",
                context=None, predicted_value=0.0, actual_value=-0.8, prediction_error=-0.8,
                outcome_kind="explicit", weight=1.0, observed_at=t0,
            ),
            OutcomeEvent(
                outcome_id=2, realm="r", space="s", target_table="items", target_id="1",
                context=None, predicted_value=-0.5, actual_value=0.2, prediction_error=0.7,
                outcome_kind="explicit", weight=0.5, observed_at=t1,
            ),
            OutcomeEvent(
                outcome_id=3, realm="r", space="s", target_table="items", target_id="1",
                context=None, predicted_value=0.0, actual_value=0.9, prediction_error=0.9,
                outcome_kind="explicit", weight=1.0, observed_at=t2,
            ),
        ]
        mean_val, n_eff, var, cnt, last_obs = evaluate_ewma(
            events, half_life_seconds=hl_sec, now=t2
        )
        # Analytical weights at t2:
        # ev1 age = 360d = 2*H -> w_eff = 1.0 * 0.25 = 0.25
        # ev2 age = 180d = 1*H -> w_eff = 0.5 * 0.5  = 0.25
        # ev3 age =   0d = 0*H -> w_eff = 1.0 * 1.0  = 1.00
        expected_neff = 0.25 + 0.25 + 1.0
        expected_mean = (0.25 * (-0.8) + 0.25 * 0.2 + 1.0 * 0.9) / expected_neff
        expected_var = (
            0.25 * ((-0.8 - expected_mean) ** 2)
            + 0.25 * ((0.2 - expected_mean) ** 2)
            + 1.0 * ((0.9 - expected_mean) ** 2)
        ) / expected_neff

        assert cnt == 3
        assert last_obs == t2
        assert abs(n_eff - expected_neff) < 1e-12
        assert mean_val is not None and abs(mean_val - expected_mean) < 1e-6
        assert abs(var - expected_var) < 1e-12

    def test_hierarchical_context_smoothing(self):
        now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        base_events = [
            OutcomeEvent(
                outcome_id=i, realm="r", space="s", target_table="items", target_id="7",
                context=None, predicted_value=0.0, actual_value=0.8, prediction_error=0.8,
                outcome_kind="explicit", weight=1.0, observed_at=now,
            )
            for i in range(1, 5)
        ]
        sparse_ctx = [
            OutcomeEvent(
                outcome_id=10, realm="r", space="s", target_table="items", target_id="7",
                context="date_night", predicted_value=0.5, actual_value=-0.4, prediction_error=-0.9,
                outcome_kind="explicit", weight=1.0, observed_at=now,
            )
        ]
        rv = evaluate_realized_value(
            "items",
            "7",
            base_events + sparse_ctx,
            context="date_night",
            prior_strength=2.0,
            now=now,
        )
        # alpha = 1 / (1 + 2) = 1/3 -> smoothed = (1/3)*(-0.4) + (2/3)*(0.8) = +0.4
        assert rv.raw_context_value == pytest.approx(-0.4, abs=1e-12)
        assert rv.baseline_value == pytest.approx(0.8, abs=1e-12)
        assert rv.value == pytest.approx((1.0 / 3.0) * (-0.4) + (2.0 / 3.0) * 0.8, abs=1e-9)
        assert rv.observation_count == 1
        assert rv.baseline_observation_count == 4

        # Many context observations dominate baseline smoothly.
        dense_ctx = [
            OutcomeEvent(
                outcome_id=20 + i, realm="r", space="s", target_table="items", target_id="7",
                context="date_night", predicted_value=0.0, actual_value=-0.4, prediction_error=-0.4,
                outcome_kind="explicit", weight=1.0, observed_at=now,
            )
            for i in range(19)
        ]
        rv_dense = evaluate_realized_value(
            "items",
            "7",
            base_events + sparse_ctx + dense_ctx,
            context="date_night",
            prior_strength=2.0,
            now=now,
        )
        assert rv_dense.value is not None
        assert rv_dense.value < -0.25
        assert rv_dense.uncertainty < rv.uncertainty

        # Disjoint context with NO baseline stays unseen (no leakage from date_night).
        rv_other = evaluate_realized_value(
            "items",
            "7",
            sparse_ctx,
            context="quick_solo_lunch",
            prior_strength=2.0,
            now=now,
        )
        assert rv_other.value is None
        assert rv_other.observation_count == 0
        assert rv_other.uncertainty == pytest.approx(1.0)

    def test_calibration_stats_early_vs_late(self):
        t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        # Early predictions have high error (~0.8); late predictions converge (~0.1).
        pairs = [
            (0.0, 0.8), (0.0, -0.8), (0.1, 0.9), (-0.1, -0.9),
            (0.7, 0.8), (-0.7, -0.8), (0.85, 0.9), (-0.85, -0.9),
        ]
        events = [
            OutcomeEvent(
                outcome_id=idx + 1, realm="r", space="s", target_table="items", target_id=str(idx),
                context=None, predicted_value=p, actual_value=a, prediction_error=a - p,
                outcome_kind="explicit", weight=1.0, observed_at=t0 + timedelta(days=idx),
            )
            for idx, (p, a) in enumerate(pairs)
        ]
        stats = compute_calibration_stats(events, space="s", now=t0 + timedelta(days=10))
        assert isinstance(stats, CalibrationStats)
        assert stats.count == 8
        assert stats.early_count == 4
        assert stats.late_count == 4
        assert stats.early_mae == pytest.approx(0.8, abs=1e-9)
        assert stats.late_mae == pytest.approx(0.075, abs=1e-9)
        assert stats.mae_improvement is not None and stats.mae_improvement > 0.7

        # Window filter keeps only last 4 events (days 4, 5, 6, 7 when cutoff = day 4).
        recent = compute_calibration_stats(
            events, space="s", window_days=3.0, now=t0 + timedelta(days=7)
        )
        assert recent.count == 4
        assert recent.mae is not None and recent.mae < 0.15

    def test_zero_rag_coupling_in_post_graph(self):
        """post-graph must stand completely on its own with zero RAG/LLM/Pydantic imports."""
        pkg_dir = pathlib.Path(__file__).resolve().parent.parent / "post_graph"
        forbidden = {"post_graph_rag", "openai", "pydantic", "fastembed"}
        for py_file in pkg_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        assert root not in forbidden, f"{py_file} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    assert root not in forbidden, f"{py_file} imports from {node.module}"


# ===========================================================================
# 2. Live PostgreSQL integration tests (AsyncPostGraph, SPR, & SQLAlchemy parity)
# ===========================================================================


@requires_pg
@pytest.mark.asyncio
async def test_opt_in_zero_overhead_when_disabled(pg_client_spr):
    """When enable_value_learning=False (default), zero outcome tables/queries are created."""
    realm = _val_realm("optin")
    try:
        assert pg_client_spr.enable_value_learning is False
        await pg_client_spr.create_vertex_table("items", realm=realm)
        v = await pg_client_spr.add_vertex("items", realm=realm, payload={"name": "Item1"})

        # Verify outcome_events table does NOT exist in this realm's schema.
        row = await pg_client_spr._fetchrow(
            "SELECT to_regclass($1) IS NOT NULL AS exists",
            f'"{realm}"."outcome_events"',
        )
        assert row["exists"] is False

        # Read APIs return neutral empty results without provisioning any table.
        rv = await pg_client_spr.get_realized_value(realm, "items", v.id)
        assert rv.value is None
        assert rv.observation_count == 0
        assert await pg_client_spr.list_outcome_events(realm, "items", v.id) == []
        stats = await pg_client_spr.get_value_calibration_stats(realm)
        assert stats.count == 0 and stats.mae is None

        row_after = await pg_client_spr._fetchrow(
            "SELECT to_regclass($1) IS NOT NULL AS exists",
            f'"{realm}"."outcome_events"',
        )
        assert row_after["exists"] is False

        # Attempting to write without enabling/creating raises cleanly and creates no table.
        with pytest.raises(PostGraphError, match="outcome_events"):
            await pg_client_spr.record_outcome_event(realm, "items", v.id, 0.5)

        # Verify zero outcome_events queries during standard graph reads/writes.
        import asyncpg

        raw_conn = await asyncpg.connect(DSN)
        try:
            rec = RecordingConnection(raw_conn)
            scoped = AsyncPostGraph(connection_or_pool=rec, schema_per_realm=True)
            await scoped.add_vertex("items", realm=realm, payload={"name": "Item2"})
            await scoped.get_vertices("items", realm=realm)
            assert not any("outcome_events" in q for q in rec.queries)
        finally:
            await raw_conn.close()
    finally:
        await _cleanup_spr_realm(pg_client_spr, realm)


@requires_pg
@pytest.mark.asyncio
async def test_auto_provision_when_enable_value_learning_true():
    """Clients constructed with enable_value_learning=True auto-provision outcome_events."""
    realm = _val_realm("autoprov")
    client = AsyncPostGraph(dsn=DSN, schema_per_realm=True, enable_value_learning=True)
    try:
        await client.connect()
        await client.create_vertex_table("items", realm=realm, signals=True)
        v = await client.add_vertex("items", realm=realm, payload={"name": "AutoItem"})
        receipt = await client.record_outcome_event(
            realm, "items", v.id, 5, scale="stars5", predicted_value=0.2
        )
        assert receipt.actual_value == pytest.approx(1.0)
        assert receipt.prediction_error == pytest.approx(0.8)
        assert receipt.updated_realized_value.value == pytest.approx(1.0)
    finally:
        await _cleanup_spr_realm(client, realm)
        await client.close()


@requires_pg
@pytest.mark.asyncio
async def test_immutability_ewma_and_hierarchical_smoothing_pg(pg_client_spr):
    """Append-only ledger preserves complete lineage and computes exact EWMA + smoothing."""
    realm = _val_realm("immut")
    try:
        await pg_client_spr.create_vertex_table("venues", realm=realm, signals=True)
        await pg_client_spr.create_outcome_events_table(realm=realm)
        venue = await pg_client_spr.add_vertex("venues", realm=realm, payload={"name": "Ramen_X"})

        t0 = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        hl_sec = 180.0 * 86400.0
        t1 = t0 + timedelta(days=180)
        t2 = t0 + timedelta(days=360)

        r1 = await pg_client_spr.record_outcome_event(
            realm, "venues", venue.id, -0.6,
            predicted_value=0.5, observed_at=t0, half_life_seconds=hl_sec,
        )
        r2 = await pg_client_spr.record_outcome_event(
            realm, "venues", venue.id, 0.4,
            predicted_value=-0.2, observed_at=t1, half_life_seconds=hl_sec,
        )
        r3 = await pg_client_spr.record_outcome_event(
            realm, "venues", venue.id, 0.9,
            predicted_value=0.3, observed_at=t2, half_life_seconds=hl_sec,
        )

        # All 3 rows exist immutably with distinct IDs and preserved original fields.
        assert len({r1.outcome_id, r2.outcome_id, r3.outcome_id}) == 3
        history = await pg_client_spr.get_outcome_history(realm, "venues", venue.id)
        assert len(history) == 3
        # Newest first: r3, r2, r1.
        assert [ev.outcome_id for ev in history] == [r3.outcome_id, r2.outcome_id, r1.outcome_id]
        assert history[2].predicted_value == pytest.approx(0.5)
        assert history[2].actual_value == pytest.approx(-0.6)
        assert history[2].prediction_error == pytest.approx(-1.1)

        # Verify exact EWMA math at t2 (weights: 0.25, 0.5, 1.0).
        expected_base = (0.25 * (-0.6) + 0.5 * 0.4 + 1.0 * 0.9) / 1.75
        rv_base = await pg_client_spr.get_realized_value(
            realm, "venues", venue.id, half_life_seconds=hl_sec, now=t2
        )
        assert rv_base.value is not None
        assert abs(rv_base.value - expected_base) < 1e-6
        assert rv_base.observation_count == 3

        # Add one sparse context observation and verify hierarchical smoothing toward baseline.
        await pg_client_spr.record_outcome_event(
            realm, "venues", venue.id, -0.8,
            predicted_value=expected_base,
            context="date_night",
            observed_at=t2,
            half_life_seconds=hl_sec,
            prior_strength=2.0,
        )
        rv_ctx = await pg_client_spr.get_realized_value(
            realm, "venues", venue.id,
            context="date_night",
            half_life_seconds=hl_sec,
            prior_strength=2.0,
            now=t2,
        )
        expected_smoothed = (1.0 / 3.0) * (-0.8) + (2.0 / 3.0) * expected_base
        assert rv_ctx.raw_context_value == pytest.approx(-0.8, abs=1e-6)
        assert rv_ctx.baseline_value == pytest.approx(expected_base, abs=1e-6)
        assert rv_ctx.value == pytest.approx(expected_smoothed, abs=1e-6)

        # Target's signal channels reflect updated realized value.
        refreshed = await pg_client_spr.get_vertex("venues", realm=realm, vertex_id=venue.id)
        assert refreshed is not None and refreshed.signals is not None
        dn_sig = evaluate_signal_channel(refreshed.signals, "value:date_night", now=t2)
        assert dn_sig.value == pytest.approx(expected_smoothed, abs=1e-4)
    finally:
        await _cleanup_spr_realm(pg_client_spr, realm)


@requires_pg
@pytest.mark.asyncio
async def test_closed_loop_multi_recommender_credit_convergence(pg_client_spr):
    """Reliable Recommender A and Unreliable Recommender B separate and MAE drops monotonically."""
    realm = _val_realm("converge")
    try:
        await pg_client_spr.create_vertex_table("recommenders", realm=realm, signals=True)
        await pg_client_spr.create_vertex_table("items", realm=realm, signals=True)
        await pg_client_spr.create_edge_table(
            "recommends",
            from_vertex_table="recommenders",
            to_vertex_table="items",
            realm=realm,
            signals=True,
        )
        await pg_client_spr.create_outcome_events_table(realm=realm)

        rec_a = await pg_client_spr.add_vertex("recommenders", realm=realm, payload={"name": "RecA"})
        rec_b = await pg_client_spr.add_vertex("recommenders", realm=realm, payload={"name": "RecB"})
        unrelated = await pg_client_spr.add_vertex(
            "recommenders", realm=realm, payload={"name": "Unrelated"}
        )
        # Edge from rec_a to unrelated to verify propagate=False prevents runaway ripple!
        await pg_client_spr.create_edge_table(
            "knows",
            from_vertex_table="recommenders",
            to_vertex_table="recommenders",
            realm=realm,
            signals=True,
        )
        await pg_client_spr.add_edge(
            "knows", realm=realm, from_id=rec_a.id, to_id=unrelated.id, relation_type="knows"
        )

        t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        errors_by_round = []

        for step_idx in range(12):
            now = t0 + timedelta(days=step_idx)
            # Each round: 1 item from RecA (true utility +0.9), 1 item from RecB (true utility -0.8)
            round_errs = []
            for rec, true_val in ((rec_a, 0.9), (rec_b, -0.8)):
                item = await pg_client_spr.add_vertex(
                    "items", realm=realm, payload={"name": f"Item_{step_idx}_{rec.id}"}
                )
                await pg_client_spr.add_edge(
                    "recommends", realm=realm, from_id=rec.id, to_id=item.id, relation_type="recommends"
                )
                # Read recommender's live value_credit to form V_hat.
                rec_v = await pg_client_spr.get_vertex("recommenders", realm=realm, vertex_id=rec.id)
                v_hat = evaluate_signal_channel(rec_v.signals, "value_credit", now=now).value
                receipt = await pg_client_spr.record_outcome_event(
                    realm,
                    "items",
                    item.id,
                    true_val,
                    predicted_value=v_hat,
                    attribution=[
                        AttributionContributor(
                            table="recommenders", id=str(rec.id), role="source", share=1.0
                        )
                    ],
                    backpropagate=True,
                    learning_rate=0.35,
                    observed_at=now,
                )
                assert len(receipt.credit_updates) == 1
                assert -1.0 <= receipt.credit_updates[0].new_value <= 1.0
                round_errs.append(abs(receipt.prediction_error))
            errors_by_round.append(sum(round_errs) / len(round_errs))

        # Monotonically decreasing error across rounds!
        for prev_err, next_err in zip(errors_by_round, errors_by_round[1:]):
            assert next_err < prev_err + 1e-9
        assert errors_by_round[-1] < errors_by_round[0] * 0.25

        # Calibration stats confirm significant early-to-late MAE improvement.
        stats = await pg_client_spr.get_value_calibration_stats(realm)
        assert stats.count == 24
        assert stats.early_mae is not None and stats.late_mae is not None
        assert stats.late_mae < stats.early_mae * 0.4
        assert stats.mae_improvement is not None and stats.mae_improvement > 0.2

        # Recommender A strongly positive, Recommender B strongly negative, Unrelated untouched!
        t_end = t0 + timedelta(days=12)
        va = await pg_client_spr.get_vertex("recommenders", realm=realm, vertex_id=rec_a.id)
        vb = await pg_client_spr.get_vertex("recommenders", realm=realm, vertex_id=rec_b.id)
        vc = await pg_client_spr.get_vertex("recommenders", realm=realm, vertex_id=unrelated.id)
        score_a = evaluate_signal_channel(va.signals, "value_credit", now=t_end).value
        score_b = evaluate_signal_channel(vb.signals, "value_credit", now=t_end).value
        score_c = evaluate_signal_channel(vc.signals, "value_credit", now=t_end).value
        assert 0.65 < score_a <= 1.0
        assert -1.0 <= score_b < -0.60
        assert score_c == pytest.approx(0.0, abs=1e-12)
    finally:
        await _cleanup_spr_realm(pg_client_spr, realm)


@requires_pg
@pytest.mark.asyncio
async def test_boundedness_exclude_ids_spillover_and_multi_tenant_isolation(pg_client_spr):
    """Verify [-1, 1] bounds, exclude_ids hub safety, baseline_spillover, and 0.0% leakage."""
    realm_a = _val_realm("iso_a")
    realm_b = _val_realm("iso_b")
    try:
        for r in (realm_a, realm_b):
            await pg_client_spr.create_vertex_table("nodes", realm=r, signals=True)
            await pg_client_spr.create_outcome_events_table(realm=r)

        # Realm A, Space S1: target + source + shared hub.
        t_s1 = await pg_client_spr.add_vertex("nodes", realm=realm_a, space="s1", payload={"n": "t1"})
        src_s1 = await pg_client_spr.add_vertex("nodes", realm=realm_a, space="s1", payload={"n": "src1"})
        hub_s1 = await pg_client_spr.add_vertex("nodes", realm=realm_a, space="s1", payload={"n": "hub"})
        # Realm A, Space S2: node that must NEVER receive credit from S1 outcomes.
        node_s2 = await pg_client_spr.add_vertex("nodes", realm=realm_a, space="s2", payload={"n": "s2"})
        # Realm B, Space S1: node in another realm.
        node_rb = await pg_client_spr.add_vertex("nodes", realm=realm_b, space="s1", payload={"n": "rb"})

        now = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        # Stress with 20 extreme outcomes to verify boundedness, exclude_ids, spillover, and space isolation.
        for i in range(20):
            receipt = await pg_client_spr.record_outcome_event(
                realm_a,
                "nodes",
                t_s1.id,
                1.0,
                predicted_value=-1.0,
                context="date_night",
                attribution=[
                    AttributionContributor(table="nodes", id=str(src_s1.id), role="source", share=0.5),
                    AttributionContributor(table="nodes", id=str(hub_s1.id), role="neighbor", share=0.3),
                    # Attempt cross-space attribution pointing at S2 node: must be blocked!
                    AttributionContributor(table="nodes", id=str(node_s2.id), role="source", share=0.2),
                ],
                exclude_ids=[str(hub_s1.id)],
                learning_rate=0.5,
                baseline_spillover=0.25,
                space="s1",
                observed_at=now + timedelta(minutes=i),
            )
            assert str(hub_s1.id) in receipt.skipped_contributor_ids
            for cu in receipt.credit_updates:
                assert -1.0 <= cu.new_value <= 1.0
                assert cu.id != str(hub_s1.id)
                assert cu.id != str(node_s2.id)

        t_check = now + timedelta(minutes=30)
        v_src = await pg_client_spr.get_vertex("nodes", realm=realm_a, vertex_id=src_s1.id)
        v_hub = await pg_client_spr.get_vertex("nodes", realm=realm_a, vertex_id=hub_s1.id)
        v_s2 = await pg_client_spr.get_vertex("nodes", realm=realm_a, vertex_id=node_s2.id)
        v_rb = await pg_client_spr.get_vertex("nodes", realm=realm_b, vertex_id=node_rb.id)

        # Source got context credit AND baseline spillover (strictly bounded in [-1, 1]).
        src_ctx = evaluate_signal_channel(v_src.signals, "value_credit:date_night", now=t_check)
        src_base = evaluate_signal_channel(v_src.signals, "value_credit", now=t_check)
        assert 0.9 < src_ctx.value <= 1.0
        assert 0.5 < src_base.value <= 1.0
        assert src_ctx.direct_z > src_base.direct_z > 0.0
        assert src_base.direct_z == pytest.approx(0.25 * src_ctx.direct_z, rel=1e-4)

        # Hub was excluded -> exact 0.0.
        assert evaluate_signal_channel(v_hub.signals, "value_credit:date_night", now=t_check).value == 0.0
        assert evaluate_signal_channel(v_hub.signals, "value_credit", now=t_check).value == 0.0

        # Space S2 and Realm B have 0.0% credit AND ledger leakage!
        assert evaluate_signal_channel(v_s2.signals, "value_credit:date_night", now=t_check).value == 0.0
        assert evaluate_signal_channel(v_rb.signals, "value_credit:date_night", now=t_check).value == 0.0
        assert (await pg_client_spr.get_realized_value(realm_a, "nodes", t_s1.id, space="s2")).value is None
        assert (await pg_client_spr.get_value_calibration_stats(realm_a, space="s2")).count == 0
        assert (await pg_client_spr.get_value_calibration_stats(realm_b, space="s1")).count == 0
    finally:
        await _cleanup_spr_realm(pg_client_spr, realm_a)
        await _cleanup_spr_realm(pg_client_spr, realm_b)


@requires_pg
@pytest.mark.asyncio
async def test_sqlalchemy_and_shared_schema_parity_with_knn_and_neighborhood(
    pg_client, sa_client, sa_client_spr, has_pgvector
):
    """Full parity across AsyncPostGraph (shared) and SQLAlchemyPostGraph (shared + SPR)."""
    if not has_pgvector:
        pytest.skip("pgvector extension not available")

    realm_async = _val_realm("ash")
    realm_sa = _val_realm("sash")
    realm_sa_spr = _val_realm("saspr")

    async def _exercise_client(client, realm: str):
        await client.create_vertex_table("places", realm=realm, vector_dim=4, signals=True)
        await client.create_edge_table(
            "near", from_vertex_table="places", to_vertex_table="places", realm=realm, signals=True
        )
        await client.create_outcome_events_table(realm=realm)

        p1 = await client.add_vertex(
            "places", realm=realm, payload={"name": "Ramen1"}, embedding=[1.0, 0.0, 0.0, 0.0]
        )
        p2 = await client.add_vertex(
            "places", realm=realm, payload={"name": "Ramen2"}, embedding=[0.95, 0.31, 0.0, 0.0]
        )
        p3 = await client.add_vertex(
            "places", realm=realm, payload={"name": "Steakhouse"}, embedding=[0.0, 0.0, 1.0, 0.0]
        )
        p4_unseen = await client.add_vertex(
            "places", realm=realm, payload={"name": "Ramen3_Unseen"}, embedding=[0.99, 0.14, 0.0, 0.0]
        )
        await client.add_edge("near", realm=realm, from_id=p1.id, to_id=p2.id, relation_type="similar")

        now = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)
        r1 = await client.record_outcome_event(
            realm,
            "places",
            p1.id,
            0.9,
            predicted_value=0.1,
            attribution=[AttributionContributor(table="places", id=str(p2.id), role="neighbor", share=1.0)],
            observed_at=now,
        )
        await client.record_outcome_event(
            realm, "places", p3.id, -0.7, predicted_value=0.2, observed_at=now
        )
        assert r1.prediction_error == pytest.approx(0.8)

        # Batch realized values.
        batch = await client.get_realized_values_batch(
            realm, "places", [p1.id, p3.id, p4_unseen.id], now=now
        )
        assert batch[str(p1.id)].value == pytest.approx(0.9)
        assert batch[str(p3.id)].value == pytest.approx(-0.7)
        assert batch[str(p4_unseen.id)].value is None

        # Signal neighborhood fetch.
        nbrs = await client.get_signal_neighborhood(
            "places",
            realm,
            p1.id,
            policy=RipplePolicy(max_hops=1, direction="both", edge_tables=("near",), hop_decay=0.5),
            now=now,
        )
        assert len(nbrs) == 1
        assert str(nbrs[0][0].id) == str(p2.id)
        assert nbrs[0][1] == pytest.approx(0.5)
        assert evaluate_signal_channel(nbrs[0][0].signals, "value_credit", now=now).value > 0.2

        # pgvector kNN over ONLY previously realized items (excludes p4_unseen and p2 which have no outcomes!).
        knn = await client.search_similar_with_realized_value(
            "places",
            realm,
            [0.99, 0.14, 0.0, 0.0],
            top_k=5,
            exclude_target_ids=[p4_unseen.id],
            now=now,
        )
        assert [str(v.id) for v, _, _ in knn] == [str(p1.id), str(p3.id)]
        assert knn[0][2].value == pytest.approx(0.9)
        assert knn[1][2].value == pytest.approx(-0.7)
        assert knn[0][1] < knn[1][1]

        # Calibration stats.
        stats = await client.get_value_calibration_stats(realm, now=now)
        assert stats.count == 2
        assert stats.mae == pytest.approx((0.8 + 0.9) / 2.0, abs=1e-9)

        # Transaction rollback atomicity: rolled-back outcome leaves ledger and credit clean.
        try:
            async with client.transaction(user_id="tester") as tx:
                await tx.record_outcome_event(
                    realm,
                    "places",
                    p4_unseen.id,
                    -1.0,
                    predicted_value=0.0,
                    attribution=[
                        AttributionContributor(table="places", id=str(p3.id), role="source", share=1.0)
                    ],
                    observed_at=now,
                )
                raise RuntimeError("force rollback")
        except RuntimeError:
            pass
        assert (await client.get_realized_value(realm, "places", p4_unseen.id, now=now)).value is None
        p3_after = await client.get_vertex("places", realm=realm, vertex_id=p3.id)
        assert evaluate_signal_channel(p3_after.signals, "value_credit", now=now).value == 0.0

    try:
        assert isinstance(sa_client, SQLAlchemyPostGraph)
        assert sa_client.enable_value_learning is False
        await _exercise_client(pg_client, realm_async)
        await _exercise_client(sa_client, realm_sa)
        await _exercise_client(sa_client_spr, realm_sa_spr)
    finally:
        await _cleanup_shared_realm(pg_client, realm_async)
        await _cleanup_shared_realm(pg_client, realm_sa)
        try:
            await sa_client_spr.delete_realm(realm_sa_spr)
        except Exception:
            pass
        try:
            from sqlalchemy import text

            async with sa_client_spr.engine_or_connection.begin() as conn:
                await conn.execute(text(f'DROP SCHEMA IF EXISTS "{realm_sa_spr}" CASCADE'))
        except Exception:
            pass
