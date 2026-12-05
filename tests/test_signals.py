"""Comprehensive unit and live-PostgreSQL tests for the Signals primitive.

Exercises both AsyncPostGraph and SQLAlchemyPostGraph with full parity:
- Continuous-time exponential decay & squash functions (tanh, softsign, clamp)
- Backward compatibility for non-signal tables & Vertex/Edge models
- Entity property diffusion ("User1 is green -> User2 is somewhat green")
- Topology-change propagation (propagate_across_edge, add_edge(propagate_signals=True))
- Recommender edge-to-edge ripples, materialize_edges, and query-time edge inference
- Space isolation (default scope="space") vs cross-space (scope="realm")
- Cycle safety, zero self-echo, "max" vs "sum" path aggregation
- Edge signal weights, negative sign inversion, degree damping, embeddings, metric_fn
- Hybrid SignalSpec resolution (explicit > client registry > DB persistence)
- Atomic concurrent emits, transaction rollback, schema_per_realm, and on_wire_bytes
"""

import asyncio
import math
import uuid
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

from post_graph import (
    AsyncPostGraph,
    Edge,
    PostGraphError,
    RipplePolicy,
    SignalSpec,
    Vertex,
    apply_squash,
    decay_latent,
    evaluate_signal_channel,
    inverse_squash,
)
from post_graph._signals_engine import compile_named_to_asyncpg


@pytest_asyncio.fixture(params=["asyncpg", "sqlalchemy"])
async def both_clients(request, pg_client, sa_client):
    """Run every live-Postgres test against both AsyncPostGraph and SQLAlchemyPostGraph."""
    if request.param == "asyncpg":
        return pg_client
    return sa_client


# ===========================================================================
# 1. Pure unit tests (no database needed)
# ===========================================================================


class TestSignalMathUnit:
    def test_squash_bounds_symmetry_and_inverses(self):
        for fn in ("tanh", "softsign", "clamp"):
            assert apply_squash(0.0, fn) == 0.0
            for z in (0.1, 0.5, 1.0, 2.5, 10.0, 100.0):
                pos = apply_squash(z, fn)
                neg = apply_squash(-z, fn)
                assert -1.0 <= neg < 0.0 < pos <= 1.0
                assert pos == pytest.approx(-neg, abs=1e-12)
            for target in (-0.95, -0.5, 0.0, 0.4, 0.9):
                z_inv = inverse_squash(target, fn)
                assert apply_squash(z_inv, fn) == pytest.approx(target, abs=1e-6)
            # Endpoints remain finite.
            assert math.isfinite(inverse_squash(1.0, fn))
            assert math.isfinite(inverse_squash(-1.0, fn))
            assert apply_squash(inverse_squash(1.0, fn), fn) == pytest.approx(1.0, abs=1e-5)

        with pytest.raises(ValueError):
            inverse_squash(1.5, "tanh")
        with pytest.raises(ValueError):
            apply_squash(0.5, "unknown")

    def test_continuous_time_half_life_decay(self):
        t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        assert decay_latent(2.0, t0, t0, 3600.0) == pytest.approx(2.0)
        assert decay_latent(2.0, t0, t0 + timedelta(seconds=3600), 3600.0) == pytest.approx(1.0)
        assert decay_latent(2.0, t0, t0 + timedelta(seconds=7200), 3600.0) == pytest.approx(0.5)
        # Huge elapsed time decays cleanly to 0 without underflow.
        assert decay_latent(2.0, t0, t0 + timedelta(days=36500), 1.0) == 0.0
        # No half-life means no decay.
        assert decay_latent(2.0, t0, t0 + timedelta(days=365), None) == pytest.approx(2.0)

    def test_evaluate_signal_channel_separates_direct_and_propagated(self):
        t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        raw = {
            "green": {
                "direct_z": 1.0,
                "propagated_z": 0.5,
                "updated_at": t0.isoformat(),
                "half_life_seconds": 100.0,
                "squash": "tanh",
            }
        }
        r0 = evaluate_signal_channel(raw, "green", now=t0)
        assert r0.direct_z == pytest.approx(1.0)
        assert r0.propagated_z == pytest.approx(0.5)
        assert r0.value == pytest.approx(math.tanh(1.5))
        assert r0.direct == pytest.approx(math.tanh(1.0))
        assert r0.propagated == pytest.approx(math.tanh(0.5))

        r1 = evaluate_signal_channel(raw, "green", now=t0 + timedelta(seconds=100))
        assert r1.direct_z == pytest.approx(0.5)
        assert r1.propagated_z == pytest.approx(0.25)
        assert r1.value == pytest.approx(math.tanh(0.75))

        missing = evaluate_signal_channel(raw, "blue", now=t0)
        assert missing.value == 0.0
        assert missing.direct_z == 0.0
        assert missing.propagated_z == 0.0

    def test_policy_and_spec_serialization_and_validation(self):
        pol = RipplePolicy(
            max_hops=3,
            max_targets=100,
            min_magnitude=0.05,
            hop_decay=0.7,
            edge_signal="trust",
            degree_damping=True,
            allow_sign_inversion=False,
            path_aggregation="sum",
            direction="out",
            scope="realm",
            edge_tables=("follows",),
            bridge_edge_tables=("similar",),
            materialize_edges=True,
        )
        spec = SignalSpec(
            name="green",
            half_life_seconds=86400.0,
            squash="softsign",
            policy=pol,
            description="Soft green property",
        )
        restored = SignalSpec.from_dict(spec.to_dict())
        assert restored == spec
        assert restored.policy.scope == "realm"

        with pytest.raises(ValueError):
            RipplePolicy(scope="global")
        with pytest.raises(ValueError):
            RipplePolicy(hop_decay=0.0)
        with pytest.raises(ValueError):
            RipplePolicy(path_aggregation="avg")
        with pytest.raises(ValueError):
            SignalSpec(name="x", half_life_seconds=-10.0)

    def test_compile_named_to_asyncpg_ignores_literals_and_casts(self):
        sql = (
            "SELECT 'time:12:30:00', CAST(:a AS text), x::jsonb, :b, :a "
            'FROM "tbl:x" WHERE col = :b'
        )
        compiled, args = compile_named_to_asyncpg(sql, {"a": "hello", "b": 42})
        assert "'time:12:30:00'" in compiled
        assert "x::jsonb" in compiled
        assert '"tbl:x"' in compiled
        assert compiled.count("$1") == 2
        assert compiled.count("$2") == 2
        assert args == ["hello", 42]

    def test_model_to_dict_backward_compatibility(self):
        v_plain = Vertex(realm="r", id="1", table_name="users")
        assert v_plain.signals is None
        assert "signals" not in v_plain.to_dict()
        assert v_plain.signal_value("green") == 0.0

        v_sig = Vertex(realm="r", id="2", table_name="users", signals={})
        assert "signals" in v_sig.to_dict()
        assert v_sig.to_dict()["signals"] == {}

        e_plain = Edge(realm="r", id="1", from_id="1", to_id="2", relation_type="rel")
        assert e_plain.signals is None
        assert "signals" not in e_plain.to_dict()

        e_sig = Edge(realm="r", id="2", from_id="1", to_id="2", relation_type="rel", signals={})
        assert "signals" in e_sig.to_dict()


# ===========================================================================
# 2. Live PostgreSQL tests (AsyncPostGraph + SQLAlchemyPostGraph parity)
# ===========================================================================


class TestSignalsBackwardCompatibility:
    @pytest.mark.asyncio
    async def test_opt_in_default_and_upgrade_existing_table(self, both_clients, clean_realm):
        client = both_clients
        realm = clean_realm
        vt = f"sig_bc_{uuid.uuid4().hex[:8]}"

        # Default create_vertex_table has signals=False: zero schema change.
        await client.create_vertex_table(vt, realm=realm, audited=False, history=False)
        v = await client.add_vertex(vt, realm=realm, payload={"name": "legacy"})
        loaded = await client.get_vertex(vt, realm, v.id)
        assert loaded is not None
        assert loaded.signals is None
        assert "signals" not in loaded.to_dict()

        with pytest.raises(PostGraphError, match="signals"):
            await client.emit_vertex_signal(vt, realm, v.id, "green", 1.0)

        # Idempotently opt in on the existing table without losing data.
        await client.create_vertex_table(
            vt, realm=realm, audited=False, history=False, signals=True
        )
        upgraded = await client.get_vertex(vt, realm, v.id)
        assert upgraded is not None
        assert upgraded.payload == {"name": "legacy"}
        assert upgraded.signals == {}
        assert "signals" in upgraded.to_dict()

        # include_signals=False skips projecting the column.
        no_sig = await client.get_vertex(vt, realm, v.id, include_signals=False)
        assert no_sig is not None
        assert no_sig.signals is None


class TestEntityPropertyDiffusion:
    """User1 is green + User1/User2 are similar => User2 becomes somewhat green."""

    @pytest.mark.asyncio
    async def test_green_property_ripples_and_combines(self, both_clients, clean_realm):
        client = both_clients
        realm = clean_realm
        u_tbl = f"u_prop_{uuid.uuid4().hex[:8]}"
        sim_tbl = f"sim_prop_{uuid.uuid4().hex[:8]}"

        await client.create_vertex_table(u_tbl, realm=realm, audited=False, history=False, signals=True)
        await client.create_edge_table(
            sim_tbl,
            from_vertex_table=u_tbl,
            to_vertex_table=u_tbl,
            realm=realm,
            audited=False,
            history=False,
            signals=True,
        )

        u1 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User1"})
        u2 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User2"})
        u3 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User3"})
        u4 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User4"})

        # User1 --(0.8)--> User2 --(0.5)--> User3, and User4 --(0.5)--> User2
        await client.add_edge(sim_tbl, realm=realm, from_id=u1.id, to_id=u2.id, relation_type="similar", payload={"sim": 0.8})
        await client.add_edge(sim_tbl, realm=realm, from_id=u2.id, to_id=u3.id, relation_type="similar", payload={"sim": 0.5})
        await client.add_edge(sim_tbl, realm=realm, from_id=u4.id, to_id=u2.id, relation_type="similar", payload={"sim": 0.5})

        policy = RipplePolicy(max_hops=2, hop_decay=0.8, weight_key="sim", edge_tables=(sim_tbl,))
        t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

        receipt = await client.emit_vertex_signal(
            u_tbl, realm, u1.id, "green", 1.0, policy=policy, now=t0
        )
        # With direction="both", User2 (hop 1), User3 (hop 2), and User4 (hop 2) are all reached.
        assert receipt.nodes_updated == 3
        assert receipt.max_hop_reached == 2
        assert receipt.origin_reading.direct_z == pytest.approx(1.0)
        assert receipt.origin_reading.propagated_z == pytest.approx(0.0)

        v1 = await client.get_vertex(u_tbl, realm, u1.id)
        v2 = await client.get_vertex(u_tbl, realm, u2.id)
        v3 = await client.get_vertex(u_tbl, realm, u3.id)

        # User1 is directly green with zero self-echo.
        b1 = v1.signal_breakdown("green", now=t0)
        assert b1.direct_z == pytest.approx(1.0)
        assert b1.propagated_z == pytest.approx(0.0)

        # User2 inherited greenness: 1.0 * (0.8 * 0.8) = 0.64.
        b2 = v2.signal_breakdown("green", now=t0)
        assert b2.direct_z == pytest.approx(0.0)
        assert b2.propagated_z == pytest.approx(0.64)
        assert 0.0 < b2.value < b1.value

        # User3 is 2 hops away: 0.64 * (0.8 * 0.5) = 0.256.
        b3 = v3.signal_breakdown("green", now=t0)
        assert b3.direct_z == pytest.approx(0.0)
        assert b3.propagated_z == pytest.approx(0.256)
        assert 0.0 < b3.value < b2.value

        # Negative counter-evidence from User4 ("not green" = -1.0) reduces User2's greenness.
        await client.emit_vertex_signal(
            u_tbl, realm, u4.id, "green", -1.0, policy=policy, now=t0
        )
        v2_after = await client.get_vertex(u_tbl, realm, u2.id)
        b2_after = v2_after.signal_breakdown("green", now=t0)
        # 0.64 + (-1.0 * 0.8 * 0.5) = 0.24
        assert b2_after.propagated_z == pytest.approx(0.24)
        assert b2_after.value < b2.value

    @pytest.mark.asyncio
    async def test_topology_change_and_query_time_vertex_inference(self, both_clients, clean_realm):
        client = both_clients
        realm = clean_realm
        u_tbl = f"u_topo_{uuid.uuid4().hex[:8]}"
        sim_tbl = f"sim_topo_{uuid.uuid4().hex[:8]}"

        await client.create_vertex_table(u_tbl, realm=realm, audited=False, history=False, signals=True)
        await client.create_edge_table(
            sim_tbl,
            from_vertex_table=u_tbl,
            to_vertex_table=u_tbl,
            realm=realm,
            audited=False,
            history=False,
        )

        u1 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User1"})
        u2 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User2"})
        u3 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User3"})

        policy = RipplePolicy(max_hops=2, hop_decay=0.8, weight_key="sim", edge_tables=(sim_tbl,))
        t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

        # User1 is ALREADY green and active BEFORE connecting to User2 or User3.
        await client.emit_vertex_signal(u_tbl, realm, u1.id, "green", 1.0, policy=policy, now=t0)
        await client.emit_vertex_signal(u_tbl, realm, u1.id, "active", 0.5, policy=policy, now=t0)

        # Connect User1 -> User2 with opt-in propagate_signals=True.
        await client.add_edge(
            sim_tbl,
            realm=realm,
            from_id=u1.id,
            to_id=u2.id,
            relation_type="similar",
            payload={"sim": 0.75},
            propagate_signals=True,
            signal_policy=policy,
        )
        v2 = await client.get_vertex(u_tbl, realm, u2.id)
        assert v2.signal_breakdown("green").propagated_z == pytest.approx(0.6)
        assert v2.signal_breakdown("active").propagated_z == pytest.approx(0.3)

        # Connect User1 -> User3 WITHOUT write-time propagation: query-time inference still sees it!
        e13 = await client.add_edge(
            sim_tbl,
            realm=realm,
            from_id=u1.id,
            to_id=u3.id,
            relation_type="similar",
            payload={"sim": 0.5},
        )
        v3 = await client.get_vertex(u_tbl, realm, u3.id)
        assert v3.signal_value("green") == 0.0

        inf_green = await client.infer_vertex_signal(
            u_tbl, realm, u3.id, "green", policy=policy, now=t0
        )
        assert inf_green.direct_z == 0.0
        assert inf_green.inferred_z == pytest.approx(0.4)
        assert inf_green.value == pytest.approx(math.tanh(0.4))
        assert inf_green.contributors == 1

        all_inf = await client.infer_vertex_signals(u_tbl, realm, u3.id, policy=policy, now=t0)
        assert set(all_inf.keys()) == {"green", "active"}
        assert all_inf["active"].inferred_z == pytest.approx(0.2)

        # Explicit propagate_across_edge pushes the properties into User3's stored signals.
        receipts = await client.propagate_across_edge(
            sim_tbl, realm, e13.id, policy=policy, now=t0
        )
        assert len(receipts) == 2
        v3_after = await client.get_vertex(u_tbl, realm, u3.id)
        assert v3_after.signal_breakdown("green", now=t0).propagated_z == pytest.approx(0.4)


class TestTemporalDecayRetractionAndRanking:
    @pytest.mark.asyncio
    async def test_decay_retraction_and_sql_ranking(self, both_clients, clean_realm):
        client = both_clients
        realm = clean_realm
        vt = f"v_dec_{uuid.uuid4().hex[:8]}"
        et = f"e_dec_{uuid.uuid4().hex[:8]}"

        await client.create_vertex_table(vt, realm=realm, audited=False, history=False, signals=True)
        await client.create_edge_table(
            et, from_vertex_table=vt, to_vertex_table=vt, realm=realm, audited=False, history=False
        )

        a = await client.add_vertex(vt, realm=realm, payload={"name": "A"})
        b = await client.add_vertex(vt, realm=realm, payload={"name": "B"})
        c = await client.add_vertex(vt, realm=realm, payload={"name": "C"})
        await client.add_edge(et, realm=realm, from_id=a.id, to_id=b.id, relation_type="link")

        spec = SignalSpec(
            name="heat",
            half_life_seconds=3600.0,
            squash="tanh",
            policy=RipplePolicy(max_hops=1, hop_decay=0.5, edge_tables=(et,)),
        )
        t0 = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(seconds=3600)  # 1 half-life later

        # A emits +2.0 at t0 (decays to 1.0 by t1). C emits +1.5 at t1 (fresh!).
        await client.emit_vertex_signal(vt, realm, a.id, "heat", 2.0, spec=spec, now=t0)
        await client.emit_vertex_signal(vt, realm, c.id, "heat", 1.5, spec=spec, now=t1)

        # At t1, C (1.5) must outrank A (decayed 1.0) and B (decayed 0.5).
        top = await client.get_top_vertices_by_signal(vt, realm, "heat", limit=5, now=t1)
        assert [v.id for v, _ in top] == [c.id, a.id, b.id]
        for v, sql_score in top:
            assert sql_score == pytest.approx(v.signal_value("heat", now=t1), abs=1e-9)

        # Second additive pulse on A at t1 decays old 2.0 -> 1.0 then adds +0.5 => 1.5.
        r_add = await client.emit_vertex_signal(vt, realm, a.id, "heat", 0.5, spec=spec, now=t1)
        assert r_add.origin_reading.direct_z == pytest.approx(1.5)

        # Clear A's signal at t1: exact negative delta (-1.5) cancels A and ripples -0.75 to B!
        r_clear = await client.clear_vertex_signal(vt, realm, a.id, "heat", spec=spec, now=t1)
        assert r_clear.delta_z == pytest.approx(-1.5)
        assert r_clear.origin_reading.direct_z == pytest.approx(0.0, abs=1e-9)

        b_after = await client.get_vertex(vt, realm, b.id)
        # B had 1.0 at t0 -> 0.5 at t1, +0.25 from A's second emit = 0.75, then -0.75 on clear = 0.0!
        assert b_after.signal_breakdown("heat", now=t1).propagated_z == pytest.approx(0.0, abs=1e-9)


class TestCyclesAggregationAndMetrics:
    @pytest.mark.asyncio
    async def test_cycles_max_vs_sum_and_sign_inversion(self, both_clients, clean_realm):
        client = both_clients
        realm = clean_realm
        vt = f"v_cyc_{uuid.uuid4().hex[:8]}"
        et = f"e_cyc_{uuid.uuid4().hex[:8]}"

        await client.create_vertex_table(vt, realm=realm, audited=False, history=False, signals=True)
        await client.create_edge_table(
            et,
            from_vertex_table=vt,
            to_vertex_table=vt,
            realm=realm,
            audited=False,
            history=False,
            signals=True,
        )

        # Diamond with cycle back to origin: A -> B -> D, A -> C -> D, D -> A
        a = await client.add_vertex(vt, realm=realm, payload={"n": "A"})
        b = await client.add_vertex(vt, realm=realm, payload={"n": "B"})
        c = await client.add_vertex(vt, realm=realm, payload={"n": "C"})
        d = await client.add_vertex(vt, realm=realm, payload={"n": "D"})

        await client.add_edge(et, realm=realm, from_id=a.id, to_id=b.id, relation_type="r", payload={"w": 0.8})
        await client.add_edge(et, realm=realm, from_id=a.id, to_id=c.id, relation_type="r", payload={"w": 0.6})
        await client.add_edge(et, realm=realm, from_id=b.id, to_id=d.id, relation_type="r", payload={"w": 0.5})
        await client.add_edge(et, realm=realm, from_id=c.id, to_id=d.id, relation_type="r", payload={"w": 0.5})
        await client.add_edge(et, realm=realm, from_id=d.id, to_id=a.id, relation_type="r", payload={"w": 1.0})

        # "max" (default): D gets max(0.8*0.5, 0.6*0.5) * hop_decay^2 = 0.4 * 1.0 = 0.4, A gets 0 self-echo.
        pol_max = RipplePolicy(
            max_hops=3, hop_decay=1.0, weight_key="w", direction="out", path_aggregation="max", edge_tables=(et,)
        )
        await client.emit_vertex_signal(vt, realm, a.id, "s_max", 1.0, policy=pol_max)
        va = await client.get_vertex(vt, realm, a.id)
        vd = await client.get_vertex(vt, realm, d.id)
        assert va.signal_breakdown("s_max").propagated_z == pytest.approx(0.0)
        assert vd.signal_breakdown("s_max").propagated_z == pytest.approx(0.4)

        # "sum": D gets (0.8*0.5) + (0.6*0.5) = 0.7; A still gets 0 self-echo!
        pol_sum = RipplePolicy(
            max_hops=3, hop_decay=1.0, weight_key="w", direction="out", path_aggregation="sum", edge_tables=(et,)
        )
        await client.emit_vertex_signal(vt, realm, a.id, "s_sum", 1.0, policy=pol_sum)
        va2 = await client.get_vertex(vt, realm, a.id)
        vd2 = await client.get_vertex(vt, realm, d.id)
        assert va2.signal_breakdown("s_sum").propagated_z == pytest.approx(0.0)
        assert vd2.signal_breakdown("s_sum").propagated_z == pytest.approx(0.7)

        # Edge-signal affinity + negative sign inversion + custom metric_fn.
        e_neg = await client.add_edge(et, realm=realm, from_id=a.id, to_id=c.id, relation_type="trust")
        await client.emit_edge_signal(et, realm, e_neg.id, "trust", -1.0, propagate=False)
        trust_val = (await client.get_edge(et, realm, e_neg.id)).signal_value("trust")
        assert trust_val < 0.0

        pol_inv = RipplePolicy(
            max_hops=1, hop_decay=1.0, edge_signal="trust", allow_sign_inversion=True, direction="out", edge_tables=(et,)
        )
        await client.emit_vertex_signal(vt, realm, a.id, "taste", 1.0, policy=pol_inv)
        vc = await client.get_vertex(vt, realm, c.id)
        assert vc.signal_breakdown("taste").propagated_z == pytest.approx(trust_val)

        pol_no_inv = RipplePolicy(
            max_hops=1, hop_decay=1.0, edge_signal="trust", allow_sign_inversion=False, direction="out", edge_tables=(et,)
        )
        await client.emit_vertex_signal(vt, realm, a.id, "taste_blocked", 1.0, policy=pol_no_inv)
        vc_blk = await client.get_vertex(vt, realm, c.id)
        assert vc_blk.signal_breakdown("taste_blocked").propagated_z == pytest.approx(0.0)

        # Custom metric_fn override.
        pol_custom = RipplePolicy(
            max_hops=1,
            direction="out",
            edge_tables=(et,),
            metric_fn=lambda src, edge, dst, hop: 0.25 if dst.payload.get("n") == "B" else 0.0,
        )
        await client.emit_vertex_signal(vt, realm, a.id, "custom_sig", 2.0, policy=pol_custom)
        vb_c = await client.get_vertex(vt, realm, b.id)
        assert vb_c.signal_breakdown("custom_sig").propagated_z == pytest.approx(0.5)

        # Degree damping and max_targets truncation.
        pol_damp = RipplePolicy(
            max_hops=1,
            max_targets=1,
            hop_decay=1.0,
            degree_damping=True,
            direction="out",
            edge_tables=(et,),
        )
        r_damp = await client.emit_vertex_signal(vt, realm, a.id, "damped", 1.0, policy=pol_damp)
        assert r_damp.nodes_updated == 1
        assert r_damp.truncated is True
        # A has 3 outgoing edges (a->b, a->c, a->c trust), so 1 / sqrt(3) damping applies.
        vb_d = await client.get_vertex(vt, realm, b.id)
        vc_d = await client.get_vertex(vt, realm, c.id)
        updated_vals = [
            v.signal_breakdown("damped").propagated_z
            for v in (vb_d, vc_d)
            if v.signal_breakdown("damped").propagated_z > 0.0
        ]
        assert len(updated_vals) == 1
        assert updated_vals[0] == pytest.approx(1.0 / math.sqrt(3.0))


class TestMovieRecommenderEdgeSignals:
    """User1 -> Movie1 (+1) ripples to User2 -> Movie1 via User1 <-> User2 similarity."""

    @pytest.mark.asyncio
    async def test_edge_to_edge_ripple_materialize_and_inference(self, both_clients, clean_realm):
        client = both_clients
        realm = clean_realm
        u_tbl = f"rec_u_{uuid.uuid4().hex[:8]}"
        m_tbl = f"rec_m_{uuid.uuid4().hex[:8]}"
        usim_tbl = f"rec_usim_{uuid.uuid4().hex[:8]}"
        umov_tbl = f"rec_umov_{uuid.uuid4().hex[:8]}"

        await client.create_vertex_table(u_tbl, realm=realm, audited=False, history=False)
        await client.create_vertex_table(m_tbl, realm=realm, audited=False, history=False)
        await client.create_edge_table(
            usim_tbl, from_vertex_table=u_tbl, to_vertex_table=u_tbl, realm=realm, audited=False, history=False
        )
        await client.create_edge_table(
            umov_tbl,
            from_vertex_table=u_tbl,
            to_vertex_table=m_tbl,
            realm=realm,
            audited=False,
            history=False,
            signals=True,
        )

        u1 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User1"})
        u2 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User2"})
        u3 = await client.add_vertex(u_tbl, realm=realm, payload={"name": "User3"})
        m1 = await client.add_vertex(m_tbl, realm=realm, payload={"title": "Movie1"})
        m2 = await client.add_vertex(m_tbl, realm=realm, payload={"title": "Movie2"})

        # User1 <-> User2 (sim=0.9), User2 <-> User3 (sim=0.5)
        await client.add_edge(usim_tbl, realm=realm, from_id=u1.id, to_id=u2.id, relation_type="similar", payload={"sim": 0.9})
        await client.add_edge(usim_tbl, realm=realm, from_id=u2.id, to_id=u3.id, relation_type="similar", payload={"sim": 0.5})

        # Existing edges: User1 -> Movie1, User1 -> Movie2, User2 -> Movie1
        e_u1_m1 = await client.add_edge(umov_tbl, realm=realm, from_id=u1.id, to_id=m1.id, relation_type="rated")
        e_u1_m2 = await client.add_edge(umov_tbl, realm=realm, from_id=u1.id, to_id=m2.id, relation_type="rated")
        e_u2_m1 = await client.add_edge(umov_tbl, realm=realm, from_id=u2.id, to_id=m1.id, relation_type="rated")

        # 1. Non-materializing ripple: updates existing User2 -> Movie1, does NOT create User3 -> Movie1.
        pol = RipplePolicy(
            max_hops=2,
            hop_decay=0.8,
            weight_key="sim",
            bridge_edge_tables=(usim_tbl,),
            materialize_edges=False,
        )
        receipt = await client.emit_edge_signal(umov_tbl, realm, e_u1_m1.id, "like", 1.0, policy=pol)
        assert receipt.edges_updated == 1
        assert receipt.edges_materialized == 0

        loaded_u2_m1 = await client.get_edge(umov_tbl, realm, e_u2_m1.id)
        assert loaded_u2_m1.signal_breakdown("like").direct_z == pytest.approx(0.0)
        assert loaded_u2_m1.signal_breakdown("like").propagated_z == pytest.approx(0.72)

        # 2. Query-time inferred edge signal for non-existent User3 -> Movie1!
        inf_u3_m1 = await client.infer_edge_signal(
            umov_tbl, realm, u3.id, m1.id, "like", policy=pol
        )
        assert inf_u3_m1.edge_exists is False
        assert inf_u3_m1.direct_z == 0.0
        # 2 hops: (0.8 * 0.5) * (0.8 * 0.9) = 0.288
        assert inf_u3_m1.inferred_z == pytest.approx(0.288)
        assert inf_u3_m1.value == pytest.approx(math.tanh(0.288))
        assert inf_u3_m1.contributors == 1

        # 3. User1 also likes Movie2 (+0.5) with materialize_edges=False -> recommend movies for User2!
        await client.emit_edge_signal(umov_tbl, realm, e_u1_m2.id, "like", 0.5, policy=pol)
        recs = await client.infer_edge_signals_for_vertex(
            umov_tbl, realm, u2.id, "like", exclude_existing=True, policy=pol
        )
        # User2 already has edge to Movie1, so only Movie2 is recommended.
        assert len(recs) == 1
        assert recs[0].to_id == m2.id
        assert recs[0].inferred_z == pytest.approx(0.5 * 0.8 * 0.9)

        # 4. Opt-in materialize_edges=True creates missing User3 -> Movie1 edge on emit.
        pol_mat = RipplePolicy(
            max_hops=2,
            hop_decay=0.8,
            weight_key="sim",
            bridge_edge_tables=(usim_tbl,),
            materialize_edges=True,
        )
        r_mat = await client.emit_edge_signal(umov_tbl, realm, e_u1_m1.id, "watch", 1.0, policy=pol_mat)
        assert r_mat.edges_updated == 1
        assert r_mat.edges_materialized == 1
        all_edges = await client.get_edges(umov_tbl, realm)
        u3_m1_edges = [e for e in all_edges if e.from_id == u3.id and e.to_id == m1.id]
        assert len(u3_m1_edges) == 1
        assert u3_m1_edges[0].signal_breakdown("watch").propagated_z == pytest.approx(0.288)

        # 5. Top edges by signal SQL ranking.
        top_edges = await client.get_top_edges_by_signal(umov_tbl, realm, "like", limit=5)
        assert top_edges[0][0].id == e_u1_m1.id


class TestSpaceIsolationAndSpecs:
    @pytest.mark.asyncio
    async def test_space_boundary_default_vs_realm_scope(self, both_clients, clean_realm):
        client = both_clients
        realm = clean_realm
        vt = f"v_sp_{uuid.uuid4().hex[:8]}"
        et = f"e_sp_{uuid.uuid4().hex[:8]}"

        await client.create_vertex_table(vt, realm=realm, audited=False, history=False, signals=True)
        await client.create_edge_table(
            et, from_vertex_table=vt, to_vertex_table=vt, realm=realm, audited=False, history=False
        )

        v_a1 = await client.add_vertex(vt, realm=realm, space="space_a", payload={"name": "A1"})
        v_a2 = await client.add_vertex(vt, realm=realm, space="space_a", payload={"name": "A2"})
        v_b1 = await client.add_vertex(vt, realm=realm, space="space_b", payload={"name": "B1"})

        # Edge within space_a, plus cross-space edge stored in space_a pointing to space_b vertex.
        await client.add_edge(et, realm=realm, space="space_a", from_id=v_a1.id, to_id=v_a2.id, relation_type="rel")
        await client.add_edge(et, realm=realm, space="space_a", from_id=v_a1.id, to_id=v_b1.id, relation_type="rel")

        # Default scope="space": ripples ONLY to v_a2 (space_a), NEVER leaks into v_b1 (space_b).
        pol_space = RipplePolicy(max_hops=2, hop_decay=0.5, edge_tables=(et,))
        assert pol_space.scope == "space"
        await client.emit_vertex_signal(vt, realm, v_a1.id, "green", 1.0, policy=pol_space)

        a2 = await client.get_vertex(vt, realm, v_a2.id)
        b1 = await client.get_vertex(vt, realm, v_b1.id)
        assert a2.signal_breakdown("green").propagated_z == pytest.approx(0.5)
        assert b1.signal_breakdown("green").propagated_z == pytest.approx(0.0)

        # Inference also respects space isolation by default.
        inf_b1_space = await client.infer_vertex_signal(vt, realm, v_b1.id, "green", policy=pol_space)
        assert inf_b1_space.inferred_z == pytest.approx(0.0)

        # Explicit scope="realm" spans across spaces.
        pol_realm = RipplePolicy(max_hops=2, hop_decay=0.5, scope="realm", edge_tables=(et,))
        await client.emit_vertex_signal(vt, realm, v_a1.id, "cross", 1.0, policy=pol_realm)
        b1_cross = await client.get_vertex(vt, realm, v_b1.id)
        assert b1_cross.signal_breakdown("cross").propagated_z == pytest.approx(0.5)

        inf_b1_realm = await client.infer_vertex_signal(vt, realm, v_b1.id, "green", policy=pol_realm)
        assert inf_b1_realm.inferred_z == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_hybrid_signal_spec_persistence_and_precedence(self, both_clients, clean_realm):
        client = both_clients
        realm = clean_realm
        vt = f"v_spec_{uuid.uuid4().hex[:8]}"

        await client.create_vertex_table(vt, realm=realm, audited=False, history=False, signals=True)
        v = await client.add_vertex(vt, realm=realm, payload={"k": 1})

        db_spec = SignalSpec(
            name="trust_db",
            half_life_seconds=120.0,
            squash="softsign",
            policy=RipplePolicy(max_hops=1, hop_decay=0.6),
            description="Persisted spec",
        )
        await client.save_signal_spec(db_spec, realm=realm)
        fetched = await client.get_signal_spec("trust_db", realm=realm)
        assert fetched == db_spec
        listed = await client.list_signal_specs(realm=realm)
        assert any(s.name == "trust_db" for s in listed)

        # Emit without passing spec -> resolves DB spec (softsign, half_life=120).
        r1 = await client.emit_vertex_signal(vt, realm, v.id, "trust_db", 1.0, propagate=False)
        assert r1.origin_reading.squash == "softsign"
        assert r1.origin_reading.half_life_seconds == pytest.approx(120.0)

        # Client registry overrides DB spec; explicit spec overrides both.
        reg_spec = SignalSpec(name="trust_db", half_life_seconds=600.0, squash="clamp")
        client.register_signal_spec(reg_spec)
        try:
            r2 = await client.emit_vertex_signal(vt, realm, v.id, "trust_db", 0.0, propagate=False)
            assert r2.origin_reading.squash == "clamp"
            assert r2.origin_reading.half_life_seconds == pytest.approx(600.0)

            exp_spec = SignalSpec(name="trust_db", half_life_seconds=30.0, squash="tanh")
            r3 = await client.emit_vertex_signal(
                vt, realm, v.id, "trust_db", 0.0, spec=exp_spec, propagate=False
            )
            assert r3.origin_reading.squash == "tanh"
            assert r3.origin_reading.half_life_seconds == pytest.approx(30.0)
        finally:
            client.unregister_signal_spec("trust_db")
            assert await client.delete_signal_spec("trust_db", realm=realm) is True
            assert await client.get_signal_spec("trust_db", realm=realm) is None


class TestConcurrencyTransactionsAndObservability:
    @pytest.mark.asyncio
    async def test_concurrent_emits_never_lose_pulses(self, pg_client, clean_realm):
        realm = clean_realm
        vt = f"v_conc_{uuid.uuid4().hex[:8]}"
        await pg_client.create_vertex_table(vt, realm=realm, audited=False, history=False, signals=True)
        v = await pg_client.add_vertex(vt, realm=realm, payload={"name": "hot"})

        # Fire 10 concurrent additive emits of +0.1 each.
        await asyncio.gather(
            *[
                pg_client.emit_vertex_signal(vt, realm, v.id, "clicks", 0.1, propagate=False)
                for _ in range(10)
            ]
        )
        loaded = await pg_client.get_vertex(vt, realm, v.id)
        assert loaded.signal_breakdown("clicks").direct_z == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.asyncio
    async def test_transaction_rollback_and_wire_bytes(self, clean_realm):
        from conftest import DSN

        realm = clean_realm
        events = []
        client = AsyncPostGraph(dsn=DSN, on_wire_bytes=events.append)
        await client.connect()
        try:
            vt = f"v_tx_{uuid.uuid4().hex[:8]}"
            await client.create_vertex_table(vt, realm=realm, audited=False, history=False, signals=True)
            v = await client.add_vertex(vt, realm=realm, payload={"name": "tx"})

            events.clear()
            with pytest.raises(RuntimeError, match="abort"):
                async with client.transaction(user_id="tester") as tx:
                    await tx.emit_vertex_signal(vt, realm, v.id, "green", 1.0, propagate=False)
                    raise RuntimeError("abort")

            # Rollback must undo the signal write completely.
            after_rb = await client.get_vertex(vt, realm, v.id)
            assert after_rb.signal_value("green") == 0.0

            events.clear()
            await client.emit_vertex_signal(vt, realm, v.id, "green", 0.5, propagate=False)
            assert any(e.op == "emit_vertex_signal" and e.tx_bytes > 0 and e.rx_bytes > 0 for e in events)
        finally:
            await client.close()

    @pytest.mark.asyncio
    async def test_schema_per_realm_and_embedding_similarity(
        self, pg_client_spr, clean_realm_spr, has_pgvector
    ):
        realm = clean_realm_spr
        vt = f"v_spr_{uuid.uuid4().hex[:8]}"
        et = f"e_spr_{uuid.uuid4().hex[:8]}"

        vec_dim = 2 if has_pgvector else None
        await pg_client_spr.create_vertex_table(
            vt, realm=realm, vector_dim=vec_dim, audited=False, history=False, signals=True
        )
        await pg_client_spr.create_edge_table(
            et, from_vertex_table=vt, to_vertex_table=vt, realm=realm, audited=False, history=False
        )

        v1 = await pg_client_spr.add_vertex(
            vt, realm=realm, payload={"n": "1"}, embedding=[1.0, 0.0] if has_pgvector else None
        )
        v2 = await pg_client_spr.add_vertex(
            vt, realm=realm, payload={"n": "2"}, embedding=[1.0, 0.0] if has_pgvector else None
        )
        v3 = await pg_client_spr.add_vertex(
            vt, realm=realm, payload={"n": "3"}, embedding=[0.0, 1.0] if has_pgvector else None
        )
        await pg_client_spr.add_edge(et, realm=realm, from_id=v1.id, to_id=v2.id, relation_type="r")
        await pg_client_spr.add_edge(et, realm=realm, from_id=v1.id, to_id=v3.id, relation_type="r")

        pol = RipplePolicy(
            max_hops=1,
            hop_decay=0.5,
            use_embedding_similarity=bool(has_pgvector),
            edge_tables=(et,),
        )
        await pg_client_spr.emit_vertex_signal(vt, realm, v1.id, "green", 1.0, policy=pol)
        r2 = (await pg_client_spr.get_vertex(vt, realm, v2.id)).signal_breakdown("green")
        r3 = (await pg_client_spr.get_vertex(vt, realm, v3.id)).signal_breakdown("green")
        assert r2.propagated_z == pytest.approx(0.5)
        if has_pgvector:
            # Orthogonal embedding (cos = 0.0) blocks ripple to v3!
            assert r3.propagated_z == pytest.approx(0.0)
        else:
            assert r3.propagated_z == pytest.approx(0.5)
