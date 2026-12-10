"""Unit, live-PostgreSQL, schema-per-realm, and SQLAlchemy-parity tests for Domain-Scoped Transferable Trust."""

from __future__ import annotations

import ast
import math
import pathlib
import uuid
from datetime import datetime, timezone

import pytest

from post_graph import (
    AsyncPostGraph,
    AttributionContributor,
    DomainAffinityResult,
    DomainTransferGraph,
    DomainTrustReading,
    SQLAlchemyPostGraph,
    VertexNotFoundError,
    evaluate_domain_trust,
    normalize_domain_name,
)
from post_graph.signals import evaluate_signal_channel
from tests.conftest import DSN, requires_pg


def _dt_realm(tag: str = "dt") -> str:
    return f"test_dt_{tag}_{uuid.uuid4().hex[:8]}"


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


def _make_lifestyle_healthcare_graph() -> DomainTransferGraph:
    dtg = DomainTransferGraph(embedding_threshold=0.65, hierarchy_decay=0.6)
    dtg.add_parent("restaurant", "lifestyle", relation_type="is_a")
    dtg.add_parent("movie", "lifestyle", relation_type="is_a")
    dtg.add_parent("italian_restaurant", "restaurant", relation_type="is_a")
    dtg.add_parent("indie_film", "movie", relation_type="is_a")
    dtg.add_parent("doctor", "healthcare", relation_type="is_a")
    dtg.add_parent("cardiologist", "doctor", relation_type="is_a")
    dtg.add_overlap("restaurant", "movie", 0.5)
    dtg.add_disjoint("lifestyle", "healthcare")
    dtg.set_stakes("healthcare", "high")
    dtg.set_stakes("lifestyle", "low")
    return dtg


def _signal_entry(val: float, ts: datetime, *, squash: str = "tanh") -> dict:
    from post_graph.signals import inverse_squash

    return {
        "direct_z": inverse_squash(val, squash),
        "propagated_z": 0.0,
        "updated_at": ts.isoformat(),
        "half_life_seconds": None,
        "squash": squash,
    }


# ===========================================================================
# 1. Pure-Python unit & dependency-isolation tests
# ===========================================================================


class TestDomainTrustStandaloneUnit:
    def test_pure_python_zero_heavy_dependencies(self):
        """post_graph/domain_trust.py must remain pure Python with zero DB/NumPy/LLM imports."""
        src_path = pathlib.Path(__file__).resolve().parents[1] / "post_graph" / "domain_trust.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        imported_roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        forbidden = {"asyncpg", "sqlalchemy", "numpy", "scipy", "openai", "pydantic", "post_graph_rag"}
        assert imported_roots.isdisjoint(forbidden), f"Unexpected imports: {imported_roots & forbidden}"

    def test_layered_affinity_identity_overlap_hierarchy_disjoint_and_embeddings(self):
        dtg = _make_lifestyle_healthcare_graph()

        # Identity
        r_id = dtg.affinity("Restaurant", "restaurant")
        assert isinstance(r_id, DomainAffinityResult)
        assert r_id.affinity == pytest.approx(1.0)
        assert r_id.mechanism == "identity"
        assert r_id.path == ("restaurant",)

        # Direct explicit overlap
        r_ov = dtg.affinity("restaurant", "movie")
        assert r_ov.affinity == pytest.approx(0.5)
        assert r_ov.mechanism == "explicit_overlap"
        assert r_ov.path == ("restaurant", "movie")

        # Hierarchy ancestor similarity (without explicit overlap)
        dtg.add_parent("podcast", "lifestyle", relation_type="is_a")
        r_hier = dtg.affinity("restaurant", "podcast")
        assert r_hier.affinity == pytest.approx(0.6 * 0.6)
        assert r_hier.mechanism == "hierarchy_ancestor"
        assert r_hier.path == ("restaurant", "lifestyle", "podcast")

        # Ancestor-mediated explicit overlap
        r_anc_ov = dtg.affinity("italian_restaurant", "indie_film")
        assert r_anc_ov.affinity == pytest.approx(0.6 * 0.5 * 0.6)
        assert r_anc_ov.mechanism == "explicit_overlap"

        # Hard disjoint barrier propagates automatically to all descendants,
        # even if identical embeddings or explicit overlaps are added.
        dtg.set_embedding("restaurant", [1.0, 0.0, 0.0])
        dtg.set_embedding("doctor", [1.0, 0.0, 0.0])
        dtg.set_embedding("cardiologist", [1.0, 0.0, 0.0])
        dtg.add_overlap("restaurant", "doctor", 0.9)
        r_disj = dtg.affinity("restaurant", "doctor")
        assert r_disj.affinity == 0.0
        assert r_disj.mechanism == "disjoint_barrier"
        assert r_disj.blocked_by_disjoint == ("healthcare", "lifestyle")
        r_deep_disj = dtg.affinity("italian_restaurant", "cardiologist")
        assert r_deep_disj.affinity == 0.0
        assert r_deep_disj.mechanism == "disjoint_barrier"

        # Conservative thresholded cosine fallback (non-disjoint domains)
        dtg.set_embedding("books", [1.0, 0.0])
        dtg.set_embedding("theater", [0.85, math.sqrt(1.0 - 0.85 * 0.85)])
        dtg.set_embedding("plumbing", [0.50, math.sqrt(1.0 - 0.50 * 0.50)])
        r_emb_hit = dtg.affinity("books", "theater")
        expected_emb = (0.85 - 0.65) / (1.0 - 0.65)
        assert r_emb_hit.affinity == pytest.approx(expected_emb, abs=1e-6)
        assert r_emb_hit.mechanism == "embedding_fallback"

        r_emb_miss = dtg.affinity("books", "plumbing")
        assert r_emb_miss.affinity == 0.0
        assert r_emb_miss.mechanism == "none"

    def test_stakes_inheritance_empirical_damping_aliases_and_serialization(self):
        dtg = _make_lifestyle_healthcare_graph()
        dtg.add_alias("physician", "doctor")
        assert dtg.get_stakes("doctor") == "high"
        assert dtg.get_stakes("cardiologist") == "high"
        assert dtg.get_stakes("physician") == "high"
        assert dtg.get_stakes("restaurant") == "low"
        assert dtg.get_stakes("unclassified_domain") == "medium"

        # Empirical affinity damping reduces transfer smoothly without affecting reverse unless symmetric
        assert dtg.affinity("restaurant", "movie").affinity == pytest.approx(0.5)
        new_f = dtg.damp_empirical_affinity("restaurant", "movie", damping=0.5)
        assert new_f == pytest.approx(0.5)
        r_damped = dtg.affinity("restaurant", "movie")
        assert r_damped.affinity == pytest.approx(0.25)
        assert r_damped.base_affinity == pytest.approx(0.5)
        assert r_damped.empirical_factor == pytest.approx(0.5)
        assert dtg.affinity("movie", "restaurant").affinity == pytest.approx(0.5)

        # Roundtrip serialization
        restored = DomainTransferGraph.from_dict(dtg.to_dict())
        assert restored.affinity("restaurant", "movie").affinity == pytest.approx(0.25)
        assert restored.affinity("restaurant", "physician").affinity == 0.0
        assert restored.get_stakes("cardiologist") == "high"

    def test_evaluate_domain_trust_orthogonality_transfer_and_disjoint_block(self):
        now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
        dtg = _make_lifestyle_healthcare_graph()

        # Alice is highly honest (trust=+0.90), great at restaurants (+0.85),
        # and even has global value_credit (+0.90) which MUST NOT leak across disjoint domains.
        alice_signals = {
            "trust": _signal_entry(0.90, now),
            "value_credit": _signal_entry(0.90, now),
            "value_credit:restaurant": _signal_entry(0.85, now),
        }

        # 1. Direct restaurant competence
        r_rest = evaluate_domain_trust(alice_signals, "restaurant", dtg, now=now)
        assert isinstance(r_rest, DomainTrustReading)
        assert r_rest.integrity_trust == pytest.approx(0.90, abs=1e-4)
        assert r_rest.direct_competence == pytest.approx(0.85, abs=1e-4)
        assert r_rest.competence_trust == pytest.approx(0.85, abs=1e-4)
        assert r_rest.effective_trust > 0.80
        assert r_rest.uncertainty < 0.45
        assert r_rest.high_stakes_unverified is False
        assert r_rest.attribution[0].role == "direct_domain"

        # 2. Overlapping movie domain transfers attenuated competence with higher uncertainty
        r_movie = evaluate_domain_trust(alice_signals, "movie", dtg, now=now)
        assert r_movie.integrity_trust == pytest.approx(0.90, abs=1e-4)
        assert r_movie.direct_competence is None
        assert r_movie.transferred_competence == pytest.approx(0.5 * 0.85, abs=1e-4)
        assert r_movie.competence_trust == pytest.approx(0.5 * 0.85, abs=1e-4)
        assert 0.30 < r_movie.effective_trust < r_rest.effective_trust
        assert r_movie.uncertainty > r_rest.uncertainty
        assert r_movie.high_stakes_unverified is False
        assert r_movie.attribution[0].role == "transferred_domain"
        assert "restaurant->movie" in (r_movie.attribution[0].label or "")

        # 3. Disjoint high-stakes doctor domain transfers 0.000 competence and cannot spoof high trust
        r_doc = evaluate_domain_trust(alice_signals, "doctor", dtg, now=now)
        assert r_doc.integrity_trust == pytest.approx(0.90, abs=1e-4)
        assert r_doc.direct_competence is None
        assert r_doc.transferred_competence is None
        assert r_doc.competence_trust == 0.0
        assert r_doc.effective_trust == 0.0
        assert r_doc.uncertainty == pytest.approx(1.0)
        assert r_doc.high_stakes_unverified is True
        assert r_doc.attribution == []

        # 4. Direct negative movie outcome overrides transferred restaurant prior
        alice_after_bad_movie = dict(alice_signals)
        alice_after_bad_movie["value_credit:movie"] = _signal_entry(-0.55, now)
        r_movie_after = evaluate_domain_trust(alice_after_bad_movie, "movie", dtg, now=now)
        assert r_movie_after.direct_competence == pytest.approx(-0.55, abs=1e-4)
        assert r_movie_after.competence_trust < -0.35
        # Direct restaurant competence and baseline integrity remain completely untouched;
        # Bayesian precision weighting keeps direct restaurant strongly dominant.
        r_rest_after = evaluate_domain_trust(alice_after_bad_movie, "restaurant", dtg, now=now)
        assert r_rest_after.direct_competence == pytest.approx(0.85, abs=1e-4)
        assert r_rest_after.competence_trust > 0.70
        assert r_rest_after.integrity_trust == pytest.approx(0.90, abs=1e-4)

    def test_validation_errors(self):
        dtg = DomainTransferGraph()
        with pytest.raises(ValueError):
            normalize_domain_name("")
        with pytest.raises(ValueError):
            dtg.add_parent("a", "a")
        with pytest.raises(ValueError):
            dtg.add_parent("a", "b", relation_type="invalid")
        with pytest.raises(ValueError):
            dtg.add_disjoint("a", "a")
        with pytest.raises(ValueError):
            dtg.set_stakes("a", "extreme")
        with pytest.raises(ValueError):
            DomainTransferGraph(embedding_threshold=1.0)


# ===========================================================================
# 2. Live PostgreSQL tests: AsyncPostGraph + SQLAlchemyPostGraph parity
# ===========================================================================


async def _run_domain_trust_parity_suite(client, realm: str, *, space: str = "default"):
    """Shared live-Postgres verification exercised on both AsyncPostGraph and SQLAlchemyPostGraph."""
    dtg = _make_lifestyle_healthcare_graph()

    await client.create_vertex_table("people", realm=realm, signals=True)
    await client.create_vertex_table("places", realm=realm, signals=True)
    await client.create_edge_table(
        "endorsements",
        from_vertex_table="people",
        to_vertex_table="people",
        realm=realm,
        signals=True,
    )
    await client.create_outcome_events_table(realm=realm)

    me = await client.add_vertex("people", realm=realm, space=space, payload={"name": "Me"})
    alice = await client.add_vertex("people", realm=realm, space=space, payload={"name": "Alice"})
    bob = await client.add_vertex("people", realm=realm, space=space, payload={"name": "Bob"})
    charlie = await client.add_vertex("people", realm=realm, space=space, payload={"name": "Charlie"})
    mallory = await client.add_vertex("people", realm=realm, space=space, payload={"name": "Mallory"})
    oscar = await client.add_vertex("people", realm=realm, space=space, payload={"name": "Oscar"})
    movie_item = await client.add_vertex("places", realm=realm, space=space, payload={"name": "IndigoFilm"})

    # Seed Alice's orthogonal integrity trust and restaurant competence
    await client.set_vertex_signal("people", realm, alice.id, "trust", 0.90, propagate=False)
    await client.set_vertex_signal(
        "people", realm, alice.id, "value_credit:restaurant", 0.85, propagate=False
    )

    # (a) Direct + cross-domain transfer + disjoint high-stakes block on Alice
    r_rest = await client.infer_domain_trust(
        "people", realm, alice.id, "restaurant", transfer_graph=dtg, space=space
    )
    r_movie = await client.infer_domain_trust(
        "people", realm, alice.id, "movie", transfer_graph=dtg, space=space
    )
    r_doc = await client.infer_domain_trust(
        "people", realm, alice.id, "doctor", transfer_graph=dtg, space=space
    )
    assert r_rest.competence_trust == pytest.approx(0.85, abs=1e-3)
    assert r_rest.integrity_trust == pytest.approx(0.90, abs=1e-3)
    assert 0.35 < r_movie.competence_trust < r_rest.competence_trust
    assert r_movie.direct_competence is None
    assert r_movie.transferred_competence == pytest.approx(0.425, abs=1e-3)
    assert r_doc.competence_trust == 0.0
    assert r_doc.effective_trust == 0.0
    assert r_doc.integrity_trust == pytest.approx(0.90, abs=1e-3)
    assert r_doc.uncertainty == pytest.approx(1.0)
    assert r_doc.high_stakes_unverified is True

    # (b) 2-hop endorsement walk: Me -> Alice -> Bob (Bob has zero own signals)
    await client.set_vertex_signal("people", realm, me.id, "trust", 0.95, propagate=False)
    await client.set_vertex_signal(
        "people", realm, me.id, "value_credit:restaurant", 0.90, propagate=False
    )
    await client.add_edge(
        "endorsements",
        realm=realm,
        space=space,
        from_id=me.id,
        to_id=alice.id,
        relation_type="trusts",
        payload={"domain": "restaurant"},
    )
    await client.add_edge(
        "endorsements",
        realm=realm,
        space=space,
        from_id=alice.id,
        to_id=bob.id,
        relation_type="vouched_for",
        payload={"domain": "restaurant"},
    )
    # Generic 'knows' edge from Alice to Charlie MUST NOT transfer trust
    await client.add_edge(
        "endorsements",
        realm=realm,
        space=space,
        from_id=alice.id,
        to_id=charlie.id,
        relation_type="knows",
        payload={},
    )

    bob_rest = await client.infer_domain_trust(
        "people",
        realm,
        bob.id,
        "restaurant",
        transfer_graph=dtg,
        edge_tables=("endorsements",),
        max_hops=2,
        hop_decay=0.5,
        space=space,
    )
    assert bob_rest.has_multihop_evidence is True
    assert bob_rest.multihop_competence is not None and bob_rest.multihop_competence > 0.25
    assert bob_rest.competence_trust > 0.25
    assert any(c.role == "endorser_hop_1" and c.id == str(alice.id) for c in bob_rest.attribution)
    assert any(c.role == "endorser_hop_2" and c.id == str(me.id) for c in bob_rest.attribution)

    # Overlapping movie domain ripples through restaurant-scoped endorsement edges attenuated
    bob_movie = await client.infer_domain_trust(
        "people",
        realm,
        bob.id,
        "movie",
        transfer_graph=dtg,
        edge_tables=("endorsements",),
        max_hops=2,
        hop_decay=0.5,
        space=space,
    )
    assert 0.0 < bob_movie.competence_trust < bob_rest.competence_trust

    # Disjoint doctor domain is strictly blocked across the entire 2-hop endorsement chain
    bob_doc = await client.infer_domain_trust(
        "people",
        realm,
        bob.id,
        "doctor",
        transfer_graph=dtg,
        edge_tables=("endorsements",),
        max_hops=2,
        hop_decay=0.5,
        space=space,
    )
    assert bob_doc.competence_trust == 0.0
    assert bob_doc.effective_trust == 0.0
    assert bob_doc.multihop_competence is None
    assert bob_doc.high_stakes_unverified is True

    # Generic 'knows' edge gives Charlie zero multi-hop trust
    charlie_rest = await client.infer_domain_trust(
        "people",
        realm,
        charlie.id,
        "restaurant",
        transfer_graph=dtg,
        edge_tables=("endorsements",),
        max_hops=2,
        space=space,
    )
    assert charlie_rest.competence_trust == 0.0
    assert charlie_rest.has_multihop_evidence is False

    # (c) Asymmetric negative rule: (-0.8) * (-0.8) MUST NEVER flip to positive
    await client.set_vertex_signal("people", realm, mallory.id, "trust", -0.80, propagate=False)
    await client.set_vertex_signal(
        "people", realm, mallory.id, "value_credit:restaurant", -0.80, propagate=False
    )
    await client.set_vertex_signal("people", realm, oscar.id, "trust", -0.80, propagate=False)
    await client.set_vertex_signal(
        "people", realm, oscar.id, "value_credit:restaurant", -0.80, propagate=False
    )
    e_mal_osc = await client.add_edge(
        "endorsements",
        realm=realm,
        space=space,
        from_id=mallory.id,
        to_id=oscar.id,
        relation_type="trusts",
        payload={},
    )
    await client.set_edge_signal("endorsements", realm, e_mal_osc.id, "trust", -0.80, propagate=False)
    e_osc_ch = await client.add_edge(
        "endorsements",
        realm=realm,
        space=space,
        from_id=oscar.id,
        to_id=charlie.id,
        relation_type="trusts",
        payload={},
    )
    await client.set_edge_signal("endorsements", realm, e_osc_ch.id, "trust", -0.80, propagate=False)

    charlie_neg_chain = await client.infer_domain_trust(
        "people",
        realm,
        charlie.id,
        "restaurant",
        transfer_graph=dtg,
        edge_tables=("endorsements",),
        max_hops=2,
        space=space,
    )
    assert charlie_neg_chain.competence_trust <= 0.0
    assert charlie_neg_chain.effective_trust <= 0.0

    # Distrusted intermediate node also blocks a trusted grandparent from leaking through
    e_me_mal = await client.add_edge(
        "endorsements",
        realm=realm,
        space=space,
        from_id=me.id,
        to_id=mallory.id,
        relation_type="trusts",
        payload={},
    )
    assert e_me_mal.id is not None
    oscar_via_mal = await client.infer_domain_trust(
        "people",
        realm,
        oscar.id,
        "restaurant",
        transfer_graph=dtg,
        edge_tables=("endorsements",),
        max_hops=2,
        space=space,
    )
    assert oscar_via_mal.competence_trust < 0.0

    # Trusted endorser emitting a negative endorsement edge DOES warn negatively
    dave = await client.add_vertex("people", realm=realm, space=space, payload={"name": "Dave"})
    e_alice_dave = await client.add_edge(
        "endorsements",
        realm=realm,
        space=space,
        from_id=alice.id,
        to_id=dave.id,
        relation_type="trusts",
        payload={},
    )
    await client.set_edge_signal("endorsements", realm, e_alice_dave.id, "trust", -0.80, propagate=False)
    dave_warn = await client.infer_domain_trust(
        "people",
        realm,
        dave.id,
        "restaurant",
        transfer_graph=dtg,
        edge_tables=("endorsements",),
        max_hops=2,
        space=space,
    )
    assert dave_warn.competence_trust < 0.0

    # (d) Target-domain-only backpropagation guard (baseline_spillover=0.0 + empirical damping)
    alice_before = await client.get_vertex("people", realm, alice.id, include_signals=True)
    rest_before = dict(alice_before.signals["value_credit:restaurant"])
    trust_before = dict(alice_before.signals["trust"])
    assert "value_credit" not in alice_before.signals

    receipt = await client.record_outcome_event(
        realm,
        "places",
        movie_item.id,
        -0.80,
        predicted_value=r_movie.competence_trust,
        context="movie",
        attribution=[
            AttributionContributor(
                table="people",
                id=str(alice.id),
                role="source",
                share=1.0,
                label="Alice",
                predicted_signal=r_movie.competence_trust,
            )
        ],
        space=space,
        domain_transfer_graph=dtg,
        transferred_from_domains=["restaurant"],
        empirical_damping=0.5,
    )
    assert len(receipt.credit_updates) == 1
    assert receipt.credit_updates[0].channel == "value_credit:movie"
    assert receipt.credit_updates[0].new_value < 0.0

    alice_after = await client.get_vertex("people", realm, alice.id, include_signals=True)
    # Only value_credit:movie updated; restaurant, global value_credit, and trust are bit-for-bit untouched
    assert alice_after.signals["value_credit:restaurant"] == rest_before
    assert alice_after.signals["trust"] == trust_before
    assert "value_credit" not in alice_after.signals
    assert evaluate_signal_channel(alice_after.signals, "value_credit:movie").value < 0.0
    # Empirical transfer affinity restaurant->movie was damped cleanly from 0.5 to 0.25
    assert dtg.affinity("restaurant", "movie").affinity == pytest.approx(0.25)

    # Space isolation check: vertex in another space is rejected when querying this space
    other_v = await client.add_vertex("people", realm=realm, space="other_space", payload={"name": "Other"})
    with pytest.raises(VertexNotFoundError):
        await client.infer_domain_trust(
            "people", realm, other_v.id, "restaurant", transfer_graph=dtg, space=space
        )


@requires_pg
@pytest.mark.asyncio
async def test_domain_trust_live_asyncpg_shared_and_spr():
    client = AsyncPostGraph(dsn=DSN)
    await client.connect()
    realm = _dt_realm("async")
    try:
        await _run_domain_trust_parity_suite(client, realm)
    finally:
        await _cleanup_shared_realm(client, realm)
        await client.close()

    spr_client = AsyncPostGraph(dsn=DSN, schema_per_realm=True)
    await spr_client.connect()
    spr_realm = _dt_realm("spr")
    try:
        await _run_domain_trust_parity_suite(spr_client, spr_realm, space="work")
    finally:
        await _cleanup_spr_realm(spr_client, spr_realm)
        await spr_client.close()


@requires_pg
@pytest.mark.asyncio
async def test_domain_trust_live_sqlalchemy_parity(sa_engine):
    client = SQLAlchemyPostGraph(sa_engine)
    realm = _dt_realm("sa")
    try:
        await _run_domain_trust_parity_suite(client, realm)
    finally:
        try:
            await client.delete_realm(realm)
        except Exception:
            pass
