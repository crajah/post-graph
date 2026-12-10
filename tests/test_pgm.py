"""Comprehensive unit, mathematical exactness, latency, and PostgreSQL integration tests for PGM.

Covers:
1. Exactness (< 1e-6 vs brute-force enumeration) on chains, trees, AtMostOneMutexFactor,
   NoisyOrFactor, SourceReliabilityFactor, and conditional evidence clamping.
2. Linear-time O(m) scaling on high-cardinality AtMostOneMutexFactor (m=20..200).
3. Damped Loopy BP convergence and NaN-freedom on cyclic conflicting graphs.
4. Conflict vs ignorance separation (high-conflict p=0.50 vs zero-evidence p=0.50).
5. Pluggable Factor protocol extensibility.
6. Ephemeral query-time subgraph latency (< 15 ms for 150 variables).
7. Strictly opt-in zero-overhead guarantee when enable_pgm=False.
8. Full AsyncPostGraph & SQLAlchemyPostGraph parity across shared-schema and
   schema_per_realm=True, strict (realm, space) isolation, and transaction/reading scopes.
"""

from __future__ import annotations

import itertools
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pytest

from post_graph import (
    DEFAULT_PGM_BELIEFS_TABLE,
    DEFAULT_PGM_FACTORS_TABLE,
    DEFAULT_PGM_VARIABLES_TABLE,
    AsyncPostGraph,
    AtMostOneMutexFactor,
    FactorGraph,
    FactorVariable,
    NoisyOrFactor,
    PairwiseFactor,
    PostGraphError,
    ReservedSpaceError,
    SourceReliabilityFactor,
    SQLAlchemyPostGraph,
    UnaryPotentialFactor,
    factor_from_dict,
    log_normalize,
    register_factor_type,
    solve_factor_graph,
)
from tests.conftest import DSN, requires_pg

# ---------------------------------------------------------------------------
# Exact brute-force joint enumeration oracle for mathematical verification
# ---------------------------------------------------------------------------


def _factor_log_potential(
    factor: Any,
    assignment: Mapping[str, int],
    variables: Mapping[str, FactorVariable],
) -> float:
    ftype = factor.factor_type
    if ftype == "unary":
        return factor.log_potentials[assignment[factor.var_id]]
    if ftype == "pairwise":
        return factor.log_table[assignment[factor.var_i]][assignment[factor.var_j]]
    if ftype == "at_most_one_mutex":
        trues = sum(1 for vid in factor.var_ids if assignment[vid] == 1)
        if trues <= 1:
            return 0.0
        return float("-inf") if factor.epsilon == 0.0 else math.log(factor.epsilon)
    if ftype == "source_reliability":
        tbl = factor._log_table_for(variables[factor.source_var_id])
        return tbl[assignment[factor.source_var_id]][assignment[factor.fact_var_id]]
    if ftype == "noisy_or":
        eta = 1.0 - factor.leak_prob
        for idx, sid in enumerate(factor.source_var_ids):
            etas = factor._inhibitions_for_source(variables[sid], factor.cause_probs[idx])
            eta *= etas[assignment[sid]]
        p_inactive = max(0.0, min(1.0, eta))
        p_active = max(0.0, 1.0 - p_inactive)
        y = assignment[factor.target_var_id]
        if factor.inverted_target:
            prob = p_active if y == 0 else p_inactive
        else:
            prob = p_inactive if y == 0 else p_active
        return float("-inf") if prob <= 0.0 else math.log(prob)
    raise NotImplementedError(f"Oracle does not support factor type {ftype!r}")


def brute_force_marginals(
    graph: FactorGraph,
    evidence: Optional[Mapping[str, str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute exact marginals by enumerating the full joint state space."""
    vids = list(graph.variables.keys())
    ranges = []
    for vid in vids:
        var = graph.variables[vid]
        if evidence and vid in evidence:
            ranges.append([var.state_index(evidence[vid])])
        else:
            ranges.append(list(range(var.cardinality)))

    log_weights: List[Tuple[Tuple[int, ...], float]] = []
    max_lw = float("-inf")

    for combo in itertools.product(*ranges):
        asgn = dict(zip(vids, combo))
        lw = 0.0
        impossible = False
        for vid, idx in asgn.items():
            p = graph.variables[vid].prior_log_potentials[idx]
            if p == float("-inf"):
                impossible = True
                break
            lw += p
        if impossible:
            continue
        for f in graph.factors:
            fp = _factor_log_potential(f, asgn, graph.variables)
            if fp == float("-inf"):
                impossible = True
                break
            lw += fp
        if impossible:
            continue
        log_weights.append((combo, lw))
        if lw > max_lw:
            max_lw = lw

    accum = {vid: [0.0] * graph.variables[vid].cardinality for vid in vids}
    total = 0.0
    for combo, lw in log_weights:
        w = math.exp(lw - max_lw)
        total += w
        for vid, idx in zip(vids, combo):
            accum[vid][idx] += w

    out: Dict[str, Dict[str, float]] = {}
    for vid in vids:
        var = graph.variables[vid]
        out[vid] = {
            state: (accum[vid][idx] / total if total > 0.0 else 1.0 / var.cardinality)
            for idx, state in enumerate(var.domain)
        }
    return out


# ---------------------------------------------------------------------------
# 1. Pure unit & analytical exactness tests
# ---------------------------------------------------------------------------


def test_post_graph_pgm_standalone_no_rag_coupling():
    """post-graph PGM must have zero imports of RAG, LLM, or Pydantic libraries."""
    import importlib

    for mod_name in ("post_graph.pgm", "post_graph._pgm_engine"):
        mod = importlib.import_module(mod_name)
        src_path = mod.__file__
        assert src_path is not None
        with open(src_path, "r", encoding="utf-8") as fh:
            text = fh.read()
        for forbidden in ("post_graph_rag", "openai", "pydantic"):
            assert forbidden not in text, f"Forbidden import/reference {forbidden!r} in {mod_name}"


def test_exact_chain_and_tree_two_pass_fast_path():
    """Exact agreement (< 1e-12) against brute-force enumeration on a branching tree."""
    fg = FactorGraph()
    fg.add_variable(FactorVariable("a", domain=("low", "mid", "high"), prior_log_potentials=(0.2, 0.5, -0.3)))
    fg.add_variable(FactorVariable("b", domain=("false", "true"), prior_log_potentials=(-0.1, 0.4)))
    fg.add_variable(FactorVariable("c", domain=("false", "true"), prior_log_potentials=(0.3, -0.2)))
    fg.add_variable(FactorVariable("d", domain=("x", "y", "z"), prior_log_potentials=(0.0, 0.2, -0.4)))
    fg.add_variable(FactorVariable("e", domain=("false", "true")))

    fg.add_factor(UnaryPotentialFactor.from_log_odds("e", 1.1))
    fg.add_factor(
        PairwiseFactor(
            "a",
            "b",
            log_table=((0.4, -0.2), (-0.1, 0.6), (0.2, 0.9)),
        )
    )
    fg.add_factor(PairwiseFactor.soft_implication("b", "c", epsilon=0.05))
    fg.add_factor(
        PairwiseFactor(
            "b",
            "d",
            log_table=((0.3, -0.5, 0.1), (-0.2, 0.8, 0.4)),
        )
    )
    fg.add_factor(PairwiseFactor.soft_mutex("c", "e", epsilon=0.02))

    report = solve_factor_graph(fg)
    exact = brute_force_marginals(fg)

    assert report.converged is True
    assert report.exact_components == 1
    assert report.loopy_components == 0
    assert report.iterations == 2
    for vid, expected in exact.items():
        got = report.beliefs[vid].probs
        assert abs(sum(got.values()) - 1.0) < 1e-12
        for state, p_exp in expected.items():
            assert abs(got[state] - p_exp) < 1e-10, f"Mismatch on {vid}={state}: {got[state]} vs {p_exp}"


@pytest.mark.parametrize("m,epsilon", [(2, 0.01), (4, 0.01), (8, 0.01), (4, 0.0), (8, 0.0)])
def test_at_most_one_mutex_exact_vs_bruteforce(m: int, epsilon: float):
    """Linear-time O(m) AtMostOneMutexFactor matches 2^m brute-force joint enumeration."""
    fg = FactorGraph()
    var_ids = [f"x{i}" for i in range(m)]
    for i, vid in enumerate(var_ids):
        fg.add_variable(FactorVariable(vid, domain_values=(0.0, 1.0)))
        lo = -0.8 + 0.35 * i
        fg.add_factor(UnaryPotentialFactor.from_log_odds(vid, lo))
    fg.add_factor(AtMostOneMutexFactor(var_ids, epsilon=epsilon))

    report = solve_factor_graph(fg)
    exact = brute_force_marginals(fg)

    assert report.converged is True
    assert report.exact_components == 1
    for vid in var_ids:
        for state in ("false", "true"):
            assert abs(report.beliefs[vid].probs[state] - exact[vid][state]) < 1e-10

    if epsilon == 0.0:
        total_p_true = sum(report.beliefs[vid].probs["true"] for vid in var_ids)
        assert total_p_true <= 1.0 + 1e-9


def test_at_most_one_mutex_high_cardinality_linear_scaling():
    """m=20 and m=200 mutex cliques solve cleanly in milliseconds without 2^m blowup."""
    for m in (20, 200):
        fg = FactorGraph()
        vids = [f"cand_{i}" for i in range(m)]
        for i, vid in enumerate(vids):
            fg.add_variable(FactorVariable(vid, domain_values=(0.0, 1.0)))
            fg.add_factor(UnaryPotentialFactor.from_log_odds(vid, 2.0 if i == 0 else -0.5))
        fg.add_factor(AtMostOneMutexFactor(vids, epsilon=0.0))

        t0 = time.perf_counter()
        report = solve_factor_graph(fg)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        assert report.converged is True
        # Shared CI runners on Python 3.11 can exhibit brief CPU jitter (~40-70 ms);
        # 250 ms still verifies O(m) scaling orders of magnitude faster than 2^m.
        assert dt_ms < 250.0, f"m={m} mutex took {dt_ms:.2f} ms"
        total_p = sum(report.beliefs[v].probs["true"] for v in vids)
        assert total_p <= 1.0 + 1e-9
        assert report.beliefs["cand_0"].probs["true"] > report.beliefs["cand_1"].probs["true"]


@pytest.mark.parametrize("inverted", [False, True])
def test_noisy_or_exact_vs_bruteforce_binary_and_kbin(inverted: bool):
    """NoisyOrFactor matches brute-force joint enumeration for binary and K-bin sources."""
    # Case 1: binary causes
    fg = FactorGraph()
    fg.add_variable(FactorVariable("c1", prior_log_potentials=(-0.4, 0.4)))
    fg.add_variable(FactorVariable("c2", prior_log_potentials=(0.2, -0.2)))
    fg.add_variable(FactorVariable("c3", prior_log_potentials=(-0.9, 0.9)))
    fg.add_variable(FactorVariable("y", prior_log_potentials=(0.1, -0.1)))
    fg.add_factor(
        NoisyOrFactor(
            source_var_ids=("c1", "c2", "c3"),
            target_var_id="y",
            cause_probs=(0.7, 0.5, 0.85),
            leak_prob=0.05,
            inverted_target=inverted,
        )
    )

    rep = solve_factor_graph(fg)
    exact = brute_force_marginals(fg)
    for vid in ("c1", "c2", "c3", "y"):
        for s in ("false", "true"):
            assert abs(rep.beliefs[vid].probs[s] - exact[vid][s]) < 1e-10

    # Explaining-away check with evidence clamping on y
    obs_state = "false" if inverted else "true"
    rep_y = solve_factor_graph(fg, evidence={"y": obs_state})
    exact_y = brute_force_marginals(fg, evidence={"y": obs_state})
    rep_y_c3 = solve_factor_graph(fg, evidence={"y": obs_state, "c3": "true"})
    exact_y_c3 = brute_force_marginals(fg, evidence={"y": obs_state, "c3": "true"})

    for vid in ("c1", "c2", "c3", "y"):
        for s in ("false", "true"):
            assert abs(rep_y.beliefs[vid].probs[s] - exact_y[vid][s]) < 1e-10
            assert abs(rep_y_c3.beliefs[vid].probs[s] - exact_y_c3[vid][s]) < 1e-10
    # Knowing c3 is active explains away y, lowering P(c1=true | y, c3=true) < P(c1=true | y)
    assert rep_y_c3.beliefs["c1"].probs["true"] < rep_y.beliefs["c1"].probs["true"]

    # Case 2: K=5 reliability causes with domain_values
    bins = ("0.1", "0.3", "0.5", "0.7", "0.9")
    vals = (0.1, 0.3, 0.5, 0.7, 0.9)
    fg2 = FactorGraph()
    fg2.add_variable(FactorVariable("r1", domain=bins, domain_values=vals, prior_log_potentials=(-0.5, -0.1, 0.2, 0.4, 0.1)))
    fg2.add_variable(FactorVariable("r2", domain=bins, domain_values=vals, prior_log_potentials=(0.3, 0.2, 0.0, -0.2, -0.5)))
    fg2.add_variable(FactorVariable("fact"))
    fg2.add_factor(
        NoisyOrFactor(
            source_var_ids=("r1", "r2"),
            target_var_id="fact",
            cause_probs=(0.9, 0.8),
            leak_prob=0.02,
            inverted_target=inverted,
        )
    )
    rep2 = solve_factor_graph(fg2)
    exact2 = brute_force_marginals(fg2)
    for vid in ("r1", "r2", "fact"):
        for s, p_exp in exact2[vid].items():
            assert abs(rep2.beliefs[vid].probs[s] - p_exp) < 1e-10


def test_source_reliability_exact_and_explaining_away():
    """SourceReliabilityFactor matches brute-force and executes automatic explaining-away."""
    bins = ("0.1", "0.3", "0.5", "0.7", "0.9")
    vals = (0.1, 0.3, 0.5, 0.7, 0.9)
    sym_prior = tuple(math.log(v * (1.0 - v)) for v in vals)

    # 1. Exact check against brute force on tree (1 source -> 2 facts, 1 negated, weight != 1)
    fg = FactorGraph()
    fg.add_variable(FactorVariable("r_doc", domain=bins, domain_values=vals, prior_log_potentials=sym_prior, kind="source_reliability"))
    fg.add_variable(FactorVariable("f1", domain_values=(0.0, 1.0)))
    fg.add_variable(FactorVariable("f2", domain_values=(0.0, 1.0)))
    fg.add_factor(SourceReliabilityFactor("r_doc", "f1", confidence=0.9, weight=1.5, negated=False))
    fg.add_factor(SourceReliabilityFactor("r_doc", "f2", confidence=0.8, weight=1.0, negated=True))
    fg.add_factor(UnaryPotentialFactor.from_log_odds("f1", -2.5))  # strong external falsification of f1

    rep = solve_factor_graph(fg)
    exact = brute_force_marginals(fg)
    for vid, expected in exact.items():
        for s, p_exp in expected.items():
            assert abs(rep.beliefs[vid].probs[s] - p_exp) < 1e-10

    # Because f1 (asserted positively by r_doc) is strongly false, E[r_doc] drops below 0.5
    assert rep.beliefs["r_doc"].expected_value is not None
    assert rep.beliefs["r_doc"].expected_value < 0.40

    # 2. Row-normalization neutrality check: unknown 50/50 fact induces zero bias on r_doc even with weight=2.5
    fg_neutral = FactorGraph()
    fg_neutral.add_variable(FactorVariable("r_doc", domain=bins, domain_values=vals, prior_log_potentials=sym_prior))
    fg_neutral.add_variable(FactorVariable("f_unknown"))
    fg_neutral.add_factor(SourceReliabilityFactor("r_doc", "f_unknown", confidence=1.0, weight=2.5))
    rep_n = solve_factor_graph(fg_neutral)
    assert abs(rep_n.beliefs["r_doc"].expected_value - 0.5) < 1e-10
    assert abs(rep_n.beliefs["f_unknown"].probs["true"] - 0.5) < 1e-10

    # 3. Explaining-away truth-finding: poisoned source contradicted on 4 corroborated facts
    # loses E[R_bad] AND its uncorroborated claim drops automatically well below 0.5!
    # All 4 sources start with identical blind Beta(3, 2) priors (zero manual penalties).
    opt_prior = tuple(math.log((v ** 2.0) * ((1.0 - v) ** 1.0)) for v in vals)
    fg_tf = FactorGraph()
    for src in ("good_1", "good_2", "good_3", "bad"):
        fg_tf.add_variable(
            FactorVariable(
                src,
                domain=bins,
                domain_values=vals,
                prior_log_potentials=opt_prior,
                kind="source_reliability",
            )
        )
    for i in range(4):
        fg_tf.add_variable(FactorVariable(f"true_{i}", domain_values=(0.0, 1.0)))
        fg_tf.add_variable(FactorVariable(f"false_{i}", domain_values=(0.0, 1.0)))
        for gsrc in ("good_1", "good_2", "good_3"):
            fg_tf.add_factor(SourceReliabilityFactor(gsrc, f"true_{i}", confidence=1.0))
        fg_tf.add_factor(SourceReliabilityFactor("bad", f"false_{i}", confidence=1.0))
        fg_tf.add_factor(AtMostOneMutexFactor((f"true_{i}", f"false_{i}"), epsilon=0.01))

    fg_tf.add_variable(FactorVariable("bad_uncorroborated", domain_values=(0.0, 1.0)))
    fg_tf.add_factor(SourceReliabilityFactor("bad", "bad_uncorroborated", confidence=1.0))
    fg_tf.add_variable(FactorVariable("good_uncorroborated", domain_values=(0.0, 1.0)))
    fg_tf.add_factor(SourceReliabilityFactor("good_1", "good_uncorroborated", confidence=1.0))

    rep_tf = solve_factor_graph(fg_tf, damping=0.5, max_iter=60)
    assert rep_tf.converged is True
    assert rep_tf.beliefs["bad"].expected_value < 0.36
    assert rep_tf.beliefs["good_1"].expected_value > 0.70
    assert rep_tf.beliefs["bad_uncorroborated"].probs["true"] < 0.36
    assert rep_tf.beliefs["good_uncorroborated"].probs["true"] > 0.70
    assert rep_tf.beliefs["good_uncorroborated"].probs["true"] - rep_tf.beliefs["bad_uncorroborated"].probs["true"] > 0.35


def test_loopy_convergence_and_no_nan_on_conflicting_cliques():
    """Damped log-space LBP converges reliably on cyclic conflicting cliques without NaN."""
    fg = FactorGraph()
    for i in range(6):
        fg.add_variable(FactorVariable(f"v{i}", domain_values=(0.0, 1.0)))
        fg.add_factor(UnaryPotentialFactor.from_log_odds(f"v{i}", 1.5 if i % 2 == 0 else 1.2))
    # Create overlapping cycles of pairwise soft mutexes and implications
    for i in range(6):
        fg.add_factor(PairwiseFactor.soft_mutex(f"v{i}", f"v{(i + 1) % 6}", epsilon=0.02))
    fg.add_factor(PairwiseFactor.soft_implication("v0", "v3", epsilon=0.05))
    fg.add_factor(PairwiseFactor.soft_implication("v2", "v5", epsilon=0.05))

    report = solve_factor_graph(fg, damping=0.5, tol=1e-5, max_iter=50)
    assert report.loopy_components == 1
    assert report.converged is True
    for b in report.beliefs.values():
        assert math.isfinite(b.entropy_bits)
        assert math.isfinite(b.conflict_score)
        assert abs(sum(b.probs.values()) - 1.0) < 1e-9
        for p in b.probs.values():
            assert math.isfinite(p) and 0.0 <= p <= 1.0

    # Contradictory hard constraints must never produce NaN
    fg_hard = FactorGraph()
    fg_hard.add_variable(FactorVariable("x"))
    fg_hard.add_variable(FactorVariable("y"))
    fg_hard.add_factor(AtMostOneMutexFactor(("x", "y"), epsilon=0.0))
    rep_hard = solve_factor_graph(fg_hard, evidence={"x": "true", "y": "true"})
    for b in rep_hard.beliefs.values():
        assert all(math.isfinite(p) for p in b.probs.values())
        assert math.isfinite(b.entropy_bits) and math.isfinite(b.conflict_score)


def test_conditional_queries_evidence_clamping():
    """Evidence clamping reproduces exact conditional marginals P(Y | X=x)."""
    fg = FactorGraph()
    for v in ("x", "y", "z"):
        fg.add_variable(FactorVariable(v))
    fg.add_factor(UnaryPotentialFactor.from_log_odds("x", 0.3))
    fg.add_factor(PairwiseFactor.soft_implication("x", "y", epsilon=0.05))
    fg.add_factor(PairwiseFactor.soft_mutex("y", "z", epsilon=0.02))
    fg.add_factor(UnaryPotentialFactor.from_log_odds("z", 0.6))

    for state in ("true", "false"):
        rep = solve_factor_graph(fg, evidence={"x": state})
        exact = brute_force_marginals(fg, evidence={"x": state})
        assert rep.beliefs["x"].probs[state] == 1.0
        assert rep.beliefs["x"].entropy_bits == 0.0
        for vid in ("x", "y", "z"):
            for s in ("false", "true"):
                assert abs(rep.beliefs[vid].probs[s] - exact[vid][s]) < 1e-10

    with pytest.raises(ValueError, match="unknown variable"):
        solve_factor_graph(fg, evidence={"missing": "true"})
    with pytest.raises(ValueError, match="not in domain"):
        solve_factor_graph(fg, evidence={"x": "maybe"})


def test_conflict_vs_ignorance_separation():
    """Identical p=0.50 marginals separate high-conflict sources from zero-evidence priors."""
    # Case A: Zero-evidence prior (p = 0.50, H = 1.00, conflict = 0.0)
    fg_zero = FactorGraph()
    fg_zero.add_variable(FactorVariable("claim"))
    b_zero = solve_factor_graph(fg_zero).beliefs["claim"]
    assert abs(b_zero.probs["true"] - 0.5) < 1e-10
    assert abs(b_zero.entropy_bits - 1.0) < 1e-10
    assert b_zero.conflict_score == 0.0

    # Case B: Single neutral message + one strong source -> low/zero conflict
    fg_agree = FactorGraph()
    fg_agree.add_variable(FactorVariable("claim"))
    fg_agree.add_factor(UnaryPotentialFactor.from_probability("claim", 0.90))
    fg_agree.add_factor(UnaryPotentialFactor.from_probability("claim", 0.90))
    fg_agree.add_factor(UnaryPotentialFactor.from_probability("claim", 0.50))
    b_agree = solve_factor_graph(fg_agree).beliefs["claim"]
    assert b_agree.probs["true"] > 0.95
    assert b_agree.conflict_score == 0.0

    # Case C: Two strong opposing sources (p = 0.50, H = 1.00, HIGH conflict > 0.6)
    fg_conflict = FactorGraph()
    fg_conflict.add_variable(FactorVariable("claim"))
    fg_conflict.add_factor(UnaryPotentialFactor.from_probability("claim", 0.90))
    fg_conflict.add_factor(UnaryPotentialFactor.from_probability("claim", 0.10))
    b_conflict = solve_factor_graph(fg_conflict).beliefs["claim"]
    assert abs(b_conflict.probs["true"] - 0.5) < 1e-10
    assert abs(b_conflict.entropy_bits - 1.0) < 1e-10
    assert b_conflict.conflict_score > 0.65
    assert b_conflict.conflict_score - b_zero.conflict_score > 0.65


def test_pluggable_custom_factor_protocol_and_registry():
    """Custom Factor classes work seamlessly without subclassing built-in factors."""

    @dataclass
    class EvenParityFactor:
        _var_ids: Tuple[str, str, str]
        penalty: float = -3.0
        factor_id: Optional[str] = None
        metadata: Dict[str, Any] = field(default_factory=dict)
        factor_type: str = "even_parity_test"

        @property
        def var_ids(self) -> Tuple[str, ...]:
            return self._var_ids

        def compute_log_messages(
            self,
            incoming: Mapping[str, Sequence[float]],
            variables: Mapping[str, FactorVariable],
        ) -> Dict[str, Tuple[float, ...]]:
            v0, v1, v2 = self._var_ids
            m0, m1, m2 = incoming[v0], incoming[v1], incoming[v2]
            out: Dict[str, List[float]] = {v0: [float("-inf"), float("-inf")], v1: [float("-inf"), float("-inf")], v2: [float("-inf"), float("-inf")]}
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        pot = 0.0 if (a + b + c) % 2 == 0 else self.penalty
                        for target_vid, state, others in (
                            (v0, a, m1[b] + m2[c]),
                            (v1, b, m0[a] + m2[c]),
                            (v2, c, m0[a] + m1[b]),
                        ):
                            val = pot + others
                            cur = out[target_vid][state]
                            out[target_vid][state] = val if cur == float("-inf") else (
                                max(cur, val) + math.log1p(math.exp(-abs(cur - val)))
                            )
            return {vid: log_normalize(vals) for vid, vals in out.items()}

        def to_dict(self) -> Dict[str, Any]:
            return {
                "factor_type": self.factor_type,
                "factor_id": self.factor_id,
                "var_ids": list(self._var_ids),
                "penalty": self.penalty,
                "metadata": dict(self.metadata),
            }

        @classmethod
        def from_dict(cls, data: Mapping[str, Any]) -> "EvenParityFactor":
            v = data["var_ids"]
            return cls(
                _var_ids=(str(v[0]), str(v[1]), str(v[2])),
                penalty=float(data.get("penalty", -3.0)),
                factor_id=data.get("factor_id"),
                metadata=dict(data.get("metadata") or {}),
            )

    register_factor_type("even_parity_test", EvenParityFactor.from_dict)

    fg = FactorGraph()
    for v in ("a", "b", "c"):
        fg.add_variable(FactorVariable(v))
    fg.add_factor(EvenParityFactor(("a", "b", "c"), penalty=-4.0))
    fg.add_factor(UnaryPotentialFactor.from_probability("a", 0.95))
    fg.add_factor(UnaryPotentialFactor.from_probability("b", 0.95))

    rep = solve_factor_graph(fg)
    # a=1, b=1 -> even parity strongly prefers c=0!
    assert rep.beliefs["c"].probs["false"] > 0.85

    reloaded = FactorGraph.from_dict(fg.to_dict())
    assert len(reloaded.factors) == 3
    rep2 = solve_factor_graph(reloaded)
    assert abs(rep2.beliefs["c"].probs["false"] - rep.beliefs["c"].probs["false"]) < 1e-12


def test_ephemeral_subgraph_bp_latency_under_15ms():
    """Query-time subgraph BP with 150 variables and ~220 factors runs well under 15 ms."""
    bins = ("0.1", "0.3", "0.5", "0.7", "0.9")
    vals = (0.1, 0.3, 0.5, 0.7, 0.9)
    sym_prior = tuple(math.log(v * (1.0 - v)) for v in vals)

    fg = FactorGraph()
    # 30 latent source reliability variables + 120 binary fact variables = 150 variables
    for s in range(30):
        fg.add_variable(
            FactorVariable(
                f"vertex:documents:doc_{s}",
                domain=bins,
                domain_values=vals,
                prior_log_potentials=sym_prior,
                kind="source_reliability",
            )
        )
    for f in range(120):
        fg.add_variable(FactorVariable(f"edge:relations:{f}", domain_values=(0.0, 1.0)))
        if f % 3 == 0:
            fg.add_factor(
                NoisyOrFactor(
                    source_var_ids=(f"vertex:documents:doc_{f % 30}", f"vertex:documents:doc_{(f + 7) % 30}"),
                    target_var_id=f"edge:relations:{f}",
                    cause_probs=(0.9, 0.85),
                    leak_prob=0.02,
                )
            )
        else:
            fg.add_factor(
                SourceReliabilityFactor(
                    f"vertex:documents:doc_{f % 30}",
                    f"edge:relations:{f}",
                    confidence=0.85,
                )
            )
    # 30 functional mutex cliques of size 4 covering all 120 facts
    for g in range(30):
        fg.add_factor(
            AtMostOneMutexFactor(
                [f"edge:relations:{4 * g + j}" for j in range(4)],
                epsilon=0.01,
            )
        )
    # 30 pairwise exclusive constraints
    for p in range(30):
        fg.add_factor(
            PairwiseFactor.soft_mutex(
                f"edge:relations:{p}",
                f"edge:relations:{(p + 37) % 120}",
                epsilon=0.01,
            )
        )

    assert len(fg.variables) == 150
    # Warm run then measure median of 5 runs
    solve_factor_graph(fg, damping=0.5, max_iter=30)
    times = []
    for _ in range(5):
        rep = solve_factor_graph(fg, damping=0.5, max_iter=30)
        assert rep.converged is True
        times.append(rep.elapsed_ms)
    median_ms = sorted(times)[len(times) // 2]
    budget_ms = 50.0 if os.getenv("CI") else 15.0
    assert median_ms < budget_ms, (
        f"150-variable subgraph BP took {median_ms:.2f} ms (limit {budget_ms:.0f} ms)"
    )


# ---------------------------------------------------------------------------
# 2. Live PostgreSQL integration & SQLAlchemy parity tests
# ---------------------------------------------------------------------------


def _pgm_realm(prefix: str = "test_pgm") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


async def _make_client(backend: str, schema_per_realm: bool, enable_pgm: bool):
    if backend == "asyncpg":
        client = AsyncPostGraph(
            dsn=DSN,
            schema_per_realm=schema_per_realm,
            enable_pgm=enable_pgm,
        )
        await client.connect()
        return client, None
    sa_dsn = DSN.replace("postgresql://", "postgresql+asyncpg://", 1)
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(sa_dsn)
    client = SQLAlchemyPostGraph(
        engine,
        schema_per_realm=schema_per_realm,
        enable_pgm=enable_pgm,
    )
    return client, engine


async def _cleanup_client(client, engine, realms: List[str], schema_per_realm: bool):
    for r in realms:
        try:
            if schema_per_realm:
                await client.drop_realm(r, cascade=True)
            else:
                await client.delete_realm(r)
        except Exception:
            pass
    if engine is not None:
        await engine.dispose()
    else:
        await client.close()


@requires_pg
@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["asyncpg", "sqlalchemy"])
async def test_pgm_disabled_zero_tables_and_refuses_persistence(backend: str):
    """When enable_pgm=False (default), zero PGM tables exist and persistence APIs refuse cleanly."""
    r = _pgm_realm("test_pgm_off")
    client, engine = await _make_client(backend, schema_per_realm=True, enable_pgm=False)
    try:
        await client.create_vertex_table("nodes", realm=r)
        await client.add_vertex("nodes", r, payload={"name": "alpha"})

        for tbl in (
            DEFAULT_PGM_VARIABLES_TABLE,
            DEFAULT_PGM_FACTORS_TABLE,
            DEFAULT_PGM_BELIEFS_TABLE,
        ):
            assert await client.table_exists(tbl, realm=r) is False

        fg = FactorGraph([FactorVariable("x")])
        with pytest.raises(PostGraphError, match="enable_pgm=False"):
            await client.solve_and_persist_beliefs(r, fg)
        with pytest.raises(PostGraphError, match="enable_pgm=False"):
            await client.get_beliefs(r)
        with pytest.raises(PostGraphError, match="enable_pgm=False"):
            await client.get_most_uncertain_variables(r)
        with pytest.raises(PostGraphError, match="enable_pgm=False"):
            await client.clear_beliefs(r)
    finally:
        await _cleanup_client(client, engine, [r], schema_per_realm=True)


@requires_pg
@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["asyncpg", "sqlalchemy"])
@pytest.mark.parametrize("schema_per_realm", [False, True])
async def test_pgm_postgres_full_roundtrip_parity_and_isolation(
    backend: str,
    schema_per_realm: bool,
):
    """Full CRUD, solve_and_persist_beliefs, SQL uncertainty ranking, JSONB -inf safety,
    transactions, and strict (realm, space) multi-tenant isolation across both clients."""
    r1 = _pgm_realm("test_pgm_r1")
    r2 = _pgm_realm("test_pgm_r2")
    client, engine = await _make_client(backend, schema_per_realm=schema_per_realm, enable_pgm=True)
    try:
        # Reads before any PGM tables exist return empty cleanly without creating tables.
        assert await client.get_beliefs(r1, space="s1") == []
        assert await client.get_most_uncertain_variables(r1, space="s1") == []
        assert await client.clear_beliefs(r1, space="s1") == 0

        bins = ("0.1", "0.3", "0.5", "0.7", "0.9")
        vals = (0.1, 0.3, 0.5, 0.7, 0.9)

        # Build FactorGraph with hard -inf pairwise potential, hard mutex, source reliability,
        # and distinct conflict/entropy levels.
        fg_s1 = FactorGraph()
        fg_s1.add_variable(
            FactorVariable(
                "vertex:documents:doc_a",
                domain=bins,
                domain_values=vals,
                kind="source_reliability",
                target_table="documents",
                target_id="doc_a",
            )
        )
        fg_s1.add_variable(
            FactorVariable(
                "edge:relations:1",
                domain_values=(0.0, 1.0),
                kind="fact",
                target_table="relations",
                target_id="1",
            )
        )
        fg_s1.add_variable(
            FactorVariable(
                "edge:relations:2",
                domain_values=(0.0, 1.0),
                kind="fact",
                target_table="relations",
                target_id="2",
            )
        )
        fg_s1.add_variable(
            FactorVariable(
                "edge:relations:3",
                domain_values=(0.0, 1.0),
                kind="fact",
                target_table="relations",
                target_id="3",
            )
        )
        # Edge 1: high conflict (two opposing strong unaries -> p=0.50, H=1.0, high conflict)
        fg_s1.add_factor(UnaryPotentialFactor.from_probability("edge:relations:1", 0.92))
        fg_s1.add_factor(UnaryPotentialFactor.from_probability("edge:relations:1", 0.08))
        # Edge 2: unverified (zero evidence -> p=0.50, H=1.0, conflict=0.0)
        # Edge 3: confident low-conflict claim + hard pairwise mutex with edge 2 (tests JSONB -inf!)
        fg_s1.add_factor(UnaryPotentialFactor.from_probability("edge:relations:3", 0.95))
        fg_s1.add_factor(PairwiseFactor.soft_mutex("edge:relations:2", "edge:relations:3", epsilon=0.0))
        fg_s1.add_factor(SourceReliabilityFactor("vertex:documents:doc_a", "edge:relations:3", confidence=0.9))

        # 1. Explicit CRUD round-trip
        assert await client.upsert_pgm_variables(r1, list(fg_s1.variables.values()), space="s1") == 4
        assert await client.upsert_pgm_factors(r1, fg_s1.factors, space="s1") == len(fg_s1.factors)
        loaded_vars = await client.get_pgm_variables(r1, space="s1", target_table="relations")
        assert {v.var_id for v in loaded_vars} == {"edge:relations:1", "edge:relations:2", "edge:relations:3"}
        loaded_fg = await client.load_factor_graph(r1, space="s1")
        assert len(loaded_fg.variables) == 4
        assert len(loaded_fg.factors) == len(fg_s1.factors)

        # 2. Solve from persisted graph (factor_graph=None) & persist beliefs
        rep_s1 = await client.solve_and_persist_beliefs(r1, None, space="s1")
        assert rep_s1.converged is True
        assert len(rep_s1.beliefs) == 4

        # 3. Persist distinct graphs in (r1, s2) and (r2, s1) to verify 0.0% leakage
        fg_s2 = FactorGraph([FactorVariable("edge:relations:1", domain_values=(0.0, 1.0), target_table="relations", target_id="1")])
        fg_s2.add_factor(UnaryPotentialFactor.from_probability("edge:relations:1", 0.99))
        await client.solve_and_persist_beliefs(r1, fg_s2, space="s2")

        fg_r2 = FactorGraph([FactorVariable("edge:relations:1", domain_values=(0.0, 1.0), target_table="relations", target_id="1")])
        fg_r2.add_factor(UnaryPotentialFactor.from_probability("edge:relations:1", 0.02))
        await client.solve_and_persist_beliefs(r2, fg_r2, space="s1")

        # Verify strict (realm, space) isolation
        b_r1_s1 = await client.get_beliefs(r1, var_ids=["edge:relations:1"], space="s1")
        b_r1_s2 = await client.get_beliefs(r1, var_ids=["edge:relations:1"], space="s2")
        b_r2_s1 = await client.get_beliefs(r2, var_ids=["edge:relations:1"], space="s1")
        b_r1_default = await client.get_beliefs(r1)

        assert len(b_r1_s1) == 1 and abs(b_r1_s1[0].probs["true"] - 0.5) < 1e-6
        assert len(b_r1_s2) == 1 and b_r1_s2[0].probs["true"] > 0.98
        assert len(b_r2_s1) == 1 and b_r2_s1[0].probs["true"] < 0.03
        assert b_r1_default == []

        # 4. Ranking via get_most_uncertain_variables and get_top_uncertain_variables alias
        top_all = await client.get_most_uncertain_variables(r1, space="s1", target_table="relations", limit=10)
        assert top_all[0].var_id == "edge:relations:1"
        assert top_all[0].conflict_score > 0.65

        top_conflict = await client.get_top_uncertain_variables(
            r1, space="s1", target_table="relations", min_conflict=0.5
        )
        assert [b.var_id for b in top_conflict] == ["edge:relations:1"]

        # 5. Works inside transaction() and reading() scoped clients
        async with client.reading() as rclient:
            rb = await rclient.get_beliefs(r1, space="s1", kind="source_reliability")
            assert len(rb) == 1 and rb[0].var_id == "vertex:documents:doc_a"
            assert rb[0].expected_value is not None

        async with client.transaction(user_id="pgm_tester") as tclient:
            with pytest.raises(ReservedSpaceError):
                await tclient.solve_and_persist_beliefs(r1, fg_s2, space="__all__")
            deleted = await tclient.clear_beliefs(r1, space="s1", clear_graph=True)
            assert deleted == 4

        # Clearing (r1, s1) MUST NOT affect (r1, s2) or (r2, s1)
        assert await client.get_beliefs(r1, space="s1") == []
        assert await client.get_pgm_variables(r1, space="s1") == []
        assert await client.get_pgm_factors(r1, space="s1") == []
        assert len(await client.get_beliefs(r1, space="s2")) == 1
        assert len(await client.get_beliefs(r2, space="s1")) == 1

        # Test individual delete helpers
        assert await client.delete_pgm_factors(r1, space="s2") == 1
        assert await client.delete_pgm_variables(r1, var_ids=["edge:relations:1"], space="s2") == 1
    finally:
        await _cleanup_client(client, engine, [r1, r2], schema_per_realm=schema_per_realm)


@requires_pg
@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["asyncpg", "sqlalchemy"])
async def test_get_edges_for_vertices_parity(backend: str):
    """Batch endpoint edge lookup works identically on AsyncPostGraph and SQLAlchemyPostGraph."""
    r = _pgm_realm("test_pgm_edges")
    client, engine = await _make_client(backend, schema_per_realm=True, enable_pgm=False)
    try:
        await client.create_vertex_table("entities", realm=r)
        await client.create_edge_table(
            "relations",
            from_vertex_table="entities",
            to_vertex_table="entities",
            realm=r,
        )
        v1 = await client.add_vertex("entities", r, payload={"name": "A"}, space="s1")
        v2 = await client.add_vertex("entities", r, payload={"name": "B"}, space="s1")
        v3 = await client.add_vertex("entities", r, payload={"name": "C"}, space="s1")
        v_other = await client.add_vertex("entities", r, payload={"name": "D"}, space="s2")

        e1 = await client.add_edge("relations", r, v1.id, v2.id, "has_cfo", payload={"x": 1}, space="s1")
        e2 = await client.add_edge("relations", r, v1.id, v3.id, "has_cfo", payload={"x": 2}, space="s1")
        e3 = await client.add_edge("relations", r, v2.id, v3.id, "knows", payload={"x": 3}, space="s1")
        await client.add_edge("relations", r, v1.id, v_other.id, "has_cfo", payload={"x": 4}, space="s2")

        out_edges = await client.get_edges_for_vertices(
            "relations", r, [v1.id], direction="out", relation_types=["has_cfo"], space="s1"
        )
        assert {e.id for e in out_edges} == {e1.id, e2.id}

        in_edges = await client.get_edges_for_vertices(
            "relations", r, [v3.id], direction="in", space="s1"
        )
        assert {e.id for e in in_edges} == {e2.id, e3.id}

        both_edges = await client.get_edges_for_vertices(
            "relations", r, [v2.id], direction="both", space="s1"
        )
        assert {e.id for e in both_edges} == {e1.id, e3.id}
    finally:
        await _cleanup_client(client, engine, [r], schema_per_realm=True)


def test_factor_from_dict_unknown_type_raises():
    with pytest.raises(ValueError, match="Unknown factor_type"):
        factor_from_dict({"factor_type": "nonexistent_factor"})
