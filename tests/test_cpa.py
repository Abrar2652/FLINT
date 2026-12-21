"""Unit tests of the CPA decoders, scoring and fold-local priors (synthetic inputs, no data needed)."""
import itertools
import random

import numpy as np
import pytest

from flint.cpa.decoders import decode_d0, decode_d1, decode_d2, proposals
from flint.cpa.ranker import MLPEnsemble, fill_prior, prior_counts, tune
from flint.cpa.scoring import Counts, paired_bootstrap, per_table_counts, summarize


def rand_props(rng, n_tables=20, max_cols=5):
    props = []
    for t in range(n_tables):
        nc = rng.randint(2, max_cols)
        for i, j in itertools.permutations(range(nc), 2):
            if rng.random() < 0.5:
                props.append((f"t{t}", i, j, f"P{rng.randint(1, 4)}", round(rng.random(), 3)))
    return props


def branching_objective(edges, tau, eps=1e-9):
    return sum((s - tau) + eps - 1e-12 * i for _, i, j, _, s in edges)


def is_branching(edges):
    parents = {}
    for _, i, j, _, _ in edges:
        if j in parents:
            return False
        parents[j] = i
    for start in parents:  # acyclic: following parents never revisits a node
        seen, v = set(), start
        while v in parents:
            if v in seen:
                return False
            seen.add(v)
            v = parents[v]
    return True


@pytest.mark.parametrize("seed", range(10))
def test_subset_chain_at_shared_tau(seed):
    rng = random.Random(seed)
    props = rand_props(rng)
    for tau in (0.1, 0.3, 0.5, 0.7):
        d0, d1, d2 = decode_d0(props, tau), decode_d1(props, tau), decode_d2(props, tau)
        assert d1 <= d0 and d2 <= d0
        by_t = {}
        for t, i, j, p in d2:
            assert (t, j) not in by_t  # one parent
            by_t[(t, j)] = i


@pytest.mark.parametrize("seed", range(40))
def test_arborescence_is_exhaustive_optimum(seed):
    """D2 attains the best objective over all branchings of eligible edges (tiny graphs); when the D1
    choice is acyclic it attains the same objective as D1."""
    rng = random.Random(1000 + seed)
    nc = rng.randint(2, 4)
    tau = 0.3
    props = [("t", i, j, "P1", round(rng.random(), 2)) for i, j in itertools.permutations(range(nc), 2)
             if rng.random() < 0.7]
    elig = [e for e in props if e[4] >= tau]
    best = 0.0
    for k in range(len(elig) + 1):
        for sub in itertools.combinations(elig, k):
            if is_branching(sub):
                best = max(best, branching_objective(sub, tau))
    d2 = decode_d2(props, tau)
    d2_edges = [e for e in elig if (e[0], e[1], e[2], e[3]) in d2]
    assert is_branching(d2_edges)
    assert abs(branching_objective(d2_edges, tau) - best) < 1e-9
    d1 = decode_d1(props, tau)
    d1_edges = [e for e in elig if (e[0], e[1], e[2], e[3]) in d1]
    if is_branching(d1_edges):
        assert abs(branching_objective(d1_edges, tau) - best) < 1e-9


def test_cycle_two_parents_disconnected():
    props = [("t", 0, 1, "P1", 0.9), ("t", 1, 0, "P2", 0.8),  # 2-cycle
             ("t", 2, 3, "P3", 0.7), ("t", 4, 3, "P4", 0.6),  # two parents of column 3
             ("t", 5, 6, "P5", 0.5)]                        # disconnected component
    d1, d2 = decode_d1(props, 0.4), decode_d2(props, 0.4)
    assert ("t", 0, 1, "P1") in d1 and ("t", 1, 0, "P2") in d1  # D1 keeps the cycle
    assert ("t", 1, 0, "P2") not in d2 and ("t", 0, 1, "P1") in d2  # D2 drops the weaker cycle edge
    assert ("t", 4, 3, "P4") not in d1 and ("t", 2, 3, "P3") in d1
    assert ("t", 5, 6, "P5") in d1 and ("t", 5, 6, "P5") in d2


def test_tie_rules():
    # argmax ties go to the first candidate in sorted property order
    rows = [dict(tid="t", i=0, j=1, cands=["P1", "P2"], probs=[0.5, 0.5])]
    assert proposals(rows)[0][3] == "P1"
    # a score equal to tau is eligible (>=); tune picks the smallest tau among equal F1
    props = [("t", 0, 1, "P1", 0.5)]
    assert decode_d0(props, 0.5) == {("t", 0, 1, "P1")}
    tau, f = tune(props, {("t", 0, 1, "P1")}, decode_d0)
    assert tau == 0.02 and f == 1.0


def test_counts_missing_wrong_empty():
    gold = {("a", 0, 1, "P1"), ("a", 0, 2, "P2"), ("b", 0, 1, "P3")}
    pred = {("a", 0, 1, "P1"), ("a", 0, 2, "P9")}  # one right, one wrong property; table b empty
    pt = per_table_counts(pred, gold, ["a", "b"])
    assert (pt["a"].tp, pt["a"].fp, pt["a"].fn) == (1, 1, 1)  # wrong property = FP + FN
    assert (pt["b"].tp, pt["b"].fp, pt["b"].fn) == (0, 0, 1)  # empty candidate table = FN
    s = summarize(pt)
    assert s["micro_f1"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 2))
    assert Counts(0, 0, 0).f1 == 0.0


def test_bootstrap_identity_and_sign():
    tables = [f"t{k}" for k in range(30)]
    a = [{t: Counts(2, 0, 0) for t in tables}]
    b = [{t: Counts(1, 1, 1) for t in tables}]
    p, lo, hi, fr = paired_bootstrap(a, b, tables, B=200)
    assert p > 0 and lo > 0 and fr == 1.0
    p, lo, hi, _ = paired_bootstrap(a, a, tables, B=50)
    assert p == lo == hi == 0.0


def _toy_pairs():
    return [dict(tid=t, i=0, j=1, gold=g, cands=["P1", "P2"]) for t, g in
            [("a", "P1"), ("b", "P1"), ("c", "P2"), ("d", None)]]


def test_prior_uses_fitting_tables_only():
    pairs = _toy_pairs()
    X = np.zeros((8, 13))
    offs = np.array([0, 2, 4, 6, 8])
    cand_prop = ["P1", "P2"] * 4
    Xa = fill_prior(X, pairs, offs, cand_prop, {"a", "b"})
    pairs2 = [dict(p) for p in pairs]
    pairs2[2]["gold"] = "P1"  # change a label outside the fitting tables
    Xb = fill_prior(X, pairs2, offs, cand_prop, {"a", "b"})
    assert np.array_equal(Xa, Xb)
    assert prior_counts(pairs, {"a", "b"}) == prior_counts(pairs2, {"a", "b"})


def test_mlp_can_overfit_small_fixture():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 13))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    rows = {f"t{k}": np.arange(k * 10, k * 10 + 10) for k in range(20)}
    m = MLPEnsemble(0).fit(X, y, rows, set(rows))
    acc = ((m.predict(X) > 0.5) == y).mean()
    assert acc > 0.9
