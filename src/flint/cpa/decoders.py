"""Structural CPA decoders over per-pair proposals.

Every ordered column pair (i, j) with candidates proposes one property: the argmax of its
candidate probabilities (first index among candidates sorted by property ID). A proposal is
eligible when its score is at least the null threshold tau. Three decoders read the same
proposals and the same tau:

  D0  threshold: emit every eligible proposal.
  D1  one parent: per (table, object column) keep only the strongest eligible incoming edge.
  D2  arborescence: maximum-weight spanning arborescence per table with a virtual root
      (Edmonds' algorithm); eligible edges only, so cycles of D1 are broken.

At a shared tau, D1 and D2 are both subsets of D0, so neither structural decoder can raise
true positives or recall above D0 (checked in tests/test_cpa_decoders.py).
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx


def proposals(rows):
    """rows: iterable of dicts with tid, i, j, cands, probs. Returns (tid, i, j, p, score) using
    the first maximum over candidates sorted by property ID."""
    out = []
    for r in rows:
        probs = r["probs"]
        k = max(range(len(probs)), key=lambda q: (probs[q], -q))
        out.append((r["tid"], r["i"], r["j"], r["cands"][k], float(probs[k])))
    return out


def decode_d0(props, tau):
    """D0: every per-pair argmax property with score >= tau."""
    return {(t, i, j, p) for t, i, j, p, s in props if s >= tau}


def decode_d1(props, tau):
    """D1: per (table, object column) the strongest eligible incoming edge (cycles allowed).
    Ties: larger score, then smaller subject column index."""
    best = {}
    for t, i, j, p, s in props:
        if s < tau:
            continue
        key = (t, j)
        cur = best.get(key)
        if cur is None or (s, -i) > (cur[4], -cur[1]):
            best[key] = (t, i, j, p, s)
    return {(t, i, j, p) for t, i, j, p, s in best.values()}


def decode_d2(props, tau, eps=1e-9):
    """D2: maximum-weight arborescence per table with a virtual root. Only eligible edges enter the
    graph, with weight (score - tau) + eps > 0; root edges have weight 0. D2 equals D1 whenever the
    D1 choice of a table is acyclic."""
    by_t = defaultdict(list)
    for e in props:
        if e[4] >= tau:
            by_t[e[0]].append(e)
    out = set()
    for t, es in by_t.items():
        g = nx.DiGraph()
        cols = {e[1] for e in es} | {e[2] for e in es}
        for c in cols:
            g.add_edge("ROOT", c, weight=0.0)
        for _, i, j, p, s in es:
            # deterministic tie-break among equal scores: tiny preference for the smaller subject column
            g.add_edge(i, j, weight=(s - tau) + eps - 1e-12 * i, prop=p)
        arb = nx.maximum_spanning_arborescence(g, preserve_attrs=True)
        for u, v, d in arb.edges(data=True):
            if u != "ROOT":
                out.add((t, u, v, d["prop"]))
    return out


DECODERS = {"D0": decode_d0, "D1": decode_d1, "D2": decode_d2}


def d1_cycles(d1_pred):
    """(number of tables whose D1 graph has a directed cycle, number of cycles)."""
    by_t = defaultdict(list)
    for t, i, j, p in d1_pred:
        by_t[t].append((i, j))
    n_tab = n_cyc = 0
    for es in by_t.values():
        cyc = list(nx.simple_cycles(nx.DiGraph(es)))
        if cyc:
            n_tab += 1
            n_cyc += len(cyc)
    return n_tab, n_cyc
