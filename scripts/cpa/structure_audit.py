"""Structure of the gold CPA graphs and decoder performance by structure.

For 250WT (read from the raw semantic models, before any collapsing) and the SemTab sets with
directed CPA gold, per table: subject columns, object columns with more than one incoming gold
edge, directed cycles, parallel properties on one ordered column pair, alternative semantic
models. The number of gold edges an arborescence can represent is computed exactly as a maximum
branching of the unit-weight gold graph (a virtual root with zero-weight edges adds nothing);
the one-parent ceiling ignores cycles (number of object columns with an incoming gold edge).
Then the decoders of a run are evaluated by stratum (subject count, structural violation, width).

Usage: python scripts/cpa/structure_audit.py [--runs p1_main gold_main] [--out experiments/cpa/analysis]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

from flint.cpa.evaluation import run_dir
from flint.cpa.scoring import Counts
from flint.data.loaders import load_dataset


def graph_stats(edges):
    """edges: list of (i, j, p) directed gold edges of one table (parallel properties allowed)."""
    pairs = Counter((i, j) for i, j, _ in edges)
    g = nx.DiGraph()
    g.add_edges_from({(i, j) for i, j, _ in edges})
    indeg = Counter(j for i, j in g.edges)
    cycles = list(nx.simple_cycles(g))
    ug = nx.DiGraph()
    ug.add_weighted_edges_from([(i, j, 1.0) for i, j in g.edges])
    branching = nx.maximum_branching(ug, attr="weight") if ug.number_of_edges() else nx.DiGraph()
    return dict(n_edges=len(edges), n_pairs=len(pairs), subjects=sorted({i for i, _, _ in edges}),
                multi_parent_objects=sum(1 for v in indeg.values() if v > 1),
                parallel_pairs=sum(1 for v in pairs.values() if v > 1),
                cycles=[len(c) for c in cycles],
                representable_tree=branching.number_of_edges(),
                representable_one_parent=len(indeg))


def raw_250wt_edges():
    """Gold edges of 250WT straight from every semantic model, without collapsing one ordered pair
    to one property. Returns {tid: {"sm0": [...], "n_sms": k, "sm_edges": [[...], ...]}}."""
    from sm.dataset import Dataset

    from flint.data.loaders import _RDFS_LABEL, _STATEMENT, _wd_id
    from flint.utils.paths import dataset_dir
    out = {}
    for ex in Dataset(dataset_dir("250wt")).load():
        per_sm = []
        for sm0 in ex.sms:
            col_cls = {}
            for e in sm0.iter_edges():
                if e.abs_uri == _RDFS_LABEL:
                    ci = getattr(sm0.get_node(e.target), "col_index", None)
                    if ci is not None:
                        col_cls[e.source] = ci
            col_dn = {n.id: n.col_index for n in sm0.iter_nodes() if getattr(n, "col_index", None) is not None}
            colof = lambda nid: col_cls.get(nid, col_dn.get(nid))  # noqa: E731
            edges = []
            for e in sm0.iter_edges():
                if e.source not in col_cls or e.abs_uri == _RDFS_LABEL:
                    continue
                s = col_cls[e.source]
                prop = _wd_id(e.abs_uri)
                tgt = sm0.get_node(e.target)
                if getattr(tgt, "abs_uri", None) == _STATEMENT:
                    for e2 in sm0.iter_edges():
                        if e2.source != e.target or e2.abs_uri == _RDFS_LABEL:
                            continue
                        o = colof(e2.target)
                        if o is None or o == s:
                            continue
                        rel = _wd_id(e2.abs_uri) or prop
                        if rel:
                            edges.append((s, o, rel))
                else:
                    o = colof(e.target)
                    if prop and o is not None and o != s:
                        edges.append((s, o, prop))
            per_sm.append(edges)
        out[ex.table.table.table_id] = dict(sm0=per_sm[0], n_sms=len(per_sm), sm_edges=per_sm)
    return out


def audit(tables):
    """tables: {tid: [(i, j, p), ...]} -> (summary, per-table stats)."""
    per = {t: graph_stats(e) for t, e in tables.items() if e}
    tot = sum(s["n_edges"] for s in per.values())
    summ = dict(
        tables_with_cpa=len(per), gold_edges=tot,
        multi_subject_tables=sum(1 for s in per.values() if len(s["subjects"]) > 1),
        tables_with_multi_parent_object=sum(1 for s in per.values() if s["multi_parent_objects"]),
        multi_parent_objects=sum(s["multi_parent_objects"] for s in per.values()),
        tables_with_cycle=sum(1 for s in per.values() if s["cycles"]),
        cycle_lengths=dict(Counter(c for s in per.values() for c in s["cycles"])),
        tables_with_parallel_properties=sum(1 for s in per.values() if s["parallel_pairs"]),
        parallel_pairs=sum(s["parallel_pairs"] for s in per.values()),
        representable_by_arborescence=sum(s["representable_tree"] for s in per.values()),
        representable_by_one_parent=sum(s["representable_one_parent"] for s in per.values()),
    )
    summ["arborescence_ceiling"] = summ["representable_by_arborescence"] / tot if tot else None
    summ["one_parent_ceiling"] = summ["representable_by_one_parent"] / tot if tot else None
    return summ, per


def stratified(run, per_stats, ncols, decoders=("D0@shared", "D1@shared", "D2@shared", "D2@own")):
    preds = json.load(open(run_dir(run) / "predictions.json"))
    recs = {r.table_id: r for r in load_dataset("250wt") if r.gold_cpa}
    G = {(t, i, j, p) for t, r in recs.items() for (i, j), p in r.gold_cpa.items()}

    def stratum(t):
        s = per_stats.get(t)
        sub = "1 subject" if s is None or len(s["subjects"]) <= 1 else "2+ subjects"
        viol = "violation" if s and (s["multi_parent_objects"] or s["cycles"]) else "no violation"
        w = ncols[t]
        width = "width <= 5" if w <= 5 else ("width 6-9" if w <= 9 else "width >= 10")
        return {"subjects": sub, "violation": viol, "width": width}

    strata = {t: stratum(t) for t in recs}
    out = {}
    for dec in decoders:
        for dim in ("subjects", "violation", "width"):
            for lev in sorted({s[dim] for s in strata.values()}):
                tids = {t for t, s in strata.items() if s[dim] == lev}
                f1s = []
                for seed_pred in preds[dec]:
                    P = {tuple(x) for x in seed_pred if x[0] in tids}
                    g = {x for x in G if x[0] in tids}
                    c = Counts(len(P & g), len(P - g), len(g - P))
                    f1s.append((c.f1, c.tp, c.fp, c.fn))
                out[f"{dec} | {dim} = {lev}"] = dict(
                    tables=len(tids), gold=sum(1 for x in G if x[0] in tids),
                    micro_f1=sum(x[0] for x in f1s) / len(f1s),
                    tp=sum(x[1] for x in f1s), fp=sum(x[2] for x in f1s), fn=sum(x[3] for x in f1s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["p1_main", "gold_main"])
    ap.add_argument("--out", default="experiments/cpa/analysis")
    a = ap.parse_args()
    res = {}
    raw = raw_250wt_edges()
    recs = {r.table_id: r for r in load_dataset("250wt")}
    collapsed = {t: [(i, j, p) for (i, j), p in r.gold_cpa.items()] for t, r in recs.items()}
    s_raw, per_raw = audit({t: v["sm0"] for t, v in raw.items()})
    s_col, per_col = audit(collapsed)
    res["250wt"] = dict(
        loader_collapsed=s_col, raw_first_semantic_model=s_raw,
        tables=len(recs), tables_with_cpa_gold=sum(1 for r in recs.values() if r.gold_cpa),
        tables_with_several_semantic_models=sum(1 for v in raw.values() if v["n_sms"] > 1),
        edges_lost_by_collapsing_parallel_properties=s_raw["gold_edges"] - s_col["gold_edges"],
        subject_column_count=dict(Counter(len(s["subjects"]) for s in per_col.values())))
    for ds in ("hardtables", "wikidatatables"):
        try:
            tabs = {r.table_id: [(i, j, p) for (i, j), p in r.gold_cpa.items()] for r in load_dataset(ds)}
            s, per = audit(tabs)
            s["subject_column_count"] = dict(Counter(len(x["subjects"]) for x in per.values()))
            res[ds] = s
        except Exception as e:  # noqa: BLE001
            res[ds] = dict(error=repr(e))
    ncols = {t: len(r.headers) for t, r in recs.items()}
    res["stratified"] = {}
    for run in a.runs:
        if (run_dir(run) / "predictions.json").exists():
            res["stratified"][run] = stratified(run, per_col, ncols)
    res["250wt_violating_tables"] = {t: dict(subjects=s["subjects"], multi_parent_objects=s["multi_parent_objects"],
                                             cycles=s["cycles"]) for t, s in per_col.items()
                                     if s["multi_parent_objects"] or s["cycles"]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / "structure.json", "w"), indent=1)
    for k in ("250wt", "hardtables", "wikidatatables"):
        print(k, json.dumps(res[k], indent=None)[:900])


if __name__ == "__main__":
    main()
