"""Decode and evaluate CPA runs written by flint.cpa.pipeline.

For every seed and outer fold the test proposals are decoded with that fold's thresholds:
  own     D0 at tau_D0, D1 at tau_D1, D2 at tau_D2 (each decoder with its own inner-tuned tau)
  shared  D0, D1 and D2 all at tau_D0 (isolates the structural rule; D1, D2 are subsets of D0)
Reports pooled micro and mean per-table metrics (mean and sd over seeds), candidate recall,
threshold-free ranking metrics on reachable gold pairs (top-1 accuracy, mean reciprocal rank),
supplied-pair F1 (the gold column pairs are given; unreachable pairs count as errors), change counts
between decoders, cycles in the predicted D1 graphs, exact score ties, a retrospective oracle
threshold (best single tau on the test predictions, all gold relations in the denominator; a
sensitivity diagnostic only) and paired table bootstraps between decoders.
"""
from __future__ import annotations

import gzip
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from flint.cpa.decoders import DECODERS, d1_cycles, proposals
from flint.cpa.ranker import TAU_GRID
from flint.cpa.scoring import gold_set, paired_bootstrap, per_table_counts, summarize
from flint.utils.paths import repo_root

RUNS = repo_root() / "experiments/cpa/runs"


def run_dir(name) -> Path:
    p = Path(name)
    return p if p.is_dir() else RUNS / name


def load_run(name):
    runs = []
    for s in range(5):
        fp = run_dir(name) / f"scores_s{s}.json.gz"
        if fp.exists():
            with gzip.open(fp, "rt") as f:
                runs.append(json.load(f))
    return runs


def _taus(meta, fk):
    ft = meta["fold_tau"]
    return ft[fk] if fk in ft else ft[str(fk)]


def decode_run(run):
    """name -> set of predicted tuples for one seed, plus all proposals."""
    meta, rows = run["meta"], run["rows"]
    by_fold = defaultdict(list)
    for r in rows:
        by_fold[meta["fold_of"][r["tid"]]].append(r)
    out = defaultdict(set)
    props_all = []
    for fk, rs in by_fold.items():
        props = proposals(rs)
        props_all += props
        taus = _taus(meta, fk)
        t0 = taus["D0"][0]
        for name, fn in DECODERS.items():
            out[f"{name}@own"] |= fn(props, taus[name][0])
            out[f"{name}@shared"] |= fn(props, t0)
    return dict(out), props_all


def ranking_metrics(rows, G):
    """Threshold-free metrics on one seed's test rows."""
    gold_pairs = {(t, i, j): p for t, i, j, p in G}
    by_pair = {(r["tid"], r["i"], r["j"]): r for r in rows}
    reach, top1, rr, sup_tp, sup_pred, argmax_ties = 0, 0, 0.0, 0, 0, 0
    for key, gp in gold_pairs.items():
        r = by_pair.get(key)
        if r is None or not r["cands"]:
            continue
        pr = r["probs"]
        k = max(range(len(pr)), key=lambda q: (pr[q], -q))
        sup_pred += 1
        sup_tp += r["cands"][k] == gp
        if gp in r["cands"]:
            reach += 1
            top1 += r["cands"][k] == gp
            g = r["cands"].index(gp)
            rank = 1 + sum(1 for q in range(len(pr)) if (pr[q], -q) > (pr[g], -g))
            rr += 1.0 / rank
    for r in rows:
        pr = r["probs"]
        if len(pr) > 1 and sorted(pr)[-1] == sorted(pr)[-2]:
            argmax_ties += 1
    ng = len(gold_pairs)
    sp = sup_tp / sup_pred if sup_pred else 0.0
    sr = sup_tp / ng
    return dict(reachable=reach, top1_acc_reachable=top1 / max(reach, 1), mrr_reachable=rr / max(reach, 1),
                supplied_pair_tp=sup_tp, supplied_pair_predicted=sup_pred, supplied_pair_P=sp,
                supplied_pair_R=sr, supplied_pair_f1=2 * sp * sr / (sp + sr) if sp + sr else 0.0,
                pairs_with_tied_argmax=argmax_ties)


def oracle_threshold(props, G, decoder):
    """Best single tau on TAU_GRID for the given (test) proposals; all gold relations in the
    recall denominator. Retrospective sensitivity analysis, never used for a reported operating point."""
    best = (-1.0, None)
    for tau in TAU_GRID:
        pred = decoder(props, tau)
        tp = len(pred & G)
        d = 2 * tp + (len(pred) - tp) + (len(G) - tp)
        f = 2 * tp / d if d else 0.0
        if f > best[0]:
            best = (f, tau)
    return dict(f1=best[0], tau=best[1])


def change_stats(a, b, G):
    """Edges in a but not b and in b but not a; a = before, b = after."""
    rem, add = a - b, b - a
    return dict(changed_tables=len({t[0] for t in rem | add}), fp_removed=sum(t not in G for t in rem),
                tp_removed=sum(t in G for t in rem), tp_added=sum(t in G for t in add),
                fp_added=sum(t not in G for t in add))


def gold_250wt():
    from flint.data.loaders import load_dataset
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    return recs, sorted(r.table_id for r in recs), gold_set({r.table_id: r.gold_cpa for r in recs})


def evaluate_run(name, write=True, bootstrap=True):
    recs, tables, G = gold_250wt()
    runs = load_run(name)
    if not runs:
        raise SystemExit(f"no scores for run {name}")
    per, pts, extra, preds = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    taus = []
    for run in runs:
        dec, _ = decode_run(run)
        rows = run["rows"]
        reach = [r for r in rows if r["gold"] and r["gold"] in r["cands"]]
        ok = 0
        for r in reach:
            k = max(range(len(r["probs"])), key=lambda q: (r["probs"][q], -q))
            ok += r["cands"][k] == r["gold"]
        extra["candidate_recall"].append(len(reach) / len(G))
        extra["argmax_acc_on_reachable"].append(ok / max(len(reach), 1))
        extra["ranking"].append(ranking_metrics(rows, G))
        _, props_all = decode_run(run)
        grid = set(TAU_GRID)
        extra["scores_equal_to_a_grid_tau"].append(sum(1 for p in props_all if p[4] in grid))
        for dn in ("D0", "D2"):
            extra[f"oracle_{dn}"].append(oracle_threshold(props_all, G, DECODERS[dn]))
        for name_, pred in dec.items():
            pt = per_table_counts(pred, G, tables)
            pts[name_].append(pt)
            per[name_].append(summarize(pt))
            preds[name_].append(sorted(pred))
        for sh in ("shared", "own"):
            extra[f"D0->D1@{sh}"].append(change_stats(dec[f"D0@{sh}"], dec[f"D1@{sh}"], G))
            extra[f"D1->D2@{sh}"].append(change_stats(dec[f"D1@{sh}"], dec[f"D2@{sh}"], G))
            extra[f"D1 cycles@{sh}"].append(d1_cycles(dec[f"D1@{sh}"]))
        assert dec["D1@shared"] <= dec["D0@shared"] and dec["D2@shared"] <= dec["D0@shared"]
        ft = run["meta"]["fold_tau"]
        taus.append({str(k): {d: v[0] for d, v in ft[k].items()} for k in ft})
    cfg = runs[0]["meta"]["config"]
    res = {"run": Path(name).name, "n_seeds": len(runs),
           "config": {k: v for k, v in cfg.items() if k not in ("out", "dump_pairs", "dump_only")},
           "taus": taus, "metrics": {}}
    for name_ in sorted(per):
        L = per[name_]
        sd = (lambda xs: st.stdev(xs) if len(xs) > 1 else 0.0)
        res["metrics"][name_] = dict(
            micro_f1=st.mean(x["micro_f1"] for x in L), micro_f1_sd=sd([x["micro_f1"] for x in L]),
            P=st.mean(x["P"] for x in L), R=st.mean(x["R"] for x in L),
            mean_table_f1=st.mean(x["mean_table_f1"] for x in L),
            mean_table_f1_sd=sd([x["mean_table_f1"] for x in L]),
            tp=sum(x["tp"] for x in L), fp=sum(x["fp"] for x in L), fn=sum(x["fn"] for x in L),
            by_seed=[dict(tp=x["tp"], fp=x["fp"], fn=x["fn"], micro_f1=x["micro_f1"]) for x in L])
    res["candidate_recall"] = st.mean(extra["candidate_recall"])
    res["argmax_acc_on_reachable"] = st.mean(extra["argmax_acc_on_reachable"])
    res["ranking"] = {k: st.mean(x[k] for x in extra["ranking"]) for k in extra["ranking"][0]}
    res["ranking_by_seed"] = extra["ranking"]
    res["scores_equal_to_a_grid_tau"] = sum(extra["scores_equal_to_a_grid_tau"])
    for dn in ("D0", "D2"):
        res[f"oracle_{dn}_retrospective"] = dict(f1=st.mean(x["f1"] for x in extra[f"oracle_{dn}"]),
                                                 by_seed=extra[f"oracle_{dn}"])
    for k in [k for k in extra if "->" in k]:
        res[k] = {kk: sum(x[kk] for x in extra[k]) for kk in extra[k][0]}
    for k in [k for k in extra if "cycles" in k]:
        res[k] = dict(tables_with_cycle=sum(x[0] for x in extra[k]), cycles=sum(x[1] for x in extra[k]))
    if bootstrap:
        boots = {}
        for a_, b_ in (("D1@shared", "D0@shared"), ("D2@shared", "D1@shared"), ("D2@shared", "D0@shared"),
                       ("D1@own", "D0@own"), ("D2@own", "D1@own"), ("D2@own", "D0@own")):
            for stat in ("micro_seedavg", "mean_f1"):
                p_, lo, hi, fr = paired_bootstrap(pts[a_], pts[b_], tables, stat=stat, B=10000, seed=0)
                boots[f"{a_} - {b_} [{stat}]"] = dict(delta=p_, lo=lo, hi=hi, frac_pos=fr)
        res["bootstrap"] = boots
    if write:
        d = run_dir(name)
        json.dump(res, open(d / "eval.json", "w"), indent=1)
        json.dump({k: v for k, v in preds.items()}, open(d / "predictions.json", "w"))
    return res, pts


def show(res):
    print(f"\n=== {res['run']} ({res['n_seeds']} seeds) cand-recall {res['candidate_recall']:.3f} "
          f"argmax-acc(reachable) {res['argmax_acc_on_reachable']:.3f}")
    for name, m in res["metrics"].items():
        print(f"  {name:10s} P {m['P']:.3f} R {m['R']:.3f} microF1 {m['micro_f1']:.3f}±{m['micro_f1_sd']:.3f} "
              f"meanTableF1 {m['mean_table_f1']:.3f} [TP {m['tp']} FP {m['fp']} FN {m['fn']}]")
    rk = res["ranking"]
    print(f"  top-1(reachable) {rk['top1_acc_reachable']:.3f} MRR {rk['mrr_reachable']:.3f} "
          f"supplied-pair F1 {rk['supplied_pair_f1']:.3f}  oracle(D0,D2) "
          f"{res['oracle_D0_retrospective']['f1']:.3f}/{res['oracle_D2_retrospective']['f1']:.3f}")
    for k in [k for k in res if "->" in k or "cycles" in k]:
        print(f"  {k}: {res[k]}")
    for k, v in res.get("bootstrap", {}).items():
        print(f"  {k}: {v['delta']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")
