"""Released 250WT CPA predictions of GRAMS+, MTab and DAGOBAH (GRAMS+ artifact) scored with FLINT's
metric, and paired comparisons with FLINT runs.

The artifact reports, per table, semantic-model CPA precision/recall/F1 and an aggregate that is
the mean of the per-table values. On the common metric used here, the released predicted semantic
model of each table is reduced to column-pair relations with the same rule as the 250WT gold
(class-to-column edges, one level of statement reification); prediction and gold are exact
(table, subject column, object column, property) tuples over all 591 gold relations. Table
alignment is checked: the gold rendering of every artifact table must reduce to the loader's gold.

Usage: python scripts/cpa/baselines_common_metric.py [run ...]   (default: p1_main)
Writes experiments/cpa/analysis/baselines_common_metric.json
"""
from __future__ import annotations

import json
import statistics as st
import sys

from flint.cpa.evaluation import run_dir
from flint.cpa.scoring import paired_bootstrap, per_table_counts, sign_test, summarize
from flint.eval.sm_artifact import ART, SYSTEMS, column_pairs, load_system, parse_rendering
from flint.utils.paths import repo_root


def main(runs, decoders=("D2@own", "D1@own", "D0@own")):
    import h5py

    from flint.cpa.evaluation import gold_250wt
    recs, tables, G = gold_250wt()
    order = [r.table_id for r in recs]
    rep = dict(artifact={}, common_metric={}, flint={}, paired={})
    sys_pt = {}
    for sysn in SYSTEMS:
        P, R, F, preds = [], [], [], set()
        for idx, _, prim, gold, pred in load_system(sysn):
            tid = order[idx]
            assert column_pairs(parse_rendering(gold[0])[0]) == recs[idx].gold_cpa
            P.append(prim["cpa-p"]); R.append(prim["cpa-r"]); F.append(prim["cpa-f"])
            for (i, j), p in column_pairs(parse_rendering(pred[0])[0]).items():
                preds.add((tid, i, j, p))
        with h5py.File(ART / SYSTEMS[sysn] / "data.h5", "r") as h:
            ag = {k: float(h["aggregated/primitive"][k][()]) for k in ("cpa-p", "cpa-r", "cpa-f")}
        rep["artifact"][sysn] = dict(aggregated=ag, n_tables=len(F),
                                     aggregate_is_mean_of_tables=abs(ag["cpa-f"] - sum(F) / len(F)) < 1e-12)
        sys_pt[sysn] = per_table_counts(preds, G, tables)
        rep["common_metric"][sysn] = summarize(sys_pt[sysn])
        c = rep["common_metric"][sysn]
        print(f"[{sysn}] artifact F {ag['cpa-f']:.4f} (mean of tables: {rep['artifact'][sysn]['aggregate_is_mean_of_tables']}); "
              f"common metric P {c['P']:.4f} R {c['R']:.4f} micro-F1 {c['micro_f1']:.4f} mean-table F1 {c['mean_table_f1']:.4f}")
    for run in runs:
        preds = json.load(open(run_dir(run) / "predictions.json"))
        for d in decoders:
            sets = [{tuple(x) for x in s} for s in preds[d]]
            pts = [per_table_counts(s, G, tables) for s in sets]
            sums = [summarize(pt) for pt in pts]
            name = f"{run} {d}"
            rep["flint"][name] = dict(micro_f1=st.mean(x["micro_f1"] for x in sums),
                                      micro_f1_sd=st.stdev(x["micro_f1"] for x in sums) if len(sums) > 1 else 0.0,
                                      mean_table_f1=st.mean(x["mean_table_f1"] for x in sums),
                                      P=st.mean(x["P"] for x in sums), R=st.mean(x["R"] for x in sums))
            for sysn in SYSTEMS:
                rows = {}
                base = [sys_pt[sysn]] * len(pts)
                for stat in ("micro_seedavg", "mean_f1"):
                    pnt, lo, hi, fr = paired_bootstrap(pts, base, tables, stat=stat, B=10000, seed=0)
                    rows[stat] = dict(delta=pnt, lo=lo, hi=hi, frac_pos=fr)
                dd = [sum(pt[t].f1 for pt in pts) / len(pts) - sys_pt[sysn][t].f1 for t in tables]
                w, l_, p = sign_test(dd)
                rows["sign_test_per_table"] = dict(wins=w, losses=l_, p=p)
                rep["paired"][f"{name} vs {sysn}"] = rows
                print(f"  {name} - {sysn}: micro {rows['micro_seedavg']['delta']:+.4f} [{rows['micro_seedavg']['lo']:+.4f}, "
                      f"{rows['micro_seedavg']['hi']:+.4f}] mean-table {rows['mean_f1']['delta']:+.4f} "
                      f"[{rows['mean_f1']['lo']:+.4f}, {rows['mean_f1']['hi']:+.4f}] sign {w}W/{l_}L p={p:.3g}")
    fn = repo_root() / "experiments/cpa/analysis/baselines_common_metric.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(fn, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or ["p1_main"])
