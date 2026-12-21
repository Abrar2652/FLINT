"""Evaluate every run and write the result tables (CSV) to experiments/cpa/tables/.

Tables: main, calibration, decoders, snapshot, generators, scorers, ledger, paired_deltas,
thresholds, plus copies of the analysis outputs as flat CSV (baselines, linking, structure, tfood,
semtab, runtime) when their JSON exists. Every number is read from a run's scores or an analysis
JSON; nothing is typed in.

Usage: python scripts/cpa/make_tables.py [--no-eval] [--list-pairs]
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
import sys
from pathlib import Path

from flint.cpa.evaluation import RUNS, evaluate_run, load_run
from flint.utils.paths import repo_root

ROOT = repo_root()
OUT = ROOT / "experiments/cpa/tables"
ANA = ROOT / "experiments/cpa/analysis"
DECS = ["D0@own", "D1@own", "D2@own", "D0@shared", "D1@shared", "D2@shared"]

CALIB = [  # (run, entities, calibration, cache)
    ("p1_warmcache_pooled", "P1", "pooled slices, all-table priors", "annotation-warmed"),
    ("p1_warmcache_fold", "P1", "fold, inner out-of-fold", "annotation-warmed"),
    ("p1_calib_pooled", "P1", "pooled slices, all-table priors", "prediction-derived"),
    ("p1_calib_pooled_fitprior", "P1", "pooled, fit-only priors", "prediction-derived"),
    ("p1_calib_slice", "P1", "fold, 1/6 slice", "prediction-derived"),
    ("p1_main", "P1", "fold, inner out-of-fold", "prediction-derived"),
    ("gold_gen_G0_pooled", "gold", "pooled slices, all-table priors, statement matching (G0)", "annotation-warmed"),
    ("gold_gen_G0", "gold", "fold, inner out-of-fold, statement matching (G0)", "annotation-warmed"),
    ("gold_calib_pooled", "gold", "pooled slices, all-table priors", "annotation-warmed"),
    ("gold_calib_pooled_fitprior", "gold", "pooled, fit-only priors", "annotation-warmed"),
    ("gold_calib_slice", "gold", "fold, 1/6 slice", "annotation-warmed"),
    ("gold_main", "gold", "fold, inner out-of-fold", "annotation-warmed"),
    ("gold_recovery_pooled", "gold", "pooled slices, all-table priors, + recovery", "annotation-warmed"),
    ("gold_recovery", "gold", "fold, inner out-of-fold, + recovery", "annotation-warmed"),
]
SNAPSHOT = [
    ("p1_snapshot_june_records", "annotation-warmed policy, June 2026 records"),
    ("p1_snapshot_warm_policy_2026", "annotation-warmed policy, December 2026 records"),
    ("p1_snapshot_fresh_2026", "prediction-derived policy, December 2026 records only"),
    ("p1_main", "prediction-derived policy, December records (June where refetch absent)"),
]
GEN_LADDER = ["G0", "G1", "G2", "G3", "G4"]
GEN_RUN = {"p1": {"G0": "p1_gen_G0", "G1": "p1_main", "G2": "p1_gen_G2", "G3": "p1_gen_G3", "G4": "p1_recovery"},
           "gold": {"G0": "gold_gen_G0", "G1": "gold_main", "G2": "gold_gen_G2", "G3": "gold_gen_G3", "G4": "gold_recovery"}}
LOO = ["recovery-label", "recovery-qualifier", "recovery-rich_literal"]
SCORERS = [(e, g, s) for e in ("p1", "gold") for g in ("enriched", "recovery") for s in ("hgb", "mlp", "neural")]


def scorer_run(e, g, s):
    if s == "hgb":
        return GEN_RUN[e]["G1" if g == "enriched" else "G4"]
    return f"{e}_{s}_{g}"


def have(run):
    return bool(glob.glob(str(RUNS / run / "scores_s*.json.gz")))


def ev(run, cache={}):  # noqa: B006
    if run not in cache:
        fp = RUNS / run / "eval.json"
        cache[run] = json.load(open(fp)) if fp.exists() else None
    return cache[run]


def write(name, rows):
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name}.csv ({len(rows)} rows)")


def r4(x):
    return round(x, 4) if isinstance(x, float) else x


def metric_row(run, d):
    e = ev(run)
    m = e["metrics"][d]
    rk = e["ranking"]
    return dict(P=r4(m["P"]), R=r4(m["R"]), micro_f1=r4(m["micro_f1"]), micro_f1_sd=r4(m["micro_f1_sd"]),
                mean_table_f1=r4(m["mean_table_f1"]), tp=m["tp"], fp=m["fp"], fn=m["fn"], seeds=e["n_seeds"],
                candidate_recall=r4(e["candidate_recall"]), top1_acc_reachable=r4(rk["top1_acc_reachable"]),
                mrr_reachable=r4(rk["mrr_reachable"]), supplied_pair_f1=r4(rk["supplied_pair_f1"]))


def candidate_stats(run):
    runs = load_run(run)
    rows = runs[0]["rows"]
    n_c = sum(len(r["cands"]) for r in rows)
    gold_c = sum(1 for r in rows if r["gold"] and r["gold"] in r["cands"])
    return dict(pairs_with_candidates=len(rows), candidates=n_c, candidates_per_pair=r4(n_c / max(len(rows), 1)),
                gold_candidates=gold_c, non_gold_candidates=n_c - gold_c)


def main():
    from compare_runs import compare
    runs = sorted(p.name for p in RUNS.iterdir() if p.is_dir() and have(p.name))
    if "--no-eval" not in sys.argv:
        for r in runs:
            fp = RUNS / r / "eval.json"
            newest = max(Path(x).stat().st_mtime for x in glob.glob(str(RUNS / r / "scores_s*.json.gz")))
            if not fp.exists() or fp.stat().st_mtime < newest:
                evaluate_run(r)
                print("evaluated", r, flush=True)
    paired = []

    def pair(a, b, label, decs=("D2@own", "D0@own")):
        if not (have(a) and have(b)):
            return
        if "--list-pairs" in sys.argv:  # print the comparisons (to precompute them in parallel) and skip
            print("PAIR", a, b, *decs)
            return
        c = compare(a, b, decs, B=10000)
        for d, x in c["decoders"].items():
            paired.append(dict(comparison=label, A=a, B=b, decoder=d, seeds=c["seeds"],
                               delta_micro_f1=r4(x["micro_seedavg"]["delta"]), ci_lo=r4(x["micro_seedavg"]["lo"]),
                               ci_hi=r4(x["micro_seedavg"]["hi"]), delta_mean_table_f1=r4(x["mean_f1"]["delta"]),
                               ci_lo_table=r4(x["mean_f1"]["lo"]), ci_hi_table=r4(x["mean_f1"]["hi"]),
                               sign_wins=x["sign_test_per_table"]["wins"], sign_losses=x["sign_test_per_table"]["losses"],
                               sign_p=r4(x["sign_test_per_table"]["p"]),
                               gold_gained_by_A=x.get("gold_gained_by_A"), gold_lost_by_A=x.get("gold_lost_by_A")))

    # main
    write("main", [dict(run=r, entities="P1" if r.startswith("p1") else "gold", decoder=d, **metric_row(r, d))
                   for r in ("p1_main", "gold_main") if ev(r) for d in DECS])
    # calibration x cache
    write("calibration", [dict(run=r, entities=e, calibration=c, cache=k, decoder=d, **metric_row(r, d))
                          for r, e, c, k in CALIB if ev(r) for d in ("D0@own", "D1@own", "D2@own")])
    for a, b, lab in [("p1_warmcache_fold", "p1_warmcache_pooled", "calibration: fold - pooled (annotation-warmed cache)"),
                      ("p1_calib_pooled_fitprior", "p1_calib_pooled", "priors: fit-only - all training tables (pooled)"),
                      ("p1_calib_slice", "p1_calib_pooled_fitprior", "pooling: per-fold slice - pooled slices"),
                      ("p1_main", "p1_calib_slice", "calibration data: inner out-of-fold - 1/6 slice"),
                      ("p1_calib_pooled", "p1_warmcache_pooled", "cache: prediction-derived - annotation-warmed (pooled)"),
                      ("p1_main", "p1_warmcache_pooled", "P1 total: fold calibration, prediction-derived cache - pooled calibration, annotation-warmed cache"),
                      ("gold_calib_pooled_fitprior", "gold_calib_pooled", "gold, priors: fit-only - all training tables"),
                      ("gold_calib_slice", "gold_calib_pooled_fitprior", "gold, pooling: per-fold slice - pooled"),
                      ("gold_main", "gold_calib_slice", "gold, calibration data: inner out-of-fold - slice"),
                      ("gold_main", "gold_calib_pooled", "gold, total: fold calibration - pooled calibration with all-table priors"),
                      ("gold_recovery_pooled", "gold_calib_pooled", "gold, recovery effect, pooled calibration"),
                      ("gold_recovery", "gold_main", "gold, recovery effect, fold calibration"),
                      ("gold_gen_G0", "gold_gen_G0_pooled", "gold G0: fold calibration - pooled calibration with all-table priors")]:
        pair(a, b, lab, ("D2@own", "D1@own", "D0@own"))
    # decoders
    rows = []
    for r in ("p1_main", "gold_main", "p1_recovery", "gold_recovery", "p1_mlp_enriched", "gold_mlp_enriched"):
        e = ev(r)
        if not e:
            continue
        for sh in ("shared", "own"):
            for step, a, b in (("D0->D1", "D1", "D0"), ("D1->D2", "D2", "D1"), ("D0->D2", "D2", "D0")):
                bs = e["bootstrap"].get(f"{a}@{sh} - {b}@{sh} [micro_seedavg]")
                bt = e["bootstrap"].get(f"{a}@{sh} - {b}@{sh} [mean_f1]")
                ch = e.get(f"{step}@{sh}", {})
                rows.append(dict(run=r, threshold=sh, step=step, delta_micro_f1=r4(bs["delta"]), ci_lo=r4(bs["lo"]),
                                 ci_hi=r4(bs["hi"]), delta_mean_table_f1=r4(bt["delta"]), ci_lo_table=r4(bt["lo"]),
                                 ci_hi_table=r4(bt["hi"]), **ch,
                                 d1_tables_with_cycle=e[f"D1 cycles@{sh}"]["tables_with_cycle"],
                                 d1_cycles=e[f"D1 cycles@{sh}"]["cycles"]))
    write("decoders", rows)
    # snapshot / cache policy
    write("snapshot", [dict(run=r, condition=c, decoder=d, **metric_row(r, d))
                       for r, c in SNAPSHOT if ev(r) for d in ("D2@own", "D0@own")])
    pair("p1_snapshot_warm_policy_2026", "p1_snapshot_june_records", "snapshot date, annotation-warmed policy: December - June records")
    pair("p1_snapshot_fresh_2026", "p1_snapshot_warm_policy_2026", "cache policy on December records: prediction-derived - annotation-warmed")
    pair("p1_main", "p1_snapshot_fresh_2026", "record reuse: main - December records only")
    pair("p1_headers_blank", "p1_main", "headers: blank - verbatim (predicted entities)", ("D2@own", "D1@own", "D0@own"))
    pair("gold_headers_blank", "gold_main", "headers: blank - verbatim (gold entities)", ("D2@own", "D1@own", "D0@own"))
    # generators: refit ladder, leave-one-out, frozen scorer
    rows = []
    for e_ in ("p1", "gold"):
        for g in GEN_LADDER:
            r = GEN_RUN[e_][g]
            if ev(r):
                rows.append(dict(entities=e_, arm="refit", generator=g, run=r, **candidate_stats(r), **metric_row(r, "D2@own")))
        for g in LOO:
            r = f"{e_}_gen_{g}"
            if ev(r):
                rows.append(dict(entities=e_, arm="refit, leave one matcher out", generator=g, run=r, **candidate_stats(r),
                                 **metric_row(r, "D2@own")))
        for start in ("G0", "G1"):
            for g in GEN_LADDER[GEN_LADDER.index(start):]:
                r = f"{e_}_frozen_{start}_to_{g}"
                if have(r) and ev(r):
                    rows.append(dict(entities=e_, arm=f"frozen scorer from {start}", generator=g, run=r, **candidate_stats(r),
                                     **metric_row(r, "D2@own")))
        lad = GEN_RUN[e_]
        for k in range(1, 5):
            pair(lad[GEN_LADDER[k]], lad[GEN_LADDER[k - 1]], f"{e_} refit: {GEN_LADDER[k]} - {GEN_LADDER[k-1]}")
        pair(lad["G4"], lad["G0"], f"{e_} refit: G4 - G0")
        for g in LOO:
            pair(lad["G4"], f"{e_}_gen_{g}", f"{e_} refit: recovery - ({g})")
        for g in ("G2", "G3", "G4"):
            pair(f"{e_}_frozen_G1_to_{g}", lad["G1"], f"{e_} frozen scorer: {g} - G1")
        pair(f"{e_}_frozen_G0_to_G4", lad["G0"], f"{e_} frozen scorer: G4 - G0")
    write("generators", rows)
    # scorers
    rows = []
    for e_, g, s in SCORERS:
        r = scorer_run(e_, g, s)
        if ev(r):
            for d in ("D2@own", "D1@own", "D0@own"):
                rows.append(dict(entities=e_, generator=g, scorer=s, run=r, decoder=d, **metric_row(r, d)))
    write("scorers", rows)
    for e_ in ("p1", "gold"):
        for g in ("enriched", "recovery"):
            for s in ("mlp", "neural"):
                pair(scorer_run(e_, g, s), scorer_run(e_, g, "hgb"), f"{e_}, {g}: {s} - hgb", ("D2@own", "D1@own", "D0@own"))
    # ledger
    rows = []
    for fp in sorted(ANA.glob("ledger/*.json")):
        d = json.load(open(fp))
        rows.append(dict(run=d["run"], decoder=d["decoder"], n_gold=d["n_gold"], seeds=d["n_seeds"],
                         **{f"cat_{k}": r4(v) for k, v in d["mean"].items()}, coverage=r4(d["coverage"]),
                         recall=r4(d["recall"]), unavailable_loss=r4(d["unavailable_loss"]),
                         downstream_loss=r4(d["downstream_loss"]),
                         unavailable_share_of_misses=r4(d["unavailable_share_of_misses"])))
    write("ledger", rows)
    # thresholds
    rows = []
    for r in runs:
        for run in load_run(r):
            m = run["meta"]
            for fk, t in m["fold_tau"].items():
                rows.append(dict(run=r, seed=m["seed"], fold=fk, calibration=m["config"].get("calibration"),
                                 **{f"tau_{d}": v[0] for d, v in t.items()},
                                 **{f"calibration_f1_{d}": r4(v[1]) for d, v in t.items()}))
    write("thresholds", rows)
    write("paired_deltas", paired)
    # analysis outputs as CSV
    fp = ANA / "baselines_common_metric.json"
    if fp.exists():
        d = json.load(open(fp))
        rows = [dict(system=k, source="artifact aggregate (mean of per-table semantic-model F1)",
                     F=r4(v["aggregated"]["cpa-f"])) for k, v in d["artifact"].items()]
        rows += [dict(system=k, source="common metric", P=r4(v["P"]), R=r4(v["R"]), micro_f1=r4(v["micro_f1"]),
                      mean_table_f1=r4(v["mean_table_f1"]), tp=v["tp"], fp=v["fp"], fn=v["fn"]) for k, v in d["common_metric"].items()]
        rows += [dict(system=k, source="FLINT (common metric)", P=r4(v["P"]), R=r4(v["R"]), micro_f1=r4(v["micro_f1"]),
                      mean_table_f1=r4(v["mean_table_f1"])) for k, v in d["flint"].items()]
        rows += [dict(system=k, source="paired: FLINT - system", delta_micro_f1=r4(v["micro_seedavg"]["delta"]),
                      ci_lo=r4(v["micro_seedavg"]["lo"]), ci_hi=r4(v["micro_seedavg"]["hi"]),
                      delta_mean_table_f1=r4(v["mean_f1"]["delta"]), ci_lo_table=r4(v["mean_f1"]["lo"]),
                      ci_hi_table=r4(v["mean_f1"]["hi"]), sign_wins=v["sign_test_per_table"]["wins"],
                      sign_losses=v["sign_test_per_table"]["losses"], sign_p=r4(v["sign_test_per_table"]["p"]))
                 for k, v in d["paired"].items()]
        write("baselines", rows)
    fp = ANA / "linking.json"
    if fp.exists():
        d = json.load(open(fp))
        rows = [dict(measure=f"top-1 outcome: {k}", count=v["count"], denominator=d["gold_cells"], share=r4(v["share"]))
                for k, v in d["cell_weighted"].items()]
        rows += [dict(measure=f"recall@{k} (all gold cells)", share=r4(v), denominator=d["gold_cells"])
                 for k, v in d["recall_at_k_all_gold_cells"].items()]
        rows += [dict(measure=f"recall@{k} (cells with a non-empty list)", share=r4(v), denominator=d["cells_with_nonempty_list"])
                 for k, v in d["recall_at_k_given_nonempty_list"].items()]
        rows += [dict(measure="mean stored list length", share=r4(d["mean_list_length"])),
                 dict(measure="distinct mentions", count=d["distinct_mentions"]),
                 dict(measure="predicted links on cells without a gold link", count=d["links_on_cells_without_gold_link"],
                      denominator=d["predicted_links"])]
        for k, v in d["fact_record_coverage_of_predicted_links"].items():
            rows.append(dict(measure=f"{k}: distinct predicted IDs with a record", count=v["distinct_with_record"],
                             denominator=v["distinct"], share=r4(v["distinct_with_record"] / v["distinct"])))
            rows.append(dict(measure=f"{k}: linked cells with a record", count=v["cells_with_record"],
                             denominator=v["cells"], share=r4(v["cells_with_record"] / v["cells"])))
        v = d.get("warm_cache_links_gold_entity_columns")
        if v:
            rows.append(dict(measure="original P1 links: distinct IDs without a record", count=v["distinct_missing"],
                             denominator=v["distinct"], share=r4(v["distinct_missing"] / v["distinct"])))
            rows.append(dict(measure="original P1 links: linked cells without a record",
                             count=v["cells"] - v["cells_with_warm_record"], denominator=v["cells"],
                             share=r4(1 - v["cells_with_warm_record"] / v["cells"])))
        write("linking", rows)
    fp = ANA / "structure.json"
    if fp.exists():
        d = json.load(open(fp))
        rows = []
        for ds in ("250wt", "hardtables", "wikidatatables"):
            s = d[ds]["loader_collapsed"] if ds == "250wt" else d[ds]
            if "error" in s:
                continue
            rows.append(dict(dataset=ds, **{k: (json.dumps(v) if isinstance(v, dict) else r4(v)) for k, v in s.items()}))
        write("structure", rows)
        rows = [dict(run=run, stratum=k, **v) for run, x in d.get("stratified", {}).items() for k, v in x.items()]
        write("structure_strata", [{k: r4(v) for k, v in r.items()} for r in rows])
    fp = ANA / "tfood.json"
    if fp.exists():
        d = json.load(open(fp))
        write("tfood", [dict(generator=g, tables=d["n_tables"], gold=d["n_gold"], rows=d["rows_total"],
                             rows_with_usable_subject_id=d["rows_with_usable_subject_id"],
                             candidate_recall=r4(v["candidate_recall"]),
                             argmax_acc_on_reachable=r4(v["argmax_acc_on_reachable_mean"]),
                             top1_over_all_gold=r4(v["top1_over_all_gold_mean"]),
                             support_counting_acc_on_reachable=r4(v["support_counting_acc_on_reachable"]))
                        for g, v in d["generators"].items()])
    rows = []
    off_fp = ROOT / "experiments/semtab/cpa/official.json"
    official = json.load(open(off_fp)) if off_fp.exists() else {}
    for fp in sorted(glob.glob(str(ROOT / "experiments/semtab/cpa/*/result.json"))):
        d = json.load(open(fp))
        off = official.get(Path(fp).parent.name, {})
        rows.append(dict(task="CPA (targets given)", dataset=d["dataset"], protocol=d["protocol"], headers=d["headers"],
                         tables=d["tables"], valid_tables=d["valid_tables"], test_tables=d["test_tables"],
                         targets_evaluated=d["by_seed"][0]["targets"], predicted=d["by_seed"][0]["predicted"],
                         P=r4(sum(x["P"] for x in d["by_seed"]) / len(d["by_seed"])),
                         R=r4(sum(x["R"] for x in d["by_seed"]) / len(d["by_seed"])),
                         f1=r4(d["f1_mean"]), f1_sd=r4(d["f1_sd"]), seeds=len(d["by_seed"]),
                         official_scorer_f1=r4(off["official_f1_mean"]) if off else ""))
    for fp in sorted(glob.glob(str(ROOT / "experiments/semtab/cta/*.json"))
                     + glob.glob(str(ROOT / "experiments/semtab/cta_diagnostic/*.json"))
                     + glob.glob(str(ROOT / "experiments/cta/*.json"))):
        d = json.load(open(fp))
        diag = "cta_diagnostic" in fp
        rows.append(dict(task="CTA (approximate cscore)" + (", diagnostic: prior feature constant" if diag else ""), dataset=d["dataset"], protocol=d["protocol"], headers=d["headers"],
                         tables=d["n_tables_evaluated"], targets_evaluated=d["n_columns_evaluated"],
                         f1=r4(d["flint_micro_f1_mean"]), f1_sd=r4(d["flint_micro_f1_sd"]), seeds=len(d["seeds"]),
                         counting_f1=r4(d["counting"]["cta_micro_f1"]), grams_algorithm_f1=r4(d["grams_algorithm"]["cta_micro_f1"])))
    write("semtab", rows)
    rows = []
    for fp in sorted(ANA.glob("runtime_r*.json")):
        d = json.load(open(fp))
        rows.append(dict(repeat=fp.stem, **{k: v for k, v in d["timings_s"].items() if not isinstance(v, dict)},
                         per_table_latency_median=r4(d["timings_s"]["per_table_online_latency_s"]["median"]),
                         tables_per_second_test_inference=r4(d["tables_per_second_test_inference"]),
                         fitted_ensemble_bytes=d["fitted_ensemble_bytes"], peak_rss_mb=r4(d["peak_rss_mb"]),
                         record_cache_bytes=d["record_cache_bytes"], omp_num_threads=d["omp_num_threads"],
                         load_average=json.dumps([round(x, 1) for x in d.get("load_average_at_end", [])])))
    write("runtime", rows)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
