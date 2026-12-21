"""Paired table bootstrap between two runs (same tables; seeds paired by index; table IDs resampled
jointly over seeds and both runs; 10,000 replicates, seed 0) for the given decoders, plus the
per-table exact sign test on seed-averaged per-table F1 and the counts of gained and lost
gold relations (summed over seeds).

Usage: python scripts/cpa/compare_runs.py <run A> <run B> [decoder ...]   (reports A - B)
Writes experiments/cpa/analysis/compare/<A>__vs__<B>.json. A stored result is reused only when it is
newer than every score file of both runs and was computed with the same decoders and replicate count.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

from flint.cpa.evaluation import evaluate_run, gold_250wt, run_dir
from flint.cpa.scoring import paired_bootstrap, sign_test
from flint.utils.paths import repo_root


def _cached(fn, a, b, decs, B):
    if not fn.exists():
        return None
    newest = max(Path(x).stat().st_mtime for r in (a, b) for x in glob.glob(str(run_dir(r) / "scores_s*.json.gz")))
    if fn.stat().st_mtime < newest:
        return None
    out = json.load(open(fn))
    return out if out.get("B_replicates") == B and all(d in out["decoders"] for d in decs) else None


def compare(a, b, decs=("D2@own", "D1@own", "D0@own", "D2@shared", "D1@shared", "D0@shared"), B=10000):
    fn = repo_root() / "experiments/cpa/analysis/compare" / f"{a}__vs__{b}.json"
    hit = _cached(fn, a, b, decs, B)
    if hit is not None:
        hit["decoders"] = {d: hit["decoders"][d] for d in decs}
        return hit
    ra, pa = evaluate_run(a, write=False, bootstrap=False)
    rb, pb = evaluate_run(b, write=False, bootstrap=False)
    _, tables, G = gold_250wt()
    n = min(ra["n_seeds"], rb["n_seeds"])
    preds_a = json.load(open(run_dir(a) / "predictions.json")) if (run_dir(a) / "predictions.json").exists() else None
    preds_b = json.load(open(run_dir(b) / "predictions.json")) if (run_dir(b) / "predictions.json").exists() else None
    out = dict(A=a, B=b, seeds=n, B_replicates=B, decoders={})
    for d in decs:
        e = dict(A=ra["metrics"][d], B=rb["metrics"][d])
        for stat in ("micro_seedavg", "mean_f1"):
            p_, lo, hi, fr = paired_bootstrap(pa[d][:n], pb[d][:n], tables, stat=stat, B=B, seed=0)
            e[stat] = dict(delta=p_, lo=lo, hi=hi, frac_pos=fr)
        diffs = [sum(pa[d][s][t].f1 for s in range(n)) / n - sum(pb[d][s][t].f1 for s in range(n)) / n for t in tables]
        w, l_, p = sign_test(diffs)
        e["sign_test_per_table"] = dict(wins=w, losses=l_, p=p)
        if preds_a and preds_b:
            corr = new_wrong = 0
            for s in range(n):
                A_ = {tuple(x) for x in preds_a[d][s]}
                B_ = {tuple(x) for x in preds_b[d][s]}
                corr += len((A_ & G) - B_)        # gold relations A gets and B misses
                new_wrong += len((B_ & G) - A_)   # gold relations B gets and A misses
            e["gold_gained_by_A"] = corr
            e["gold_lost_by_A"] = new_wrong
        out["decoders"][d] = e
        print(f"{a} - {b} {d}: micro {e['micro_seedavg']['delta']:+.4f} [{e['micro_seedavg']['lo']:+.4f}, "
              f"{e['micro_seedavg']['hi']:+.4f}] mean-table {e['mean_f1']['delta']:+.4f} "
              f"[{e['mean_f1']['lo']:+.4f}, {e['mean_f1']['hi']:+.4f}] sign {w}W/{l_}L p={p:.3g}")
    fn.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(fn, "w"), indent=1)
    return out


if __name__ == "__main__":
    compare(sys.argv[1], sys.argv[2], tuple(sys.argv[3:]) or ("D2@own", "D1@own", "D0@own"))
