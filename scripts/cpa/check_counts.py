"""Second, count-only check of every evaluated run (independent of flint.cpa.evaluation).

For each run and decoder it recomputes TP, FP, FN, P, R and pooled micro-F1 = 2TP / (2TP + FP + FN)
per seed from predictions.json and the gold relations, and compares them with eval.json. It also
checks that each seed holds at most one score row per (table, subject column, object column), that
every predicted tuple names a 250WT table, and that recall never exceeds candidate coverage.

Usage: python scripts/cpa/check_counts.py [run ...]   (default: every run with eval.json)
Exit status 1 on any mismatch.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from flint.data.loaders import load_dataset
from flint.utils.paths import repo_root

RUNS = repo_root() / "experiments/cpa/runs"


def main():
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    G = {(r.table_id, i, j, p) for r in recs for (i, j), p in r.gold_cpa.items()}
    T = {r.table_id for r in recs}
    assert len(G) == 591 and len(T) == 250, (len(G), len(T))
    names = sys.argv[1:] or sorted(p.name for p in RUNS.iterdir() if (p / "eval.json").exists())
    bad = 0
    for name in names:
        d = RUNS / name
        ev = json.load(open(d / "eval.json"))
        pr = json.load(open(d / "predictions.json"))
        worst = 0.0
        for dec, seeds in pr.items():
            ref = ev["metrics"][dec]["by_seed"]
            assert len(seeds) == len(ref) == ev["n_seeds"]
            for s, (pred, r) in enumerate(zip(seeds, ref)):
                P = {tuple(x) for x in pred}
                assert len(P) == len(pred), f"{name} {dec} s{s}: duplicate predicted tuple"
                assert all(t in T for t, *_ in P), f"{name} {dec} s{s}: unknown table"
                tp = len(P & G); fp = len(P) - tp; fn = len(G) - tp
                f1 = 2 * tp / (2 * tp + fp + fn)
                if (tp, fp, fn) != (r["tp"], r["fp"], r["fn"]) or abs(f1 - r["micro_f1"]) > 1e-12:
                    print(f"MISMATCH {name} {dec} s{s}: {(tp, fp, fn, f1)} vs {r}"); bad += 1
                worst = max(worst, abs(f1 - r["micro_f1"]))
        cov = []
        for f in sorted(d.glob("scores_s*.json.gz")):
            rows = json.load(gzip.open(f))["rows"]
            c = Counter((r["tid"], r["i"], r["j"]) for r in rows)
            dup = sum(v > 1 for v in c.values())
            if dup:
                print(f"DUPLICATE ROWS {name} {f.name}: {dup}"); bad += 1
            cov.append(sum(1 for r in rows if r["gold"] and r["gold"] in r["cands"]) / len(G))
        for dec, m in ev["metrics"].items():
            for s, r in enumerate(m["by_seed"]):
                if r["tp"] / len(G) > cov[s] + 1e-12:
                    print(f"RECALL > COVERAGE {name} {dec} s{s}"); bad += 1
        print(f"ok {name}: {len(pr)} decoders x {ev['n_seeds']} seeds, max |dF1| {worst:.1e}")
    print("FAIL" if bad else "all runs consistent", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
