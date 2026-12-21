"""Decode and evaluate runs: writes eval.json and predictions.json (per-table predictions of every
decoder and seed) into each run directory. Usage: python scripts/cpa/evaluate_runs.py <run> [<run> ...]"""
import sys

from flint.cpa.evaluation import evaluate_run, show

for name in sys.argv[1:]:
    r, _ = evaluate_run(name)
    show(r)
