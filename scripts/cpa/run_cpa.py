"""Train, calibrate and score one FLINT CPA configuration on 250WT (one file per seed).

Usage: python scripts/cpa/run_cpa.py --out experiments/cpa/runs/<name> [options]
Options and defaults: see flint.cpa.pipeline.Config. Example (main setting):
  python scripts/cpa/run_cpa.py --out experiments/cpa/runs/p1_main
"""
from __future__ import annotations

import argparse

from flint.cpa.candidates import GENERATORS
from flint.cpa.pipeline import Config, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", choices=["pred", "gold"], default="pred")
    ap.add_argument("--cache", choices=["prediction", "warm"], default="prediction")
    ap.add_argument("--links", choices=["auto", "prediction", "warm"], default="auto")
    ap.add_argument("--subject-columns", choices=["auto", "gold", "predicted"], default="auto")
    ap.add_argument("--record-mode", choices=["reuse", "fresh", "warm_policy"], default="reuse")
    ap.add_argument("--calibration", choices=["fold", "slice", "pooled_fitprior", "pooled"],
                    default="fold")
    ap.add_argument("--generator", choices=sorted(GENERATORS), default="enriched")
    ap.add_argument("--scorer", choices=["hgb", "mlp", "neural"], default="hgb")
    ap.add_argument("--headers", choices=["verbatim", "blank"], default="verbatim")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--inner-k", type=int, default=5)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump-pairs", default="", help="pickle of candidate pairs (input of error_ledger.py)")
    ap.add_argument("--dump-only", action="store_true")
    a = ap.parse_args()
    if not a.out and not a.dump_only:
        ap.error("--out is required unless --dump-only")
    run(Config(entities=a.entities, cache=a.cache, links=a.links, subject_columns=a.subject_columns,
               record_mode=a.record_mode, calibration=a.calibration, generator=a.generator,
               scorer=a.scorer, headers=a.headers, seeds=a.seeds, inner_k=a.inner_k, out=a.out, dump_pairs=a.dump_pairs,
               dump_only=a.dump_only))


if __name__ == "__main__":
    main()
