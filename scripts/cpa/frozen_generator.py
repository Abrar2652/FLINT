"""Generator ladder without retraining: the ranker, its priors and the fold thresholds are fit once
on the starting generator's candidates; the test pairs of every larger generator are then scored by
these frozen models with their own (updated) support features.

For each seed and outer fold: priors = gold property frequencies over the start generator's pairs
of the outer training tables; the 5-model ensemble is fit on those pairs; thresholds come from the
start generator's inner out-of-fold scores (exactly as in the refit pipeline, so the start stage
reproduces the refit run). Output: one run directory per stage,
experiments/cpa/runs/<entities>_frozen_<start>_to_<stage>/scores_s{seed}.json.gz.

Usage: python scripts/cpa/frozen_generator.py --entities pred --start G1 --stages G2 G3 G4 --seeds 0
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from flint.cpa.decoders import DECODERS
from flint.cpa.pipeline import Config, make_pairs
from flint.cpa.ranker import HGBEnsemble, fill_prior, prior_counts, rows_to_props, static_features, tune
from flint.cpa.scoring import gold_set
from flint.data.splits import frozen_kfold
from flint.utils.paths import cache_dir


def features(pairs, enc, plabels):
    X, offs, cand_prop = static_features(pairs, enc, plabels)
    y = np.array([1 if cand_prop[q] == pairs[k]["gold"] else 0
                  for k in range(len(pairs)) for q in range(offs[k], offs[k + 1])])
    rows_by_tid = defaultdict(list)
    for k, pr in enumerate(pairs):
        rows_by_tid[pr["tid"]].extend(range(offs[k], offs[k + 1]))
    return dict(pairs=pairs, X=X, offs=offs, cand_prop=cand_prop, y=y,
                rows=defaultdict(lambda: np.array([], int), {t: np.array(v, int) for t, v in rows_by_tid.items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", choices=["pred", "gold"], default="pred")
    ap.add_argument("--start", default="G1")
    ap.add_argument("--stages", nargs="+", default=["G2", "G3", "G4"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--inner-k", type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    from flint.graph.features import SentenceTransformerEncoder
    enc = SentenceTransformerEncoder()
    plabels = json.loads((cache_dir() / "property_labels.json").read_text())
    base = dict(entities=a.entities, cache="warm" if a.entities == "gold" else "prediction")
    stages = [a.start] + [s for s in a.stages if s != a.start]
    F, recs = {}, None
    for g in stages:
        recs, _, _, _, _, pairs = make_pairs(Config(generator=g, **base), recs)
        F[g] = features(pairs, enc, plabels)
        print(f"[{g}] pairs {len(pairs)} ({time.time()-t0:.0f}s)", flush=True)
    gold_by_t = {r.table_id: r.gold_cpa for r in recs}
    G = gold_set(gold_by_t)
    all_tids = sorted(gold_by_t)
    S = F[a.start]
    for seed in [int(s) for s in a.seeds.split(",")]:
        fs = frozen_kfold(all_tids, k=5, seed=seed, name="250wt_cpa")
        test_probs = {g: np.zeros(len(F[g]["cand_prop"])) for g in stages}
        fold_tau = {}
        for fk, test in enumerate(fs):
            train = [t for t in all_tids if t not in set(test)]
            prior = prior_counts(S["pairs"], set(train))
            Xs = fill_prior(S["X"], S["pairs"], S["offs"], S["cand_prop"], None, prior=prior)
            model = HGBEnsemble(seed * 10 + fk).fit(Xs, S["y"], S["rows"], set(train))
            for g in stages:
                Fg = F[g]
                Xg = fill_prior(Fg["X"], Fg["pairs"], Fg["offs"], Fg["cand_prop"], None, prior=prior)
                sr = np.concatenate([Fg["rows"][t] for t in sorted(test)])
                if len(sr):
                    test_probs[g][sr] = model.predict(Xg[sr])
            # thresholds: start generator, inner out-of-fold (identical to the refit pipeline)
            tl = sorted(train)
            oof = np.zeros(len(S["cand_prop"]))
            for v in [set(tl[k::a.inner_k]) for k in range(a.inner_k)]:
                fit = set(train) - v
                Xi = fill_prior(S["X"], S["pairs"], S["offs"], S["cand_prop"], fit)
                rr = np.concatenate([S["rows"][t] for t in sorted(v)])
                oof[rr] = HGBEnsemble(seed * 10 + fk).fit(Xi, S["y"], S["rows"], fit).predict(Xi[rr])
            props_in = rows_to_props(S["pairs"], S["offs"], S["cand_prop"], oof, set(train))
            g_in = {x for x in G if x[0] in set(train)}
            fold_tau[fk] = {d: tune(props_in, g_in, fn) for d, fn in DECODERS.items()}
            print(f"  seed {seed} fold {fk} ({time.time()-t0:.0f}s)", flush=True)
        for g in stages:
            Fg = F[g]
            rows = [dict(tid=pr["tid"], i=pr["i"], j=pr["j"], gold=pr["gold"], cands=list(pr["cands"]),
                         probs=[float(x) for x in test_probs[g][Fg["offs"][k]:Fg["offs"][k + 1]]])
                    for k, pr in enumerate(Fg["pairs"])]
            cfg = asdict(Config(generator=g, **base))
            cfg.update(frozen_from=a.start)
            meta = dict(config=cfg, seed=seed, folds=fs, fold_tau=fold_tau,
                        fold_of={t: fk for fk, f in enumerate(fs) for t in f})
            out = Path("experiments/cpa/runs") / f"{'p1' if a.entities == 'pred' else 'gold'}_frozen_{a.start}_to_{g}"
            out.mkdir(parents=True, exist_ok=True)
            with gzip.open(out / f"scores_s{seed}.json.gz", "wt") as f:
                json.dump(dict(meta=meta, rows=rows), f)
        print(f"[seed {seed}] done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
