"""Wall-clock and memory of the actual 250WT CPA pipeline on warm offline caches (no network).

Stages timed separately: data loading, link loading, knowledge-cache opening, candidate generation
(fact-record reads included), encoder loading, feature computation (encoding included), model
fitting (one outer fold: the ensemble on the outer-training tables), threshold calibration (inner
out-of-fold refits), inference on the outer-test tables, decoding. Also per-table inference
latency, tables per second, the serialized size of the fitted ensemble, peak resident memory of the
process and the record-cache disk footprint. Repeats are independent processes (--repeat k).

Usage: python scripts/cpa/profile_pipeline.py --out experiments/cpa/analysis/runtime_r0.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def du(path):
    tot, n = 0, 0
    for root, _, files in os.walk(path, followlinks=True):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f)); n += 1
            except OSError:
                pass
    return tot, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", choices=["pred", "gold"], default="pred")
    ap.add_argument("--generator", default="enriched")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = {}
    t_all = time.perf_counter()

    def tick(name, t):
        T[name] = round(time.perf_counter() - t, 3)

    import socket

    def _no_net(*_a, **_k):
        raise RuntimeError("network access during an offline profile")
    socket.socket.connect = _no_net

    t = time.perf_counter()
    from flint.cpa.decoders import DECODERS
    from flint.cpa.pipeline import Config, knowledge, load_links
    from flint.cpa.candidates import GENERATORS, build_pairs
    from flint.cpa.ranker import HGBEnsemble, fill_prior, rows_to_props, static_features, tune
    from flint.cpa.scoring import gold_set
    from flint.data.loaders import load_dataset
    from flint.data.splits import frozen_kfold
    from flint.utils.paths import cache_dir
    tick("imports", t)
    cfg = Config(entities=a.entities, cache="warm" if a.entities == "gold" else "prediction", generator=a.generator)
    t = time.perf_counter()
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    tick("load_tables", t)
    t = time.perf_counter()
    kg, full_rec = knowledge(cfg)
    tick("open_knowledge_cache", t)
    t = time.perf_counter()
    cea, subjcols, _ = load_links(cfg, recs)
    tick("load_links", t)
    t = time.perf_counter()
    pairs = build_pairs(recs, kg, cea, subjcols, full_rec=full_rec, matchers=GENERATORS[cfg.generator])
    tick("candidate_generation", t)
    t = time.perf_counter()
    from flint.graph.features import SentenceTransformerEncoder
    enc = SentenceTransformerEncoder()
    tick("encoder_load", t)
    plabels = json.loads((cache_dir() / "property_labels.json").read_text())
    t = time.perf_counter()
    X, offs, cand_prop = static_features(pairs, enc, plabels)
    tick("features_and_encoding", t)
    y = np.array([1 if cand_prop[q] == pairs[k]["gold"] else 0 for k in range(len(pairs)) for q in range(offs[k], offs[k + 1])])
    rows_by_tid = defaultdict(lambda: np.array([], int))
    tmp = defaultdict(list)
    for k, pr in enumerate(pairs):
        tmp[pr["tid"]].extend(range(offs[k], offs[k + 1]))
    rows_by_tid.update({t_: np.array(v, int) for t_, v in tmp.items()})
    G = gold_set({r.table_id: r.gold_cpa for r in recs})
    tids = sorted(r.table_id for r in recs)
    test = set(frozen_kfold(tids, k=5, seed=0, name="250wt_cpa")[0])
    train = set(tids) - test
    t = time.perf_counter()
    Xf = fill_prior(X, pairs, offs, cand_prop, train)
    model = HGBEnsemble(0).fit(Xf, y, rows_by_tid, train)
    tick("fit_one_outer_fold", t)
    t = time.perf_counter()
    tl = sorted(train)
    oof = np.zeros(len(cand_prop))
    for v in [set(tl[k::5]) for k in range(5)]:
        fit = train - v
        Xi = fill_prior(X, pairs, offs, cand_prop, fit)
        rr = np.concatenate([rows_by_tid[x] for x in sorted(v)])
        oof[rr] = HGBEnsemble(0).fit(Xi, y, rows_by_tid, fit).predict(Xi[rr])
    props_in = rows_to_props(pairs, offs, cand_prop, oof, train)
    taus = {d: tune(props_in, {g for g in G if g[0] in train}, fn)[0] for d, fn in DECODERS.items()}
    tick("calibration_inner_refits_one_outer_fold", t)
    t = time.perf_counter()
    sr = np.concatenate([rows_by_tid[x] for x in sorted(test)])
    probs = np.zeros(len(cand_prop))
    probs[sr] = model.predict(Xf[sr])
    tick("inference_test_fold", t)
    t = time.perf_counter()
    props = rows_to_props(pairs, offs, cand_prop, probs, test)
    out = DECODERS["D2"](props, taus["D2"])
    tick("decoding_D2_test_fold", t)
    # per-table online latency: candidates + features + inference + decoding for one table at a time
    lat = []
    sample = sorted(test)[:20]
    for tid in sample:
        t = time.perf_counter()
        r = next(x for x in recs if x.table_id == tid)
        pp = build_pairs([r], kg, cea, subjcols, full_rec=full_rec, matchers=GENERATORS[cfg.generator])
        if pp:
            Xt, ot, cp = static_features(pp, enc, plabels)
            Xt = fill_prior(Xt, pp, ot, cp, set(), prior=__import__("collections").Counter(
                p["gold"] for p in pairs if p["tid"] in train and p["gold"]))
            pr_ = model.predict(Xt)
            DECODERS["D2"](rows_to_props(pp, ot, cp, pr_, {tid}), taus["D2"])
        lat.append(time.perf_counter() - t)
    T["per_table_online_latency_s"] = dict(median=float(np.median(lat)), min=float(min(lat)), max=float(max(lat)),
                                           n_tables=len(lat))
    T["total_elapsed"] = round(time.perf_counter() - t_all, 3)
    model_bytes = len(pickle.dumps(model.models))
    recdir = cache_dir() / ("wikidata" if cfg.cache == "warm" else "prediction/records")
    disk, nfiles = du(recdir)
    res = dict(config=dict(entities=a.entities, generator=a.generator, cache=cfg.cache), timings_s=T,
               n_tables=len(recs), n_pairs=len(pairs), n_candidate_rows=int(len(cand_prop)),
               test_tables=len(test), test_predictions_D2=len(out),
               tables_per_second_test_inference=len(test) / max(T["inference_test_fold"] + T["decoding_D2_test_fold"], 1e-9),
               fitted_ensemble_bytes=model_bytes,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               record_cache_bytes=disk, record_cache_files=nfiles,
               cpu=platform.processor() or platform.machine(), logical_cpus=os.cpu_count(),
               omp_num_threads=os.environ.get("OMP_NUM_THREADS"), python=platform.python_version(),
               gpu_used=False, network_calls=0, load_average_at_end=os.getloadavg())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
