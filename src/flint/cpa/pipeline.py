"""FLINT CPA pipeline: links -> candidates -> ranker -> fold-calibrated null threshold -> decoders.

`run(cfg)` trains and scores one configuration on 250WT under the frozen outer splits
`data/processed/splits/250wt_cpa_k5_s{seed}.json` and writes one file per seed with every test
pair's full candidate probability vector, the per-fold thresholds of every decoder and the run
metadata (`scores_s{seed}.json.gz`). Decoding and evaluation are done afterwards from these files (flint.cpa.evaluation), so
all decoders read identical scores.

Configuration (defaults are the main setting):
  entities        pred: top-1 entity-search links (P1) | gold: gold CEA links (diagnostic)
  cache           prediction: fact records for predicted entities (no annotation read)
                  warm: the annotation-warmed entity cache (ablation; correct for gold entities)
  links           auto (follows cache) | prediction: links of the prediction cache |
                  warm: top-1 candidate of the warm candidate cache for every cell that has one
  subject_columns auto (gold columns with cache=warm, else predicted) | gold | predicted
  record_mode     reuse | fresh | warm_policy (see flint.cpa.knowledge)
  calibration     fold: per decoder, tau chosen on inner out-of-fold scores of the outer training
                  tables only (priors re-fit inside every inner split)
                  slice: per outer split, tau chosen on a fixed 1/6 slice of its training tables
                  (every sixth table) scored by an ensemble fit on the rest, priors from the rest
                  pooled_fitprior: the same slices, pooled over the five outer splits (diagnostic;
                  occurrences keyed by split and table; all calibration gold in the denominator)
                  pooled (ablation): slices pooled over the five splits,
                  priors computed before the slice is removed, recall denominator = calibration
                  pairs carrying a gold label, repeated table IDs merged
  generator       enriched | recovery | G0..G4 | recovery-<matcher> (flint.cpa.candidates.GENERATORS)
  scorer          hgb | mlp (control on the identical feature matrix) | neural (cross-encoder control,
                  flint.cpa.neural)
"""
from __future__ import annotations

import gzip
import json
import os
import pickle
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import hashlib

from flint.cpa.candidates import GENERATORS, build_pairs
from flint.cpa.decoders import DECODERS
from flint.cpa.knowledge import PredictionCacheKG, WarmCacheKG, full_records, prediction_dir
from flint.cpa.ranker import (FEATURE_NAMES, SCORERS, fill_prior, pairs_to_props, rows_to_props,
                              static_features, tune)
from flint.cpa.scoring import gold_set
from flint.data.loaders import load_dataset
from flint.data.splits import frozen_kfold
from flint.utils.paths import cache_dir


@dataclass
class Config:
    entities: str = "pred"
    cache: str = "prediction"
    links: str = "auto"
    subject_columns: str = "auto"
    record_mode: str = "reuse"
    calibration: str = "fold"
    generator: str = "enriched"
    scorer: str = "hgb"
    headers: str = "verbatim"  # verbatim | blank (header text removed from every feature and input)
    seeds: str = "0,1,2,3,4"
    inner_k: int = 5
    out: str = ""
    dump_pairs: str = ""
    dump_only: bool = False


def load_links(cfg, recs):
    """Returns (cea, subjcols) for the configuration."""
    links_src = cfg.links if cfg.links != "auto" else cfg.cache
    subj = cfg.subject_columns if cfg.subject_columns != "auto" else ("gold" if cfg.cache == "warm" else "predicted")
    cea = {}
    if cfg.entities == "gold":
        for r in recs:
            for (row, col), e in r.gold_cea.items():
                cea[(r.table_id, row, col)] = e
    elif links_src == "warm":
        from flint.data.candgen import CachedCandidateGenerator
        cg = CachedCandidateGenerator(offline=True)
        for r in recs:
            for col in range(len(r.headers)):
                for row in range(len(r.rows)):
                    cell = r.rows[row][col] if col < len(r.rows[row]) else ""
                    if cell.strip():
                        cs = cg.candidates(cell, k=1)
                        if cs:
                            cea[(r.table_id, row, col)] = cs[0]
    else:
        links = json.loads((prediction_dir() / "links.json").read_text())
        for t, v in links.items():
            for k, e in v["cea"].items():
                row, col = map(int, k.split(","))
                cea[(t, row, col)] = e
    if subj == "gold":
        subjcols = {r.table_id: list(r.entity_columns) for r in recs}
    else:
        links = json.loads((prediction_dir() / "links.json").read_text())
        subjcols = {t: v["entity_columns"] for t, v in links.items()}
    return cea, subjcols, subj


def knowledge(cfg):
    if cfg.cache == "warm":
        return WarmCacheKG(offline=True), full_records("warm")
    return PredictionCacheKG(mode=cfg.record_mode), full_records("prediction")


def _sha(obj):
    h = hashlib.sha256()
    if isinstance(obj, np.ndarray):
        h.update(np.ascontiguousarray(obj).tobytes())
    else:
        h.update(json.dumps(obj, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def make_pairs(cfg: Config, recs=None, provenance=False):
    """Links, knowledge and candidate pairs for a configuration."""
    if recs is None:
        recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    kg, full_rec = knowledge(cfg)
    cea, subjcols, subj = load_links(cfg, recs)
    pairs = build_pairs(recs, kg, cea, subjcols, full_rec=full_rec, provenance=provenance,
                        matchers=GENERATORS[cfg.generator])
    if cfg.headers == "blank":
        for p in pairs:
            p["hdr_obj"] = p["hdr_subj"] = ""
    return recs, kg, cea, subjcols, subj, pairs


def run(cfg: Config):
    t0 = time.time()
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    gold_by_t = {r.table_id: r.gold_cpa for r in recs}
    G = gold_set(gold_by_t)
    all_tids = sorted(gold_by_t)
    recs, kg, cea, subjcols, subj, pairs = make_pairs(cfg, recs, provenance=bool(cfg.dump_pairs))
    print(f"[build] pairs={len(pairs)} cands={sum(len(p['cands']) for p in pairs)} "
          f"gold pairs with gold in cands={sum(1 for p in pairs if p['gold'] in p['cands'])}/{len(G)} "
          f"({time.time()-t0:.0f}s)", flush=True)
    if cfg.dump_pairs:
        Path(cfg.dump_pairs).parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(dict(pairs=pairs, cea=cea, subjcols=subjcols,
                         has_record={e: kg.has_record(e) for e in set(cea.values())}),
                    open(cfg.dump_pairs, "wb"))
    if cfg.dump_only:
        return

    plabels = json.loads((cache_dir() / "property_labels.json").read_text())
    neural_hp = None
    inputs = dict(pairs=_sha([(p["tid"], p["i"], p["j"], p["cands"]) for p in pairs]),
                  links=_sha(sorted((list(k), v) for k, v in cea.items())), subject_columns=_sha(subjcols))
    feature_info = None
    if cfg.scorer in SCORERS:
        from flint.graph.features import SentenceTransformerEncoder
        X, offs, cand_prop = static_features(pairs, SentenceTransformerEncoder(), plabels)
        y = np.array([1 if cand_prop[q] == pairs[k]["gold"] else 0
                      for k in range(len(pairs)) for q in range(offs[k], offs[k + 1])])
        inputs.update(features=_sha(X), targets=_sha(y), candidate_rows=_sha(cand_prop))
        feature_info = dict(names=FEATURE_NAMES,
                            constant=[FEATURE_NAMES[c] for c in range(X.shape[1])
                                      if c != 9 and np.all(X[:, c] == X[0, c])])
    else:
        from flint.cpa import neural
        neural.set_context(recs, cea, plabels)
        X = offs = cand_prop = y = None
        if not neural.HP_FILE.exists() and not os.environ.get("NEURAL_HP"):
            fs0 = frozen_kfold(all_tids, k=5, seed=0, name="250wt_cpa")
            best = neural.tune(pairs, [t for t in all_tids if t not in set(fs0[0])], seed=0)
            print(f"[neural] tuned hyper-parameters: {best}", flush=True)
        neural_hp = os.environ.get("NEURAL_HP") or neural.HP_FILE.read_text()
    rows_by_tid = defaultdict(list)
    if offs is not None:
        for k, pr in enumerate(pairs):
            rows_by_tid[pr["tid"]].extend(range(offs[k], offs[k + 1]))
    rows_by_tid = {t: np.array(v, dtype=int) for t, v in rows_by_tid.items()}
    for t in all_tids:
        rows_by_tid.setdefault(t, np.array([], dtype=int))

    for seed in [int(s) for s in cfg.seeds.split(",")]:
        fs = frozen_kfold(all_tids, k=5, seed=seed, name="250wt_cpa")
        test_probs = np.zeros(len(cand_prop)) if cand_prop is not None else None
        cal_pool, fold_tau, neural_out, calib, fold_cal = [], {}, {}, [], {}
        meta = dict(config=asdict(cfg), subject_columns=subj, seed=seed, folds=fs, n_pairs=len(pairs),
                    neural_hp=neural_hp, inputs=inputs, features=feature_info, member_logs={})
        for fk, test in enumerate(fs):
            testset = set(test)
            train = [t for t in all_tids if t not in testset]
            if cfg.scorer in SCORERS:
                scorer = SCORERS[cfg.scorer](seed * 10 + fk)
            else:
                from flint.cpa.neural import NeuralScorer
                scorer = NeuralScorer(seed * 10 + fk)

            def score(fit_tids, score_tids):
                if cfg.scorer in SCORERS:
                    Xf = fill_prior(X, pairs, offs, cand_prop, set(fit_tids))
                    sr = (np.concatenate([rows_by_tid[t] for t in sorted(score_tids)])
                          if score_tids else np.array([], int))
                    pr_ = np.zeros(len(cand_prop))
                    if len(sr):
                        pr_[sr] = scorer.fit_predict(Xf, y, rows_by_tid, set(fit_tids), sr)
                    return pr_
                return scorer.fit_predict(pairs, set(fit_tids), set(score_tids))

            # test scores: fit on all outer-training tables
            pt = score(train, testset)
            if hasattr(scorer, "log"):
                meta["member_logs"][fk] = scorer.log
            if cfg.scorer in SCORERS:
                sr = np.concatenate([rows_by_tid[t] for t in sorted(testset)])
                test_probs[sr] = pt[sr]
            else:
                neural_out.update(pt)
            if cfg.calibration == "fold":
                tl = sorted(train)
                inner = [set(tl[k::cfg.inner_k]) for k in range(cfg.inner_k)]
                oof = np.zeros(len(cand_prop)) if cfg.scorer in SCORERS else {}
                for v in inner:
                    po = score(set(train) - v, v)
                    if cfg.scorer in SCORERS:
                        rr = np.concatenate([rows_by_tid[t] for t in sorted(v)])
                        oof[rr] = po[rr]
                    else:
                        oof.update(po)
                props_in = (rows_to_props(pairs, offs, cand_prop, oof, set(train)) if cfg.scorer in SCORERS
                            else pairs_to_props(pairs, oof, set(train)))
                g_in = {g for g in G if g[0] in set(train)}
                fold_tau[fk] = {d: tune(props_in, g_in, fn) for d, fn in DECODERS.items()}
                calib += [[fk] + list(p) for p in props_in]
            else:  # 1/6 calibration slice of every outer split's training tables
                cal = set(sorted(train)[::6])
                rest = set(train) - cal
                all_table_priors = cfg.calibration == "pooled"
                if cfg.scorer in SCORERS:
                    # pooled: priors computed on all outer-training tables, before the slice is removed
                    Xf = fill_prior(X, pairs, offs, cand_prop, set(train) if all_table_priors else rest)
                    sr = np.concatenate([rows_by_tid[t] for t in sorted(cal)])
                    pc = np.zeros(len(cand_prop))
                    pc[sr] = scorer.fit_predict(Xf, y, rows_by_tid, rest, sr)
                    pcal = rows_to_props(pairs, offs, cand_prop, pc, cal)
                else:
                    pcal = pairs_to_props(pairs, score(rest, cal), cal)
                calib += [[fk] + list(p) for p in pcal]
                if all_table_priors:
                    cal_pool += pcal
                else:
                    gcal = {g for g in G if g[0] in cal}
                    fold_cal[fk] = (pcal, gcal)
            print(f"  seed {seed} fold {fk} done ({time.time()-t0:.0f}s)", flush=True)
        if cfg.calibration == "pooled":
            gcal = {g for g in G if g[0] in {p[0] for p in cal_pool}}
            ng = sum(1 for p in cal_pool if gold_by_t[p[0]].get((p[1], p[2])))
            tau_all = {d: tune(cal_pool, gcal, fn, ng=ng) for d, fn in DECODERS.items()}
            fold_tau = {fk: tau_all for fk in range(5)}
        elif cfg.calibration == "slice":
            for fk, (pcal, gcal) in fold_cal.items():
                if not gcal:
                    raise RuntimeError(f"fold {fk}: calibration slice has no gold relation")
                fold_tau[fk] = {d: tune(pcal, gcal, fn) for d, fn in DECODERS.items()}
        elif cfg.calibration == "pooled_fitprior":
            # occurrences keyed by (split, table) so repeated tables are not merged into one graph
            pool = [(f"{fk}|{p[0]}",) + tuple(p[1:]) for fk, (pcal, _) in fold_cal.items() for p in pcal]
            gpool = {(f"{fk}|{g[0]}",) + tuple(g[1:]) for fk, (_, gcal) in fold_cal.items() for g in gcal}
            tau_all = {d: tune(pool, gpool, fn) for d, fn in DECODERS.items()}
            fold_tau = {fk: tau_all for fk in range(5)}
        rows = []
        for k, pr in enumerate(pairs):
            pv = (test_probs[offs[k]:offs[k + 1]].tolist() if cfg.scorer in SCORERS
                  else neural_out[(pr["tid"], pr["i"], pr["j"])])
            rows.append(dict(tid=pr["tid"], i=pr["i"], j=pr["j"], gold=pr["gold"], cands=list(pr["cands"]),
                             probs=[float(x) for x in pv]))
        meta["fold_tau"] = fold_tau
        meta["calibration_scores"] = calib  # [fold, tid, i, j, argmax property, score]
        meta["fold_of"] = {t: fk for fk, f in enumerate(fs) for t in f}
        out = Path(cfg.out) / f"scores_s{seed}.json.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out, "wt") as f:
            json.dump(dict(meta=meta, rows=rows), f)
        print(f"[seed {seed}] wrote {out} ({time.time()-t0:.0f}s)", flush=True)
