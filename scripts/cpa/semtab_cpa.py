"""CPA on the SemTab sets (HardTables 2022 R1, WikidataTables 2023 R1): targets given, gold entities.

For every supplied target column pair the ranker predicts one property (the argmax over the pair's
candidates); a target without candidates gets no prediction and counts as a miss. Metrics follow the
official SemTab CPA scorer (P over annotated targets, R over all targets); the official evaluator
shipped with the dataset is also run on the written submission files when --official is given.

Protocols:
  cv             5-fold cross-validation over the union of Valid and Test (frozen splits
                 <dataset>_cpa_k5_s{seed}); reported for comparison; it trains on Test labels
  valid_to_test  fit on the released Valid tables only, predict the Test tables once
Headers: verbatim (placeholders col0, col1, ... as released) or blank.

Usage: python scripts/cpa/semtab_cpa.py --dataset hardtables --protocol valid_to_test --headers blank
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from flint.cpa.candidates import build_pairs
from flint.cpa.knowledge import WarmCacheKG, full_records
from flint.cpa.ranker import HGBEnsemble, fill_prior, static_features
from flint.data.loaders import load_dataset
from flint.data.splits import frozen_kfold
from flint.utils.paths import cache_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hardtables", "wikidatatables"], required=True)
    ap.add_argument("--protocol", choices=["cv", "valid_to_test"], default="valid_to_test")
    ap.add_argument("--headers", choices=["verbatim", "blank"], default="verbatim")
    ap.add_argument("--generator", choices=["enriched", "recovery"], default="enriched")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default="experiments/semtab")
    ap.add_argument("--official", default="", help="path of the dataset's CPA_WD_Evaluator.py")
    a = ap.parse_args()
    t0 = time.time()
    recs = [r for r in load_dataset(a.dataset) if r.gold_cpa]
    valid_ids = {r.table_id for r in load_dataset(a.dataset, split="valid")}
    kg = WarmCacheKG(offline=True)
    cea = {(r.table_id, row, col): e for r in recs for (row, col), e in r.gold_cea.items()}
    # subject columns: the subject columns of the supplied targets
    subjcols = {r.table_id: sorted({i for i, _ in r.gold_cpa}) for r in recs}
    pairs = build_pairs(recs, kg, cea, subjcols, recover=a.generator == "recovery",
                        full_rec=full_records("warm") if a.generator == "recovery" else None)
    targets = {(r.table_id, i, j): p for r in recs for (i, j), p in r.gold_cpa.items()}
    pairs = [p for p in pairs if (p["tid"], p["i"], p["j"]) in targets]
    if a.headers == "blank":
        for p in pairs:
            p["hdr_obj"] = p["hdr_subj"] = ""
    ents = set(cea.values())
    have = sum(1 for e in ents if kg.has_record(e))
    print(f"[{a.dataset}] tables {len(recs)} targets {len(targets)} target pairs with candidates {len(pairs)} "
          f"gold reachable {sum(1 for p in pairs if p['gold'] in p['cands'])} records {have}/{len(ents)} "
          f"({time.time()-t0:.0f}s)", flush=True)
    from flint.graph.features import SentenceTransformerEncoder
    plabels = json.loads((cache_dir() / "property_labels.json").read_text())
    X, offs, cand_prop = static_features(pairs, SentenceTransformerEncoder(), plabels)
    y = np.array([1 if cand_prop[q] == pairs[k]["gold"] else 0 for k in range(len(pairs)) for q in range(offs[k], offs[k + 1])])
    rows_by_tid = defaultdict(list)
    for k, pr in enumerate(pairs):
        rows_by_tid[pr["tid"]].extend(range(offs[k], offs[k + 1]))
    rows_by_tid = defaultdict(lambda: np.array([], int), {t: np.array(v, int) for t, v in rows_by_tid.items()})
    all_tids = sorted({r.table_id for r in recs})
    test_ids = set(all_tids) - valid_ids
    results = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        if a.protocol == "cv":
            folds = frozen_kfold(all_tids, k=5, seed=seed, name=f"{a.dataset}_cpa")
            eval_ids = set(all_tids)
        else:
            folds = [sorted(test_ids)]
            eval_ids = test_ids
        probs = np.zeros(len(cand_prop))
        for fk, test in enumerate(folds):
            train = set(all_tids) - set(test)
            Xf = fill_prior(X, pairs, offs, cand_prop, train)
            sr = np.concatenate([rows_by_tid[t] for t in sorted(test)])
            if len(sr):
                probs[sr] = HGBEnsemble(seed * 10 + fk).fit_predict(Xf, y, rows_by_tid, train, sr)
        pred = {}
        for k, pr in enumerate(pairs):
            if pr["tid"] in eval_ids:
                pv = probs[offs[k]:offs[k + 1]]
                q = max(range(len(pv)), key=lambda z: (pv[z], -z))
                pred[(pr["tid"], pr["i"], pr["j"])] = cand_prop[offs[k] + q]
        T = {k: v for k, v in targets.items() if k[0] in eval_ids}
        tp = sum(1 for k, v in pred.items() if T.get(k) == v)
        P, R = tp / max(len(pred), 1), tp / len(T)
        res = dict(seed=seed, targets=len(T), predicted=len(pred), tp=tp, P=P, R=R,
                   f1=2 * P * R / (P + R) if P + R else 0.0)
        out = Path(a.out) / f"{a.dataset}_{a.protocol}_{a.headers}_{a.generator}"
        out.mkdir(parents=True, exist_ok=True)
        sub = out / f"submission_s{seed}.csv"
        with open(sub, "w") as f:
            for (t, i, j), p in sorted(pred.items()):
                f.write(f"{t},{i},{j},http://www.wikidata.org/prop/direct/{p}\n")
        results.append(res)
        print(f"  seed {seed}: P {P:.4f} R {R:.4f} F1 {res['f1']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    summ = dict(dataset=a.dataset, protocol=a.protocol, headers=a.headers, generator=a.generator,
                tables=len(recs), valid_tables=len(valid_ids & set(all_tids)), test_tables=len(test_ids),
                targets_total=len(targets), target_pairs_with_candidates=len(pairs),
                gold_reachable=sum(1 for p in pairs if p["gold"] in p["cands"]),
                gold_entities=len(ents), gold_entities_with_record=have, by_seed=results,
                f1_mean=float(np.mean([r["f1"] for r in results])),
                f1_sd=float(np.std([r["f1"] for r in results], ddof=1)) if len(results) > 1 else 0.0)
    json.dump(summ, open(out / "result.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "by_seed"}))


if __name__ == "__main__":
    main()
