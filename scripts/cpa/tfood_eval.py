"""tFood (SemTab 2023, horizontal Test split): coverage and ranking transfer of the 250WT ranker.

tFood is targets-given and semi-synthetic: the subject of every gold relation is column 0, whose
mentions are anonymized codes, the targets equal the gold pairs and no object column has two gold
parents. It therefore tests only candidate coverage and ranking (not null decisions or structural
decoding), with gold entities: subject entities from r2i_gt.csv, object entities from cea_gt.csv
(see flint.data.loaders._load_tfood). Facts: records fetched for the tFood gold entities and their
types (data/cache/tfood/, built by build_prediction_cache.py --tfood), kept apart from the 250WT
caches. The ranker (gold entities, annotation-warmed cache, prior from all 250 tables) is trained on
all 250WT tables and applied zero-shot. No tFood label is used for fitting.

Reports per generator: rows with a usable subject ID, candidate recall, argmax accuracy on reachable
gold pairs (per seed), top-1 over all gold pairs, statement-support counting alone, a coverage
ledger, and a diagnostic split by whether the gold property occurs in 250WT gold, with the prior
feature held constant (labeled diagnostic, seed 0).

Usage: python scripts/cpa/tfood_eval.py [--seeds 0,1,2,3,4]
Writes experiments/cpa/analysis/tfood.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from flint.cpa.candidates import build_pairs
from flint.cpa.knowledge import RecordDirKG, WarmCacheKG, full_record_reader, full_records
from flint.cpa.ranker import HGBEnsemble, fill_prior, static_features
from flint.data.loaders import load_dataset
from flint.utils.paths import cache_dir, repo_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    plabels = json.loads((cache_dir() / "property_labels.json").read_text())
    from flint.graph.features import SentenceTransformerEncoder
    enc = SentenceTransformerEncoder()
    W = [r for r in load_dataset("250wt") if r.gold_cpa]
    T = list(load_dataset("tfood"))
    kg_w, kg_t = WarmCacheKG(offline=True), RecordDirKG(cache_dir() / "tfood/records")
    full_t = full_record_reader(cache_dir() / "tfood/records_full")
    cea_w = {(r.table_id, a_, b): e for r in W for (a_, b), e in r.gold_cea.items()}
    cea_t = {(r.table_id, a_, b): e for r in T for (a_, b), e in r.gold_cea.items()}
    G_t = {(r.table_id, i, j, p) for r in T for (i, j), p in r.gold_cpa.items()}
    parents = Counter((r.table_id, j) for r in T for (_, j) in r.gold_cpa)
    rows_total = sum(len(r.rows) for r in T)
    subj_rows = sum(1 for r in T for row in range(len(r.rows)) if (row, 0) in r.gold_cea)
    ents = set(cea_t.values())
    res = dict(n_tables=len(T), n_gold=len(G_t), rows_total=rows_total, rows_with_usable_subject_id=subj_rows,
               gold_entities=len(ents), gold_entities_with_record=sum(kg_t.has_record(e) for e in ents),
               gold_subject_columns=dict(Counter(i for (_, i, _, _) in G_t)),
               gold_object_columns_with_2plus_parents=sum(v > 1 for v in parents.values()), generators={})
    seen = {p for r in W for p in r.gold_cpa.values()}
    for gen in ("enriched", "recovery"):
        rec = gen == "recovery"
        pw = build_pairs(W, kg_w, cea_w, {r.table_id: list(r.entity_columns) for r in W}, recover=rec,
                         full_rec=full_records("warm"))
        pt_all = build_pairs(T, kg_t, cea_t, {r.table_id: [0] for r in T}, recover=rec, full_rec=full_t)
        tgt = {(r.table_id, i, j) for r in T for (i, j) in r.gold_cpa}
        pt = [p for p in pt_all if (p["tid"], p["i"], p["j"]) in tgt]
        pairs = pw + pt
        X, offs, cp = static_features(pairs, enc, plabels)
        y = np.array([1 if cp[q] == pairs[k]["gold"] else 0 for k in range(len(pairs)) for q in range(offs[k], offs[k + 1])])
        wt = {r.table_id for r in W}
        rows = defaultdict(list)
        for k, pr in enumerate(pairs):
            rows[pr["tid"]].extend(range(offs[k], offs[k + 1]))
        rows = {t: np.array(v, int) for t, v in rows.items()}
        sr = np.arange(offs[len(pw)], offs[-1])
        reach = [k for k in range(len(pw), len(pairs)) if pairs[k]["gold"] in pairs[k]["cands"]]

        def acc_of(probs, keyf=lambda k: "all"):
            acc = defaultdict(lambda: [0, 0])
            for k in reach:
                a_, b = offs[k], offs[k + 1]
                ok = cp[a_ + int(np.argmax(probs[a_:b]))] == pairs[k]["gold"]
                for key in {"all", keyf(k)}:
                    acc[key][0] += ok; acc[key][1] += 1
            return {kk: dict(correct=v[0], n=v[1], acc=v[0] / v[1]) for kk, v in acc.items()}

        split = lambda k: "gold property in 250WT gold" if pairs[k]["gold"] in seen else "gold property not in 250WT gold"  # noqa: E731
        per_seed, diag = [], {}
        Xf = fill_prior(X, pairs, offs, cp, wt)
        for seed in seeds:
            probs = np.zeros(len(cp))
            probs[sr] = HGBEnsemble(seed).fit_predict(Xf, y, rows, wt, sr)
            r_ = acc_of(probs)["all"]
            per_seed.append(dict(seed=seed, argmax_acc_on_reachable=r_["acc"], top1_over_all_gold=r_["correct"] / len(G_t)))
            if seed == seeds[0]:
                diag["as reported"] = acc_of(probs, split)
                X0 = Xf.copy(); X0[:, 9] = 0.0
                p0 = np.zeros(len(cp)); p0[sr] = HGBEnsemble(seed).fit_predict(X0, y, rows, wt, sr)
                diag["prior feature constant"] = acc_of(p0, split)
        sup = defaultdict(lambda: [0, 0])
        for k in reach:
            pr = pairs[k]
            tot = {p: pr["ent_c"].get(p, 0) + pr["lit_c"].get(p, 0) for p in pr["cands"]}
            ok = max(pr["cands"], key=lambda p: (tot[p], -pr["cands"].index(p))) == pr["gold"]
            for key in {"all", split(k)}:
                sup[key][0] += ok; sup[key][1] += 1
        diag["statement-support counting only"] = {kk: dict(correct=v[0], n=v[1], acc=v[0] / v[1]) for kk, v in sup.items()}
        pair_of = {(p["tid"], p["i"], p["j"]): p for p in pt_all}
        recd = {r.table_id: r for r in T}
        led = Counter()
        for (t, i, j, g) in G_t:
            pr = pair_of.get((t, i, j))
            if pr is not None and g in pr["cands"]:
                led["in_candidates"] += 1; continue
            es = [e for e in (cea_t.get((t, row, i)) for row in range(len(recd[t].rows))) if e]
            if not es:
                led["1b_no_subject_cell_linked"] += 1; continue
            wr = [e for e in es if kg_t.has_record(e)]
            if not wr:
                led["1c_no_record"] += 1; continue
            has = any(any(p == g for p, _ in kg_t.statements(e)) or any(p == g for p, _, _ in kg_t.literal_statements(e))
                      for e in wr)
            led["1e_statement_present_no_match" if has else "1d_no_statement_with_property"] += 1
        assert sum(led.values()) == len(G_t)
        res["generators"][gen] = dict(
            target_pairs=len(tgt), target_pairs_with_candidates=len(pt), candidate_recall=len(reach) / len(G_t),
            reachable=len(reach), ledger=dict(led), per_seed=per_seed,
            argmax_acc_on_reachable_mean=float(np.mean([s["argmax_acc_on_reachable"] for s in per_seed])),
            top1_over_all_gold_mean=float(np.mean([s["top1_over_all_gold"] for s in per_seed])),
            support_counting_acc_on_reachable=diag["statement-support counting only"]["all"]["acc"],
            diagnostic_seed0=diag)
        print(gen, {k: v for k, v in res["generators"][gen].items() if k not in ("per_seed", "diagnostic_seed0")}, flush=True)
    fn = repo_root() / "experiments/cpa/analysis/tfood.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(fn, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "generators"}, indent=1))


if __name__ == "__main__":
    main()
