"""Exact error ledger over the gold CPA relations of a run.

Every gold relation (t, i, j, g) of every seed is assigned to exactly one outcome, checked in order:
  1  gold property absent from the candidates of (t, i, j) (including an absent pair)
       1a subject column i not considered (not a subject-column candidate)
       1b column i considered but no subject cell linked
       1c subject cells linked but no linked subject entity has a fact record
       1d records read: no linked subject entity has any statement with property g
       1e some statement with property g exists but no matcher accepted its value (value
          disagreement or snapshot change: unknown which)
  2  g present but another property wins the pair's argmax
  3  g wins the argmax but its score is below the null threshold
  4  g clears the threshold but the structural decoder removes it
  5  predicted correctly
Outcomes sum to the gold total and outcomes 1-4 equal FN (both asserted). Also reported from raw
counts: candidate coverage C, recall R, unavailable loss 1 - C, downstream loss C - R and the
unavailable share of misses (1 - C) / (1 - R). The pairs are rebuilt from the run's configuration.

Usage: python scripts/cpa/error_ledger.py <run> [decoder=D2@own] [--per-relation]
Writes experiments/cpa/analysis/ledger/<run>__<decoder>.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter

from flint.cpa.decoders import DECODERS
from flint.cpa.evaluation import decode_run, load_run
from flint.cpa.pipeline import Config, make_pairs
from flint.cpa.scoring import gold_set
from flint.utils.paths import repo_root

CATS = ["1a", "1b", "1c", "1d", "1e", "2", "3", "4", "5"]


def ledger(run_name, decoder="D2@own", per_relation=False):
    runs = load_run(run_name)
    cfgd = {k: v for k, v in runs[0]["meta"]["config"].items() if k in Config.__dataclass_fields__}
    cfgd.update(out="", dump_pairs="", dump_only=False)
    cfg = Config(**cfgd)
    recs, kg, cea, subjcols, _, pairs = make_pairs(cfg)
    G = gold_set({r.table_id: r.gold_cpa for r in recs})
    recd = {r.table_id: r for r in recs}
    pair_of = {(p["tid"], p["i"], p["j"]): p for p in pairs}
    static = {}
    for (t, i, j, g) in G:
        pr = pair_of.get((t, i, j))
        if pr is not None and g in pr["cands"]:
            static[(t, i, j, g)] = None
            continue
        if i not in subjcols.get(t, []):
            static[(t, i, j, g)] = "1a"; continue
        ents = [e for e in (cea.get((t, row, i)) for row in range(len(recd[t].rows))) if e]
        if not ents:
            static[(t, i, j, g)] = "1b"; continue
        with_rec = [e for e in ents if kg.has_record(e)]
        if not with_rec:
            static[(t, i, j, g)] = "1c"; continue
        has_prop = any(any(p == g for p, _ in kg.statements(e)) or any(p == g for p, _, _ in kg.literal_statements(e))
                       for e in with_rec)
        static[(t, i, j, g)] = "1e" if has_prop else "1d"
    per_seed, rel = [], {}
    dname = decoder.split("@")[0]
    for run in runs:
        dec, props = decode_run(run)
        emitted = dec[decoder]
        best = {(t, i, j): (p, s) for t, i, j, p, s in props}
        meta = run["meta"]
        c = Counter()
        for x in sorted(G):
            t, i, j, g = x
            cat = static[x]
            if not cat:
                p, s = best[(t, i, j)]
                ft = meta["fold_tau"]
                taus = ft.get(meta["fold_of"][t], ft.get(str(meta["fold_of"][t])))
                tau = taus["D0"][0] if decoder.endswith("@shared") else taus[dname][0]
                cat = "2" if p != g else ("3" if s < tau else ("4" if x not in emitted else "5"))
            c[cat] += 1
            rel.setdefault("|".join(map(str, x)), []).append(cat)
        fn = len(G - emitted)
        assert sum(c.values()) == len(G)
        assert c["5"] == len(emitted & G)
        assert sum(c[k] for k in CATS[:-1]) == fn
        per_seed.append(dict({k: c.get(k, 0) for k in CATS}, fp=len(emitted - G)))
    n = len(per_seed)
    mean = {k: sum(x[k] for x in per_seed) / n for k in CATS + ["fp"]}
    NG = len(G)
    C = 1 - sum(mean[k] for k in ("1a", "1b", "1c", "1d", "1e")) / NG
    R = mean["5"] / NG
    res = dict(run=run_name, decoder=decoder, n_gold=NG, n_seeds=n, per_seed=per_seed, mean=mean,
               coverage=C, recall=R, unavailable_loss=1 - C, downstream_loss=C - R,
               unavailable_share_of_misses=(1 - C) / (1 - R) if R < 1 else None)
    if per_relation:
        res["per_relation"] = rel
    return res


if __name__ == "__main__":
    name = sys.argv[1]
    dec = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "D2@own"
    res = ledger(name, dec, per_relation="--per-relation" in sys.argv)
    out = repo_root() / "experiments/cpa/analysis/ledger"
    out.mkdir(parents=True, exist_ok=True)
    fn = out / f"{name}__{dec.replace('@', '_')}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print(json.dumps(res["mean"]), f"C={res['coverage']:.3f} R={res['recall']:.3f} "
          f"unavailable share of misses={res['unavailable_share_of_misses']:.3f}", "->", fn)
