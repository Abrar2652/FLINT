"""Candidate coverage of the generator ladder (G0 ... G4 and leave-one-matcher-out variants).

For gold and predicted links, and for the first 200 rows of every table and for all rows: number of
pairs and candidates, gold relations whose property is in the candidates (coverage over all 591),
the presence bound (some linked subject entity has a statement with the gold property, whether or
not its value matches), and a check that every stage keeps all gold candidates of the previous one.

Usage: python scripts/cpa/coverage_ladder.py
Writes experiments/cpa/analysis/coverage_ladder.json
"""
from __future__ import annotations

import json

from flint.cpa.candidates import GENERATORS, build_pairs
from flint.cpa.pipeline import Config, knowledge, load_links
from flint.cpa.scoring import gold_set
from flint.data.loaders import load_dataset
from flint.utils.paths import repo_root

LADDER = ["G0", "G1", "G2", "G3", "G4"]


def main():
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    G = gold_set({r.table_id: r.gold_cpa for r in recs})
    out = {}
    for ent in ("gold", "pred"):
        cfg = Config(entities=ent, cache="warm" if ent == "gold" else "prediction")
        kg, full_rec = knowledge(cfg)
        cea, subjcols, _ = load_links(cfg, recs)
        for rows in (200, None):
            key = f"{ent}, {'first 200 rows' if rows else 'all rows'}"
            res, prev = {}, None
            for g in LADDER + ["recovery-label", "recovery-qualifier", "recovery-rich_literal"]:
                pairs = build_pairs(recs, kg, cea, subjcols, full_rec=full_rec, matchers=GENERATORS[g], max_rows=rows)
                cov = {(p["tid"], p["i"], p["j"], p["gold"]) for p in pairs if p["gold"] and p["gold"] in p["cands"]}
                pres = {(p["tid"], p["i"], p["j"], p["gold"]) for p in pairs if p["gold"] and p["presence"].get(p["gold"], 0) > 0}
                n_c = sum(len(p["cands"]) for p in pairs)
                res[g] = dict(pairs=len(pairs), candidates=n_c, gold_in_candidates=len(cov), coverage=len(cov) / len(G),
                              non_gold_candidates=n_c - len(cov))
                if g in LADDER:
                    if prev is not None:
                        lost = prev - cov
                        res[g]["gold_lost_vs_previous_stage"] = len(lost)
                        res[g]["gold_added_vs_previous_stage"] = len(cov - prev)
                    prev = cov
                if g == "G4":
                    # presence bound: needs statements of any matcher kind, read from the G4 pairs' presence
                    # counts plus subject entities of pairs without candidates
                    pres_all = set(pres)
                    have_pair = {(p["tid"], p["i"], p["j"]) for p in pairs}
                    for (t, i, j, gp) in G:
                        if (t, i, j) in have_pair or i not in subjcols.get(t, []):
                            continue
                        r = next(x for x in recs if x.table_id == t)
                        nrow = len(r.rows) if rows is None else min(rows, len(r.rows))
                        es = [cea.get((t, row, i)) for row in range(nrow)]
                        if any(e and (any(p == gp for p, _ in kg.statements(e)) or
                                      any(p == gp for p, _, _ in kg.literal_statements(e))) for e in es):
                            pres_all.add((t, i, j, gp))
                    res["presence_bound"] = dict(gold_with_statement=len(pres_all), share=len(pres_all) / len(G))
                print(key, g, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[g].items()}, flush=True)
            out[key] = res
    fn = repo_root() / "experiments/cpa/analysis/coverage_ladder.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(fn, "w"), indent=1)


if __name__ == "__main__":
    main()
