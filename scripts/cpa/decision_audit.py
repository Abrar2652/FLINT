"""Changed decisions of the structural decoders, selected by a fixed rule.

Rule: seed 0, shared threshold (tau_D0 of each fold); strata D0->D1 and D1->D2, each split into
false positives removed and true positives removed; within a stratum the k edges with the smallest
blake2b(table|i|j|property) digest. For each case: headers, removed edge and score, the edge kept
in its place, and the gold property of both pairs.

Usage: python scripts/cpa/decision_audit.py <run> [k=3]
Writes experiments/cpa/analysis/decision_audit_<run>.csv
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys

from flint.cpa.evaluation import decode_run, load_run
from flint.cpa.scoring import gold_set
from flint.data.loaders import load_dataset
from flint.utils.paths import cache_dir, repo_root


def h(t):
    return hashlib.blake2b("|".join(map(str, t)).encode(), digest_size=8).hexdigest()


def main(run_name, k=3):
    plab = json.loads((cache_dir() / "property_labels.json").read_text())
    recs = {r.table_id: r for r in load_dataset("250wt") if r.gold_cpa}
    G = gold_set({t: r.gold_cpa for t, r in recs.items()})
    dec, props = decode_run(load_run(run_name)[0])
    score = {(t, i, j, p): s for t, i, j, p, s in props}
    d0, d1, d2 = dec["D0@shared"], dec["D1@shared"], dec["D2@shared"]
    lab = lambda p: f"{plab.get(p, p)} ({p})" if p else "none"  # noqa: E731
    out_rows = []
    for step, before, after in (("D0->D1 one-parent", d0, d1), ("D1->D2 cycle removal", d1, d2)):
        removed = sorted(before - after)
        for stratum, sel in (("FP removed", [e for e in removed if e not in G]),
                             ("TP removed", [e for e in removed if e in G])):
            for e in sorted(sel, key=h)[:k]:
                t, i, j, p = e
                r = recs[t]
                if step.startswith("D0"):
                    kept = [o for o in after if o[0] == t and o[2] == j]
                else:
                    kept = [o for o in before if o[0] == t and o != e and (o[2] == i or o[1] == j) and o in after]
                for o in kept or [None]:
                    out_rows.append(dict(
                        step=step, stratum=stratum, n_in_stratum=len(sel), table=t,
                        removed_edge=f"col{i} '{r.headers[i]}' -> col{j} '{r.headers[j]}'", removed_property=lab(p),
                        removed_score=round(score[e], 3), gold_of_removed_pair=lab(r.gold_cpa.get((i, j))),
                        kept_edge=(f"col{o[1]} '{r.headers[o[1]]}' -> col{o[2]} '{r.headers[o[2]]}'" if o else ""),
                        kept_property=lab(o[3]) if o else "", kept_score=round(score[o], 3) if o else "",
                        kept_correct=(o in G) if o else ""))
    fn = repo_root() / "experiments/cpa/analysis" / f"decision_audit_{run_name}.csv"
    fn.parent.mkdir(parents=True, exist_ok=True)
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    for r_ in out_rows:
        print(r_)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
