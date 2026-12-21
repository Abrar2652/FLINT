"""Entity-linking (CEA) diagnostics of the P1 linker on 250WT.

The P1 linker takes the top-1 hit of Wikidata entity search (wbsearchentities, stored lists of up
to 50 hits per normalized mention) for every non-empty cell of the columns chosen by the label-free
entity-column rule (links.json). For every gold-annotated cell this script reports, cell-weighted
and per distinct mention: top-1 accuracy, recall@1/5/10 of the stored list, mean list length and
the reason of every top-1 failure:
  column_not_selected  the cell's column is not a predicted entity column (no link)
  no_stored_list       no search result stored for the mention (never requested or failed)
  empty_result         the search returned no item
  gold_absent          non-empty list without the gold entity
  gold_below_first     gold entity in the list at rank > 1
Accepted gold IDs are all entities linked to the cell in the 250WT annotation (several are
possible). Also: fact-record coverage of predicted links (distinct IDs and cell-weighted) for the
prediction-derived and the annotation-warmed caches.

Usage: python scripts/cpa/linking_diagnostics.py [--out experiments/cpa/analysis]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from flint.cpa.knowledge import WarmCacheKG, prediction_dir
from flint.utils.paths import cache_dir, dataset_dir


def _norm(m):
    return " ".join((m or "").strip().lower().split())


def stored_list(m):
    """Stored search hits for a mention: the warm candidate cache first, then the prediction cache
    (same order as the linker). None if neither holds the mention."""
    h = hashlib.blake2b(_norm(m).encode(), digest_size=12).hexdigest() + ".json"
    for base in (cache_dir() / "candidates", prediction_dir() / "candidates"):
        fp = base / h
        if fp.exists():
            return [c["id"] for c in json.loads(fp.read_text())]
    return None


def gold_cells():
    """{(tid, row, col): (mention, set of accepted QIDs)} from the 250WT link matrix."""
    from sm.dataset import Dataset
    out = {}
    for ex in Dataset(dataset_dir("250wt")).load():
        ft = ex.table
        cols = ft.table.columns
        for r in range(ft.nrows()):
            for c in range(len(cols)):
                links = ft.links[r, c]
                ids = set()
                for ln in links or []:
                    ids |= {str(e) for e in (getattr(ln, "entities", None) or [])}
                if ids:
                    out[(ft.table.table_id, r, c)] = (str(cols[c].values[r]), ids)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/cpa/analysis")
    a = ap.parse_args()
    links = json.loads((prediction_dir() / "links.json").read_text())
    ent_cols = {t: set(v["entity_columns"]) for t, v in links.items()}
    cea = {(t, *map(int, k.split(","))): e for t, v in links.items() for k, e in v["cea"].items()}
    gold = gold_cells()
    reasons, rec_at, lens = Counter(), Counter(), []
    mention_reason = {}
    multi_ids = sum(1 for _, ids in gold.values() if len(ids) > 1)
    for (t, r, c), (m, ids) in gold.items():
        if c not in ent_cols.get(t, set()):
            why = "column_not_selected"
        else:
            L = stored_list(m)
            if L is None:
                why = "no_stored_list"
            elif not L:
                why = "empty_result"
            else:
                lens.append(len(L))
                rank = next((k for k, q in enumerate(L, 1) if q in ids), None)
                for k in (1, 5, 10):
                    rec_at[k] += rank is not None and rank <= k
                why = "correct" if rank == 1 else ("gold_absent" if rank is None else "gold_below_first")
                pred = cea.get((t, r, c))
                assert rank != 1 or pred in ids, (t, r, c)
        reasons[why] += 1
        mention_reason.setdefault(_norm(m), Counter())[why] += 1
    n = len(gold)
    n_listed = len(lens)
    distinct = Counter(max(v, key=v.get) for v in mention_reason.values())
    spurious = sum(1 for k in cea if k not in gold)
    res = dict(
        gold_cells=n, gold_cells_with_several_accepted_ids=multi_ids,
        cell_weighted={k: dict(count=v, share=v / n) for k, v in reasons.items()},
        top1_accuracy_all_gold_cells=reasons["correct"] / n,
        cells_with_nonempty_list=n_listed,
        recall_at_k_given_nonempty_list={k: rec_at[k] / max(n_listed, 1) for k in (1, 5, 10)},
        recall_at_k_all_gold_cells={k: rec_at[k] / n for k in (1, 5, 10)},
        mean_list_length=sum(lens) / max(n_listed, 1),
        top1_failures_gold_absent_share=(reasons["gold_absent"] / max(n - reasons["correct"], 1)),
        distinct_mentions=len(mention_reason), distinct_mentions_by_majority_reason=dict(distinct),
        links_on_cells_without_gold_link=spurious, predicted_links=len(cea),
        notes=("Lists are capped at 50 hits; redirects and merged items are not resolved, so a gold ID "
               "that now redirects counts as absent (unknown share)."))
    # fact-record coverage of predicted links
    from flint.cpa.knowledge import PredictionCacheKG
    pkg, wkg = PredictionCacheKG(mode="fresh"), WarmCacheKG(offline=True)
    ents = Counter(cea.values())
    cov = {}
    for name, kg in (("prediction_cache", pkg), ("annotation_warmed_cache", wkg)):
        have = {e for e in ents if kg.has_record(e)}
        cov[name] = dict(distinct=len(ents), distinct_with_record=len(have), distinct_missing=len(ents) - len(have),
                         cells=sum(ents.values()), cells_with_record=sum(ents[e] for e in have))
    res["fact_record_coverage_of_predicted_links"] = cov
    # links from the annotation-warmed candidate cache: top-1 for every cell of the gold entity columns
    from flint.data.candgen import CachedCandidateGenerator
    from flint.data.loaders import load_dataset
    cg = CachedCandidateGenerator(offline=True)
    leg = Counter()
    for r in load_dataset("250wt"):
        for c in r.entity_columns:
            for row in r.rows:
                x = row[c] if c < len(row) else ""
                if x.strip():
                    cs = cg.candidates(x, k=1)
                    if cs:
                        leg[cs[0]] += 1
    have = {e for e in leg if wkg.has_record(e)}
    res["warm_cache_links_gold_entity_columns"] = dict(
        distinct=len(leg), distinct_with_warm_record=len(have), distinct_missing=len(leg) - len(have),
        cells=sum(leg.values()), cells_with_warm_record=sum(leg[e] for e in have))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / "linking.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
