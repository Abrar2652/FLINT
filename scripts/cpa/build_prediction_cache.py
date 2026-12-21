"""Build the prediction-derived Wikidata cache used by the main (P1) setting.

No gold annotation (CEA, CTA, CPA, entity-column list) is read by any step that decides what is
fetched or linked. Steps (resumable; outputs under data/cache/prediction/):

  cand_sample  wbsearchentities for the first SAMPLE_K unsearched cells of every column whose
               entity status depends on unsearched cells (see the entity-column rule)
  cand_entity  wbsearchentities for every unsearched cell of the predicted entity columns
               (candidate lists: up to 50 hits per normalized mention; the annotation-warmed
               candidate cache data/cache/candidates is read first and never written)
  link         label-free entity-column detection + top-1 linking -> links.json
  facts_missing / facts_full
               current entity JSON via wbgetentities (50 ids per request) for every predicted
               entity and the P31 types of those entities; each record stores its lastrevid (the
               snapshot is reproducible via Special:EntityData?revision=). Written as records/<qid>.json
               (trimmed: label, P31, statements, literals) and records_full/<qid>.json (label,
               aliases, entity values, qualifier values, literals). A missing or deleted id is stored
               as {"missing_at_fetch": true}; a redirect is stored under the requested id with the
               target's content.
  labels       English labels of statement objects (offline: search-hit labels of the 250WT cell
               mentions and labels of fetched records) -> labels.jsonl, used only for label matching
  warm_policy  ablation only: 2026 records of the annotation-warmed QID set
               (experiments/cpa/warm_policy_qids.json) -> warm_policy_records{,_full}/
  tfood        records of the tFood gold entities and their types -> data/cache/tfood/records{,_full}/

Entity-column rule (fixed before any result was seen): a column is an entity column iff fewer than
50% of its non-empty cells look numeric (regex NUM) and at least 50% of its non-empty cells have
>= 1 search candidate. Only cells of entity columns are linked (top-1 candidate).

Requests are sequential with at least MIN_INTERVAL seconds between them, and honor Retry-After on
HTTP 429/503. Set FLINT_USER_AGENT to a user agent with your contact address (Wikimedia policy).

Usage: PYTHONPATH=src python scripts/cpa/build_prediction_cache.py <step> [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flint.utils.paths import cache_dir

API = "https://www.wikidata.org/w/api.php"
UA = {"User-Agent": os.environ.get("FLINT_USER_AGENT", "flint-research/1.0 (semantic table interpretation)")}
OUT = cache_dir() / "prediction"
CAND_NEW = OUT / "candidates"
TRIM = OUT / "records"
FULL = OUT / "records_full"
LINKS = OUT / "links.json"
LABELS = OUT / "labels.jsonl"
NUM = re.compile(r"^[\s\$€£%+\-−–.,:/()0-9]*$")
for d in (OUT, CAND_NEW, TRIM, FULL):
    d.mkdir(parents=True, exist_ok=True)


_LAST = [0.0]
MIN_INTERVAL = 2.0  # seconds between requests (single worker): Wikimedia API etiquette


def _get(params: dict, retries: int = 8) -> dict:
    """Sequential, throttled GET; on HTTP 429/503 waits Retry-After (>= 30 s) and retries."""
    import urllib.error
    url = f"{API}?{urllib.parse.urlencode(params)}"
    last = None
    for a in range(retries):
        wait = MIN_INTERVAL - (time.time() - _LAST[0])
        if wait > 0:
            time.sleep(wait)
        _LAST[0] = time.time()
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 503):
                ra = e.headers.get("Retry-After")
                time.sleep(min(60.0, max(float(ra) if ra and ra.isdigit() else 5.0, 1.5 ** a)))
                continue
            time.sleep(min(2 ** a, 30))
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(min(2 ** a, 30))
    raise RuntimeError(f"fetch failed: {last}")


# ----------------------------------------------------------------------------- candidates
def _norm(m: str) -> str:
    return " ".join((m or "").strip().lower().split())


def _cand_file(base: Path, m: str) -> Path:
    return base / f"{hashlib.blake2b(_norm(m).encode(), digest_size=12).hexdigest()}.json"


def candidates(m: str, k: int = 1) -> list[str]:
    """Annotation-warmed candidate cache first, then the prediction cache. [] if neither has it."""
    for base in (cache_dir() / "candidates", CAND_NEW):
        fp = _cand_file(base, m)
        if fp.exists():
            return [c["id"] for c in json.loads(fp.read_text())[:k]]
    return []


def candidate_source(m: str) -> str:
    if _cand_file(cache_dir() / "candidates", m).exists():
        return "warm"
    if _cand_file(CAND_NEW, m).exists():
        return "prediction"
    return "none"


def _fetch_mention(m):
    try:
        d = _get({"action": "wbsearchentities", "search": m, "language": "en", "uselang": "en",
                  "type": "item", "limit": "50", "format": "json"})
    except RuntimeError:
        return False
    out = [{"id": x["id"], "label": x.get("label", "")} for x in d.get("search", []) if x.get("id", "").startswith("Q")]
    _cand_file(CAND_NEW, m).write_text(json.dumps(out))
    return True


def step_candidates(recs, tier="sample", limit=0):
    """tier 'sample': first SAMPLE_K unsearched cells of every undecided column;
    tier 'entity': every unsearched cell of the (current) predicted entity columns."""
    todo = []
    for r in recs:
        ec = set(entity_columns_pred(r)) if tier == "entity" else set()
        for c in range(len(r.headers)):
            st, ne, unc = column_status(r, c)
            if tier == "sample" and st == "undecided":
                todo += [x for x in dict.fromkeys(unc)][:SAMPLE_K]
            elif tier == "entity" and c in ec:
                todo += unc
    todo = [m for m in dict.fromkeys(_norm(x) for x in todo) if m and candidate_source(m) == "none"]
    if limit:
        todo = todo[:limit]
    print(f"[candidates/{tier}] to fetch: {len(todo)}", flush=True)
    t0 = time.time(); ok = 0
    for n, m in enumerate(todo, 1):
        ok += _fetch_mention(m)
        if n % 50 == 0:
            print(f"  {n}/{len(todo)} ok={ok} {time.time()-t0:.0f}s", flush=True)
    print(f"[candidates/{tier}] done ok={ok}/{len(todo)}", flush=True)


# ----------------------------------------------------------------------------- linking
SAMPLE_K = 4  # unsearched cells searched per undecided column (rule fixed before any C/D result)


def column_status(r, c):
    """Return (status, ne, unsearched) for a column: 'numeric' | 'entity' | 'nonentity' | 'undecided'."""
    ne = [(row[c] or "").strip() for row in r.rows if c < len(row) and (row[c] or "").strip()]
    if not ne or sum(bool(NUM.match(x)) for x in ne) / len(ne) >= 0.5:
        return "numeric", ne, []
    unc = [x for x in ne if candidate_source(x) == "none"]
    withc = sum(1 for x in ne if candidate_source(x) != "none" and candidates(x))
    if withc / len(ne) >= 0.5:
        return "entity", ne, unc
    if (withc + len(unc)) / len(ne) < 0.5:
        return "nonentity", ne, unc
    return "undecided", ne, unc


def entity_columns_pred(r) -> list[int]:
    """Gold-free rule: fewer than 50% numeric-looking cells and at least 50% of non-empty cells with
    >= 1 search candidate. Cells never searched (the annotation-warmed cache covered gold columns)
    are NOT treated as candidate-less: for a column whose decision depends on them, the first
    SAMPLE_K of them (row order) are searched and their hit rate is extrapolated to the rest."""
    cols = []
    for c in range(len(r.headers)):
        st, ne, unc = column_status(r, c)
        if st == "entity":
            cols.append(c)
        elif st == "undecided":
            searched = [x for x in ne if candidate_source(x) != "none"]
            withc = sum(1 for x in searched if candidates(x))
            samp = [x for x in dict.fromkeys(unc)][:SAMPLE_K]
            samp_done = [x for x in samp if candidate_source(x) != "none"]
            if not samp_done:
                continue  # not yet estimable: treated as non-entity until the sample is fetched
            h = sum(1 for x in samp_done if candidates(x)) / len(samp_done)
            still = sum(1 for x in ne if candidate_source(x) == "none")
            if (withc + h * still) / len(ne) >= 0.5:
                cols.append(c)
    return cols


def step_link(recs):
    out = {}
    for r in recs:
        ec = entity_columns_pred(r)
        cea = {}
        for c in ec:
            for k, row in enumerate(r.rows):
                x = (row[c] or "").strip() if c < len(row) else ""
                if x:
                    cs = candidates(x)
                    if cs:
                        cea[f"{k},{c}"] = cs[0]
        out[r.table_id] = {"entity_columns": ec, "cea": cea}
    LINKS.write_text(json.dumps(out))
    ents = {e for v in out.values() for e in v["cea"].values()}
    print(f"[link] tables {len(out)}, entity columns {sum(len(v['entity_columns']) for v in out.values())},"
          f" linked cells {sum(len(v['cea']) for v in out.values())}, distinct entities {len(ents)}")


# ----------------------------------------------------------------------------- facts
def _parse_full(entity):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from warm_full_entities import parse  # same compact format as the annotation-warmed full cache
    return parse(entity)


_kg = None


def _trim(entity):
    global _kg
    if _kg is None:
        from flint.data.kg import CachedWikidataKG
        _kg = CachedWikidataKG(offline=True)
    return _kg._trim(entity)


def _store(qid, ent, fetched_at):
    if ent is None or "missing" in ent:
        rec = {"missing_at_fetch": True, "qid": qid, "fetched_at": fetched_at}
        (TRIM / f"{qid}.json").write_text(json.dumps(rec))
        (FULL / f"{qid}.json").write_text(json.dumps(rec))
        return "missing"
    # Wikidata moved many English labels to the language-neutral "mul" code; the annotation-warmed
    # trim reads only "en" and falls back to the QID. Here: en, else mul (recorded difference).
    labs = ent.get("labels") or {}
    if isinstance(labs, dict) and "en" not in labs and "mul" in labs:
        labs["en"] = labs["mul"]
    als = ent.get("aliases") or {}
    if isinstance(als, dict) and "mul" in als:
        als["en"] = list(als.get("en", [])) + list(als["mul"])
    tr = _trim(ent)
    tr["rev_id"], tr["fetched_at"] = ent.get("lastrevid"), fetched_at
    (TRIM / f"{qid}.json").write_text(json.dumps(tr))
    full = _parse_full(ent)
    full["rev_id"], full["fetched_at"] = tr["rev_id"], fetched_at
    (FULL / f"{qid}.json").write_text(json.dumps(full))
    return "ok"


def fetch_batch(qids):
    """wbgetentities for up to 50 ids: current revision; lastrevid stored for reproducibility.
    Redirected ids are stored under the requested id with the target's content."""
    from collections import Counter
    st = Counter()
    try:
        d = _get({"action": "wbgetentities", "ids": "|".join(qids), "props": "info|claims|labels|aliases",
                  "languages": "en|mul", "format": "json"})
    except RuntimeError:
        st["error"] += len(qids)
        return st
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ents = d.get("entities", {})
    redirect = {}
    for q, e in ents.items():
        if isinstance(e, dict) and e.get("redirects"):
            redirect[e["redirects"]["from"]] = q
    for q in qids:
        e = ents.get(q) or ents.get(redirect.get(q, ""), None)
        if e is None:
            for k, v in ents.items():
                if isinstance(v, dict) and v.get("redirects", {}).get("from") == q:
                    e = v
        st[_store(q, e, now)] += 1
    return st


def _fetch_all(qids, label):
    from collections import Counter
    todo = [q for q in sorted(set(qids)) if q.startswith("Q") and not (TRIM / f"{q}.json").exists()]
    print(f"[{label}] {len(set(qids))} ids, {len(todo)} to fetch", flush=True)
    st = Counter()
    t0 = time.time()
    for n, b in enumerate(range(0, len(todo), 50), 1):
        st.update(fetch_batch(todo[b:b + 50]))
        if n % 20 == 0:
            print(f"  {b+50}/{len(todo)} {dict(st)} {time.time()-t0:.0f}s", flush=True)
    print(f"[{label}] done {dict(st)}", flush=True)


def _has_hist(q):
    return (cache_dir() / "wikidata" / f"{q}.json").exists()


def step_facts(which="missing"):
    """which='missing': predicted entities (and their P31 types) with no annotation-warmed record;
    which='full': every remaining predicted entity (full records with qualifiers/aliases for the
    recovery generator)."""
    links = json.loads(LINKS.read_text())
    ents = sorted({e for v in links.values() for e in v["cea"].values()})
    if which == "missing":
        _fetch_all([e for e in ents if not _has_hist(e)], "facts/missing-entities")
        types = set()
        for e in ents:
            fp = TRIM / f"{e}.json"
            fp = fp if fp.exists() else cache_dir() / "wikidata" / f"{e}.json"
            if fp.exists():
                types.update(json.loads(fp.read_text()).get("P31", []))
        _fetch_all([t for t in types if not _has_hist(t)], "facts/missing-types")
    else:
        _fetch_all(ents, "facts/full-all-entities")


def step_labels():
    """Offline label lexicon (no network): labels returned by wbsearchentities for the 250WT cell
    mentions (both candidate caches, all entries) plus labels of fetched records.
    Used only for label matching of statement objects. No gold annotation is read."""
    from flint.data.loaders import load_dataset
    lex = {}
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    ms = {_norm(x) for r in recs for row in r.rows for x in row if (x or "").strip()}
    for m in ms:
        for base in (cache_dir() / "candidates", CAND_NEW):
            fp = _cand_file(base, m)
            if fp.exists():
                for c in json.loads(fp.read_text()):
                    if c.get("label"):
                        lex.setdefault(c["id"], c["label"])
    for fp in TRIM.glob("*.json"):
        d = json.loads(fp.read_text())
        if d.get("label") and not str(d["label"]).startswith("Q"):
            lex[fp.stem] = d["label"]
    # labels of the annotation-warmed records that the prediction policy serves (predicted entities only)
    if LINKS.exists():
        for e in {e for v in json.loads(LINKS.read_text()).values() for e in v["cea"].values()}:
            fp = cache_dir() / "wikidata" / f"{e}.json"
            if e not in lex and fp.exists():
                lb = json.loads(fp.read_text()).get("label")
                if lb and not str(lb).startswith("Q"):
                    lex[e] = lb
    with open(LABELS, "w") as f:
        f.write(json.dumps(lex) + "\n")
    print(f"[labels] lexicon size {len(lex)}", flush=True)


def step_warm_policy():
    """2026 records of the annotation-warmed QID set (ablation of the cache policy on one snapshot)."""
    global TRIM, FULL
    qids = json.load(open(Path(__file__).resolve().parents[2] / "experiments/cpa/warm_policy_qids.json"))
    have = {p.stem for p in (OUT / "records").glob("*.json")}
    TRIM, FULL = OUT / "warm_policy_records", OUT / "warm_policy_records_full"
    TRIM.mkdir(parents=True, exist_ok=True); FULL.mkdir(parents=True, exist_ok=True)
    _fetch_all([q for q in qids if q not in have], "warm_policy")


def step_tfood():
    """Records of the tFood gold entities (Test split) and of their P31 types."""
    global TRIM, FULL
    from flint.data.loaders import load_dataset
    TRIM, FULL = cache_dir() / "tfood/records", cache_dir() / "tfood/records_full"
    TRIM.mkdir(parents=True, exist_ok=True); FULL.mkdir(parents=True, exist_ok=True)
    ents = sorted({e for r in load_dataset("tfood") for e in r.gold_cea.values()})
    _fetch_all(ents, "tfood/entities")
    types = set()
    for e in ents:
        fp = TRIM / f"{e}.json"
        if fp.exists():
            types.update(json.loads(fp.read_text()).get("P31", []))
    _fetch_all(sorted(types), "tfood/types")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cand_sample", "cand_entity", "link", "facts_missing", "facts_full", "labels",
                                     "warm_policy", "tfood"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from flint.data.loaders import load_dataset
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]  # table set only; gold not read
    if a.step == "cand_sample":
        step_candidates(recs, "sample", a.limit)
    elif a.step == "cand_entity":
        step_candidates(recs, "entity", a.limit)
    elif a.step == "link":
        step_link(recs)
    elif a.step == "facts_missing":
        step_facts("missing")
    elif a.step == "facts_full":
        step_facts("full")
    elif a.step == "warm_policy":
        step_warm_policy()
    elif a.step == "tfood":
        step_tfood()
    else:
        step_labels()


if __name__ == "__main__":
    main()
