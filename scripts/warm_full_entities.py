"""Re-fetch FULL entity JSON (statements WITH qualifiers, aliases) for 250WT gold-CPA
entities, to enable qualifier mining + alias-based object resolution in CPA candidate
generation. Writes compact rich records to data/cache/wikidata_full/<qid>.json:

  {"label": str, "aliases": [str],
   "main_ent":  [[prop, obj_qid], ...],           # entity-valued main statements
   "qual_ent":  [[qual_prop, qual_val_qid], ...],  # entity-valued qualifiers (the new lever)
   "lit":       [[prop, value_str, kind], ...]}    # literal-valued main statements

Resumable (skips cached), polite (bounded workers, backoff), proper User-Agent.
Usage: PYTHONPATH=src python3 scripts/warm_full_entities.py
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from flint.data.loaders import load_dataset
from flint.utils.paths import cache_dir

OUT = cache_dir() / "wikidata_full"
OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "flint/1.0 (research; semantic table interpretation)"}
URL = "https://www.wikidata.org/wiki/Special:EntityData/{}.json"


def _val(snak):
    if snak.get("snaktype") != "value":
        return None, None
    dv = snak.get("datavalue", {})
    t, v = dv.get("type"), dv.get("value")
    if t == "wikibase-entityid":
        return "ent", v.get("id")
    if t == "time":
        return "time", v.get("time", "")
    if t == "quantity":
        return "quantity", v.get("amount", "")
    if t == "monolingualtext":
        return "string", (v or {}).get("text", "")
    if t == "string":
        return "string", v
    return None, None


def parse(entity):
    lab = entity.get("labels", {}).get("en", {}).get("value", entity.get("id", ""))
    aliases = [a.get("value", "") for a in entity.get("aliases", {}).get("en", [])]
    main_ent, qual_ent, lit = [], [], []
    for prop, stmts in entity.get("claims", {}).items():
        for st in stmts:
            k, v = _val(st.get("mainsnak", {}))
            if k == "ent":
                main_ent.append([prop, v])
            elif k in ("time", "quantity", "string") and v:
                lit.append([prop, str(v), k])
            for qp, qsnaks in (st.get("qualifiers") or {}).items():
                for qs in qsnaks:
                    qk, qv = _val(qs)
                    if qk == "ent":
                        qual_ent.append([qp, qv])
    return {"label": lab, "aliases": aliases, "main_ent": main_ent,
            "qual_ent": qual_ent, "lit": lit}


def fetch(qid: str) -> bool:
    fp = OUT / f"{qid}.json"
    if fp.exists():
        return False
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL.format(qid), headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                j = json.loads(r.read())
            ents = j.get("entities", {})
            ent = ents.get(qid) or next(iter(ents.values()), None)
            fp.write_text(json.dumps(parse(ent) if ent else
                                     {"label": qid, "aliases": [], "main_ent": [],
                                      "qual_ent": [], "lit": []}))
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                fp.write_text(json.dumps({"label": qid, "aliases": [], "main_ent": [],
                                          "qual_ent": [], "lit": []}))
                return True
            time.sleep(min(2 ** attempt, 12))
        except Exception:  # noqa: BLE001
            time.sleep(min(2 ** attempt, 12))
    return False


def main():
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    ents = set()
    for r in recs:
        for (i, j), _ in r.gold_cpa.items():
            for row in range(len(r.rows)):
                for c in (i, j):
                    e = r.gold_cea.get((row, c))
                    if e:
                        ents.add(e)
    ents = sorted(ents)
    todo = [e for e in ents if not (OUT / f"{e}.json").exists()]
    print(f"250WT gold-CPA entities: {len(ents)}, to fetch: {len(todo)}", flush=True)
    t0, done = time.time(), 0
    CHUNK = 500
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i in range(0, len(todo), CHUNK):
            list(ex.map(fetch, todo[i:i + CHUNK]))
            done += len(todo[i:i + CHUNK])
            el = time.time() - t0
            print(f"  {done}/{len(todo)}  {done/el:.1f}/s  eta={((len(todo)-done)/max(done/el,1e-9))/60:.0f}min",
                  flush=True)
    print(f"DONE {len(todo)} fetched in {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
