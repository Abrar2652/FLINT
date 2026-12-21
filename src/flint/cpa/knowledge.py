"""Offline Wikidata fact sources for CPA candidate generation.

Two cache policies decide WHICH entities have a fact record:

  prediction  (default) records for exactly the entities the linker predicted, plus their P31
              types, built by scripts/cpa/build_prediction_cache.py. Nothing in that build reads a
              gold annotation. Label matching uses a lexicon made from entity-search results of the
              table's own mentions and from the served records.
  warm        the entity cache warmed by scripts/prewarm_cache.py from the benchmark's gold CEA
              entities and gold CTA types. Under predicted links this leaks annotation: a predicted
              entity has facts only if it also appears in the gold. It is kept as an ablation and
              is the right cache for the gold-entity setting.

`PredictionCacheKG(mode=...)` serves the prediction policy in three record modes:
  reuse        record fetched at cache-build time if one exists, otherwise the record of the earlier
               warm-cache fetch for the same QID (default; byte-identical to that fetch)
  fresh        only records fetched at cache-build time (one snapshot; every record stores lastrevid)
  warm_policy  the warm policy's QID set, with content from the cache-build snapshot (snapshot control)
`has_record()` separates "no record available" from "record present, no matching statement".
"""
from __future__ import annotations

import json

from flint.data.kg import CachedWikidataKG
from flint.utils.paths import cache_dir


def prediction_dir():
    return cache_dir() / "prediction"


def _read(fp):
    if not fp.exists():
        return None
    d = json.loads(fp.read_text())
    return None if d.get("missing_at_fetch") else d


class PredictionCacheKG:
    def __init__(self, mode: str = "reuse"):
        if mode not in ("reuse", "fresh", "warm_policy"):
            raise ValueError(mode)
        base = prediction_dir()
        self.mode = mode
        self.records = base / "records"
        self.warm = cache_dir() / "wikidata"
        self._m: dict = {}
        if mode == "warm_policy":
            self.policy_records = base / "warm_policy_records"
            self.allowed = {p.stem for p in self.warm.glob("*.json")}
            self.labels = None
            return
        links = json.loads((base / "links.json").read_text())
        self.allowed = {e for v in links.values() for e in v["cea"].values()}
        types = set()
        for e in self.allowed:
            r = self._load(e)
            if r:
                types.update(r.get("P31", []))
        self.allowed |= types
        self.labels: dict | None = {}
        lf = base / "labels.jsonl"
        if lf.exists():
            for line in lf.read_text().splitlines():
                self.labels.update(json.loads(line))

    def _load(self, q):
        if self.mode == "warm_policy":
            for base in (self.policy_records, self.records):
                fp = base / f"{q}.json"
                if fp.exists():
                    return _read(fp)
            return None
        fp = self.records / f"{q}.json"
        if fp.exists():
            return _read(fp)
        if self.mode == "reuse":
            fp = self.warm / f"{q}.json"
            if fp.exists():
                return json.loads(fp.read_text())
        return None

    def _rec(self, q):
        if q not in self._m:
            self._m[q] = self._load(q) if q in self.allowed else None
        return self._m[q]

    def has_record(self, q):
        return self._rec(q) is not None

    def instance_of(self, q):
        r = self._rec(q)
        return list(r.get("P31", [])) if r else []

    def statements(self, q):
        r = self._rec(q)
        return [(p, o) for p, o in r.get("statements", [])] if r else []

    def literal_statements(self, q):
        r = self._rec(q)
        return [(p, v, k) for p, v, k in r.get("literals", [])] if r else []

    def label(self, q):
        if self.labels is None:
            r = self._rec(q)
            return (r.get("label") if r else None) or q
        return self.labels.get(q) or q


class WarmCacheKG(CachedWikidataKG):
    """The annotation-warmed offline entity cache, with an explicit has_record()."""

    def has_record(self, q):
        return (self.cache_path / f"{q}.json").exists()


class RecordDirKG:
    """Fact source over one directory of trimmed records (used for tFood); labels from records."""

    def __init__(self, directory):
        self.dir = directory
        self._m = {}

    def _rec(self, q):
        if q not in self._m:
            self._m[q] = _read(self.dir / f"{q}.json")
        return self._m[q]

    def has_record(self, q):
        return self._rec(q) is not None

    def instance_of(self, q):
        r = self._rec(q)
        return list(r.get("P31", [])) if r else []

    def statements(self, q):
        r = self._rec(q)
        return [(p, o) for p, o in r.get("statements", [])] if r else []

    def literal_statements(self, q):
        r = self._rec(q)
        return [(p, v, k) for p, v, k in r.get("literals", [])] if r else []

    def label(self, q):
        r = self._rec(q)
        return (r.get("label") if r else None) or q


def full_record_reader(directory):
    """Reader for full records (qualifier statements, aliases) used by the recovery generator."""
    memo = {}

    def f(q):
        if q not in memo:
            rec = None
            fp = directory / f"{q}.json"
            if fp.exists():
                try:
                    rec = _read(fp)
                except Exception:  # noqa: BLE001
                    rec = None
            memo[q] = rec
        return memo[q]
    return f


def full_records(policy: str):
    return full_record_reader(cache_dir() / ("wikidata_full" if policy == "warm" else "prediction/records_full"))
