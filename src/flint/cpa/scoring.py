"""Set-based CPA scoring and paired table resampling.

Conventions used everywhere in `flint.cpa`:
  * A CPA prediction or gold item is an exact tuple (table_id, subject_col, object_col, property).
  * The gold denominator is every gold tuple of every evaluated table (591 on 250WT), whether or
    not the column pair has candidates.
  * Pooled micro-F1 = 2TP / (2TP + FP + FN), with counts pooled over tables (and seeds).
  * Mean per-table F1 uses per-table P = TP/(TP+FP) (0 without predictions), R = TP/(TP+FN)
    (0 without gold) and F1 = 0 when P + R = 0. Pooled F1 is never derived from macro P and R.
  * Tables are the resampling unit; seeds are resampled jointly with the table IDs.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def p(self):
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def r(self):
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self):
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else 0.0

    def __add__(self, o):
        return Counts(self.tp + o.tp, self.fp + o.fp, self.fn + o.fn)


def gold_set(gold_by_table: dict) -> set:
    """{table_id: {(i, j): property}} -> set of (table_id, i, j, property)."""
    return {(t, i, j, p) for t, d in gold_by_table.items() for (i, j), p in d.items()}


def per_table_counts(pred: set, gold: set, tables) -> dict:
    """pred/gold: sets of (tid, i, j, p). Returns tid -> Counts over the given tables."""
    out = {t: Counts() for t in tables}
    for t in pred & gold:
        if t[0] in out:
            out[t[0]].tp += 1
    for t in pred - gold:
        if t[0] in out:
            out[t[0]].fp += 1
    for t in gold - pred:
        if t[0] in out:
            out[t[0]].fn += 1
    return out


def summarize(pt: dict) -> dict:
    tot = Counts()
    for c in pt.values():
        tot = tot + c
    n = len(pt) or 1
    return dict(tp=tot.tp, fp=tot.fp, fn=tot.fn, P=tot.p, R=tot.r, micro_f1=tot.f1,
                macro_p=sum(c.p for c in pt.values()) / n, macro_r=sum(c.r for c in pt.values()) / n,
                mean_table_f1=sum(c.f1 for c in pt.values()) / n, n_tables=len(pt))


def _stat(pts, sample, stat):
    if stat == "micro_seedavg":
        vals = []
        for pt in pts:
            tp = fp = fn = 0
            for t in sample:
                c = pt[t]
                tp += c.tp; fp += c.fp; fn += c.fn
            d = 2 * tp + fp + fn
            vals.append(2 * tp / d if d else 0.0)
        return sum(vals) / len(vals)
    if stat == "micro":
        tp = fp = fn = 0
        for pt in pts:
            for t in sample:
                c = pt[t]
                tp += c.tp; fp += c.fp; fn += c.fn
        d = 2 * tp + fp + fn
        return 2 * tp / d if d else 0.0
    vals = [pt[t].f1 for pt in pts for t in sample]
    return sum(vals) / len(vals)


def paired_bootstrap(pt_a_by_seed: list, pt_b_by_seed: list, tables, stat="micro_seedavg", B=10000, seed=0):
    """Paired table bootstrap of stat(A) - stat(B). pt_*_by_seed: list over seeds of {tid: Counts}.
    Table IDs are resampled once per replicate (with replacement, repeats kept) and applied jointly
    to all seeds and both methods. stat='micro_seedavg' (default): pooled micro-F1 recomputed from
    counts per seed, averaged over seeds; 'micro': counts pooled over tables and seeds; 'mean_f1':
    per-table F1 averaged over resampled tables and seeds. Percentile interval (2.5, 97.5);
    conditional on the fitted runs.
    Returns (point, lo95, hi95, fraction of replicates > 0)."""
    tables = sorted(tables)
    rng = random.Random(seed)
    point = _stat(pt_a_by_seed, tables, stat) - _stat(pt_b_by_seed, tables, stat)
    diffs = []
    for _ in range(B):
        s = [tables[rng.randrange(len(tables))] for _ in tables]
        diffs.append(_stat(pt_a_by_seed, s, stat) - _stat(pt_b_by_seed, s, stat))
    diffs.sort()
    lo, hi = diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]
    return point, lo, hi, sum(d > 0 for d in diffs) / B


def sign_test(diffs):
    """Two-sided exact sign test over non-zero per-table differences: (wins, losses, p)."""
    w = sum(d > 0 for d in diffs)
    l = sum(d < 0 for d in diffs)
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return w, l, min(1.0, p)
