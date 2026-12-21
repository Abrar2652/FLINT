"""CPA candidate generation over linked subject cells.

For every subject column i (a column the linker treats as an entity column) and every other
column j of a table, the candidate properties of the ordered pair (i, j) are the properties of
statements of the linked subject entities whose value matches row-wise:

  enriched generator  entity value equals the linked object cell (QID match), or the value's label
                      matches the object cell text (label match); literal values (quantities,
                      dates, strings) match the object cell under light normalization
  recovery generator  adds qualifier statements, month-name dates and ordinals, and alias
                      resolution of entity values; all deterministic and label-free

Matchers (cumulative ladder used in the generator analysis): qid, literal (G0); + label (G1 =
enriched); + qualifier (G2); + rich_literal (G3); + alias (G4 = recovery).

Each pair keeps per-property support counts (entity, literal), presence counts and header text;
`gold` is attached for training and evaluation only and is never read by the generator.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
_MONTHS = {m: k for k, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                       "august", "september", "october", "november", "december"], 1)}


def literal_match(cell, val, kind):
    cell = (cell or "").strip()
    if not cell or not val:
        return False
    if kind == "quantity":
        cm = _NUM.findall(cell.replace(",", "")); vm = _NUM.findall(str(val).replace(",", ""))
        if not cm or not vm:
            return False
        try:
            a, b = float(cm[0]), float(vm[0])
        except ValueError:
            return False
        return a == b or abs(a - b) / max(abs(a), abs(b), 1e-9) < 0.02
    if kind == "time":
        cy, vy = re.findall(r"\d{4}", cell), re.findall(r"\d{4}", str(val))
        return bool(cy and vy and cy[0] == vy[0])
    c = re.sub(r"\s+", " ", cell.lower()); v = re.sub(r"\s+", " ", str(val).strip().lower())
    return c == v or (len(c) >= 3 and (c in v or v in c))


def label_match(kg, obj, cell):
    if not obj.startswith("Q"):
        return False
    try:
        lb = kg.label(obj)
    except Exception:  # noqa: BLE001
        return False
    if not lb or lb == obj:
        return False
    c = re.sub(r"\s+", " ", cell.strip().lower()); v = re.sub(r"\s+", " ", lb.lower())
    return c == v or (len(c) >= 3 and (c in v or v in c))


def rich_literal_match(cell, val, kind):
    c = (cell or "").strip().lower()
    v = (str(val) or "").strip().lower()
    if not c or not v:
        return False
    if kind == "time":
        return any(mn in c and f"-{mi:02d}-" in v for mn, mi in _MONTHS.items())
    if kind == "string":
        return re.sub(r"\b(\d+)(st|nd|rd|th)\b", r"\1", c) == v
    return False


def majority_type(kg, r, col, cea):
    c = Counter()
    for row in range(len(r.rows)):
        e = cea.get((r.table_id, row, col))
        if e:
            for t in kg.instance_of(e):
                c[t] += 1
    return c.most_common(1)[0][0] if c else None


ENRICHED = frozenset({"qid", "literal", "label"})
RECOVERY = frozenset(ENRICHED | {"qualifier", "rich_literal", "alias"})
GENERATORS = {
    "G0": frozenset({"qid", "literal"}),
    "G1": ENRICHED,
    "G2": frozenset(ENRICHED | {"qualifier"}),
    "G3": frozenset(ENRICHED | {"qualifier", "rich_literal"}),
    "G4": RECOVERY,
    "enriched": ENRICHED,
    "recovery": RECOVERY,
    # leave-one-matcher-out variants of the recovery generator
    "recovery-label": frozenset(RECOVERY - {"label"}),
    "recovery-qualifier": frozenset(RECOVERY - {"qualifier"}),
    "recovery-rich_literal": frozenset(RECOVERY - {"rich_literal"}),
    "recovery-alias": frozenset(RECOVERY - {"alias"}),
}


def build_pairs(recs, kg, cea, subjcols, recover=False, full_rec=None, provenance=False, matchers=None,
                max_rows=None):
    """recs: table records; kg: fact source; cea: {(tid, row, col): QID} links; subjcols:
    {tid: [subject column candidates]}; recover: use all recovery matchers (needs full_rec);
    matchers: explicit set of matchers (overrides recover); max_rows: only read the first rows
    (coverage audit). With provenance=True each pair also records which matcher produced each
    candidate."""
    M = set(matchers) if matchers is not None else set(RECOVERY if recover else ENRICHED)
    use_full = bool(M & {"qualifier", "alias"})
    pairs = []
    for r in recs:
        ncol = len(r.headers)
        coltype = {c: majority_type(kg, r, c, cea) for c in range(ncol)}
        for i in subjcols[r.table_id]:
            nrow = len(r.rows) if max_rows is None else min(len(r.rows), max_rows)
            n_subj = sum(1 for row in range(nrow) if cea.get((r.table_id, row, i)))
            if n_subj == 0:
                continue
            for j in range(ncol):
                if j == i:
                    continue
                ent_c, lit_c, presence = Counter(), Counter(), Counter()
                src = defaultdict(set)
                for row in range(nrow):
                    e = cea.get((r.table_id, row, i))
                    if not e:
                        continue
                    seen = set()
                    o = cea.get((r.table_id, row, j))
                    cell = r.rows[row][j] if j < len(r.rows[row]) else ""
                    for p, obj in kg.statements(e):
                        seen.add(p)
                        if o and obj == o:
                            if "qid" in M:
                                ent_c[p] += 1; src[p].add("qid")
                        elif "label" in M and cell.strip() and label_match(kg, obj, cell):
                            ent_c[p] += 1; src[p].add("label")
                    for p, val, kind in kg.literal_statements(e):
                        seen.add(p)
                        if "literal" in M and literal_match(cell, val, kind):
                            lit_c[p] += 1; src[p].add("literal")
                        elif "rich_literal" in M and rich_literal_match(cell, val, kind):
                            lit_c[p] += 1; src[p].add("rich_literal")
                    if use_full:
                        fr = full_rec(e)
                        if fr:
                            if "qualifier" in M:
                                for qp, qv in fr.get("qual_ent", ()):
                                    seen.add(qp)
                                    if o and qv == o:
                                        ent_c[qp] += 1; src[qp].add("qualifier")
                            oa = full_rec(o) if (o and "alias" in M) else None
                            if oa:
                                oalias = {a.lower() for a in oa.get("aliases", ())} | {(oa.get("label") or "").lower()}
                                for p, obj in kg.statements(e):
                                    if o and obj != o and ent_c.get(p, 0) == 0:
                                        lb = (kg.label(obj) or "").lower()
                                        if lb and lb in oalias:
                                            ent_c[p] += 1; src[p].add("alias")
                    for p in seen:
                        presence[p] += 1
                cands = set(ent_c) | set(lit_c)
                if not cands:
                    continue
                d = dict(tid=r.table_id, i=i, j=j, n_subj=n_subj, nrows=len(r.rows), ent_c=ent_c,
                         lit_c=lit_c, presence=presence, cands=sorted(cands), obj_is_entity=False,
                         hdr_obj=r.headers[j] if j < len(r.headers) else "",
                         hdr_subj=r.headers[i] if i < len(r.headers) else "",
                         subj_type=coltype.get(i), obj_type=coltype.get(j), gold=r.gold_cpa.get((i, j)))
                if provenance:
                    d["src"] = {p: sorted(v) for p, v in src.items()}
                pairs.append(d)
    return pairs
