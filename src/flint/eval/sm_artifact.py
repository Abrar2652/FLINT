"""Parse the GRAMS+ released artifact (binh-vu/iswc24-gp, overall-performance/*250wt/data.h5).

The artifact stores, per table, primitive scores (cpa-p/r/f, cta-p/r/f) and HTML renderings of
the gold semantic models (`gold-sm`) and the predicted semantic model (`pred-sm`). No TP/FP/FN
counts are stored. This module parses the renderings into node/edge lists so that

  (1) the column-pair CPA relations can be extracted with the SAME rule FLINT's 250WT loader
      applies to gold (class->class / class->column edges, one level of wikibase:Statement
      reification resolved, relation = qualifier property or else statement property), and
  (2) the artifact's own per-table sm-metric scores can be re-computed with sm.evaluation.cpa
      as a check on the parser.

Nothing here reads FLINT outputs. The artifact (github.com/binh-vu/iswc24-gp, commit 5847e92) is
expected at data/external/iswc24-gp (or the directory in FLINT_GRAMS_ARTIFACT); its data.h5 files are
zipped inside the repository and must be unpacked first (download_data.sh does both).
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import os

from flint.utils.paths import repo_root

ART = Path(os.environ.get("FLINT_GRAMS_ARTIFACT", repo_root() / "data/external/iswc24-gp")) / "experiments/overall-performance"
SYSTEMS = {"GRAMS+": "our250wt", "MTab": "mtab250wt", "DAGOBAH": "dagobah250wt"}
STATEMENT = "wikibase:Statement"

_LINE = re.compile(r"^\s*(?:\d+|--)\.\t(?P<body>.*)$", re.S)
_NODE = re.compile(r"\[(?P<nid>\d+)\]\s(?P<text>.*)$", re.S)
_EDGE = re.compile(r"─\[(?P<eid>\d+):\s(?P<label>.*?)\]→")
_COL = re.compile(r"\(column (\d+)\)\s*$")
_QID = re.compile(r"\((Q\d+)\)\s*$")
_PID = re.compile(r"\((P\d+)\)\s*$")


@dataclass
class Node:
    nid: int
    kind: str            # class | statement | data | literal
    qid: str | None = None
    col: int | None = None
    text: str = ""


@dataclass
class ParsedSM:
    nodes: dict = field(default_factory=dict)   # nid -> Node
    edges: dict = field(default_factory=dict)   # eid -> (src nid, label, prop or 'rdfs:label', tgt nid)


def _strip(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def parse_rendering(raw: str) -> list[ParsedSM]:
    """One rendering string may hold one semantic model (pred) or a 'Semantic Model k:' block."""
    blocks = re.split(r"<b>Semantic Model \d+:</b>", raw)
    out = []
    for blk in blocks:
        if "<pre>" not in blk and "\t" not in blk:
            continue
        sm = ParsedSM()
        stack: list[int] = []  # node id at each depth
        # multi-line column headers continue on lines without the "NN.\t" prefix: re-join them
        joined: list[str] = []
        for line in blk.split("\n"):
            if _LINE.match(line) or not joined:
                joined.append(line)
            else:
                joined[-1] += "\n" + line
        for line in joined:
            m = _LINE.match(line)
            if not m:
                continue
            body = m.group("body")
            # node colour: the LAST background span on the line is the node span
            colours = re.findall(r"background: (#[0-9a-f]+)", body)
            txt = _strip(body)
            # depth: count tree units before the branch marker
            if "├── " in txt:
                prefix = txt.split("├── ")[0]
                depth = len(prefix) // 4 + 1
                rest = txt.split("├── ", 1)[1]
            else:
                depth = 0
                rest = txt
            em = _EDGE.search(rest)
            nm = _NODE.search(rest[em.end():] if em else rest)
            if not nm:
                raise ValueError(f"unparsed line: {txt!r}")
            nid = int(nm.group("nid"))
            ntext = re.sub(r"\s*\(visited at \d+\)\s*$", "", nm.group("text").strip())
            colour = colours[-1] if colours else ""
            if ntext == STATEMENT:
                kind = "statement"
            elif _COL.search(ntext) and colour == "#ffe58f":
                kind = "data"
            elif colour in ("#d3adf7", "#c6e5ff"):
                kind = "literal"
            else:
                kind = "class"
            node = Node(nid=nid, kind=kind, text=ntext)
            if kind == "data":
                node.col = int(_COL.search(ntext).group(1))
            q = _QID.search(ntext)
            if q and kind in ("class", "literal"):
                node.qid = q.group(1)
            sm.nodes.setdefault(nid, node)
            stack = stack[:depth] + [nid]
            if em:
                if depth == 0:
                    raise ValueError(f"edge at depth 0: {txt!r}")
                label = em.group("label")
                prop = "rdfs:label" if label == "rdfs:label" else (_PID.search(label).group(1)
                                                                  if _PID.search(label) else label)
                sm.edges[int(em.group("eid"))] = (stack[depth - 1], label, prop, nid)
        out.append(sm)
    return out


def column_pairs(sm: ParsedSM) -> dict[tuple[int, int], str]:
    """FLINT loader rule (src/flint/data/loaders.py::_load_250wt) applied to a parsed SM."""
    col_of_class = {}
    for s, _, p, t in sm.edges.values():
        if p == "rdfs:label" and sm.nodes[t].kind == "data":
            col_of_class[s] = sm.nodes[t].col
    col_of_data = {n.nid: n.col for n in sm.nodes.values() if n.kind == "data"}

    def col_of(nid):
        return col_of_class.get(nid, col_of_data.get(nid))

    out: dict[tuple[int, int], str] = {}
    for s, _, p, t in sorted(sm.edges.values(), key=lambda e: (e[0], e[3])):
        if s not in col_of_class or p == "rdfs:label":
            continue
        sc = col_of_class[s]
        if sm.nodes[t].kind == "statement":
            for s2, _, p2, t2 in sm.edges.values():
                if s2 != t or p2 == "rdfs:label":
                    continue
                oc = col_of(t2)
                if oc is None or oc == sc:
                    continue
                out[(sc, oc)] = p2 if p2.startswith("P") else p
        else:
            oc = col_of(t)
            if p.startswith("P") and oc is not None and oc != sc:
                out[(sc, oc)] = p
    return out


def to_sm(parsed: ParsedSM):
    """Build an sm.outputs.SemanticModel (for sm.evaluation.cpa) from a parsed rendering."""
    from sm.outputs import ClassNode, DataNode, Edge, LiteralNode, SemanticModel
    from sm.outputs.semantic_model import LiteralNodeDataType
    WD = "http://www.wikidata.org/entity/"
    WDP = "http://www.wikidata.org/prop/"
    g = SemanticModel()
    idmap = {}
    for nid, n in sorted(parsed.nodes.items()):
        if n.kind == "data":
            node = DataNode(col_index=n.col, label=n.text)
        elif n.kind == "statement":
            node = ClassNode(abs_uri="http://wikiba.se/ontology#Statement", rel_uri=STATEMENT)
        elif n.kind == "literal":
            node = LiteralNode(value=WD + (n.qid or n.text), datatype=LiteralNodeDataType.Entity)
        else:
            node = ClassNode(abs_uri=WD + (n.qid or n.text), rel_uri="wd:" + (n.qid or n.text))
        idmap[nid] = g.add_node(node)
    RDFS = "http://www.w3.org/2000/01/rdf-schema#label"
    for eid, (s, _, p, t) in sorted(parsed.edges.items()):
        if p == "rdfs:label":
            g.add_edge(Edge(source=idmap[s], target=idmap[t], abs_uri=RDFS, rel_uri="rdfs:label"))
        else:
            g.add_edge(Edge(source=idmap[s], target=idmap[t], abs_uri=WDP + p, rel_uri="p:" + p))
    return g, RDFS


def load_system(system: str):
    """Yield (artifact_index, key, primitive dict, gold renderings, pred rendering)."""
    import h5py
    with h5py.File(ART / SYSTEMS[system] / "data.h5", "r") as h:
        ind = h["individual"]
        for idx, k in enumerate(sorted(ind.keys())):
            prim = {kk: float(ind[k]["primitive"][kk][()]) for kk in ind[k]["primitive"].keys()}
            c = ind[k]["complex"]
            gold = json.loads(c["gold-sm"][()])
            pred = json.loads(c["pred-sm"][()])
            yield idx, k, prim, gold, pred
