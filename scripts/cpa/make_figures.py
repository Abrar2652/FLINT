"""Figures: the method overview and the CPA error ledger (PNG and PDF in figures/).

Usage: python scripts/cpa/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
WARM = {"crimson": "#A4243B", "amber": "#D8973C", "plum": "#6B2D5C", "sand": "#F3E3C3", "rose": "#F2C6C2",
        "ink": "#2B2B2B", "slate": "#5C6B73", "light": "#EFEAE4", "gold": "#BD632F"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.5,
                     "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def method():
    fig, ax = plt.subplots(figsize=(13.6, 3.4))
    ax.set_xlim(0, 13.6); ax.set_ylim(0, 3.4); ax.axis("off")

    def box(x, y, w, h, title, body, fc, tc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=WARM["ink"], lw=1.4))
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=11, weight="bold", color=tc)
        ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top", fontsize=8.3, color=tc, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.6,
                                     color=WARM["ink"]))

    y, h, w = 1.42, 1.9, 2.05
    xs = [0.05 + k * 2.29 for k in range(6)]
    specs = [
        ("1  Table", "cells and headers\n(250WT: 250 tables,\n591 gold relations)", WARM["slate"]),
        ("2  Entity linking", "top-1 Wikidata search hit\nin label-free entity\ncolumns (P1); or gold\nlinks (diagnostic)", WARM["plum"]),
        ("3  Candidates", "for each ordered column\npair: properties whose\nvalues match row-wise\n(QID, label, literal;\n+ recovery matchers)", WARM["crimson"]),
        ("4  Ranker", "13 closed-form features\n(support, coverage,\nheader similarity,\nfold-local prior)\n5-model HGB ensemble", WARM["gold"]),
        ("5  Null threshold", "per pair: argmax property\nkept if score >= tau;\ntau tuned on inner\nout-of-fold scores of the\ntraining tables only", WARM["amber"]),
        ("6  Decoders", "D0  threshold\nD1  one parent per\n      object column\nD2  max arborescence\n      (D1 + no cycles)", WARM["crimson"]),
    ]
    for x, (t, b, c) in zip(xs, specs):
        box(x, y, w, h, t, b, c)
    for k in range(5):
        arrow(xs[k] + w + 0.02, y + h / 2, xs[k + 1] - 0.02, y + h / 2)
    ax.add_patch(FancyBboxPatch((0.05, 0.08), 13.5, 1.12, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=WARM["light"], ec=WARM["slate"], lw=1.0, ls="--"))
    ax.text(0.3, 0.92, "Evaluation", fontsize=10.5, weight="bold", color=WARM["ink"], va="top")
    ax.text(0.3, 0.64, "Five frozen outer splits x five seeds. Exact (table, subject column, object column, property) tuples; "
            "pooled micro-F1 = 2TP / (2TP + FP + FN) over all 591 gold relations;\nmean per-table F1; "
            "paired table bootstrap (10,000 replicates, tables resampled jointly across seeds). "
            "At a shared tau, D1 and D2 output subsets of D0.", fontsize=8.6, color=WARM["ink"], va="top", linespacing=1.4)
    save(fig, "method_overview")


def ledger(conds=(("p1_main", "P1, enriched"), ("p1_recovery", "P1, + recovery"),
                  ("gold_main", "gold links, enriched"), ("gold_recovery", "gold links, + recovery")),
           decoder="D2_own"):
    cats = [("1a", "subject column not considered", "#5C6B73"), ("1b", "no subject cell linked", "#8E9AA0"),
            ("1c", "no fact record", "#B9C2C6"), ("1d", "no statement with property", WARM["plum"]),
            ("1e", "statement present, no value match", "#A77A9B"), ("2", "another property wins", WARM["crimson"]),
            ("3", "below threshold", WARM["amber"]), ("4", "removed by decoder", WARM["gold"]),
            ("5", "correct", "#E8D3A9")]
    rows = []
    for run, lab in conds:
        fp = ROOT / "experiments/cpa/analysis/ledger" / f"{run}__{decoder}.json"
        if fp.exists():
            rows.append((lab, json.load(open(fp))))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(10, 0.65 * len(rows) + 1.3))
    for k, (lab, d) in enumerate(rows):
        left = 0.0
        for c, _, col in cats:
            v = d["mean"][c]
            ax.barh(k, v, left=left, color=col, edgecolor="black", lw=0.8, height=0.62)
            if v >= 18:
                ax.text(left + v / 2, k, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if c not in ("5", "1c") else WARM["ink"])
            left += v
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, rows[0][1]["n_gold"])
    ax.set_xlabel(f"gold relations (of {rows[0][1]['n_gold']}; mean over seeds)")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=col, ec="black", lw=0.8) for _, _, col in cats]
    ax.legend(handles, [f"{c}  {n}" for c, n, _ in cats], loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    save(fig, "error_ledger_250wt")


if __name__ == "__main__":
    method()
    ledger()
