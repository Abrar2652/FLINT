"""Score the SemTab CPA submission files with the official evaluator shipped with each dataset.

valid_to_test submissions are scored against the released Test gold; cv submissions (which cover the
Valid and Test tables) against the union of the Valid and Test gold. The evaluator's own console
output is suppressed; its returned F1 and precision are recorded, and recall is recomputed from them.

Usage: python scripts/cpa/semtab_official.py
Writes experiments/semtab/cpa/official.json
"""
from __future__ import annotations

import contextlib
import glob
import importlib.util
import io
import json
import tempfile
from pathlib import Path

from flint.utils.paths import repo_root

Z = repo_root() / "data/raw/zenodo"
ROOTS = {"hardtables": Z / "HardTablesR1/HardTablesR1", "wikidatatables": Z / "WikidataTables2023R1/WikidataTables2023R1"}


def evaluator(ds):
    spec = importlib.util.spec_from_file_location(f"cpa_eval_{ds}", ROOTS[ds] / "CPA_WD_Evaluator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CPA_Evaluator


def gold_file(ds, split):
    return next(Path(p) for p in glob.glob(str(ROOTS[ds] / f"DataSets/**/{split}/gt/cpa_gt.csv"), recursive=True))


def main():
    out = {}
    for d in sorted(glob.glob(str(repo_root() / "experiments/semtab/cpa/*_enriched"))):
        name = Path(d).name
        ds = name.split("_")[0]
        if "valid_to_test" in name:
            gt = gold_file(ds, "Test")
        else:
            tmp = Path(tempfile.mkdtemp()) / "cpa_gt.csv"
            tmp.write_text(gold_file(ds, "Valid").read_text() + gold_file(ds, "Test").read_text())
            gt = tmp
        E = evaluator(ds)
        res = []
        for sub in sorted(glob.glob(f"{d}/submission_s*.csv")):
            with contextlib.redirect_stdout(io.StringIO()):
                r = E(str(gt))._evaluate({"submission_file_path": sub})
            f1, p = r["score"], r["score_secondary"]
            rec = f1 * p / (2 * p - f1) if 2 * p - f1 > 0 else 0.0
            res.append(dict(submission=Path(sub).name, official_f1=f1, official_precision=p, official_recall=rec))
        out[name] = dict(gold="Test" if "valid_to_test" in name else "Valid+Test", seeds=res,
                         official_f1_mean=sum(x["official_f1"] for x in res) / len(res))
        print(name, round(out[name]["official_f1_mean"], 4))
    json.dump(out, open(repo_root() / "experiments/semtab/cpa/official.json", "w"), indent=1)


if __name__ == "__main__":
    main()
