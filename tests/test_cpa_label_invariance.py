"""Integration test on 250WT (needs the data and caches; about 6 minutes): changing the gold labels of
one outer test fold changes neither the candidate sets nor that fold's priors, thresholds or test
scores, and the offline run opens no network connection. Run with FLINT_SLOW=1."""
import copy
import gzip
import json
import os
import socket

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("FLINT_SLOW"), reason="slow integration test (FLINT_SLOW=1)")


def _run(tmp, perturb, monkeypatch):
    import flint.cpa.pipeline as P
    from flint.data.loaders import load_dataset
    from flint.data.splits import frozen_kfold
    recs = [r for r in load_dataset("250wt") if r.gold_cpa]
    test0 = set(frozen_kfold(sorted(r.table_id for r in recs), k=5, seed=0, name="250wt_cpa")[0])

    def loader(name, split="all"):
        for r in load_dataset(name, split):
            if perturb and r.table_id in test0 and r.gold_cpa:
                r = copy.copy(r)
                r.gold_cpa = {k: ("P0" if n % 2 == 0 else v) for n, (k, v) in enumerate(sorted(r.gold_cpa.items()))}
            yield r

    monkeypatch.setattr(P, "load_dataset", loader)
    P.run(P.Config(seeds="0", out=str(tmp)))
    with gzip.open(tmp / "scores_s0.json.gz", "rt") as f:
        return json.load(f), test0


def test_outer_test_labels_do_not_change_fold_outputs(tmp_path, monkeypatch):
    def no_net(*a, **k):
        raise AssertionError("network access during an offline run")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    a, test0 = _run(tmp_path / "a", False, monkeypatch)
    b, _ = _run(tmp_path / "b", True, monkeypatch)
    ra = {(r["tid"], r["i"], r["j"]): r for r in a["rows"]}
    rb = {(r["tid"], r["i"], r["j"]): r for r in b["rows"]}
    assert ra.keys() == rb.keys()
    assert all(ra[k]["cands"] == rb[k]["cands"] for k in ra)  # generator never reads labels
    changed = sum(ra[k]["gold"] != rb[k]["gold"] for k in ra if k[0] in test0)
    assert changed > 0
    for k in ra:
        if k[0] in test0:
            assert ra[k]["probs"] == rb[k]["probs"]
    assert a["meta"]["fold_tau"]["0"] == b["meta"]["fold_tau"]["0"]
    assert a["meta"]["inputs"]["features"] == b["meta"]["inputs"]["features"]
