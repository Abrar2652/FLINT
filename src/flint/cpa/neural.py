"""Controlled neural scorer for CPA (a baseline for FLINT's ranker; not a reproduction of GRAMS+).

GRAMS+'s own relation scorer reads features produced by its candidate-graph pipeline (local
Wikidata database and its own candidate generator), so it cannot be applied to FLINT's candidates
without re-implementing that pipeline. This scorer instead holds everything but the scoring model
fixed: same links, candidates, training tables, objective, calibration, decoders and evaluation.

Model: a supervised cross-encoder. Inputs per (ordered column pair, candidate property):
  text A  "<subject header> -> <object header> | <s1> -> <o1> ; <s2> -> <o2> ; <s3> -> <o3>"
          (first three rows whose subject cell is linked and whose object cell is non-empty)
  text B  "<property label> (<Pid>)"
  numeric the statement-support evidence the FLINT ranker reads: entity support, literal support,
          combined support, support rank, log number of candidates, subject coverage, presence,
          log training prior (re-fit on the fitting tables only), best-subject-column flag.
Encoder: sentence-transformers/all-MiniLM-L6-v2 weights (6-layer BERT, fine-tuned end to end); the
mean-pooled text vector is concatenated with the standardized numeric vector, then MLP -> logit;
binary cross-entropy per candidate (the FLINT ranker's objective). AdamW, batch 64, max length 128,
fp16 autocast. Learning rate and epochs come from `tune()` (lr in {2e-5, 5e-5} x epochs in {2, 4},
minimum validation log loss on an inner split of seed-0 outer fold 0), stored in
experiments/cpa/neural_hparams.json. The NEURAL_HP environment variable (JSON) overrides the file;
it is used only for the exploratory cell that takes the best validation ranking accuracy instead.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from flint.utils.paths import repo_root

HP_FILE = repo_root() / "experiments/cpa/neural_hparams.json"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _cached():
    """True when the encoder is in the local model cache (then no model-hub request is made)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(MODEL, "config.json"), str)
    except Exception:  # noqa: BLE001
        return False
CTX: dict = {}


def set_context(recs, cea, plabels):
    CTX["recs"] = {r.table_id: r for r in recs}
    CTX["cea"] = cea
    CTX["plabels"] = plabels
    CTX["text_cache"] = {}


def _rows_text(pr):
    r = CTX["recs"][pr["tid"]]
    out = []
    for k, row in enumerate(r.rows):
        if CTX["cea"].get((pr["tid"], k, pr["i"])) and pr["j"] < len(row) and (row[pr["j"]] or "").strip():
            out.append(f"{(row[pr['i']] or '').strip()[:40]} -> {(row[pr['j']] or '').strip()[:40]}")
        if len(out) == 3:
            break
    return " ; ".join(out)


def _examples(pairs):
    """Static per-candidate texts and numeric features (except the fold prior)."""
    strength = defaultdict(float)
    for pr in pairs:
        strength[(pr["tid"], pr["i"])] += sum(pr["ent_c"].values()) + sum(pr["lit_c"].values())
    best = {}
    for (t, i), s in strength.items():
        if t not in best or s > strength[(t, best[t])]:
            best[t] = i
    A, B, NUM, PROP, PAIR = [], [], [], [], []
    for k, pr in enumerate(pairs):
        ta = f"{pr['hdr_subj']} -> {pr['hdr_obj']} | {_rows_text(pr)}"
        tot = {p: pr["ent_c"].get(p, 0) + pr["lit_c"].get(p, 0) for p in pr["cands"]}
        for p in pr["cands"]:
            A.append(ta)
            B.append(f"{CTX['plabels'].get(p, p)} ({p})")
            NUM.append([pr["ent_c"].get(p, 0) / pr["n_subj"], pr["lit_c"].get(p, 0) / pr["n_subj"],
                        min(1.0, tot[p] / pr["n_subj"]),
                        sum(1 for q in pr["cands"] if tot[q] > tot[p]) / max(len(pr["cands"]), 1),
                        math.log(len(pr["cands"])), pr["n_subj"] / max(pr["nrows"], 1),
                        pr["presence"].get(p, 0) / pr["n_subj"], 0.0, float(best.get(pr["tid"]) == pr["i"])])
            PROP.append(p)
            PAIR.append(k)
    return A, B, np.array(NUM, dtype=np.float32), PROP, np.array(PAIR)


class NeuralScorer:
    def __init__(self, seed, hp=None):
        self.seed = seed
        self.hp = hp or (json.loads(os.environ["NEURAL_HP"]) if os.environ.get("NEURAL_HP")
                         else json.loads(HP_FILE.read_text()))

    def _prep(self, pairs):
        key = id(pairs)
        if CTX.get("prep_key") != key:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=_cached())
            A, B, NUM, PROP, PAIR = _examples(pairs)
            enc = tok(A, B, truncation=True, max_length=128, padding="max_length", return_tensors="np")
            CTX.update(prep_key=key, ids=enc["input_ids"], mask=enc["attention_mask"],
                       tt=enc.get("token_type_ids"), num=NUM, prop=PROP, pair=PAIR,
                       y=np.array([1.0 if PROP[q] == pairs[PAIR[q]]["gold"] else 0.0 for q in range(len(PROP))],
                                  dtype=np.float32))
        return CTX

    def fit_predict(self, pairs, fit_tids, score_tids, return_val=None):
        import torch
        from torch import nn
        from transformers import AutoModel
        c = self._prep(pairs)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        tid_of = np.array([pairs[k]["tid"] for k in c["pair"]])
        fit_m = np.isin(tid_of, list(fit_tids))
        sc_m = np.isin(tid_of, list(score_tids))
        prior = Counter(pr["gold"] for pr in pairs if pr["tid"] in fit_tids and pr["gold"])
        N = sum(prior.values()) or 1
        num = c["num"].copy()
        num[:, 7] = [math.log(prior.get(p, 0) / N + 1e-9) for p in c["prop"]]
        mu, sd = num[fit_m].mean(0), num[fit_m].std(0) + 1e-6
        num = (num - mu) / sd

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = AutoModel.from_pretrained(MODEL, local_files_only=_cached())
                h = self.enc.config.hidden_size
                self.head = nn.Sequential(nn.Linear(h + num.shape[1], 256), nn.GELU(), nn.Dropout(0.1),
                                          nn.Linear(256, 1))

            def forward(self, ids, mask, tt, x):
                o = self.enc(input_ids=ids, attention_mask=mask, token_type_ids=tt).last_hidden_state
                m = mask.unsqueeze(-1).float()
                v = (o * m).sum(1) / m.sum(1).clamp(min=1)
                return self.head(torch.cat([v, x], 1)).squeeze(-1)

        net = Net().to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.hp["lr"], weight_decay=0.01)
        idx = np.where(fit_m)[0]
        bs = 64
        steps = self.hp["epochs"] * math.ceil(len(idx) / bs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.06 * steps)) *
                                                  max(0.0, (steps - s) / steps))
        lossf = nn.BCEWithLogitsLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
        T = lambda a, dt=torch.long: torch.as_tensor(a, dtype=dt, device=dev)  # noqa: E731
        tt_all = c["tt"] if c["tt"] is not None else np.zeros_like(c["ids"])
        net.train()
        rng = np.random.default_rng(self.seed)
        hist = []
        for ep in range(self.hp["epochs"]):
            rng.shuffle(idx)
            tot = 0.0
            for b in range(0, len(idx), bs):
                q = idx[b:b + bs]
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    logit = net(T(c["ids"][q]), T(c["mask"][q]), T(tt_all[q]), T(num[q], torch.float32))
                    loss = lossf(logit.float(), T(c["y"][q], torch.float32))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update(); sched.step()
                tot += float(loss) * len(q)
            hist.append(tot / len(idx))
        self.train_loss = hist
        net.eval()
        out = {}
        sidx = np.where(sc_m)[0]
        probs = np.zeros(len(c["prop"]), dtype=np.float64)
        with torch.no_grad():
            for b in range(0, len(sidx), 256):
                q = sidx[b:b + 256]
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    lg = net(T(c["ids"][q]), T(c["mask"][q]), T(tt_all[q]), T(num[q], torch.float32))
                probs[q] = torch.sigmoid(lg.float()).cpu().numpy()
        for q in sidx:
            k = c["pair"][q]
            pr = pairs[k]
            out.setdefault((pr["tid"], pr["i"], pr["j"]), []).append(probs[q])
        del net
        torch.cuda.empty_cache()
        if return_val is not None:
            return out, probs, sc_m
        return out


def tune(pairs, train_tids, seed=0):
    """Prespecified budget: lr in {2e-5, 5e-5} x epochs in {2, 4}; train on 2/3 of the training
    tables of seed-0 outer fold 0, select by validation log loss on the remaining 1/3. Also report
    validation argmax accuracy on reachable pairs (learning check)."""
    tl = sorted(train_tids)
    val = set(tl[::3])
    fit = set(tl) - val
    res = []
    for lr in (2e-5, 5e-5):
        for ep in (2, 4):
            ns = NeuralScorer(seed, hp=dict(lr=lr, epochs=ep))
            out, probs, sc_m = ns.fit_predict(pairs, fit, val, return_val=True)
            c = CTX
            y = c["y"][sc_m]
            p = np.clip(probs[sc_m], 1e-6, 1 - 1e-6)
            ll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
            reach = [pr for pr in pairs if pr["tid"] in val and pr["gold"] in pr["cands"]]
            acc = sum(pr["cands"][int(np.argmax(out[(pr["tid"], pr["i"], pr["j"])]))] == pr["gold"]
                      for pr in reach) / max(len(reach), 1)
            res.append(dict(lr=lr, epochs=ep, val_logloss=ll, val_argmax_acc=acc, train_loss=ns.train_loss))
            print("  tune", res[-1], flush=True)
    best = min(res, key=lambda r: r["val_logloss"])
    HP_FILE.parent.mkdir(parents=True, exist_ok=True)
    HP_FILE.write_text(json.dumps(dict(lr=best["lr"], epochs=best["epochs"], grid=res,
                                       selection="min validation log loss, seed-0 outer fold 0, 1/3 inner validation")))
    return best
