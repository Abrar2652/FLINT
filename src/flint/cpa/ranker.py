"""FLINT CPA ranker: 13 closed-form features per (column pair, candidate property) and a 5-model
HistGradientBoosting ensemble, plus null-threshold calibration.

Features (column order): entity support, literal support, combined support, support rank,
number of candidates, subject-cell coverage, object-is-entity flag (constant), header-to-property
similarity for the object and the subject header (frozen SBERT), log training prior of the property
(column 9, re-fit on the fitting tables only), best-subject-column flag, presence, matched flag.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

TAU_GRID = [i / 100 for i in range(2, 98, 2)]


def static_features(pairs, enc, plabels):
    """All features except the fold-dependent prior (column 9). Rows: pairs in order, candidates in
    sorted order (the argmax order used by the decoders)."""
    import torch.nn.functional as F
    strength = defaultdict(float)
    for pr in pairs:
        strength[(pr["tid"], pr["i"])] += sum(pr["ent_c"].values()) + sum(pr["lit_c"].values())
    best_subj = {}
    for (tid, i), s in strength.items():
        if tid not in best_subj or s > strength[(tid, best_subj[tid])]:
            best_subj[tid] = i
    props = sorted({p for pr in pairs for p in pr["cands"]})
    P2i = {p: k for k, p in enumerate(props)}
    prop_emb = F.normalize(enc.encode([plabels.get(p, p) for p in props]), dim=1)
    hdrs = sorted({pr["hdr_obj"] for pr in pairs} | {pr["hdr_subj"] for pr in pairs})
    H2i = {h: k for k, h in enumerate(hdrs)}
    hdr_emb = F.normalize(enc.encode(hdrs), dim=1)
    X, offs, cand_prop = [], [0], []
    for pr in pairs:
        tot = {p: pr["ent_c"].get(p, 0) + pr["lit_c"].get(p, 0) for p in pr["cands"]}
        for p in pr["cands"]:
            es = pr["ent_c"].get(p, 0) / pr["n_subj"]
            ls = pr["lit_c"].get(p, 0) / pr["n_subj"]
            supp = min(1.0, tot[p] / pr["n_subj"])
            rank = sum(1 for q in pr["cands"] if tot[q] > tot[p]) / max(len(pr["cands"]), 1)
            hco = float(hdr_emb[H2i[pr["hdr_obj"]]] @ prop_emb[P2i[p]])
            hcs = float(hdr_emb[H2i[pr["hdr_subj"]]] @ prop_emb[P2i[p]])
            is_root = float(best_subj.get(pr["tid"]) == pr["i"])
            pres = pr["presence"].get(p, 0) / pr["n_subj"]
            matched = float(tot[p] > 0)
            X.append([es, ls, supp, rank, len(pr["cands"]), pr["n_subj"] / max(pr["nrows"], 1),
                      float(pr["obj_is_entity"]), hco, hcs, 0.0, is_root, pres, matched])
            cand_prop.append(p)
        offs.append(len(X))
    return np.array(X, dtype=np.float64), np.array(offs), cand_prop


FEATURE_NAMES = ["entity_support", "literal_support", "support", "support_rank", "n_candidates",
                 "subject_coverage", "obj_is_entity", "header_sim_object", "header_sim_subject",
                 "log_prior", "best_subject_column", "presence", "matched"]


def prior_counts(pairs, prior_tids):
    return Counter(pr["gold"] for pr in pairs if pr["tid"] in prior_tids and pr["gold"])


def fill_prior(X, pairs, offs, cand_prop, prior_tids, prior=None):
    """Column 9 := log frequency of the property among gold labels of the fitting tables (or of a
    given frozen prior Counter)."""
    if prior is None:
        prior = prior_counts(pairs, prior_tids)
    N = sum(prior.values()) or 1
    Xf = X.copy()
    Xf[:, 9] = [np.log(prior.get(p, 0) / N + 1e-9) for p in cand_prop]
    return Xf


def ensemble_members(fit_tids):
    """The five member fitting sets: member m leaves out every fifth table starting at m."""
    tl = sorted(fit_tids)
    return [[t for t in tl if t not in set(tl[k::5])] for k in range(5)]


class _Ensemble:
    """Five members, each fit on 4/5 of the fitting tables (ensemble_members); mean probability."""

    def __init__(self, seed):
        self.seed = seed
        self.models = []

    def fit(self, Xf, y, fit_rows_by_tid, fit_tids):
        self.models = []
        for m, member in enumerate(ensemble_members(fit_tids)):
            rows = np.concatenate([fit_rows_by_tid[t] for t in member])
            self.models.append(self._fit_member(Xf, y, rows, m, member, fit_rows_by_tid))
        return self

    def predict(self, Xs):
        return np.mean([self._predict_member(c, Xs) for c in self.models], axis=0)

    def fit_predict(self, Xf, y, fit_rows_by_tid, fit_tids, score_rows):
        self.fit(Xf, y, fit_rows_by_tid, fit_tids)
        return self.predict(Xf[score_rows])


HGB_THREADS = 4  # histogram sums depend on the OpenMP thread count; pinned for bit-identical runs
MLP_THREADS = 2


class HGBEnsemble(_Ensemble):
    """FLINT ranker: five HistGradientBoosting classifiers (OpenMP threads pinned to HGB_THREADS)."""

    def _fit_member(self, Xf, y, rows, m, member, fit_rows_by_tid):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from threadpoolctl import threadpool_limits
        c = HistGradientBoostingClassifier(max_iter=400, max_depth=4, learning_rate=0.06,
                                           min_samples_leaf=30, l2_regularization=1.0,
                                           random_state=self.seed * 1000 + m)
        with threadpool_limits(limits=HGB_THREADS, user_api="openmp"):
            c.fit(Xf[rows], y[rows])
        return c

    @staticmethod
    def _predict_member(c, Xs):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=HGB_THREADS, user_api="openmp"):
            return c.predict_proba(Xs)[:, 1]


MLP_HP = dict(hidden=(64, 32), lr=1e-3, weight_decay=1e-4, batch=256, max_epochs=100, patience=10,
              val_every=5)


class MLPEnsemble(_Ensemble):
    """Supervised control scorer on the identical feature matrix: a multilayer perceptron (64, 32,
    ReLU, one logit per candidate, BCE with logits, AdamW lr 1e-3, weight decay 1e-4, batch 256).
    Inputs standardized with statistics of the member's fitting rows. The number of epochs is chosen
    by validation loss (up to 100, patience 10) on a deterministic table-level validation subset
    (every fifth fitting table of the member), then the member is refit on all its fitting rows for
    that many epochs. Same members, rows, targets and negatives as the boosted ranker."""

    def _net(self, d, seed):
        import torch
        torch.manual_seed(seed)
        h1, h2 = MLP_HP["hidden"]
        return torch.nn.Sequential(torch.nn.Linear(d, h1), torch.nn.ReLU(), torch.nn.Linear(h1, h2),
                                   torch.nn.ReLU(), torch.nn.Linear(h2, 1))

    def _train(self, Xtr, ytr, seed, epochs=None, Xva=None, yva=None):
        import torch
        torch.set_num_threads(MLP_THREADS)
        net = self._net(Xtr.shape[1], seed)
        opt = torch.optim.AdamW(net.parameters(), lr=MLP_HP["lr"], weight_decay=MLP_HP["weight_decay"])
        lossf = torch.nn.BCEWithLogitsLoss()
        Xt = torch.tensor(Xtr, dtype=torch.float32); yt = torch.tensor(ytr, dtype=torch.float32)
        g = torch.Generator().manual_seed(seed + 7)
        best, best_ep, bad, hist = float("inf"), 0, 0, []
        n_ep = epochs if epochs is not None else MLP_HP["max_epochs"]
        for ep in range(1, n_ep + 1):
            net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for b in range(0, len(Xt), MLP_HP["batch"]):
                idx = perm[b:b + MLP_HP["batch"]]
                opt.zero_grad()
                loss = lossf(net(Xt[idx]).squeeze(1), yt[idx])
                loss.backward()
                opt.step()
            if Xva is not None:
                net.eval()
                with torch.no_grad():
                    vl = float(lossf(net(torch.tensor(Xva, dtype=torch.float32)).squeeze(1),
                                     torch.tensor(yva, dtype=torch.float32)))
                hist.append(vl)
                if vl < best - 1e-6:
                    best, best_ep, bad = vl, ep, 0
                else:
                    bad += 1
                    if bad >= MLP_HP["patience"]:
                        break
        return net, best_ep, hist

    def _fit_member(self, Xf, y, rows, m, member, fit_rows_by_tid):
        seed = self.seed * 1000 + m
        val_t = set(member[::5])
        tr = np.concatenate([fit_rows_by_tid[t] for t in member if t not in val_t])
        va = np.concatenate([fit_rows_by_tid[t] for t in member if t in val_t])
        mu, sd = Xf[tr].mean(0), Xf[tr].std(0)
        sd[sd == 0] = 1.0
        _, ep, hist = self._train((Xf[tr] - mu) / sd, y[tr], seed, Xva=(Xf[va] - mu) / sd, yva=y[va])
        ep = max(ep, 1)
        mu, sd = Xf[rows].mean(0), Xf[rows].std(0)
        sd[sd == 0] = 1.0
        net, _, _ = self._train((Xf[rows] - mu) / sd, y[rows], seed, epochs=ep)
        self.log = getattr(self, "log", []) + [dict(member=m, epochs=ep, val_curve=[round(v, 5) for v in hist])]
        return (net, mu, sd)

    @staticmethod
    def _predict_member(c, Xs):
        import torch
        net, mu, sd = c
        net.eval()
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor((Xs - mu) / sd, dtype=torch.float32)).squeeze(1)).numpy()


SCORERS = {"hgb": HGBEnsemble, "mlp": MLPEnsemble}


def rows_to_props(pairs, offs, cand_prop, probs_by_row, tids):
    out = []
    for k, pr in enumerate(pairs):
        if pr["tid"] not in tids:
            continue
        a, b = offs[k], offs[k + 1]
        pv = probs_by_row[a:b]
        q = int(np.argmax(pv))
        out.append((pr["tid"], pr["i"], pr["j"], cand_prop[a + q], float(pv[q])))
    return out


def pairs_to_props(pairs, probs_by_pair, tids):
    out = []
    for pr in pairs:
        if pr["tid"] not in tids:
            continue
        pv = probs_by_pair[(pr["tid"], pr["i"], pr["j"])]
        q = int(np.argmax(pv))
        out.append((pr["tid"], pr["i"], pr["j"], pr["cands"][q], float(pv[q])))
    return out


def tune(props, gold_tuples, decoder, ng=None):
    """tau on TAU_GRID maximising pooled micro-F1 of `decoder` on props (first maximum, i.e. ties go
    to the smallest tau).
    ng: recall denominator; default all gold tuples of the tables. The pooled calibration ablation
    uses the number of calibration pairs that carry a gold label instead."""
    best, bt = -1.0, TAU_GRID[0]
    ng = len(gold_tuples) if ng is None else ng
    for tau in TAU_GRID:
        pred = decoder(props, tau)
        tp = len(pred & gold_tuples)
        d = 2 * tp + (len(pred) - tp) + (ng - tp)
        f = 2 * tp / d if d else 0.0
        if f > best:
            best, bt = f, tau
    return bt, best
