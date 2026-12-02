"""Final model search, judged at Cropin's alerts. The rules are in docs/final_search_protocol.md, locked before running.

Two steps, run in order:
  .venv/bin/python src/final_search.py search     # QC dev cross-validation over every candidate; writes the finalists
  .venv/bin/python src/final_search.py heldback   # scores the recorded finalists ONCE on the QC held-back half
Input: data/processed/master_features_v3.csv (team Drive; contains Cropin labels; local only, gitignored).
Outputs are aggregate only, in docs/final_search/.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/final_search"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]
R_GRID = [0.0, 0.25, 1.0]

# ----------------------------------------------------------------------------- data and pools
M = pd.read_csv(ROOT / "data/processed/master_features_v3.csv")
M["RE_win"] = (M.mm_B8A_win - M.mm_B6_win) / (M.mm_B8A_win + M.mm_B6_win)
M["gblock"] = M.set + "_" + M.block.astype(str)
TEAM = json.load(open(ROOT / "combined_model/results/search_v2_log.json"))
P_TEAM, I2F = TEAM["P_int"], TEAM["I2"]["features"]
MBD = ["nc_H_mapbiomas10m_plantation", "lh_natural_run_years", "lh_n_changes", "lh_ever_open"]
S2 = ["nc_A_SAG", "nc_B_SAG_SON", "nc_B_SAG_phase_sin", "mm_SAG_win", "nc_wi3_NDMI", "nc_su3_NDMI", "nc_sg3_NDVI",
      "mm_NDVI_win", "mm_B6_win", "mm_B8A_win", "RE_win", "nc_B_NDRE_phase_sin", "nc_B_SWIR_phase_sin", "nc_B_SWIR_phase_cos"]
ALL = P_TEAM + ["nc_A_SAG", "RE_win"]
POOLS = {"ALL": ALL, "NO_MB": [c for c in ALL if c not in MBD], "S2": S2}
FIXED = {"SAG": ["nc_A_SAG"], "Lean 4": ["nc_B_SAG_phase_sin", "nc_su3_NDMI", "nc_B_SAG_SON", "nc_sg3_NDVI"],
         "I2's 14": I2F, "Meera 6": ["nc_A_SAG", "mm_SAG_win", "mm_B6_win", "mm_B8A_win", "nc_wi3_NDMI", "mm_NDVI_win"]}

T = M[M.train_eligible].reset_index(drop=True)
Q = M[(M.set == "qc") & (M.split == "dev")].reset_index(drop=True)
H = M[(M.set == "qc") & (M.split == "heldback")].reset_index(drop=True)


# ----------------------------------------------------------------------------- models
def pipe(est, scale=True):
    return make_pipeline(SimpleImputer(strategy="median"), *( [StandardScaler()] if scale else []), est)


def fit_w(model, X, y, w):
    return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})


class GAM:
    """Additive cubic splines + L2 logistic on the features an L1 logistic keeps (like the team's I3)."""
    def __init__(self, C):
        self.C = C

    def fit(self, X, y, sample_weight=None):
        l1 = fit_w(pipe(LogisticRegression(C=0.1, penalty="l1", solver="liblinear", max_iter=5000)), X, y, sample_weight)
        self.cols = [c for c, w in zip(X.columns, l1[-1].coef_[0]) if w != 0] or list(X.columns[:1])
        self.m = fit_w(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SplineTransformer(n_knots=4, degree=3),
                                     LogisticRegression(C=self.C, max_iter=5000)), X[self.cols], y, sample_weight)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X[self.cols])


FAMILIES = {  # name: (interpretable?, factory(param), grid)
    "L1 logistic": (True, lambda c: pipe(LogisticRegression(C=c, penalty="l1", solver="liblinear", max_iter=5000)), [0.02, 0.05, 0.1, 0.3]),
    "elastic net": (True, lambda c: pipe(LogisticRegression(C=c, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=5000)), [0.05, 0.1, 0.3]),
    "spline GAM": (True, lambda c: GAM(c), [0.1, 1.0]),
    "decision tree": (True, lambda d: pipe(DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=0), scale=False), [3, 4]),
    "random forest": (False, lambda _: pipe(RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=0), scale=False), [None]),
    "gradient boosting": (False, lambda _: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                                                          early_stopping=True, random_state=0), [None]),
    "L2 logistic (fixed set)": (True, lambda c: pipe(LogisticRegression(C=c, max_iter=5000)), [1.0]),
    "raw score (SAG)": (True, None, [None]),
}


def fit_any(model, X, y, w):
    if isinstance(model, GAM):
        return model.fit(X, y, w)
    if isinstance(model, HistGradientBoostingClassifier):
        return model.fit(X, y, sample_weight=w)
    return fit_w(model, X, y, w)


def tuned(fam, X, y, w, g):
    _, fac, grid = FAMILIES[fam]
    if len(grid) == 1:
        return fit_any(fac(grid[0]), X, y, w), grid[0]
    best = None
    for v in grid:
        s = np.full(len(y), np.nan)
        for tr, te in GroupKFold(4).split(X, y, g):
            s[te] = fit_any(fac(v), X.iloc[tr], y[tr], w[tr]).predict_proba(X.iloc[te])[:, 1]
        a = roc_auc_score(y, s, sample_weight=w)
        if best is None or a > best[0]:
            best = (a, v)
    return fit_any(fac(best[1]), X, y, w), best[1]


def n_used(model, cols):
    est = model if isinstance(model, (GAM, HistGradientBoostingClassifier)) else model[-1]
    if isinstance(model, GAM):
        return len(model.cols)
    if hasattr(est, "coef_"):
        return int((est.coef_[0] != 0).sum())
    if isinstance(est, DecisionTreeClassifier):
        return len({cols[i] for i in est.tree_.feature if i >= 0})
    return len(cols)


def train_set(qc_part, r):
    """MapBiomas training points (weight 1) + QC dev rows with total weight r x MapBiomas total."""
    D = pd.concat([T, qc_part], ignore_index=True)
    w = np.ones(len(D))
    nq = len(qc_part)
    w[len(T):] = (r * len(T) / nq) if (r > 0 and nq) else 0.0
    keep = w > 0
    return D[keep].reset_index(drop=True), w[keep]


def score(cand, D, w, Xnew):
    fam, cols = cand["family"], cand["cols"]
    if fam == "raw score (SAG)":
        return Xnew[cols[0]].values.astype(float), None, 1
    m, choice = tuned(fam, D[cols], D.label.values, w, D.gblock.values)
    return m.predict_proba(Xnew[cols])[:, 1], m, n_used(m, cols)


def candidates():
    out = []
    for fam in ["L1 logistic", "elastic net", "spline GAM", "decision tree", "random forest", "gradient boosting"]:
        for pool, cols in POOLS.items():
            for r in R_GRID:
                out.append({"name": f"{fam} | {pool} | r={r}", "family": fam, "pool": pool, "cols": cols, "r": r,
                            "interpretable": FAMILIES[fam][0]})
    for name, cols in FIXED.items():
        fam = "raw score (SAG)" if name == "SAG" else ("L1 logistic" if name == "I2's 14" else "L2 logistic (fixed set)")
        for r in ([0.0] if name == "SAG" else R_GRID):
            out.append({"name": f"{name} (fixed) | r={r}", "family": fam, "pool": name, "cols": cols, "r": r,
                        "interpretable": True, "reference": True})
    return out


# ----------------------------------------------------------------------------- step 1: search on QC dev
def search():
    yq, gq = Q.label.values, Q.gblock.values
    rows = []
    t0 = time.time()
    for cand in candidates():
        aucs, recs, nus, oofs = [], [], [], []
        for seed in SEEDS:
            oof = np.zeros(len(Q))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Q, yq, gq):
                D, w = train_set(Q.iloc[tr], cand["r"])
                oof[te], _, nu = score(cand, D, w, Q.iloc[te])
                nus.append(nu)
            t = np.quantile(oof[yq == 0], 0.95, method="higher")
            aucs.append(roc_auc_score(yq, oof)); recs.append((oof[yq == 1] > t).mean()); oofs.append(oof)
        rows.append({**{k: v for k, v in cand.items() if k != "cols"}, "n_pool": len(cand["cols"]),
                     "qcdev_auc": np.mean(aucs), "auc_sd_seeds": np.std(aucs), "qcdev_recall_at5": np.mean(recs),
                     "n_used_median": float(np.median(nus))})
        print(f"[{time.time() - t0:5.0f}s] {cand['name']:45s} AUC {np.mean(aucs):.3f} (sd {np.std(aucs):.3f}) | "
              f"recall@5% {np.mean(recs):.2f} | features used ~{np.median(nus):.0f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "search_results.csv", index=False)

    sag = R[R.pool == "SAG"].iloc[0]
    I = R[R.interpretable & (R.family != "raw score (SAG)")]
    I_ok = I[I.qcdev_recall_at5 >= sag.qcdev_recall_at5]
    best_auc = I_ok.qcdev_auc.max()
    near = I_ok[I_ok.qcdev_auc >= best_auc - 0.01].sort_values(["n_used_median", "qcdev_auc"], ascending=[True, False])
    best_int = near.iloc[0]
    best_bb = R[~R.interpretable].sort_values("qcdev_auc", ascending=False).iloc[0]
    cands = {c["name"]: c for c in candidates()}
    oof_by_name = {}
    # recompute the finalists' OOF (cheap) to store the alert cutoff
    fin = {}
    for label, row in [("best interpretable", best_int), ("best black box", best_bb)]:
        c = cands[row["name"]]
        oof = np.zeros(len(Q)); k = 0
        for seed in SEEDS:
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(Q, yq, gq):
                D, w = train_set(Q.iloc[tr], c["r"])
                oof[te] += score(c, D, w, Q.iloc[te])[0]
        oof /= len(SEEDS)
        fin[label] = {"name": row["name"], "family": c["family"], "pool": c["pool"], "cols": c["cols"], "r": c["r"],
                      "qcdev_auc": round(float(row.qcdev_auc), 4), "qcdev_recall_at5": round(float(row.qcdev_recall_at5), 3),
                      "alert_cutoff": float(np.quantile(oof[yq == 0], 0.95, method="higher"))}
    fin["recorded"] = time.strftime("%Y-%m-%d %H:%M:%S")
    fin["rule"] = "docs/final_search_protocol.md"
    json.dump(fin, open(OUT / "finalists.json", "w"), indent=1)
    show = ["name", "n_pool", "n_used_median", "qcdev_auc", "auc_sd_seeds", "qcdev_recall_at5"]
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print("\nTOP 15 by QC dev AUC:\n" + R.sort_values("qcdev_auc", ascending=False)[show].head(15).round(3).to_string(index=False))
    print("\nREFERENCES:\n" + R[R.get("reference", False) == True][show].round(3).to_string(index=False))  # noqa: E712
    print(f"\nFINALISTS (recorded {fin['recorded']}): interpretable = {best_int['name']}; black box = {best_bb['name']}")


# ----------------------------------------------------------------------------- step 2: held-back, once
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{max(0, m - h):.2f}-{min(1, m + h):.2f}"


def heldback():
    f = OUT / "finalists.json"
    assert f.exists(), "run the search step first"
    done = OUT / "heldback_results.csv"
    assert not done.exists() or "--force" in sys.argv, "held-back already scored once; protocol says once"
    fin = json.load(open(f))
    yh, gh = H.label.values, H.block.values
    models = {"SAG (Cropin)": {"family": "raw score (SAG)", "cols": ["nc_A_SAG"], "r": 0.0},
              "I2 (team, as run)": {"family": "L1 logistic", "cols": P_TEAM, "r": 0.0},
              "Meera 6 (team windows, r=0)": {"family": "L2 logistic (fixed set)", "cols": FIXED["Meera 6"], "r": 0.0}}
    for k in ["best interpretable", "best black box"]:
        models[f"{k}: {fin[k]['name']}"] = fin[k]
    S, rows, cut = {}, [], {}
    for name, c in models.items():
        D, w = train_set(Q, c["r"])
        sh, m, nu = score(c, D, w, H)
        # (a) team cutoff: 5% forest error on MapBiomas out-of-fold scores (QC dev, if used, stays in every training fold)
        mbmask = (D.set == "mb").values
        so = np.full(mbmask.sum(), np.nan)
        Dmb, wmb, Dq, wq = D[mbmask].reset_index(drop=True), w[mbmask], D[~mbmask], w[~mbmask]
        for tr, te in GroupKFold(5).split(Dmb, Dmb.label, Dmb.gblock):
            Dtr = pd.concat([Dmb.iloc[tr], Dq], ignore_index=True)
            wtr = np.concatenate([wmb[tr], wq])
            so[te] = score(c, Dtr, wtr, Dmb.iloc[te])[0]
        ta = np.quantile(so[Dmb.label.values == 0], 0.95, method="higher")
        tb = None
        key = next((k for k in ["best interpretable", "best black box"] if name.startswith(k)), None)
        if key:
            tb = fin[key]["alert_cutoff"]
        S[name], cut[name] = sh, ta
        nf = int((yh == 0).sum())
        r = {"model": name, "features used": nu, "held-back AUC": roc_auc_score(yh, sh)}
        for lab, t in [("team cutoff", ta), ("alert cutoff", tb)]:
            if t is None:
                r[f"{lab}: forest errors"], r[f"{lab}: recall"] = "-", "-"
                continue
            fe = int((sh[yh == 0] > t).sum())
            r[f"{lab}: forest errors"] = f"{fe}/{nf} ({wilson(fe, nf)})"
            r[f"{lab}: recall"] = f"{100 * (sh[yh == 1] > t).mean():.0f}%"
        rows.append(r)
    bl = np.unique(gh); idx = {b: np.where(gh == b)[0] for b in bl}
    rng = np.random.default_rng(2026); boots = []
    while len(boots) < 2000:
        ii = np.concatenate([idx[b] for b in rng.choice(bl, len(bl))])
        if len(set(yh[ii])) == 2:
            boots.append(ii)
    for r in rows:
        bs = [roc_auc_score(yh[i], S[r["model"]][i]) for i in boots]
        r["held-back AUC"] = f"{r['held-back AUC']:.3f} [{np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}]"
    out = pd.DataFrame(rows)
    out.to_csv(done, index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    comp = []
    for base in ["SAG (Cropin)", "I2 (team, as run)"]:
        for name in S:
            if name == base:
                continue
            d = np.array([roc_auc_score(yh[i], S[name][i]) - roc_auc_score(yh[i], S[base][i]) for i in boots])
            eA, eB = S[base][yh == 0] > cut[base], S[name][yh == 0] > cut[name]
            fx, nw = int((eA & ~eB).sum()), int((eB & ~eA).sum())
            comp.append({"model": name, "vs": base, "AUC diff": round(roc_auc_score(yh, S[name]) - roc_auc_score(yh, S[base]), 3),
                         "95% CI": f"{np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f}",
                         "one-sided p": round(float((d <= 0).mean()), 3),
                         "forest errors fixed/new (team cutoff)": f"{fx}/{nw}",
                         "McNemar p": round(binomtest(min(fx, nw), fx + nw, 0.5).pvalue, 2) if fx + nw else 1.0})
    C = pd.DataFrame(comp)
    C.to_csv(OUT / "heldback_comparisons.csv", index=False)
    print("\n" + C.to_string(index=False))


if __name__ == "__main__":
    {"search": search, "heldback": heldback}[sys.argv[1]]()
