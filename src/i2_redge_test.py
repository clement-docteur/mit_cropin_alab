"""Does the winter red-edge contrast earn a place in the team's I2 model?

I2 is the team's best interpretable model (combined_model/): an L1 (sparse) logistic regression chosen from 32 features by
grouped CV on 1,700 MapBiomas training points. Winter B6 and B8A were in its pool as two separate raw bands, and I2 kept
neither. On the held-back half, adding the pair to Lean 4 raised AUC by about +0.03 (src/heldback_comparison.py). This
script reuses the team's own data (master_features_v3.csv), pool, tuning grid, CV folds, cutoff rule and bootstrap
(copied from combined_model/scripts/search_v2.py and heldback_v2.py), and compares:
  I2 (reproduced)          the team's pool, as in their search
  I2 pool + ratio          the same pool plus one feature RE_win = (B8A - B6) / (B8A + B6), winter
  I2's 14 + ratio          I2's selected features plus the ratio, refitted the same way (L1, same grid)
Reports the MapBiomas OOF AUC, the QC dev and held-back AUC, forest errors and recall at their cutoff, whether L1 keeps the ratio,
and paired held-back differences vs I2 and vs SAG (0.25 deg block bootstrap, seed 2026).
POST-HOC: the held-back half has now been looked at several times (the team's final test, and ours), so treat any gain as a lead
to confirm on new alerts, not a final result.
Input: data/processed/master_features_v3.csv (team Drive, contains Cropin labels: local only, gitignored).
Run:  .venv/bin/python src/i2_redge_test.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore")
GRID = [0.02, 0.05, 0.1, 0.3]


def lr_l1(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, penalty="l1", solver="liblinear", max_iter=5000))


def tuned(X, y, g):
    best = None
    for C in GRID:
        s = np.full(len(y), np.nan)
        for tr, te in GroupKFold(4).split(X, y, g):
            s[te] = lr_l1(C).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        a = roc_auc_score(y, s)
        if best is None or a > best[0]:
            best = (a, C)
    return lr_l1(best[1]).fit(X, y), best[1]


def thr(y, s, fe=0.05):
    return np.quantile(s[y == 0], 1 - fe, method="higher")


def main():
    M = pd.read_csv(ROOT / "data/processed/master_features_v3.csv")
    M["RE_win"] = (M.mm_B8A_win - M.mm_B6_win) / (M.mm_B8A_win + M.mm_B6_win)
    log = json.load(open(ROOT / "combined_model/results/search_v2_log.json"))
    P, I2F = log["P_int"], log["I2"]["features"]
    T = M[M.train_eligible].reset_index(drop=True)
    Q = M[(M.set == "qc") & (M.split == "dev")].reset_index(drop=True)
    H = M[(M.set == "qc") & (M.split == "heldback")].reset_index(drop=True)
    y, g, yq, yh = T.label.values, T.block.values, Q.label.values, H.label.values
    print(f"training {len(T)} MapBiomas points | QC dev {len(Q)} ({(yq == 0).sum()} forest) | held-back {len(H)} "
          f"({(yh == 0).sum()} forest)")
    print("single-feature AUC on training points: RE_win %.3f, B6 %.3f, B8A %.3f" % tuple(
        max(a, 1 - a) for a in [roc_auc_score(y, T[c].fillna(T[c].median())) for c in ["RE_win", "mm_B6_win", "mm_B8A_win"]]))

    variants = {"I2 (reproduced)": P, "I2 pool + ratio": P + ["RE_win"], "I2's 14 + ratio": I2F + ["RE_win"]}
    S, TH, rows = {}, {}, []
    S["SAG (team REF)"] = H.nc_A_SAG.values.astype(float)
    TH["SAG (team REF)"] = thr(y, T.nc_A_SAG.values.astype(float))
    for name, pool in variants.items():
        X = T[pool]
        so = np.full(len(T), np.nan)
        for tr, te in GroupKFold(5).split(X, y, g):
            m, _ = tuned(X.iloc[tr], y[tr], g[tr])
            so[te] = m.predict_proba(X.iloc[te])[:, 1]
        m, C = tuned(X, y, g)
        coef = pd.Series(m[-1].coef_[0], index=pool)
        kept = coef[coef != 0]
        t = thr(y, so)
        sq, sh = m.predict_proba(Q[pool])[:, 1], m.predict_proba(H[pool])[:, 1]
        S[name], TH[name] = sh, t
        rows.append({"model": name, "C": C, "kept": len(kept),
                     "ratio kept (std. coef)": f"{coef.get('RE_win', np.nan):+.2f}" if "RE_win" in pool else "-",
                     "MB OOF AUC": round(roc_auc_score(y, so), 3), "QC dev AUC": round(roc_auc_score(yq, sq), 3),
                     "QC dev FE": f"{int((sq[yq == 0] > t).sum())}/{(yq == 0).sum()}",
                     "held-back AUC": round(roc_auc_score(yh, sh), 3),
                     "held-back FE": f"{int((sh[yh == 0] > t).sum())}/{(yh == 0).sum()}",
                     "held-back recall": f"{100 * (sh[yh == 1] > t).mean():.0f}%"})
        if name == "I2 (reproduced)":
            print("reproduced I2 keeps:", sorted(kept.index) == sorted(I2F), f"({len(kept)} features)")
    pd.set_option("display.width", 250)
    print("\n" + pd.DataFrame(rows).set_index("model").to_string())
    print("team's reported I2 held-back: AUC 0.874, forest errors 2/59, recall 46%")

    gh = H.block.values
    bl = np.unique(gh)
    idx = {b: np.where(gh == b)[0] for b in bl}
    rng = np.random.default_rng(2026)
    boots = []
    while len(boots) < 2000:
        ii = np.concatenate([idx[b] for b in rng.choice(bl, len(bl))])
        if len(set(yh[ii])) == 2:
            boots.append(ii)
    f0 = yh == 0
    print("\nPaired held-back comparisons (0.25 deg block bootstrap):")
    for a, b in [("SAG (team REF)", "I2 (reproduced)"), ("I2 (reproduced)", "I2 pool + ratio"),
                 ("I2 (reproduced)", "I2's 14 + ratio"), ("SAG (team REF)", "I2's 14 + ratio")]:
        d = np.array([roc_auc_score(yh[i], S[b][i]) - roc_auc_score(yh[i], S[a][i]) for i in boots])
        eA, eB = S[a][f0] > TH[a], S[b][f0] > TH[b]
        fixed, new = int((eA & ~eB).sum()), int((eB & ~eA).sum())
        p_mc = binomtest(min(fixed, new), fixed + new, 0.5).pvalue if fixed + new else 1.0
        print(f"  {b:18s} - {a:16s}: AUC {roc_auc_score(yh, S[b]) - roc_auc_score(yh, S[a]):+.3f} "
              f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], one-sided p {np.mean(d <= 0):.3f} | "
              f"forest errors fixed/new {fixed}/{new} (McNemar p {p_mc:.2f})")


if __name__ == "__main__":
    main()
