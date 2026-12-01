"""Apples-to-apples comparison of our GAM with the team's models, on the QC held-back half.

The final search's GAM (src/final_search.py) had two advantages over the team's models: QC dev in training (r = 1) and a cutoff
set on alerts. Here every model gets the SAME setup, run twice:
  Setup A, the team's way:  trained on MapBiomas only; cutoff = 5% forest error on MapBiomas out-of-fold scores.
  Setup B, the alert way:   trained on MapBiomas + QC dev (light weight r = 0.25, and equal weight r = 1); cutoff = 5% forest error on
                            QC dev out-of-fold scores (StratifiedGroupKFold over QC dev blocks, seeds 0-2, averaged).
Models (all on the team's master_features_v3 and windows):
  SAG; Lean 4; I2 (L1 on the team's 32-feature pool, as in their search); GAM on the team's pool (like their I3);
  Meera's 6 (L2); our GAM on Sentinel-2 features only; random forest on the team's pool (like their B1, no AlphaEarth);
  random forest without MapBiomas-derived features.
B5 (random forest + AlphaEarth) needs master_alphaearth_v3.csv, so it's quoted from the team (0.928, 2/59, 62%), not rerun.
POST-HOC: this is another look at the held-back half (see docs/final_search/RESULTS.md caveats). Treat differences as indicative.
Run:  .venv/bin/python src/apples_to_apples.py   (aggregate output; also writes docs/final_search/apples_to_apples.csv)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:1]
import final_search as F  # noqa: E402

warnings.filterwarnings("ignore")
MODELS = {
    "SAG (Cropin)": ("raw score (SAG)", ["nc_A_SAG"]),
    "Lean 4 (team)": ("L2 logistic (fixed set)", F.FIXED["Lean 4"]),
    "I2: L1 on team pool (team)": ("L1 logistic", F.P_TEAM),
    "GAM on team pool (like team's I3)": ("spline GAM", F.P_TEAM),
    "Meera's 6": ("L2 logistic (fixed set)", F.FIXED["Meera 6"]),
    "Our GAM, Sentinel-2 only": ("spline GAM", F.S2),
    "Random forest, team pool (like B1)": ("random forest", F.P_TEAM),
    "Random forest, no MapBiomas-derived": ("random forest", F.POOLS["NO_MB"]),
}
SETUPS = [("A: MapBiomas only, MB cutoff", 0.0, "mb"), ("B: + QC dev r=0.25, alert cutoff", 0.25, "qc"),
          ("B: + QC dev r=1, alert cutoff", 1.0, "qc")]


def mb_cutoff(c, D, w):
    mb = (D.set == "mb").values
    Dm, wm, Dq, wq = D[mb].reset_index(drop=True), w[mb], D[~mb], w[~mb]
    so = np.full(len(Dm), np.nan)
    for tr, te in GroupKFold(5).split(Dm, Dm.label, Dm.gblock):
        so[te] = F.score(c, pd.concat([Dm.iloc[tr], Dq], ignore_index=True), np.concatenate([wm[tr], wq]), Dm.iloc[te])[0]
    return np.quantile(so[Dm.label.values == 0], 0.95, method="higher")


def qc_cutoff(c, r):
    yq, gq = F.Q.label.values, F.Q.gblock.values
    oof = np.zeros(len(F.Q))
    for seed in F.SEEDS:
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(F.Q, yq, gq):
            D, w = F.train_set(F.Q.iloc[tr], r)
            oof[te] += F.score(c, D, w, F.Q.iloc[te])[0]
    oof /= len(F.SEEDS)
    return np.quantile(oof[yq == 0], 0.95, method="higher"), roc_auc_score(yq, oof)


def main():
    H = F.H
    yh, gh = H.label.values, H.block.values
    nf = int((yh == 0).sum())
    bl = np.unique(gh); idx = {b: np.where(gh == b)[0] for b in bl}
    rng = np.random.default_rng(2026); boots = []
    while len(boots) < 2000:
        ii = np.concatenate([idx[b] for b in rng.choice(bl, len(bl))])
        if len(set(yh[ii])) == 2:
            boots.append(ii)
    rows, S = [], {}
    for setup, r, rule in SETUPS:
        for name, (fam, cols) in MODELS.items():
            if fam == "raw score (SAG)" and r > 0:
                continue
            c = {"family": fam, "cols": cols, "r": r}
            D, w = F.train_set(F.Q, r)
            sh, _, nu = F.score(c, D, w, H)
            if rule == "mb":
                t = mb_cutoff(c, D, w); qa = np.nan
            else:
                t, qa = qc_cutoff(c, r)
            bs = [roc_auc_score(yh[i], sh[i]) for i in boots]
            fe = int((sh[yh == 0] > t).sum())
            S[(setup, name)] = sh
            rows.append({"setup": setup, "model": name, "features used": nu,
                         "held-back AUC": round(roc_auc_score(yh, sh), 3),
                         "95% CI": f"{np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}",
                         "forest errors": f"{fe}/{nf}", "plantations caught": f"{100 * (sh[yh == 1] > t).mean():.0f}%"})
            print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    out = []
    for setup, _, _ in SETUPS:
        base = (setup, "I2: L1 on team pool (team)")
        for name in MODELS:
            k = (setup, name)
            if k not in S or k == base:
                continue
            d = np.array([roc_auc_score(yh[i], S[k][i]) - roc_auc_score(yh[i], S[base][i]) for i in boots])
            out.append({"setup": setup, "model": name, "AUC vs I2": round(roc_auc_score(yh, S[k]) - roc_auc_score(yh, S[base]), 3),
                        "95% CI vs I2": f"{np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f}"})
    R = R.merge(pd.DataFrame(out), on=["setup", "model"], how="left")
    R.to_csv(F.OUT / "apples_to_apples.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 100)
    for setup, _, _ in SETUPS:
        print(f"\n{setup}\n" + R[R.setup == setup].drop(columns="setup").to_string(index=False))
    print("\nTeam's B5 (random forest + AlphaEarth, setup A): 0.928 [0.89-0.96], 2/59, 62% (quoted, not rerun)")


if __name__ == "__main__":
    main()
