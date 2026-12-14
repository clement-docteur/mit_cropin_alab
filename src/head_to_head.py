"""Head-to-head of every team model on the SAME test: the 207 QC held-back alerts (148 plantations, 59 forests).

Each model is trained the way its author built it (that is part of the model), but all are scored identically:
  * AUC on held-back, with a 95% block-bootstrap CI (2,000 resamples of spatial blocks);
  * one shared cutoff rule: hide 5% of MapBiomas lockbox forest (Clement's rule; lockbox is never trained on);
  * matched comparison: plantations caught when each model lets through exactly k of the 59 held-back forests.
Models:
  SAG (raw); MapBiomas 10 m map; Clement's CART / lasso / ridge (his 10 features, train dev, tuned on lockbox);
  I2 (L1 on team pool) trained on MapBiomas only and with QC dev alerts (r = 0.25); Lean 4; Meera's 6;
  Sentinel-2-only GAM (r = 1); GAM on the team pool (r = 0.25); random forest on the team pool (like Julia's B1);
  neural nets from models/nn_optuna_cv.ipynb if data/processed/nn_heldback_scores.csv exists (see nn_heldback.py).
POST-HOC: the held-back half has been looked at before, so treat small differences as noise.
Run:  .venv/bin/python src/head_to_head.py     (aggregate output; writes docs/final_search/head_to_head.csv)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:1]
import final_search as F  # noqa: E402

warnings.filterwarnings("ignore")
M, H = F.M, F.H
L = M[(M.set == "mb") & (M.split == "lockbox")].reset_index(drop=True)
yh, yl = H.label.values, L.label.values          # label 1 = plantation; all scores below are "higher = plantation"
KS = [0, 1, 3, 6]

scores = {}   # name: (lockbox score or None, held-back score, note)

# 1. SAG and the MapBiomas map
scores["SAG (Cropin)"] = (L.nc_A_SAG.values, H.nc_A_SAG.values, "raw score, no training")
scores["MapBiomas 10 m map"] = (None, H.nc_H_mapbiomas10m_plantation.values.astype(float), "yes/no map")

# 2. Clement's models (models/interpretable_model_V1_less_features.ipynb), rebuilt in sklearn
CL = ["rh_s_std", "nc_nfw", "nc_B_SAG_SON", "nc_D_h_total_loss_px", "mm_B8A_win", "mm_SAG_win", "nc_wi3_NDMI",
      "nc_E_eth_h", "nc_D_ndvi_1985_89", "nc_hansen_tc2000"]
Dv = M[M.split == "dev"].dropna(subset=["nc_F_VH_median"])


def clement(make, grid):
    fits = [make(g).fit(Dv[CL], Dv.label) for g in grid]
    aucs = [roc_auc_score(yl, m.predict_proba(L[CL])[:, 1]) for m in fits]
    m = fits[int(np.argmax(aucs))]
    return m.predict_proba(L[CL])[:, 1], m.predict_proba(H[CL])[:, 1]


note = "Clement: train MB dev + QC dev, 10 features"
scores["Clement CART"] = (*clement(lambda d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=0), range(1, 6)), note)
for r, nm in [(1, "lasso"), (0, "ridge")]:
    mk = lambda C, r=r: make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=r, C=C, solver="liblinear", max_iter=5000))
    scores[f"Clement {nm}"] = (*clement(mk, list(np.logspace(-3, 2, 11))), note)

# 3. Models from the team / final search (src/final_search.py machinery)
FS = {
    "I2 (team, MapBiomas only)": ("L1 logistic", F.P_TEAM, 0.0),
    "I2 + QC alerts (r=0.25)": ("L1 logistic", F.P_TEAM, 0.25),
    "Lean 4 (Nathan)": ("L2 logistic (fixed set)", F.FIXED["Lean 4"], 0.0),
    "Meera's 6": ("L2 logistic (fixed set)", F.FIXED["Meera 6"], 0.0),
    "Sentinel-2 GAM + QC alerts (r=1)": ("spline GAM", F.S2, 1.0),
    "GAM on team pool + QC alerts (r=0.25)": ("spline GAM", F.P_TEAM, 0.25),
    "Random forest, team pool (like Julia's B1)": ("random forest", F.P_TEAM, 0.0),
}
for name, (fam, cols, r) in FS.items():
    D, w = F.train_set(F.Q, r)
    sh, m, _ = F.score({"family": fam, "cols": cols, "r": r}, D, w, H)
    scores[name] = (m.predict_proba(L[cols])[:, 1], sh, f"{fam}, r={r}")
    print("fitted", name, flush=True)

# 4. Neural nets (optional, written by src/nn_heldback.py)
nn = F.ROOT / "data/processed/nn_heldback_scores.csv"
if nn.exists():
    N = pd.read_csv(nn)
    for c in [c for c in N.columns if c.startswith("p_plant_")]:
        nm = c.replace("p_plant_", "")
        hb = N[N.split == "heldback"].set_index("uid").loc[H.uid, c].values
        lb = N[N.split == "lockbox"].set_index("uid").loc[L.uid, c].values
        scores[f"Neural net: {nm}"] = (lb, hb, "NN, train MB only")

# ----------------------------------------------------------------------------- scoring
gh = H.block.values
bl = np.unique(gh); idx = {b: np.where(gh == b)[0] for b in bl}
rng = np.random.default_rng(2026); boots = []
while len(boots) < 2000:
    ii = np.concatenate([idx[b] for b in rng.choice(bl, len(bl))])
    if len(set(yh[ii])) == 2:
        boots.append(ii)

nf, npl = int((yh == 0).sum()), int((yh == 1).sum())
rows = []
for name, (sl, sh, note) in scores.items():
    sh = np.asarray(sh, float)
    bs = [roc_auc_score(yh[i], sh[i]) for i in boots]
    row = {"model": name, "trained as": note, "AUC": round(roc_auc_score(yh, sh), 3),
           "95% CI": f"{np.percentile(bs, 2.5):.2f}-{np.percentile(bs, 97.5):.2f}"}
    t = 0.5 if sl is None else np.quantile(np.asarray(sl)[yl == 0], 0.95)
    row["lockbox rule: forests hidden"] = f"{int((sh[yh == 0] > t).sum())}/{nf}"
    row["lockbox rule: caught"] = f"{int((sh[yh == 1] > t).sum())}/{npl}"
    fs = np.sort(sh[yh == 0])[::-1]
    for k in KS:
        row[f"caught @ {k} forests"] = np.nan if sl is None else int((sh[yh == 1] > fs[k]).sum())
    rows.append(row)

R = pd.DataFrame(rows).sort_values("AUC", ascending=False)
R.to_csv(F.OUT / "head_to_head.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 20)
print(f"\nHeld-back QC alerts: {npl} plantations, {nf} forests\n")
print(R.to_string(index=False))
print("\nNot rerun (quoted): Clement optimal tree (IAI, needs Julia) 0.853, 57% caught, 5% hidden;"
      " team B5 (RF + AlphaEarth) 0.928, 2/59, 62%.")
