"""Part 0: what the existing CCDC break count tells us, before any new export. Aggregate output only."""
import sys
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv = sys.argv[:1]
import final_search as F
warnings.filterwarnings("ignore")
M = F.M; B = "nc_D_cc_n_breaks"
G = {"MapBiomas train": F.T, "QC dev": F.Q}
for n, d in G.items():
    d["has"] = (d[B] > 0).astype(int)
print("== share with no break, by class and state")
for n, d in G.items():
    print(n); print(d.assign(no=1 - d.has).pivot_table(index="state", columns="label", values="no", aggfunc=["mean", "size"]).round(2))
print("\n== AUC of break count by state")
for n, d in G.items():
    print(n, {s: round(roc_auc_score(g.label, g[B]), 2) for s, g in d.groupby("state") if g.label.nunique() == 2}, "all", round(roc_auc_score(d.label, d[B]), 3))
print("\n== overlap with other history features (Spearman with n_breaks), and AUC")
for c in ["nc_D_max_nbr_drop", "nc_D_years_continuous_forest", "nc_D_lt_n_vertices", "nc_D_h_total_loss_px", "nc_D_ndvi_1985_89", "rh_s_std", "nc_E_eth_h", "nc_A_SAG", "mm_SAG_win"]:
    r = [(round(spearmanr(d[B], d[c], nan_policy="omit")[0], 2)) for d in G.values()]
    a = [round(max(roc_auc_score(d.dropna(subset=[c]).label, d.dropna(subset=[c])[c]), 1 - roc_auc_score(d.dropna(subset=[c]).label, d.dropna(subset=[c])[c])), 2) for d in G.values()]
    print(f"{c:32s} rho MB/QC {r}  AUC MB/QC {a}")
print("\n== QC plantations: with vs without a break (medians; p = Mann-Whitney)")
q = F.Q[F.Q.label == 1]
for c in ["area_ha", "nc_E_eth_h", "nc_A_SAG", "mm_SAG_win", "nc_D_ndvi_1985_89", "nc_D_years_continuous_forest", "nc_D_h_total_loss_px", "nc_nfw", "lh_natural_run_years", "nc_hansen_tc2000"]:
    a, b = q[q.has == 0][c].dropna(), q[q.has == 1][c].dropna()
    print(f"{c:30s} no break {a.median():8.2f}  break {b.median():8.2f}  p {mannwhitneyu(a, b).pvalue:.3f}")
print("no break n", (q.has == 0).sum(), "break n", (q.has == 1).sum())
print("\n== SAG AUC on points WITHOUT any break")
for n, d in G.items():
    d0 = d[d.has == 0]
    print(n, {c: round(roc_auc_score(d0.label, d0[c].fillna(d0[c].median())), 3) for c in ["nc_A_SAG", "mm_SAG_win", "nc_wi3_NDMI"]}, "n", len(d0), "pl", int(d0.label.sum()))
print("\n== does break count add? QC-dev CV (3 seeds), trained with r = 0.25")
def cv(cols, fam="L1 logistic"):
    out = []
    for s in F.SEEDS:
        oof = np.zeros(len(F.Q))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(F.Q, F.Q.label, F.Q.gblock):
            D, w = F.train_set(F.Q.iloc[tr], 0.25)
            oof[te] = F.score({"family": fam, "cols": cols, "r": .25}, D, w, F.Q.iloc[te])[0]
        out.append(roc_auc_score(F.Q.label, oof))
    return np.mean(out)
CL = ["rh_s_std", "nc_nfw", "nc_B_SAG_SON", "nc_D_h_total_loss_px", "mm_B8A_win", "mm_SAG_win", "nc_wi3_NDMI", "nc_E_eth_h", "nc_D_ndvi_1985_89", "nc_hansen_tc2000"]
for n, cols in {"SAG": ["nc_A_SAG"], "Meera 6": F.FIXED["Meera 6"], "Clement 10": CL}.items():
    print(f"{n:12s} without {cv(cols):.3f}  with break count {cv(cols + [B]):.3f}")
no_b = [c for c in F.P_TEAM if c != B]
print(f"I2 team pool without {cv(no_b):.3f}  with break count {cv(no_b + [B]):.3f}")
