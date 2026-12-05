"""Budget-aware optimal classification tree (budget_aware_OCT) on master v5.

The v5 OCT (v5_tree_models.ipynb) was tuned on AUC, and the <= 5% forest cutoff was applied only
afterwards. With 16 leaves that left one leaf below the cutoff. Here the tree is tuned for the
budget itself:

  * selection metric = plantations caught on the QC out-of-fold scores at the cutoff that calls at
    most 5% of QC forests plantation (the deck's operating point), instead of AUC;
  * a forest weight w_f >= 1 multiplies the training weight of every forest row, so the tree pays more
    for putting forests in plantation leaves and is pushed toward pure plantation leaves;
  * grid: forest weight x minbucket x depth 1-6. IAI still tunes its complexity penalty inside each fit.

Everything else is the v5 protocol: same rows, folds, base weights, cutoff rule, final fits and test
sets (shared code from models_trained_new_data/common.py, IAI fits from helper_train_iai_v5.jl).
Selecting on the same out-of-fold scores that set the cutoff is optimistic, so a nested check is
reported too: the cutoff is set on four folds' QC scores and applied to the fifth.

Run from models/:  python budget_aware_OCT.py
Writes aggregate CSVs and figures to budget_aware_OCT_results/ (no per-point data).
"""
import os, sys, subprocess, tempfile, shutil, warnings, itertools, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", message=".*matmul.*")
sys.path.insert(0, os.path.abspath("../models_trained_new_data"))
import common
from common import (SEED, MAX_FOREST_ERROR, load, feature_sets, make_folds, sample_weights, Prep,
                    threshold_max_forest_error, outcomes, auc_ci)

common.DATA = "../Master Data/master_features_v5.csv"   # local only (git-ignored); never commit it
OUT = "budget_aware_OCT_results"
os.makedirs(OUT, exist_ok=True)
np.random.seed(SEED)

# `julia +1.11.6/IAI/3.2.2` (as in the v5 notebook) is blocked by Windows Application Control on some
# machines; the IAI system-image loader can be called directly instead. Override with IAI_JULIA.
IAI_JULIA = os.environ.get("IAI_JULIA", "julia +1.11.6/IAI/3.2.2").split(" ")
HELPER = os.path.abspath("helper_train_iai_v5.jl")
FS = "no lh_"                              # the tree shown in the deck (no MapBiomas land-history features)
FOREST_WEIGHTS = [1, 1.5, 2, 3, 5, 8]
MINBUCKETS = [20, 50]
MAX_DEPTH = 6
N_PROC = int(os.environ.get("IAI_PROCS", "6"))

# ------------------------------------------------------------------ data (same checks as v5)
df = load()
train = df[df.role == "train"].reset_index(drop=True)
cols = feature_sets(df)[FS]
assert len(cols) == 26
FOLDS = make_folds(train)
y, is_qc = train.label_forest.to_numpy(), train.is_qc.to_numpy()
yq = y[is_qc]
fit_for_qc_test = train[~train.mb_near_qc_test].reset_index(drop=True)
qc_test = df[df.role == "qc_test"]
mb_test = df[(df.role == "mb_test") & df.filter_pass]
region_test = df[(df.role == "region_test") & df.filter_pass]
assert (len(qc_test), int(qc_test.label_forest.sum())) == (169, 59) and len(mb_test) == 932 and len(region_test) == 24680


class Filled(Prep):
    """Median fill learned on the fit rows, no scaling (as in v5_tree_models)."""
    def x(self, d):
        return self._fill(d[self.cols].to_numpy(float)).astype(np.float32)


def weights(d, wf):
    w = sample_weights(d)
    return np.where(d.label_forest.to_numpy() == 1, w * wf, w)


def write_job(root, job, d_fit, wf, to_score):
    prep = Filled(d_fit, cols)
    os.makedirs(os.path.join(root, job), exist_ok=True)
    pd.DataFrame(prep.x(d_fit), columns=cols).assign(y=d_fit.label_forest.to_numpy(), w=weights(d_fit, wf)) \
      .to_csv(os.path.join(root, job, "train.csv"), index=False)
    for k, d in to_score.items():
        pd.DataFrame(prep.x(d), columns=cols).to_csv(os.path.join(root, job, f"score_{k}.csv"), index=False)


def run_root(root, minbucket):
    t = time.time()
    r = subprocess.run(IAI_JULIA + [HELPER, root, str(MAX_DEPTH), str(minbucket)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr[-3000:]
    return root, time.time() - t


def tag(wf, mb):
    return f"w{str(wf).replace('.', 'p')}_mb{mb}"


def budget_caught(p, yy):
    """Plantations caught at the cutoff that calls at most 5% of forests plantation."""
    t = threshold_max_forest_error(p, yy)
    return float(((p < t) & (yy == 0)).sum() / (yy == 0).sum()), float(((p < t) & (yy == 1)).sum() / (yy == 1).sum())


def nested_caught(oof):
    """Cutoff set on the other four folds' QC scores, applied to the held-out fold."""
    caught = forest_err = 0
    for k, f in enumerate(FOLDS):
        other = np.concatenate([g["va"] for j, g in enumerate(FOLDS) if j != k])
        t = threshold_max_forest_error(oof[other], y[other])
        p, yy = oof[f["va"]], y[f["va"]]
        caught += ((p < t) & (yy == 0)).sum(); forest_err += ((p < t) & (yy == 1)).sum()
    return caught / (yq == 0).sum(), forest_err / (yq == 1).sum()


# ------------------------------------------------------------------ 1. CV grid
base = tempfile.mkdtemp(prefix="iai_budget_")        # per-point files: outside the repo, deleted at the end
print("IAI work folder:", base)
roots = []
for wf, mb in itertools.product(FOREST_WEIGHTS, MINBUCKETS):
    root = os.path.join(base, tag(wf, mb)); roots.append((root, mb))
    for k, f in enumerate(FOLDS):
        write_job(root, f"fold{k}", train.iloc[f["tr"]], wf, {"val": train.iloc[f["va"]]})

with ThreadPoolExecutor(N_PROC) as ex:
    for root, secs in ex.map(lambda a: run_root(*a), roots):
        print(f"{os.path.basename(root)}: {secs / 60:.1f} min", flush=True)

rows, oofs = [], {}
for wf, mb in itertools.product(FOREST_WEIGHTS, MINBUCKETS):
    root = os.path.join(base, tag(wf, mb))
    oof = {d: np.full(len(train), np.nan) for d in range(1, MAX_DEPTH + 1)}
    for k, f in enumerate(FOLDS):
        p = pd.read_csv(os.path.join(root, f"fold{k}", "p_val.csv"))
        for d in oof:
            oof[d][f["va"]] = p[f"depth_{d}"].to_numpy()
    for d, o in oof.items():
        oofs[(wf, mb, d)] = o
        pq = o[is_qc]
        c, fe = budget_caught(pq, yq)
        nc, nfe = nested_caught(o)
        rows.append({"forest weight": wf, "minbucket": mb, "depth": d, "caught at <=5% (CV)": c,
                     "forest err (CV)": fe, "caught (nested cutoff)": nc, "forest err (nested cutoff)": nfe,
                     "QC val AUC": roc_auc_score(yq, pq),
                     "mean fold AUC": np.mean([roc_auc_score(y[f["va"]], o[f["va"]]) for f in FOLDS]),
                     "distinct scores": len(np.unique(pq))})
grid = pd.DataFrame(rows)
grid.round(4).to_csv(f"{OUT}/tuning_grid.csv", index=False)

# selection: most plantations caught at <= 5% forest in CV; ties -> AUC, then smaller tree
best = grid.sort_values(["caught at <=5% (CV)", "QC val AUC", "depth"], ascending=[False, False, True]).iloc[0]
WF, MB, DEPTH = float(best["forest weight"]), int(best["minbucket"]), int(best["depth"])
WF = int(WF) if WF.is_integer() else WF
print("\nTop 10 settings by plantations caught at <= 5% forest (CV):")
print(grid.sort_values("caught at <=5% (CV)", ascending=False).head(10).round(3).to_string(index=False))
print(f"\nChosen: forest weight {WF}, minbucket {MB}, depth {DEPTH}")

# reference: the v5 OCT setting (weight 1, minbucket 20, depth chosen on AUC) re-run in this grid
ref = grid[(grid["forest weight"] == 1) & (grid.minbucket == 20)]
ref = ref.loc[ref["mean fold AUC"].idxmax()]

oof_best = oofs[(WF, MB, DEPTH)]
THR = threshold_max_forest_error(oof_best[is_qc], yq)
oof_ref = oofs[(1, 20, int(ref.depth))]
THR_REF = threshold_max_forest_error(oof_ref[is_qc], yq)

val_rows = []
for name, o, thr, setting in [("budget_aware_OCT", oof_best, THR, f"forest weight {WF}, minbucket {MB}, depth {DEPTH}"),
                              ("OCT tuned on AUC (v5 rule)", oof_ref, THR_REF, f"forest weight 1, minbucket 20, depth {int(ref.depth)}")]:
    pq = o[is_qc]; auc, lo, hi = auc_ci(yq, pq)
    nc, nfe = nested_caught(o)
    val_rows.append({"model": name, "setting": setting, "QC val AUC [95% CI]": f"{auc:.3f} [{lo:.3f}–{hi:.3f}]",
                     "threshold": thr, **{k: v for k, v in outcomes(pq, yq, thr).items() if not k.startswith("_")},
                     "caught, nested cutoff": f"{nc:.1%}", "forest err, nested cutoff": f"{nfe:.1%}"})
val = pd.DataFrame(val_rows)
val.to_csv(f"{OUT}/validation_results.csv", index=False)
print("\n" + val.drop(columns=["threshold"]).to_string(index=False))

# ------------------------------------------------------------------ 2. final fits (frozen) and test sets
froot = os.path.join(base, "final")
write_job(froot, "final_qc", fit_for_qc_test, WF, {"qctest": qc_test})
write_job(froot, "final_mb", train, WF, {"mbtest": mb_test, "regiontest": region_test})
run_root(froot, MB)
nodes = pd.read_csv(os.path.join(froot, "final_mb", f"tree_depth_{DEPTH}_nodes.csv"))
nodes.to_csv(f"{OUT}/tree_nodes.csv", index=False)
pd.DataFrame([{"model": "budget_aware_OCT", "features": FS, "forest weight": WF, "minbucket": MB,
               "depth": DEPTH, "threshold P(forest)": THR}]).to_csv(f"{OUT}/frozen_settings.csv", index=False)

SETS = {"qc_test (all)": (qc_test, "final_qc", "qctest"),
        "qc_test: old QC": (qc_test[qc_test.set == "qc"], "final_qc", "qctest"),
        "qc_test: November QC": (qc_test[qc_test.set == "qcnov"], "final_qc", "qctest"),
        "mb_test (south+southeast)": (mb_test, "final_mb", "mbtest"),
        "region_test (all)": (region_test, "final_mb", "regiontest")}
full = {"qctest": qc_test, "mbtest": mb_test, "regiontest": region_test}
test_rows = []
for set_name, (d, job, key) in SETS.items():
    p = pd.read_csv(os.path.join(froot, job, f"p_{key}.csv"))[f"depth_{DEPTH}"].to_numpy()
    p = pd.Series(p, index=full[key].index).loc[d.index].to_numpy()
    yy = d.label_forest.to_numpy()
    auc, lo, hi = auc_ci(yy, p, n_boot=2000 if len(d) < 5000 else 300)
    test_rows.append({"test set": set_name, "model": "budget_aware_OCT", "AUC": auc, "AUC 95% CI": f"[{lo:.3f}–{hi:.3f}]",
                      **{k: v for k, v in outcomes(p, yy, THR).items() if not k.startswith("_")}})
test = pd.DataFrame(test_rows)
# the v5 models on the same test sets, for comparison (already frozen and scored in v5_tree_models)
v5 = pd.read_csv("v5_tree_results/test_results.csv")
v5 = v5[v5.model.isin(["OCT | no lh_", "Ridge LR | no lh_", "XGBoost | no lh_", "SAG alone"]) & v5["test set"].isin(SETS)]
both = pd.concat([test, v5], ignore_index=True)
both.to_csv(f"{OUT}/test_results.csv", index=False)
for s in ["qc_test (all)", "mb_test (south+southeast)", "region_test (all)"]:
    print(f"\n=== {s} ===")
    print(both[both["test set"] == s][["model", "AUC", "AUC 95% CI", "plantations caught", "forests called plantation"]]
          .round(3).to_string(index=False))

# ------------------------------------------------------------------ 3. figure: caught at <= 5% by depth and weight
fig, axes = plt.subplots(1, len(MINBUCKETS), figsize=(13, 4.8), sharey=True)
shades = plt.cm.Reds(np.linspace(0.35, 0.95, len(FOREST_WEIGHTS)))
for ax, mb in zip(axes, MINBUCKETS):
    for wf, c in zip(FOREST_WEIGHTS, shades):
        g = grid[(grid["forest weight"] == wf) & (grid.minbucket == mb)]
        ax.plot(g.depth, 100 * g["caught at <=5% (CV)"], "o-", color="#750014" if wf == WF and mb == MB else c,
                lw=2.5 if wf == WF and mb == MB else 1.2, label=f"forest weight {wf}")
    ax.set(title=f"minbucket {mb}", xlabel="Tree depth (levels)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Plantations caught at ≤ 5% forest (%, QC CV)")
axes[-1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/caught_by_depth_and_weight.png", dpi=150)

shutil.rmtree(base, ignore_errors=True)
print("\nDone. Results in", OUT)
