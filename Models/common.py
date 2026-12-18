"""Shared code for every model notebook: data, folds, weights, the 5% cutoff rule, metrics and plots.

All models use the same rows, folds, sample weights and cutoff rule, so their numbers can be compared.
Target: label_forest (1 = natural forest, 0 = plantation). Every model outputs a forest score, and a
polygon is called plantation when its score is below the cutoff.
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.proportion import proportion_confint

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "master_features_v5.csv")
SEED = 0
MAX_FOREST_ERROR = 0.05   # at most 5% of QC forests may be called plantation

# Columns that are never features: ids, labels, splits, locations and bookkeeping flags
META = ["uid", "id", "set", "role", "cv_fold", "label", "label_forest", "split", "train_eligible",
        "filter_pass", "region", "biome", "state", "chunk", "lon", "lat", "block", "qc_group", "cell05",
        "mb_near_qc_test", "asof_year", "agree", "border", "area_ha", "clear_month", "tree_ndvi_summer",
        "tree_filter_pass", "team_pid", "nc_wc_dist_nontree_m", "overlap_train_50m", "near_old_m",
        "near_old_uid", "label_conflict", "dup_group", "dup_first", "clearing_detected"]
EXCLUDE = ["nc_H_mapbiomas10m_plantation",                     # the MapBiomas map itself (baseline only)
           "rh_forest_since_1985",                             # tested as a rule, did not help
           "nc_A_SAG", "nc_chm_mean_r15", "nc_chm_stdDev_r15",  # Cropin's baseline inputs
           "nc_D_cc_n_breaks", "nc_D_lt_n_vertices"]           # CCDC / LandTrendr: missing in some regions
MB_DERIVED = ["lh_natural_run_years", "lh_n_changes", "lh_ever_open"]   # built from MapBiomas history

COLORS = {"model": "#750014", "model 2": "#C27A85", "SAG alone": "#8C8C8C", "MapBiomas 10 m map": "#000000"}


# ------------------------------------------------------------------ data
def load():
    df = pd.read_csv(DATA, low_memory=False)
    df["label_forest"] = 1 - df["label"]
    df["filter_pass"] = df["filter_pass"].astype(str).eq("True")
    df["is_qc"] = df["set"].isin(["qc", "qcnov"])
    return df


def load_splits():
    """Training rows and the three test sets, with row-count checks against the data dictionary."""
    df = load()
    expected = {("train", False): (3034, 628), ("train", True): (136, 256), ("qc_test", True): (59, 110),
                ("mb_test", False): (787, 223), ("region_test", False): (25535, 222)}
    for (role, qc), counts in expected.items():
        d = df[(df.role == role) & (df.is_qc == qc)]
        assert (int(d.label_forest.sum()), int((1 - d.label_forest).sum())) == counts, role

    train = df[df.role == "train"].reset_index(drop=True)
    tests = {"qc_test": df[df.role == "qc_test"],
             "mb_test": df[(df.role == "mb_test") & df.filter_pass],
             "region_test": df[(df.role == "region_test") & df.filter_pass]}
    assert len(tests["mb_test"]) == 932 and len(tests["region_test"]) == 24680
    assert not set(train.uid) & set(pd.concat(tests.values()).uid)   # no point in both train and test
    return df, train, tests


def feature_sets(df):
    feats = [c for c in df.columns if c not in META + EXCLUDE + ["is_qc"]]
    return {"all": feats, "no lh_": [c for c in feats if c not in MB_DERIVED]}


def make_folds(train):
    """Fold k validates on the QC training rows with cv_fold == k. It trains on every other training row,
    minus the MapBiomas rows in the same 0.5-degree cell (cell05) as those QC rows."""
    qc = train["is_qc"].to_numpy()
    folds = []
    for k in range(5):
        va = np.where(qc & (train["cv_fold"] == k).to_numpy())[0]
        near = ~qc & train["cell05"].isin(set(train["cell05"].iloc[va])).to_numpy()
        keep = np.ones(len(train), bool); keep[va] = False; keep &= ~near
        folds.append({"tr": np.where(keep)[0], "va": va})
    return folds


def sample_weights(d):
    """Both classes weigh the same, and the QC rows together carry half of the total weight."""
    y, qc = d["label_forest"].to_numpy(), d["is_qc"].to_numpy()
    w = np.where(y == 1, len(y) / (2 * (y == 1).sum()), len(y) / (2 * (y == 0).sum()))
    w[qc] *= w[~qc].sum() / w[qc].sum()
    return w


class Prep:
    """Median fill + standardisation, both learned on the fit rows only."""

    def __init__(self, d, cols):
        self.cols = cols
        X = d[cols].to_numpy(float)
        self.med = np.nanmedian(X, axis=0)
        self.sc = StandardScaler().fit(self._fill(X))

    def _fill(self, X):
        return np.where(np.isnan(X), self.med, X)

    def x(self, d):                      # median-filled only (for trees)
        return self._fill(d[self.cols].to_numpy(float)).astype(np.float32)

    def z(self, d):                      # median-filled and standardised
        return self.sc.transform(self._fill(d[self.cols].to_numpy(float))).astype(np.float32)


class SagAlone:
    """Baseline: Cropin's SAG value (nc_A_SAG) as the score. Its direction is set on the training QC rows."""

    def __init__(self, d):
        s = d["nc_A_SAG"].to_numpy(float)
        self.med = np.nanmedian(s)
        qc = d["is_qc"].to_numpy()
        auc = roc_auc_score(d["label_forest"][qc], np.where(np.isnan(s), self.med, s)[qc])
        self.sign = 1.0 if auc >= 0.5 else -1.0
        self.cols = ["nc_A_SAG"]

    def predict(self, d):
        s = d["nc_A_SAG"].to_numpy(float)
        return self.sign * np.where(np.isnan(s), self.med, s)


# ------------------------------------------------------------------ cross-validation
def run_cv(make, train, folds):
    """make(rows) -> fitted model. Returns out-of-fold scores (QC rows only) and the 5 fold models."""
    oof, models = np.full(len(train), np.nan), []
    for f in folds:
        m = make(train.iloc[f["tr"]])
        oof[f["va"]] = m.predict(train.iloc[f["va"]])
        models.append(m)
    return oof, models


def mean_fold_auc(oof, train, folds):
    y = train.label_forest.to_numpy()
    return np.mean([roc_auc_score(y[f["va"]], oof[f["va"]]) for f in folds])


def cv_perm_importance(fold_models, cols, train, folds, n_repeats=10):
    """Shuffle one feature in each fold's QC validation rows and average the drop in AUC."""
    rng, out = np.random.default_rng(SEED), {}
    for c in cols:
        drops = []
        for f, m in zip(folds, fold_models):
            d_va = train.iloc[f["va"]]; yy = d_va.label_forest.to_numpy()
            base = roc_auc_score(yy, m.predict(d_va))
            for _ in range(n_repeats):
                sh = d_va.copy(); sh[c] = rng.permutation(sh[c].to_numpy())
                drops.append(base - roc_auc_score(yy, m.predict(sh)))
        out[c] = np.mean(drops)
    return pd.Series(out)


# ------------------------------------------------------------------ cutoff and metrics
def threshold_max_forest_error(p, y, max_rate=MAX_FOREST_ERROR):
    """Highest cutoff t (forest if p >= t) that calls at most max_rate of the forests plantation."""
    pf = np.sort(p[y == 1])
    k = int(np.floor(max_rate * len(pf) + 1e-9))
    return pf[k]


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return k / n, lo, hi


def outcomes(p, y, t):
    """The four outcomes at cutoff t, as 'rate (count/n) [95% Wilson interval]'. Keys with _ hold the rate."""
    called_forest = p >= t
    n_pl, n_fo = int((y == 0).sum()), int((y == 1).sum())
    k = {"plantations caught": int((~called_forest & (y == 0)).sum()),
         "plantations missed": int((called_forest & (y == 0)).sum()),
         "forests kept": int((called_forest & (y == 1)).sum()),
         "forests called plantation": int((~called_forest & (y == 1)).sum())}
    out = {}
    for name, cnt in k.items():
        n = n_pl if name.startswith("plantations") else n_fo
        if n == 0:
            out[name], out["_" + name] = "–", np.nan
            continue
        r, lo, hi = wilson(cnt, n)
        out[name] = f"{r:.1%} ({cnt}/{n}) [{lo:.1%}–{hi:.1%}]"
        out["_" + name] = r
    return out


def auc_ci(y, p, n_boot=2000, seed=SEED):
    """AUC with a bootstrap 95% interval (resampling rows)."""
    rng, aucs = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            aucs.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def validation_table(results, train):
    """One row per model from its out-of-fold scores on the QC training polygons. Sets results[name]['thr']."""
    y, is_qc = train.label_forest.to_numpy(), train.is_qc.to_numpy()
    yq = y[is_qc]
    rows = []
    for name, r in results.items():
        pq = r["oof"][is_qc]
        r["thr"] = threshold_max_forest_error(pq, yq)
        auc, lo, hi = auc_ci(yq, pq)
        rows.append({"model": name, "setting": r["setting"], "QC val AUC [95% CI]": f"{auc:.3f} [{lo:.3f}–{hi:.3f}]",
                     "threshold": r["thr"], **outcomes(pq, yq, r["thr"])})
    mb_map = 1 - train.loc[is_qc, "nc_H_mapbiomas10m_plantation"].to_numpy()
    rows.append({"model": "MapBiomas 10 m map", "setting": "fixed map", **outcomes(mb_map, yq, 0.5)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ test sets
def test_sets(tests):
    """Test sets to report. qc_test is scored with the fit that left out MapBiomas rows near it."""
    qc, mb, reg = tests["qc_test"], tests["mb_test"], tests["region_test"]
    sets = {"qc_test (all)": (qc, "for_qc_test"),
            "qc_test: old QC": (qc[qc.set == "qc"], "for_qc_test"),
            "qc_test: November QC": (qc[qc.set == "qcnov"], "for_qc_test"),
            "mb_test (south+southeast)": (mb, "for_mb_region"),
            "region_test (all)": (reg, "for_mb_region")}
    for r in sorted(reg.region.unique()):
        sets[f"region_test: {r}"] = (reg[reg.region == r], "for_mb_region")
    return sets


def score_test_sets(scores, thresholds, tests):
    """scores(name, rows, fit) -> forest scores. Returns one row per (test set, model), plus the MapBiomas map."""
    rows = []
    for set_name, (d, fit) in test_sets(tests).items():
        yy = d.label_forest.to_numpy()
        n_boot = 2000 if len(d) < 5000 else 300            # region_test is large; fewer resamples suffice
        for name, thr in thresholds.items():
            p = scores(name, d, fit)
            auc, lo, hi = auc_ci(yy, p, n_boot=n_boot)
            rows.append({"test set": set_name, "model": name, "AUC": auc, "AUC 95% CI": f"[{lo:.3f}–{hi:.3f}]",
                         **outcomes(p, yy, thr)})
        mb_map = 1 - d["nc_H_mapbiomas10m_plantation"].to_numpy()
        rows.append({"test set": set_name, "model": "MapBiomas 10 m map", "AUC": np.nan, "AUC 95% CI": "",
                     **outcomes(mb_map, yy, 0.5)})
    return pd.DataFrame(rows)


def test_summary(res):
    """Plantations caught, forests called plantation and AUC on the three main test sets."""
    main = ["qc_test (all)", "mb_test (south+southeast)", "region_test (all)"]
    r = res[res["test set"].isin(main)]
    out = r.pivot(index="model", columns="test set", values="_plantations caught").add_prefix("caught | ").join(
          r.pivot(index="model", columns="test set", values="_forests called plantation").add_prefix("forest err | ")).join(
          r.pivot(index="model", columns="test set", values="AUC").add_prefix("AUC | "))
    return out.reindex(list(dict.fromkeys(res.model)))


def save_results(table, path):
    """Save a results table without the helper columns that start with _."""
    table.drop(columns=[c for c in table if c.startswith("_")]).to_csv(path, index=False)


def save_models(models, cutoffs, path):
    """Save the final models and their frozen cutoffs to one file (load with joblib.load).

    Each model has two fits: "for_qc_test" (without the MapBiomas rows near qc_test) and "for_mb_region" (all
    training rows). Use "for_mb_region" for new polygons: plantation when model.predict(d) < cutoff.
    The file holds trained models, so keep it out of git (it is large); the final model is also in Models/final_model/.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"models": models, "cutoffs": cutoffs}, path)


# ------------------------------------------------------------------ plots
def roc_panel(ax, scores, y, thresholds, colors, mb_map=None, title=""):
    """ROC with plantation as the positive class: x = forests called plantation, y = plantations caught.
    Dot = frozen cutoff, diamond = MapBiomas map, dotted line = 5% forest error."""
    for name, p in scores.items():
        fpr, tpr, _ = roc_curve(y == 0, -p)
        ls = "--" if "lh_" in name or name == "SAG alone" else "-"
        ax.plot(fpr, tpr, color=colors[name], lw=2, ls=ls, label=f"{name}  (AUC {roc_auc_score(y, p):.3f})")
        flag = p < thresholds[name]
        ax.plot(flag[y == 1].mean(), flag[y == 0].mean(), "o", color=colors[name], ms=7, mec="white", zorder=5)
    if mb_map is not None:
        ax.plot((mb_map[y == 1] == 0).mean(), (mb_map[y == 0] == 0).mean(), "D", color="black", ms=7,
                label="MapBiomas 10 m map", zorder=6)
    ax.plot([0, 1], [0, 1], color="#BDBDBD", lw=1, zorder=0)
    ax.axvline(MAX_FOREST_ERROR, color="#6E6E6E", ls=":", lw=1)
    ax.text(MAX_FOREST_ERROR + 0.01, 0.03, "5% of forests called plantation", color="#6E6E6E", fontsize=9)
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Forests called plantation (share of real forests)")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


def plot_roc_validation(results, train, names, colors, path):
    y, is_qc = train.label_forest.to_numpy(), train.is_qc.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    roc_panel(ax, {n: results[n]["oof"][is_qc] for n in names}, y[is_qc], {n: results[n]["thr"] for n in names},
              colors, 1 - train.loc[is_qc, "nc_H_mapbiomas10m_plantation"].to_numpy(),
              f"Cross-validation on {int(is_qc.sum())} QC training polygons (dot = cutoff)")
    ax.set_ylabel("Plantations caught (share of real plantations)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.show()


def plot_roc_test(scores, thresholds, tests, names, colors, path):
    sets = test_sets(tests)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)
    for ax, set_name in zip(axes, ["qc_test (all)", "mb_test (south+southeast)"]):
        d, fit = sets[set_name]; yy = d.label_forest.to_numpy()
        roc_panel(ax, {n: scores(n, d, fit) for n in names}, yy, thresholds, colors,
                  1 - d["nc_H_mapbiomas10m_plantation"].to_numpy(),
                  f"{set_name}: {int(yy.sum())} forests, {int((1 - yy).sum())} plantations (dot = cutoff)")
    axes[0].set_ylabel("Plantations caught (share of real plantations)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.show()


def plot_importance(imp, path, xlabel="QC validation AUC drop when shuffled (CV)"):
    """Horizontal bars per feature, one panel per column of imp. Burgundy = history features, blue = the rest."""
    order = imp.mean(axis=1).sort_values().index
    color = ["#750014" if c.startswith(("rh_", "lh_", "nc_D_", "nc_nfw")) else "#3B6EA8" for c in order]
    fig, axes = plt.subplots(1, imp.shape[1], figsize=(6 * imp.shape[1], 9), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], imp.columns):
        ax.barh(order, imp.loc[order, name], color=color)
        ax.axvline(0, c="gray", lw=0.8)
        ax.set(title=name, xlabel=xlabel)
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    axes[0][0].legend(handles=[Patch(color="#750014", label="history (rh_, lh_, nc_D_, nc_nfw)"),
                               Patch(color="#3B6EA8", label="spectral / radar / height")], loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.show()
