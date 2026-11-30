"""Shared code for the v5 models (used by 01_train_validate and 02_test).

Follows "Master feature table v5 - README": rows by `role`, fixed `cv_fold`, validation on QC
training rows only, threshold = at most 5% of QC forests called plantation.
Target: label_forest = 1 - label (1 = natural forest, 0 = plantation).
"""
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint

DATA = "../master_features_v5.csv"
SEED = 0
MAX_EPOCHS, PATIENCE, MIN_DELTA = 200, 20, 0.001
MAX_FOREST_ERROR = 0.05            # at most 5% of QC forests called plantation (README)

# Never features: ids, labels, splits, locations, flags, and the v5 bookkeeping columns
META = ["uid", "id", "set", "role", "cv_fold", "label", "label_forest", "split", "train_eligible",
        "filter_pass", "region", "biome", "state", "chunk", "lon", "lat", "block", "qc_group", "cell05",
        "mb_near_qc_test", "asof_year", "agree", "border", "area_ha", "clear_month", "tree_ndvi_summer",
        "tree_filter_pass", "team_pid", "nc_wc_dist_nontree_m", "overlap_train_50m", "near_old_m",
        "near_old_uid", "label_conflict", "dup_group", "dup_first", "clearing_detected"]
EXCLUDE = ["nc_H_mapbiomas10m_plantation",                     # circular; MapBiomas-map baseline only
           "rh_forest_since_1985",                             # veto rule that did not help
           "nc_A_SAG", "nc_chm_mean_r15", "nc_chm_stdDev_r15",  # Cropin's baseline inputs
           "nc_D_cc_n_breaks", "nc_D_lt_n_vertices"]           # CCDC/LandTrendr: README says leave out
MB_DERIVED = ["lh_natural_run_years", "lh_n_changes", "lh_ever_open"]   # MapBiomas-derived (README: with and without)


def load():
    df = pd.read_csv(DATA, low_memory=False)
    df["label_forest"] = 1 - df["label"]                       # flip: forest = 1, plantation = 0
    df["filter_pass"] = df["filter_pass"].astype(str).eq("True")
    df["is_qc"] = df["set"].isin(["qc", "qcnov"])
    return df


def feature_sets(df):
    feats = [c for c in df.columns if c not in META + EXCLUDE + ["is_qc"]]
    return {"all": feats, "no lh_": [c for c in feats if c not in MB_DERIVED]}


def make_folds(train):
    """README workflow. Fold k: validate on QC training rows with cv_fold == k; train on all other
    training rows, minus MapBiomas rows in the same 0.5-degree cell (cell05) as those QC rows."""
    qc = train["is_qc"].to_numpy()
    folds = []
    for k in range(5):
        va = np.where(qc & (train["cv_fold"] == k).to_numpy())[0]
        near = ~qc & train["cell05"].isin(set(train["cell05"].iloc[va])).to_numpy()
        keep = np.ones(len(train), bool); keep[va] = False; keep &= ~near
        folds.append({"tr": np.where(keep)[0], "va": va, "n_mb_dropped": int(near.sum())})
    return folds


def sample_weights(d):
    """Class-balance weight n / (2 n_class), then QC rows rescaled so that together they carry the
    same total weight as the MapBiomas rows (QC = half of the training weight)."""
    y, qc = d["label_forest"].to_numpy(), d["is_qc"].to_numpy()
    w = np.where(y == 1, len(y) / (2 * (y == 1).sum()), len(y) / (2 * (y == 0).sum()))
    w[qc] *= w[~qc].sum() / w[qc].sum()
    return w


# ---------------------------------------------------------------- neural net (from nn_optuna_cv.ipynb)
class MLP(nn.Module):
    def __init__(self, n_in, hidden, n_layers, dropout):
        super().__init__()
        layers, d = [], n_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def to_tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def train_nn(X_tr, y_tr, w_tr, p, n_epochs, X_va=None, y_va=None):
    """Up to n_epochs of weighted BCE + group-lasso L1 on the first layer. With validation data
    (QC rows): early-stop on its AUC and return (best_auc, best_epoch). Without: return the net."""
    torch.manual_seed(SEED)
    model = MLP(X_tr.shape[1], p["hidden"], p["n_layers"], p["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    bce = nn.BCEWithLogitsLoss(reduction="none")
    loader = DataLoader(TensorDataset(to_tensor(X_tr), to_tensor(y_tr), to_tensor(w_tr)),
                        batch_size=p["batch_size"], shuffle=True)
    best_auc, best_epoch, bad = 0.0, 0, 0
    for epoch in range(n_epochs):
        model.train()
        for xb, yb, wb in loader:
            opt.zero_grad()
            loss = (bce(model(xb), yb) * wb).sum() / wb.sum()
            loss = loss + p["l1"] * model.net[0].weight.norm(dim=0).sum()
            loss.backward(); opt.step()
        if X_va is None:
            continue
        auc = roc_auc_score(y_va, nn_predict(model, X_va))
        if auc > best_auc + MIN_DELTA:
            best_auc, best_epoch, bad = auc, epoch + 1, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return (best_auc, best_epoch) if X_va is not None else model


def nn_predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(to_tensor(X))).numpy()


# ---------------------------------------------------------------- fitted models
def logreg(penalty, C):
    if penalty == "none":                              # unpenalized (for significance / elimination)
        return LogisticRegression(penalty=None, max_iter=10000)
    if penalty == "l2":
        return LogisticRegression(C=C, max_iter=5000)
    return LogisticRegression(penalty="l1", C=C, solver="saga", max_iter=20000, tol=1e-3)


class Prep:
    """Median imputation + standardisation, both learned on the rows d only."""

    def __init__(self, d, cols):
        self.cols = cols
        X = d[cols].to_numpy(float)
        self.med = np.nanmedian(X, axis=0)
        self.sc = StandardScaler().fit(self._fill(X))

    def _fill(self, X):
        return np.where(np.isnan(X), self.med, X)

    def z(self, d):
        return self.sc.transform(self._fill(d[self.cols].to_numpy(float))).astype(np.float32)

    def n_imputed(self, d):
        return int(d[self.cols].isna().any(axis=1).sum())


class Fitted(Prep):
    """A model fitted on rows d: Prep learned on d, then LR or NN. .predict(df) returns P(forest)."""

    def __init__(self, d, cols, kind, **kw):
        super().__init__(d, cols)
        self.kind, self.kw = kind, kw
        Z, y, w = self.z(d), d["label_forest"].to_numpy(), sample_weights(d)
        if kind == "lr":
            self.model = logreg(kw["penalty"], kw.get("C", 1.0)).fit(Z, y, sample_weight=w)
        else:
            self.model = train_nn(Z, y.astype(np.float32), w, kw["params"], kw["epochs"])

    def predict(self, d):
        Z = self.z(d)
        return self.model.predict_proba(Z)[:, 1] if self.kind == "lr" else nn_predict(self.model, Z)


class SagAlone:
    """Cropin's SAG (nc_A_SAG) as the score; direction set on training QC; median-imputed."""

    def __init__(self, d):
        s = d["nc_A_SAG"].to_numpy(float)
        self.med = np.nanmedian(s)
        qc = d["is_qc"].to_numpy()
        self.sign = 1.0 if roc_auc_score(d["label_forest"][qc], np.where(np.isnan(s), self.med, s)[qc]) >= 0.5 else -1.0
        self.cols = ["nc_A_SAG"]

    def n_imputed(self, d):
        return int(d["nc_A_SAG"].isna().sum())

    def predict(self, d):
        s = d["nc_A_SAG"].to_numpy(float)
        return self.sign * np.where(np.isnan(s), self.med, s)


# ---------------------------------------------------------------- thresholds and metrics
def threshold_max_forest_error(p, y, max_rate=MAX_FOREST_ERROR):
    """Highest threshold t (forest if p >= t) that calls at most max_rate of forests plantation."""
    pf = np.sort(p[y == 1])
    k = int(np.floor(max_rate * len(pf) + 1e-9))     # forests allowed below t
    return pf[k]


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = proportion_confint(k, n, method="wilson")
    return k / n, lo, hi


def outcomes(p, y, t):
    """The README's four outcomes at threshold t, with counts and Wilson 95% intervals."""
    called_forest = p >= t
    n_pl, n_fo = int((y == 0).sum()), int((y == 1).sum())
    k = {"plantations caught": int((~called_forest & (y == 0)).sum()),
         "plantations missed (called forest)": int((called_forest & (y == 0)).sum()),
         "forests kept": int((called_forest & (y == 1)).sum()),
         "forests called plantation": int((~called_forest & (y == 1)).sum())}
    out = {}
    for name, cnt in k.items():
        n = n_pl if name.startswith("plantations") else n_fo
        r, lo, hi = wilson(cnt, n)
        out[name] = f"{r:.1%} ({cnt}/{n}) [{lo:.1%}–{hi:.1%}]" if n else "–"
        out["_" + name] = r
    return out


def auc_ci(y, p, n_boot=2000, seed=SEED):
    """AUC with a bootstrap 95% interval (resampling rows)."""
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    rng, aucs = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            aucs.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)
