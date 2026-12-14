"""AUC comparison: Julia's models (ridge LR, lasso LR, neural net, history + spectral average, from
models/nov_test_models.ipynb on main) and Clement's (random forest, optimal tree, from
interpretable_model_V2_v4_OCT_RF.ipynb), against SAG alone, all on the SAME rows, folds and features.

Two feature sets, both used by every model:
- "all": the 32 v4 candidate features minus nc_H_mapbiomas10m_plantation (circular: it is the
  MapBiomas map itself), i.e. exactly Julia's 31 features;
- "selected": the reduced set from interpretable_model_V2_v4_OCT_RF.ipynb, section 4 (drops the
  MapBiomas-derived features, the weaker of each |Spearman| >= 0.8 pair, and features whose RF
  permutation AUC drop on held-out QC is < 0.001), rebuilt here with the same code.

Shared setup (from the V2 notebook): role == 'train' rows (1 QC polygon without radar data dropped),
spatially blocked 5-fold GroupKFold on `block` (seed 0), target = plantation. Each model keeps its
own recipe (Julia: median-impute + standardise, sample weights QC x class balance with w tuned by
ridge, C tuned by QC-validation AUC, Optuna 30 trials for the nets; Clement: RF grid, OCT depth 1-5
by QC out-of-fold AUC).

Reported: AUC on the 413 QC training polygons (out-of-fold) and on the 153 unique November QC
polygons (scored once, final model refit on all training rows), with 95% spatial block bootstrap CIs.
Outputs (aggregate only): models/model_comparison/auc_comparison.{csv,png} and run_config.json
(feature sets, QC weight and chosen settings, read by model_comparison_deck.py).

Run from models/:  python compare_models_auc.py      (about 50 min; set RUN_IAI = False to skip OCT)
"""
import json, os, subprocess, tempfile, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn, optuna
from torch.utils.data import TensorDataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message=".*matmul.*")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")   # 'penalty' deprecation notices (sklearn 1.8)
warnings.filterwarnings("ignore", message=".*penalty is deprecated.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "model_comparison"); os.makedirs(OUT, exist_ok=True)
SEED, N_TRIALS, MAX_EPOCHS, PATIENCE, MIN_DELTA = 0, 30, 200, 20, 0.001
RUN_IAI = True
IAI_JULIA = ["julia", "+1.11.6/IAI/3.2.2"]
np.random.seed(SEED); torch.manual_seed(SEED)

# ---------------------------------------------------------------- data, folds (V2 notebook)
df = pd.read_csv(os.path.join(HERE, "..", "Master Data", "master_features_v4.csv"))
X32 = list(df.loc[:, "nc_B_SAG_SON":"lh_ever_open"].columns)
MB_DERIVED = ["nc_H_mapbiomas10m_plantation", "lh_natural_run_years", "lh_n_changes", "lh_ever_open"]
SAG, Y = "nc_A_SAG", "label"   # label 1 = plantation
train = df[df.role == "train"].dropna(subset=X32).reset_index(drop=True)
test = df[(df.role == "test_nov") & (df.dup_first == True)].reset_index(drop=True)
is_qc = (train.set == "qc").to_numpy()
y, y_test = train[Y].to_numpy(), test[Y].to_numpy()
train["fold"] = -1
for k, (_, o) in enumerate(GroupKFold(n_splits=5, shuffle=True, random_state=0).split(train, groups=train.block)):
    train.loc[o, "fold"] = k
FOLDS = [(np.flatnonzero(train.fold != k), np.flatnonzero(train.fold == k)) for k in range(5)]
print(f"train {len(train)} rows ({is_qc.sum()} QC), test {len(test)} unique November polygons")

# ---------------------------------------------------------------- feature selection (V2 notebook, section 4)
rf_grid = [dict(max_features=mf, min_samples_leaf=msl) for mf in ["sqrt", 0.2, 0.33] for msl in [1, 5, 20]]

def rf(params):
    return RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1, **params)

def rf_oof(cols, params):
    p = np.zeros(len(train))
    for tr, va in FOLDS:
        p[va] = rf(params).fit(train.loc[tr, cols], y[tr]).predict_proba(train.loc[va, cols])[:, 1]
    return p

def tune_rf(cols):
    runs = [(g, rf_oof(cols, g)) for g in rf_grid]
    return max(runs, key=lambda r: roc_auc_score(y[is_qc], r[1][is_qc]))

def rf_permutation(cols, params, n_repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    drops = pd.DataFrame(0.0, index=range(5), columns=cols)
    for k, (tr, va) in enumerate(FOLDS):
        m = rf(params).fit(train.loc[tr, cols], y[tr])
        q = va[is_qc[va]]
        Xo, yo = train.loc[q, cols].reset_index(drop=True), y[q]
        base = roc_auc_score(yo, m.predict_proba(Xo)[:, 1])
        for c in cols:
            sh = []
            for _ in range(n_repeats):
                Xs = Xo.copy(); Xs[c] = rng.permutation(Xs[c].to_numpy())
                sh.append(roc_auc_score(yo, m.predict_proba(Xs)[:, 1]))
            drops.loc[k, c] = base - np.mean(sh)
    return drops.mean()

def top_pairs(cols):
    C = train[cols].corr(method="spearman")
    iu = np.triu_indices(len(cols), 1)
    pairs = pd.DataFrame({"a": C.index[iu[0]], "b": C.columns[iu[1]], "rho": C.values[iu]})
    return pairs.reindex(pairs.rho.abs().sort_values(ascending=False).index)

print("Rebuilding the selected feature set (RF tuning + permutation on all 32)...")
rf_params32, _ = tune_rf(X32)
perm = rf_permutation(X32, rf_params32)
dropped = {c: "MapBiomas-derived" for c in MB_DERIVED}
for _, r in top_pairs([c for c in X32 if c not in dropped]).iterrows():
    if abs(r.rho) < 0.8:
        break
    if r.a in dropped or r.b in dropped:
        continue
    weak, strong = (r.a, r.b) if perm[r.a] < perm[r.b] else (r.b, r.a)
    dropped[weak] = f"correlated with {strong} (rho {r.rho:.2f})"
for c in X32:
    if c not in dropped and perm[c] < 0.001:
        dropped[c] = f"RF permutation AUC drop {perm[c]:.4f} < 0.001"
FEATURE_SETS = {"All features": [c for c in X32 if c != "nc_H_mapbiomas10m_plantation"],
                "Selected features": [c for c in X32 if c not in dropped]}
for k, v in FEATURE_SETS.items():
    print(f"{k} ({len(v)}): {v}")

# ---------------------------------------------------------------- Julia's recipe: LR and NN
def prep(X_fit, *others):
    med = np.nanmedian(X_fit, axis=0)
    fill = lambda X: np.where(np.isnan(X), med, X)
    sc = StandardScaler().fit(fill(X_fit))
    return [sc.transform(fill(X)).astype(np.float32) for X in (X_fit, *others)]

y_f = 1 - y   # Julia models forest as the positive class; scores are flipped back to plantation below
N_MB, N_QC = int((~is_qc).sum()), int(is_qc.sum())

def sample_weights(idx, w):
    yy = y_f[idx]
    cls = np.where(yy == 1, len(yy) / (2 * (yy == 1).sum()), len(yy) / (2 * (yy == 0).sum()))
    return np.where(is_qc[idx], w, 1.0) * cls

C_GRID = list(np.logspace(-3, 2, 11))

def logreg(pen, C):
    if pen == "l2":
        return LogisticRegression(C=C, max_iter=5000)
    return LogisticRegression(penalty="l1", C=C, solver="saga", max_iter=20000, tol=1e-3)

def cv_logreg(cols, pen, C, w):
    X = train[cols].to_numpy(np.float64)
    oof, qc_aucs = np.zeros(len(train)), []
    for tr, va in FOLDS:
        Xtr, Xva = prep(X[tr], X[va])
        oof[va] = logreg(pen, C).fit(Xtr, y_f[tr], sample_weight=sample_weights(tr, w)).predict_proba(Xva)[:, 1]
        q = va[is_qc[va]]
        qc_aucs.append(roc_auc_score(y_f[q], oof[q]))
    return oof, np.mean(qc_aucs)

def tune_C(cols, pen, w):
    return max(C_GRID, key=lambda C: cv_logreg(cols, pen, C, w)[1])

def threshold_at_recall(p, yt, target):
    pf = np.sort(p[yt == 1])[::-1]
    return pf[int(np.ceil(target * len(pf) - 1e-9)) - 1]

TARGET_RECALL = (1 - train.loc[is_qc, "nc_H_mapbiomas10m_plantation"].to_numpy())[y_f[is_qc] == 1].mean()

def choose_w(cols):
    """Julia's rule: per w, tune C (ridge), then lowest QC OOF FP rate at MapBiomas recall, ties by AUC."""
    rows = []
    for w in [1.0, N_MB / N_QC, 10.0, 30.0]:
        oof, auc = cv_logreg(cols, "l2", tune_C(cols, "l2", w), w)
        pq, yq = oof[is_qc], y_f[is_qc]
        fp = float((pq[yq == 0] >= threshold_at_recall(pq, yq, TARGET_RECALL)).mean())
        rows.append((fp, -auc, w))
    return sorted(rows)[0][2]

def fit_lr(cols, pen, w):
    C = tune_C(cols, pen, w)
    oof, _ = cv_logreg(cols, pen, C, w)
    X, Xt = train[cols].to_numpy(np.float64), test[cols].to_numpy(np.float64)
    Xtr, Xte = prep(X, Xt)
    m = logreg(pen, C).fit(Xtr, y_f, sample_weight=sample_weights(np.arange(len(train)), w))
    return 1 - oof, 1 - m.predict_proba(Xte)[:, 1], f"C={C:.3g}"

class MLP(nn.Module):
    def __init__(self, n_in, hidden, n_layers, dropout):
        super().__init__()
        layers, d = [], n_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]; d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

def train_model(X_tr, y_tr, w_tr, p, n_epochs, X_va=None, y_va=None):
    torch.manual_seed(SEED)
    model = MLP(X_tr.shape[1], p["hidden"], p["n_layers"], p["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    bce = nn.BCEWithLogitsLoss(reduction="none")
    loader = DataLoader(TensorDataset(T(X_tr), T(y_tr), T(w_tr)), batch_size=p["batch_size"], shuffle=True)
    best_auc, best_ep, bad = 0.0, 0, 0
    for epoch in range(n_epochs):
        model.train()
        for xb, yb, wb in loader:
            opt.zero_grad()
            loss = (bce(model(xb), yb) * wb).sum() / wb.sum() + p["l1"] * model.net[0].weight.norm(dim=0).sum()
            loss.backward(); opt.step()
        if X_va is None:
            continue
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(y_va, torch.sigmoid(model(T(X_va))).numpy())
        if auc > best_auc + MIN_DELTA:
            best_auc, best_ep, bad = auc, epoch + 1, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return (best_auc, best_ep) if X_va is not None else model

def nn_predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(T(X))).numpy()

def fit_nn(cols, w, label):
    X, Xt = train[cols].to_numpy(np.float64), test[cols].to_numpy(np.float64)

    def objective(trial):
        p = {"hidden": trial.suggest_int("hidden", 16, 128, log=True),
             "n_layers": trial.suggest_int("n_layers", 1, 3),
             "dropout": trial.suggest_float("dropout", 0.0, 0.5),
             "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
             "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
             "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
             "l1": trial.suggest_float("l1", 1e-6, 1e-2, log=True)}
        aucs, eps = [], []
        for k, (tr, va) in enumerate(FOLDS):
            q = va[is_qc[va]]
            Xtr, Xq = prep(X[tr], X[q])
            auc, ep = train_model(Xtr, y_f[tr], sample_weights(tr, w), p, MAX_EPOCHS, Xq, y_f[q])
            aucs.append(auc); eps.append(ep)
            trial.report(np.mean(aucs), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("epochs", int(round(np.mean(eps))))
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.optimize(objective, n_trials=N_TRIALS)
    p, n_ep = study.best_trial.params, study.best_trial.user_attrs["epochs"]
    oof = np.zeros(len(train))
    for tr, va in FOLDS:
        Xtr, Xva = prep(X[tr], X[va])
        oof[va] = nn_predict(train_model(Xtr, y_f[tr], sample_weights(tr, w), p, n_ep), Xva)
    Xall, Xte = prep(X, Xt)
    final = train_model(Xall, y_f, sample_weights(np.arange(len(train)), w), p, n_ep)
    print(f"  {label}: {p['n_layers']}x{p['hidden']}, {n_ep} epochs")
    return 1 - oof, 1 - nn_predict(final, Xte), f"{p['n_layers']}x{p['hidden']}, {n_ep} ep"

# ---------------------------------------------------------------- Clement's OCT (IAI through Julia)
def fit_oct(cols):
    d = tempfile.mkdtemp(prefix="iai_")   # outside the repo: one row per point
    train[cols].assign(y=y, fold=train.fold).to_csv(os.path.join(d, "train.csv"), index=False)
    test[cols].assign(y=y_test).to_csv(os.path.join(d, "test.csv"), index=False)
    run = subprocess.run(IAI_JULIA + [os.path.join(HERE, "helper_train_iai_cv.jl"), d, "5", "20"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert run.returncode == 0, run.stderr[-1500:]
    oof, pt = pd.read_csv(os.path.join(d, "oof.csv")), pd.read_csv(os.path.join(d, "p_test.csv"))
    depth = max(oof.columns, key=lambda c: roc_auc_score(y[is_qc], oof.loc[is_qc, c]))
    return oof[depth].to_numpy(), pt[depth].to_numpy(), depth.replace("_", " ")

# ---------------------------------------------------------------- run every model on both sets
scores = {("SAG alone", "-"): (train[SAG].to_numpy(), test[SAG].to_numpy(), "no fit")}
W_CHOSEN = {}
for fs, cols in FEATURE_SETS.items():
    print(f"\n=== {fs} ({len(cols)}) ===")
    w = choose_w(cols); W_CHOSEN[fs] = w; print(f"  QC weight w = {w:.2f}")
    scores[("Ridge LR", fs)] = fit_lr(cols, "l2", w)
    scores[("Lasso LR", fs)] = fit_lr(cols, "l1", w)
    scores[("Neural net", fs)] = fit_nn(cols, w, "Neural net")
    hist = [c for c in cols if c.startswith(("rh_", "lh_", "nc_D_", "nc_nfw"))]
    spec = [c for c in cols if c not in hist]
    h, s = fit_nn(hist, w, "History-only net"), fit_nn(spec, w, "Spectral-only net")
    scores[("History + spectral avg", fs)] = ((h[0] + s[0]) / 2, (h[1] + s[1]) / 2, "equal weights")
    params, p = tune_rf(cols)
    scores[("Random forest", fs)] = (p, rf(params).fit(train[cols], y).predict_proba(test[cols])[:, 1],
                                     f"{params['max_features']}/{params['min_samples_leaf']}")
    if RUN_IAI:
        try:
            scores[("Optimal tree", fs)] = fit_oct(cols)
        except Exception as e:
            print("  OCT skipped:", type(e).__name__, str(e)[:500])
    print("  done:", {m: round(roc_auc_score(y_test, v[1]), 3) for (m, f), v in scores.items() if f == fs})

# ---------------------------------------------------------------- AUC with spatial block bootstrap CIs
def auc_ci(p, yy, blocks, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if 0 < yy[idx].sum() < len(idx):
            boots.append(roc_auc_score(yy[idx], p[idx]))
    return roc_auc_score(yy, p), *np.quantile(boots, [0.025, 0.975])

rows = []
for (m, fs), (p_oof, p_test, setting) in scores.items():
    cv = auc_ci(p_oof[is_qc], y[is_qc], train.block.to_numpy()[is_qc])
    te = auc_ci(np.asarray(p_test, float), y_test, test.block.to_numpy())
    rows.append({"model": m, "features": fs, "n features": 1 if fs == "-" else len(FEATURE_SETS[fs]),
                 "setting": setting, "CV AUC (413 QC)": cv[0], "CV lo": cv[1], "CV hi": cv[2],
                 "Nov AUC (153)": te[0], "Nov lo": te[1], "Nov hi": te[2]})
res = pd.DataFrame(rows)
res.round(4).to_csv(os.path.join(OUT, "auc_comparison.csv"), index=False)
# everything model_comparison_deck.py needs to refit a model exactly as here (no per-row data)
with open(os.path.join(OUT, "run_config.json"), "w", encoding="utf-8") as f:
    json.dump({"feature_sets": FEATURE_SETS, "dropped_for_selected": dropped, "qc_weight": W_CHOSEN,
               "settings": {f"{m} | {fs}": v[2] for (m, fs), v in scores.items()}}, f, indent=2)
print("\n", res.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure
from plot_auc_comparison import plot
plot(res, os.path.join(OUT, "auc_comparison.png"))
print("saved", os.path.join(OUT, "auc_comparison.png"))
