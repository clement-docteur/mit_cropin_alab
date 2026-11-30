"""Model checks on master table v5: which interpretable model to use, and which regions to train on.

Exploratory notes for the team's model work (Nathan, 28 Nov). Everything here uses only the training rows and the
fixed spatial folds (cv_fold); no test set is touched, except part 3, which reads the MapBiomas lockbox points.

Main metric: share of QC plantations caught when at most 5% of QC forests are called plantation (6 of 136),
from out-of-fold scores. AUC as a tiebreaker.

  1. search      ridge, lasso, elastic net, shallow trees and small feature subsets; with and without
                 MapBiomas-derived features; three QC weights  -> results/search_all.csv
  2. robustness  bootstrap intervals, 10 other random fold splits, nested feature selection  -> results/search_robust.csv
  3. regions     train on south + southeast vs all regions  -> results/region_compare.csv

Usage: python model_checks.py <master_features_v5.csv> [search|robustness|regions|all]   (all: about 10 minutes)
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings('ignore')
D = pd.read_csv(sys.argv[1])
PART = sys.argv[2] if len(sys.argv) > 2 else 'all'
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(RESULTS, exist_ok=True)

NOT_FEATURES = {'nc_wc_dist_nontree_m', 'nc_D_cc_n_breaks', 'nc_D_lt_n_vertices', 'nc_chm_mean_r15', 'nc_chm_stdDev_r15',
                'rh_forest_since_1985', 'nc_A_SAG'}          # edge-only, dropped CCDC, benchmark-only, tested veto, SAG baseline
ALL = [c for c in D.columns if c.startswith(('nc_', 'mm_', 'rh_', 'lh_')) and c not in NOT_FEATURES]
MAPBIOMAS_DERIVED = ['nc_H_mapbiomas10m_plantation', 'lh_natural_run_years', 'lh_n_changes', 'lh_ever_open']
NO_MB = [f for f in ALL if f not in MAPBIOMAS_DERIVED]
SAG_ONLY = ['nc_A_SAG']

QC = D[(D.set != 'mb') & (D.role == 'train')].reset_index(drop=True)
MB = D[(D.set == 'mb') & (D.role == 'train')].reset_index(drop=True)
y_qc = QC.label.values
N_FOREST = int((y_qc == 0).sum())
K5, K10 = int(0.05 * N_FOREST), int(0.10 * N_FOREST)


# ---------- shared pieces ----------

def make_model(kind='logit', C=1.0, penalty='l2', l1_ratio=None, depth=3, leaf=10):
    if kind == 'tree':
        return make_pipeline(SimpleImputer(strategy='median'),
                             DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0))
    solver = 'lbfgs' if penalty == 'l2' else 'saga'
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(C=C, penalty=penalty, solver=solver, l1_ratio=l1_ratio, max_iter=5000))


def fit(model, mb, qc, feats, qc_share=0.5, region_weights=False):
    """QC rows carry `qc_share` of the total weight; optionally each MapBiomas region gets the same total weight."""
    w_mb = np.ones(len(mb))
    if region_weights:
        for r in mb.region.unique():
            m = (mb.region == r).values
            w_mb[m] = 1.0 / m.sum()
    w = np.r_[(1 - qc_share) * w_mb / w_mb.sum(), np.full(len(qc), qc_share / len(qc))]
    X, y = pd.concat([mb[feats], qc[feats]]), np.r_[mb.label.values, qc.label.values]
    return model.fit(X, y, **{model.steps[-1][0] + '__sample_weight': w * len(y)})


def out_of_fold(feats, mb=MB, qc_folds=None, qc_share=0.5, region_weights=False, **model_args):
    """Score each QC fold with a model trained on the other folds, minus MapBiomas points in the fold's 0.5-degree cells."""
    folds = QC.cv_fold.values if qc_folds is None else qc_folds
    scores = np.full(len(QC), np.nan)
    for k in range(5):
        test = folds == k
        m = mb[~mb.cell05.isin(set(QC.cell05[test]))]
        model = fit(make_model(**model_args), m, QC[~test], feats, qc_share, region_weights)
        scores[test] = model.predict_proba(QC.loc[test, feats])[:, 1]
    return scores


def caught_at(y, s, k):
    """Share of plantations scored above the k-th highest forest (k forests called plantation)."""
    forest = np.sort(s[y == 0])[::-1]
    return float(((s > forest[k]) & (y == 1)).sum() / (y == 1).sum())


def metrics(s, y=y_qc):
    return {'caught_5pct': caught_at(y, s, K5), 'caught_10pct': caught_at(y, s, K10), 'auc': roc_auc_score(y, s)}


def bootstrap(s, reference, n=1000, seed=0):
    """Resample QC spatial groups: 95% intervals of caught_5pct and of its gain over the reference score."""
    groups = QC.qc_group.values
    index = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    rng = np.random.default_rng(seed)
    a, d = [], []
    for _ in range(n):
        i = np.concatenate([index[g] for g in rng.choice(list(index), len(index))])
        k = int(0.05 * (y_qc[i] == 0).sum())
        a.append(caught_at(y_qc[i], s[i], k))
        d.append(a[-1] - caught_at(y_qc[i], reference[i], k))
    return f'{np.percentile(a, 2.5):.2f}-{np.percentile(a, 97.5):.2f}', f'{np.percentile(d, 2.5):+.2f} to {np.percentile(d, 97.5):+.2f}'


def other_folds(seed):
    """Another random assignment of QC groups to 5 folds."""
    g = QC.qc_group.unique()
    a = dict(zip(np.random.default_rng(seed).permutation(g), np.arange(len(g)) % 5))
    return QC.qc_group.map(a).values


# ---------- 1. search ----------

def search():
    rows = []
    def run(name, fset, feats, **args):
        rows.append({'model': name, 'features': fset, 'n_features': len(feats), **args, **metrics(out_of_fold(feats, **args))})
    for f in ['nc_A_SAG', 'nc_B_SAG_SON', 'rh_s_std', 'nc_nfw', 'nc_H_mapbiomas10m_plantation']:
        run(f'single: {f}', 'single', [f])
    for fset, feats in [('all', ALL), ('no MapBiomas-derived', NO_MB)]:
        for qs in [0.25, 0.5, 0.75]:
            for C in np.logspace(-3, 1, 9):
                run('ridge', fset, feats, qc_share=qs, C=C, penalty='l2')
                run('lasso', fset, feats, qc_share=qs, C=C, penalty='l1')
                for r in [0.25, 0.5, 0.75]:
                    run('elastic net', fset, feats, qc_share=qs, C=C, penalty='elasticnet', l1_ratio=r)
            for depth in [2, 3, 4]:
                for leaf in [5, 10, 20, 40]:
                    run(f'tree, depth {depth}', fset, feats, qc_share=qs, kind='tree', depth=depth, leaf=leaf)
    R = pd.DataFrame(rows).sort_values(['caught_5pct', 'auc'], ascending=False)
    R.to_csv(os.path.join(RESULTS, 'search_all.csv'), index=False)
    print(R.head(15).round(3).to_string(index=False))


# ---------- 2. robustness ----------

def forward_selection(pool, n_steps, train_folds, test_fold):
    """Greedy forward selection using only the QC folds in `train_folds`."""
    chosen = []
    for _ in range(n_steps):
        best = None
        for f in [f for f in pool if f not in chosen]:
            s, y = [], []
            for j in train_folds:
                test = QC.cv_fold.values == j
                train_qc = QC[~test & (QC.cv_fold.values != test_fold)]
                mb = MB[~MB.cell05.isin(set(QC.cell05[test]))]
                s.append(fit(make_model(), mb, train_qc, chosen + [f]).predict_proba(QC.loc[test, chosen + [f]])[:, 1])
                y.append(y_qc[test])
            s, y = np.concatenate(s), np.concatenate(y)
            key = (round(caught_at(y, s, int(0.05 * (y == 0).sum())), 3), roc_auc_score(y, s))
            if best is None or key > best[0]:
                best = (key, f)
        chosen.append(best[1])
    return chosen


def robustness():
    candidates = {
        'Lasso, all features': (ALL, dict(qc_share=0.75, C=10 ** -1.5, penalty='l1')),
        'Ridge, all features': (ALL, dict(qc_share=0.75, C=0.1)),
        'Ridge, no MapBiomas-derived': (NO_MB, dict(qc_share=0.75, C=10 ** -1.5)),
        'Ridge, default settings': (ALL, dict()),
        'Tree depth 4, no MapBiomas-derived': (NO_MB, dict(qc_share=0.75, kind='tree', depth=4, leaf=20)),
        'SAG Sep-Nov alone': (['nc_B_SAG_SON'], dict()),
        "Cropin's SAG alone": (SAG_ONLY, dict()),
    }
    sag = out_of_fold(SAG_ONLY)
    rows = []
    for name, (feats, args) in candidates.items():
        s = out_of_fold(feats, **args)
        ci, gain = bootstrap(s, sag)
        other = [metrics(out_of_fold(feats, qc_folds=other_folds(seed), **args)) for seed in range(1, 11)]
        rows.append({'model': name, 'n_features': len(feats), **metrics(s), 'caught_5pct 95% CI': ci, 'gain vs SAG 95% CI': gain,
                     'other splits caught_5pct mean': np.mean([o['caught_5pct'] for o in other]),
                     'other splits caught_5pct sd': np.std([o['caught_5pct'] for o in other])})
        print(name, 'done')
    # small models without optimism: features are chosen inside each outer fold
    nested = {n: np.full(len(QC), np.nan) for n in range(1, 7)}
    for k in range(5):
        chosen = forward_selection(NO_MB, 6, [j for j in range(5) if j != k], k)
        test = QC.cv_fold.values == k
        mb = MB[~MB.cell05.isin(set(QC.cell05[test]))]
        for n in range(1, 7):
            nested[n][test] = fit(make_model(), mb, QC[~test], chosen[:n]).predict_proba(QC.loc[test, chosen[:n]])[:, 1]
        print('fold', k, 'picked', chosen)
    for n, s in nested.items():
        ci, gain = bootstrap(s, sag)
        rows.append({'model': f'nested forward selection, {n} features', 'n_features': n, **metrics(s),
                     'caught_5pct 95% CI': ci, 'gain vs SAG 95% CI': gain})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RESULTS, 'search_robust.csv'), index=False)
    print(R.round(3).to_string(index=False))


# ---------- 3. training regions ----------

def regions():
    mb_all = D[(D.set == 'mb') & (D.split == 'dev') & D.train_eligible.fillna(False).astype(bool)]
    lockbox_se = D[(D.role == 'mb_test') & D.filter_pass.fillna(False).astype(bool)]
    lockbox_other = D[(D.role == 'region_test') & (D.split == 'lockbox') & D.filter_pass.fillna(False).astype(bool)]
    setups = {'A: south + southeast': (mb_all[mb_all.region.isin(['south', 'southeast'])], False),
              'C: all regions': (mb_all, False),
              'B: all regions, regions weighted equally': (mb_all, True)}
    rows = []
    for fset, feats in [('all', ALL), ('no MapBiomas-derived', NO_MB)]:
        for name, (mb, by_region) in setups.items():
            s = out_of_fold(feats, mb=mb, region_weights=by_region)
            threshold = np.sort(s[y_qc == 0])[::-1][K5]
            final = fit(make_model(), mb, QC, feats, region_weights=by_region)
            row = {'features': fset, 'setup': name, 'MapBiomas training rows': len(mb), **metrics(s)}
            for label, T in [('south/southeast lockbox', lockbox_se), ('other-region lockbox', lockbox_other)]:
                p = final.predict_proba(T[feats])[:, 1] > threshold
                row[f'{label}: forests called plantation'] = f'{(p & (T.label == 0)).sum()}/{(T.label == 0).sum()}'
                row[f'{label}: plantations caught'] = f'{(p & (T.label == 1)).sum()}/{(T.label == 1).sum()}'
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RESULTS, 'region_compare.csv'), index=False)
    print(R.round(3).T.to_string())


if __name__ == '__main__':
    for name, part in [('search', search), ('robustness', robustness), ('regions', regions)]:
        if PART in (name, 'all'):
            part()
