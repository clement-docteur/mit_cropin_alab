"""Step 5: assemble master feature table v5.

Rows:
  - MapBiomas points, south: exactly the master table v3 rows
  - MapBiomas points, rest of Brazil: step4_build_brazil.py
  - Cropin QC: the 414 original polygons (from v3) and the 161 November polygons (step4_build_qc_nov.py), pooled

The `role` column decides how each row is used:
  train               MapBiomas points in the south and southeast that pass the filters, and 70% of the QC polygons
  qc_test             30% of the QC polygons, chosen by spatial group (seed 2026)
  mb_test             MapBiomas lockbox points in the south and southeast
  region_test         MapBiomas points in the north, centerwest and northeast (never used for training)
  excluded_*          filter failures, November duplicates, and November forest polygons next to an old plantation
`cv_fold` (0-4) gives fixed spatial cross-validation folds for the training rows.
`label` is 1 = plantation, 0 = forest; `label_forest` is the same target coded the other way (1 = forest).

Usage:
  python step5_make_master_v5.py <master_features_v3.csv> <master_alphaearth_v3.csv> <qc_nov_features.csv>
                                 <brazil_features.csv> <brazil_alphaearth.csv> <points_brazil.csv> <out folder>
Writes (holds labels and QC locations: share through the team Drive only): master_features_v5.csv, master_alphaearth_v5.csv
"""
import os
import sys
import numpy as np
import pandas as pd

V3, V3_AE, QC_NOV, BRAZIL, BRAZIL_AE, POINTS, OUT = sys.argv[1:8]
SEED, TEST_SHARE, K = 2026, 0.30, 5
TRAIN_REGIONS = ['south', 'southeast']    # see the data dictionary (section 5) for why
v3 = pd.read_csv(V3)
nov = pd.read_csv(QC_NOV)
brazil = pd.read_csv(BRAZIL)
points = pd.read_csv(POINTS)


def fix_text(s):
    """Biome names come out of the .dbf as UTF-8 read as Latin-1 (e.g. AMAZÃ\x94NIA)."""
    try:
        return s.encode('latin1').decode('utf-8')
    except (AttributeError, UnicodeError):
        return s


# ---------- MapBiomas rows ----------
south = v3[v3.set == 'mb'].merge(points[['uid', 'region', 'biome', 'chunk']], on='uid', how='left')
mb = pd.concat([south, brazil[~brazil.uid.isin(south.uid)]], ignore_index=True)
mb['biome'] = mb.biome.map(fix_text)
mb['filter_pass'] = (mb.agree >= 2) & mb.tree_filter_pass.fillna(False).astype(bool)
mb['role'] = np.where(mb.split == 'lockbox', 'mb_test',
                      np.where(mb.train_eligible.fillna(False).astype(bool), 'train', 'excluded_filter'))
mb.loc[~mb.region.isin(TRAIN_REGIONS) & mb.role.isin(['train', 'mb_test']), 'role'] = 'region_test'

# ---------- QC rows: original and November pooled ----------
nov = nov.assign(id=nov.nid, set='qcnov', split='test_nov', train_eligible=False,
                 overlap_train_50m=nov.near_old_m < 50,
                 block=np.floor(nov.lon / 0.25).astype(int).astype(str) + '_' + np.floor(nov.lat / 0.25).astype(int).astype(str))
qc = pd.concat([v3[v3.set == 'qc'], nov[[c for c in nov.columns if c in v3.columns or c in
                ['overlap_train_50m', 'near_old_m', 'near_old_uid', 'label_conflict', 'dup_group', 'dup_first', 'clearing_detected']]]],
               ignore_index=True)
qc['dup_first'] = qc.dup_first.astype('boolean').fillna(True)
qc['region'], qc['biome'], qc['chunk'] = 'south', np.nan, 'qc'
is_nov = qc.set == 'qcnov'
qc['role'] = np.where(is_nov & (qc.dup_first == False), 'excluded_duplicate',
                      np.where(is_nov & (qc.label_conflict == True), 'excluded_conflict', 'pending'))

# spatial group = 0.25-degree block; a November polygon within 50 m of an old one joins the old one's block
old_block = qc.set_index('uid').block
near = is_nov & (qc.near_old_m <= 50) & qc.near_old_uid.isin(old_block.index)
qc['qc_group'] = qc.block
qc.loc[near, 'qc_group'] = qc.loc[near, 'near_old_uid'].map(old_block)

# test set: try random orders of the groups, keep the draw closest to 30% of forests and 30% of plantations
pending = qc[qc.role == 'pending']
G = pending.groupby('qc_group').label.agg(n_forest=lambda s: (s == 0).sum(), n_plant=lambda s: (s == 1).sum())
target_f, target_p = TEST_SHARE * G.n_forest.sum(), TEST_SHARE * G.n_plant.sum()
best = None
for s in range(5000):
    order = np.random.default_rng(SEED + s).permutation(G.index)
    nf = n_p = 0
    chosen = []
    for g in order:
        if nf >= target_f and n_p >= target_p:
            break
        chosen.append(g)
        nf += G.n_forest[g]
        n_p += G.n_plant[g]
    error = abs(nf - target_f) / target_f + abs(n_p - target_p) / target_p
    if best is None or error < best[0]:
        best = (error, set(chosen))
qc.loc[(qc.role == 'pending') & qc.qc_group.isin(best[1]), 'role'] = 'qc_test'
qc.loc[qc.role == 'pending', 'role'] = 'train'


# ---------- cross-validation folds ----------
def assign_folds(weights, seed):
    """Spread groups over K folds, largest first, always into the lightest fold."""
    rng = np.random.default_rng(seed)
    groups = sorted(rng.permutation(np.array(weights.index, dtype=object)), key=lambda g: -weights[g])
    load, fold = np.zeros(K), {}
    for g in groups:
        k = int(np.argmin(load + rng.random(K) * 1e-6))
        fold[g] = k
        load[k] += weights[g]
    return fold

qc_weight = qc[qc.role == 'train'].groupby('qc_group').label.apply(lambda s: (s == 0).sum() + 0.3 * (s == 1).sum())
qc['cv_fold'] = qc.qc_group.map(assign_folds(qc_weight, SEED)).where(qc.role == 'train')
mb['cv_fold'] = mb.block.map(assign_folds(mb[mb.role == 'train'].groupby('block').size(), SEED + 1)).where(mb.role == 'train')
mb['qc_group'] = np.nan

# ---------- one table ----------
V5 = pd.concat([mb, qc], ignore_index=True)
V5['cell05'] = np.floor(V5.lon / 0.5).astype(int).astype(str) + '_' + np.floor(V5.lat / 0.5).astype(int).astype(str)
V5['mb_near_qc_test'] = (V5.set == 'mb') & V5.cell05.isin(set(V5.loc[V5.role == 'qc_test', 'cell05']))
V5['cv_fold'] = V5.cv_fold.astype('Int64')
V5['label_forest'] = 1 - V5.label              # same target, forest coded 1, for models that use forest as the positive class
info = ['uid', 'id', 'set', 'role', 'cv_fold', 'label', 'label_forest', 'split', 'train_eligible', 'filter_pass', 'region', 'biome', 'state',
        'chunk', 'lon', 'lat', 'block', 'qc_group', 'cell05', 'mb_near_qc_test', 'asof_year', 'agree', 'border', 'area_ha',
        'clear_month', 'tree_ndvi_summer', 'tree_filter_pass', 'team_pid']
features = [c for c in v3.columns if c.startswith(('nc_', 'mm_', 'rh_', 'lh_'))]
flags = ['overlap_train_50m', 'near_old_m', 'near_old_uid', 'label_conflict', 'dup_group', 'dup_first', 'clearing_detected']
V5 = V5[info + features + flags]
for c in ['overlap_train_50m', 'label_conflict', 'clearing_detected']:   # 1.0 / 0.0, empty for rows they don't apply to
    V5[c] = V5[c].astype(float)
os.makedirs(OUT, exist_ok=True)
V5.to_csv(os.path.join(OUT, 'master_features_v5.csv'), index=False)

# AlphaEarth (benchmark only), same rows
ae = [f'ae_A{j:02d}' for j in range(64)]
A = pd.concat([pd.read_csv(V3_AE)[['uid'] + ae], nov[['uid'] + ae], pd.read_csv(BRAZIL_AE)[['uid'] + ae]]).drop_duplicates('uid')
A = V5[['uid', 'id', 'set', 'role', 'cv_fold', 'region']].merge(A, on='uid', how='left')
A.to_csv(os.path.join(OUT, 'master_alphaearth_v5.csv'), index=False)

print(V5.groupby(['set', 'role']).label.value_counts().unstack(fill_value=0).rename(columns={0: 'forest', 1: 'plantation'}).to_string())
q = V5[V5.role.isin(['train', 'qc_test']) & (V5.set != 'mb')]
print('\nQC test share: forests %.3f, plantations %.3f' % tuple(
    (q[q.role == 'qc_test'].label == v).sum() / (q.label == v).sum() for v in (0, 1)))
print('rows', V5.shape, '| AlphaEarth rows missing:', int(A[ae[0]].isna().sum()))
