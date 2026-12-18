"""Step 4 (MapBiomas): feature rows for the MapBiomas points, from the step2_export_brazil.js exports.

Same definitions as master table v3, as-of year 2022. The Sentinel-2 features are computed here from the monthly
medians (features.s2_features); on the 2,254 southern points this reproduces v3 exactly.

Usage:
  python step4_build_brazil.py <exports folder> <points_brazil.csv> <out folder>
The exports folder holds m10_<chunk>.csv, static_<chunk>.csv, l30_<chunk>.csv and hansen.csv. Chunks without an m10
file are skipped (in our run the south came from master table v3 instead).
Writes (holds labels: keep local): brazil_features.csv, brazil_alphaearth.csv
"""
import glob
import os
import sys
import numpy as np
import pandas as pd
import features as F

EXPORTS, POINTS, OUT = sys.argv[1:4]
ASOF = 2022
read = lambda path: pd.read_csv(path).drop(columns=['system:index', '.geo'], errors='ignore').drop_duplicates('uid')
P = pd.read_csv(POINTS)

chunks = sorted(os.path.basename(f)[len('m10_'):-len('.csv')] for f in glob.glob(os.path.join(EXPORTS, 'm10_*.csv')))
missing = [f'{kind}_{c}.csv' for c in chunks for kind in ('static', 'l30')
           if not os.path.exists(os.path.join(EXPORTS, f'{kind}_{c}.csv'))]
assert not missing, f'exports missing: {missing}'
hansen = read(os.path.join(EXPORTS, 'hansen.csv')).set_index('uid').histogram

parts = []
for chunk in chunks:
    monthly = read(os.path.join(EXPORTS, f'm10_{chunk}.csv'))
    static = read(os.path.join(EXPORTS, f'static_{chunk}.csv'))
    l30 = read(os.path.join(EXPORTS, f'l30_{chunk}.csv'))
    X = P[P.chunk == chunk].reset_index(drop=True)

    s2 = F.s2_features(monthly, ASOF).assign(uid=monthly.uid.values)
    X = X.merge(s2, on='uid', how='left').merge(static, on='uid', how='left')
    X['nc_A_SAG'] = F.sag(X, 'sg_')                       # Cropin's SAG, Oct 2021 - Jan 2022
    X['tree_ndvi_summer'] = X['su_NDVI']                  # tree filter: summer NDVI > 0.6
    X['tree_filter_pass'] = X.tree_ndvi_summer > 0.6

    L = l30.set_index('uid').reindex(X.uid)
    for k, v in F.history_features(L, ASOF).items():
        X[k] = v
    for c in ['nc_D_cc_n_breaks', 'nc_D_lt_n_vertices']:  # empty where the 30 m task ran without CCDC
        X[c] = L[c].values if c in L.columns else np.nan
    X['nc_hansen_tc2000'] = L.tc2000_30.values            # tree cover 2000 sampled at 30 m, as in v3
    X['nc_D_h_total_loss_px'] = [F.hansen_loss_pixels(hansen.get(u, ''), ASOF) for u in X.uid]
    parts.append(X)
    print(f'{chunk}: {len(X)} points, median clear months {int(monthly.filter(like="_B8").notna().sum(1).median() / 2)} of 36')

X = pd.concat(parts, ignore_index=True)
X['set'], X['asof_year'] = 'mb', ASOF
X['train_eligible'] = (X.split == 'dev') & (X.agree >= 2) & X.tree_filter_pass

feature_cols = ['nc_B_SAG_SON', 'nc_B_SAG_phase_sin', 'mm_SAG_win', 'nc_wi3_NDMI', 'nc_su3_NDMI', 'nc_sg3_NDVI', 'mm_NDVI_win',
                'mm_B6_win', 'mm_B8A_win', 'nc_B_NDRE_phase_sin', 'nc_B_SWIR_phase_sin', 'nc_B_SWIR_phase_cos', 'nc_E_eth_h',
                'nc_E_eth_sd50', 'nc_F_VHminusVV_median', 'nc_F_VH_median', 'nc_D_max_nbr_drop', 'nc_D_cc_n_breaks',
                'nc_D_years_continuous_forest', 'nc_D_lt_n_vertices', 'nc_D_ndvi_1985_89', 'nc_D_h_total_loss_px', 'nc_nfw',
                'nc_H_mapbiomas10m_plantation', 'rh_n_cycles', 'rh_s_std', 'rh_s_frac_below_forest', 'rh_abrupt_start',
                'nc_hansen_tc2000', 'lh_natural_run_years', 'lh_n_changes', 'lh_ever_open', 'nc_A_SAG', 'rh_forest_since_1985']
info = ['uid', 'id', 'set', 'split', 'label', 'train_eligible', 'block', 'asof_year', 'agree', 'border', 'state', 'region',
        'biome', 'chunk', 'lon', 'lat', 'tree_ndvi_summer', 'tree_filter_pass']
os.makedirs(OUT, exist_ok=True)
X[info + feature_cols].to_csv(os.path.join(OUT, 'brazil_features.csv'), index=False)
X[['uid', 'id', 'set', 'split', 'region'] + [c for c in X.columns if c.startswith('ae_A')]] \
    .to_csv(os.path.join(OUT, 'brazil_alphaearth.csv'), index=False)
print('\n', X.groupby(['region', 'label']).size().unstack(fill_value=0).rename(columns={0: 'forest', 1: 'plantation'}).to_string())
