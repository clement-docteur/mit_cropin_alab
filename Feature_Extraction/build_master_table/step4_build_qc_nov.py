"""Step 4 (QC): feature rows for the November QC polygons, from the qc_nov_gee.js exports.

  1. Check: features at the 414 original QC points vs master table v3 (should match; reports any differences).
  2. Date each clearing from monthly NDVI (first drop of 0.20 below the median that lasts, NDVI < 0.65).
     The as-of year (last year features may use) is the year before the clearing; 2025 if no clearing is found.
  3. Join the Earth Engine features for that as-of year, compute the Python features, Cropin's SAG for the season
     before the clearing, the MapBiomas 10 m plantation flag, the Hansen loss pixels, and AlphaEarth.

Usage:
  python step4_build_qc_nov.py <folder with the 8 exports> <master_features_v3.csv> <qc_nov_points.csv> <out folder>
Writes (holds labels: keep local): qc_nov_features.csv, qc_nov_check.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import features as F

EXPORTS, V3, POINTS, OUT = sys.argv[1:5]
read = lambda name: pd.read_csv(os.path.join(EXPORTS, name)).drop(columns=['system:index', '.geo'], errors='ignore')
M = pd.read_csv(V3)
N = pd.read_csv(POINTS)
os.makedirs(OUT, exist_ok=True)

# ---------- 1. check against the training table ----------
C = read('qcold_check_gee_features.csv').assign(set='qc')
X = M.merge(C, on=['id', 'set'], suffixes=('', '_new'))
TOLERANCE = {'nc_nfw': 0.5, 'nc_E_eth_h': 0.5, 'nc_E_eth_sd50': 0.1, 'nc_F_VH_median': 0.05, 'nc_F_VHminusVV_median': 0.05,
             'nc_B_SAG_SON': 0.05, 'mm_SAG_win': 0.05, 'nc_wc_dist_nontree_m': 1.0, 'nc_hansen_tc2000': 0.5}
rows = []
for c in [c for c in C.columns if c in M.columns and c not in ('id', 'set')]:
    a, b = X[c], X[c + '_new']
    m = a.notna() & b.notna()
    tol = TOLERANCE.get(c, 1e-3)
    rows.append({'feature': c, 'n': int(m.sum()),
                 'spearman': round(a[m].rank().corr(b[m].rank()), 4) if m.sum() > 2 else np.nan,
                 'share within tolerance': round(float((np.abs(a[m] - b[m]) <= tol).mean()), 3) if m.sum() else np.nan,
                 'tolerance': tol})
check = pd.DataFrame(rows).sort_values('spearman')
check.to_csv(os.path.join(OUT, 'qc_nov_check.csv'), index=False)
print(check.to_string(index=False))

# ---------- 2. clearing dates ----------
m = read('qcnov_ndvi_monthly.csv').dropna(subset=['NDVI'])
m['t'] = pd.PeriodIndex(m.month, freq='M')
dates = []
for nid, g in m.sort_values('t').groupby('nid'):
    g = g.reset_index(drop=True)
    base = g[g.t <= pd.Period('2025-12', 'M')].NDVI.median()
    low = (g.NDVI < base - 0.20) & (g.NDVI < 0.65)
    cleared = None
    for k in range(len(g)):
        if not low[k] or g.t[k] < pd.Period('2022-03', 'M'):
            continue
        following = [j for j in range(k + 1, len(g)) if (g.t[j] - g.t[k]).n <= 3]
        if not following:
            if g.t[k] >= pd.Period('2026-09', 'M'):      # too recent to confirm: accept a single low month
                cleared = g.t[k]
                break
            continue
        if low[following[0]]:                           # the drop lasts into the next clear month
            cleared = g.t[k]
            break
    dates.append({'nid': nid, 'base_ndvi': base, 'clear_month': str(cleared) if cleared is not None else None})
D = pd.DataFrame(dates)

def season_before(clear_month):
    """Start year of the last Oct-Jan / Dec-Mar season that ended before the clearing."""
    if not isinstance(clear_month, str):
        return 2025
    p = pd.Period(clear_month, 'M')
    ok = [y for y in [2022, 2023, 2024, 2025] if pd.Period(f'{y + 1}-03', 'M') < p]
    return max(ok) if ok else None

D['season_start'] = D.clear_month.map(season_before)
year = pd.to_datetime(D.clear_month, errors='coerce').dt.year
D['asof_year'] = np.where(year.notna(), year - 1, 2025).astype(int)
D['clearing_detected'] = D.clear_month.notna()
N = N.merge(D, on='nid', how='left')
N['asof_year'] = N.asof_year.fillna(2025).astype(int)
print('\nclearing found for', int(D.clearing_detected.sum()), 'of', len(D), '| as-of years:', D.asof_year.value_counts().to_dict())

# ---------- 3. features ----------
G = read('qcnov_gee_features.csv').rename(columns={'asof': 'asof_year'})
N = N.merge(G, on=['nid', 'asof_year'], how='left')

S = read('qcnov_s2_seasons.csv')
S['nc_A_SAG'] = F.sag(S, 'sg_')                       # Cropin's SAG: Oct-Jan median of the season before clearing
S['tree_ndvi_summer'] = S['su_NDVI']
N = N.merge(S[['nid', 'season_start', 'nc_A_SAG', 'tree_ndvi_summer']], on=['nid', 'season_start'], how='left')
N['tree_filter_pass'] = N.tree_ndvi_summer > 0.6

A = read('qcnov_ae_mb10.csv').set_index('nid')
map_year = (N.season_start.fillna(2025) + 1).clip(upper=2025).astype(int)
N['nc_H_mapbiomas10m_plantation'] = [float(A.loc[n, f'classification_{y}'] == 9) for n, y in zip(N.nid, map_year)]

L = read('qcnov_landsat_mbhist.csv').set_index('nid').reindex(N.nid)
history = {}
for asof in sorted(N.asof_year.unique()):
    i = np.where(N.asof_year.values == asof)[0]
    for k, v in F.history_features(L.iloc[i], asof).items():
        history.setdefault(k, np.full(len(N), np.nan))[i] = v
for k, v in history.items():
    N[k] = v

H = read('qcnov_hist.csv').rename(columns={'asof': 'asof_year'})
N = N.merge(H[['nid', 'asof_year', 'nc_D_cc_n_breaks', 'nc_D_lt_n_vertices']], on=['nid', 'asof_year'], how='left')

Hh = read('qcnov_hansen.csv')
if 'tc2000_30' in Hh.columns:                          # tree cover sampled at 30 m, as in v3 (our first export lacked it,
    cover = Hh[(Hh.set == 'nov') & Hh.tc2000_30.notna()].set_index('id').tc2000_30      # so v5 keeps the 10 m sample)
    N['nc_hansen_tc2000'] = N.nid.map(cover).fillna(N.nc_hansen_tc2000)
hist = Hh[(Hh.set == 'nov') & Hh.histogram.notna()].set_index('id').histogram
N['nc_D_h_total_loss_px'] = [F.hansen_loss_pixels(hist.get(n, ''), a) for n, a in zip(N.nid, N.asof_year)]

for j in range(64):                                    # AlphaEarth for the as-of year (benchmark only)
    N[f'ae_A{j:02d}'] = [A.loc[n, f'y{min(a, 2025)}_A{j:02d}'] for n, a in zip(N.nid, N.asof_year)]

# polygons sharing a centroid get identical features: keep a flag so each location is scored once
N['dup_group'] = N.groupby([N.lon.round(7), N.lat.round(7)]).ngroup()
N['dup_first'] = ~N.duplicated('dup_group')
N.to_csv(os.path.join(OUT, 'qc_nov_features.csv'), index=False)
feature_cols = [c for c in M.columns if c.startswith(('nc_', 'mm_', 'rh_', 'lh_'))]
print('rows', len(N), '| unique locations', int(N.dup_first.sum()),
      '| v3 feature columns not produced:', [c for c in feature_cols if c not in N.columns])
