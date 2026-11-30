"""Feature definitions computed in Python, shared by the MapBiomas and November QC builds.

Each function works on arrays (one row per point), so the same code also runs on map tiles.
Definitions match master feature table v3:
  - harvest cycles (rh_)        team notebook method (harvest_core.py) on yearly Landsat NBR
  - Landsat history (nc_D_)     Wave 1 definitions, 25-year window
  - land history (lh_)          MapBiomas Collection 9 classes, up to min(as-of, 2023)
  - Sentinel-2 seasonal (nc_B_, nc_wi3_, nc_su3_, nc_sg3_, mm_)  from 36 monthly medians
  - SAG and Hansen loss helpers
"""
import re
import numpy as np
import pandas as pd
import harvest_core as H

YEARS = np.arange(1985, 2026)                                   # yearly Landsat series 1985-2025
CANOPY, OPEN = 0.5740103751420975, 0.33971246331930155         # closed-canopy and open-land NBR levels (fixed, from Hansen at our points)
NATURAL = {3, 4, 5, 6, 49}
FARM = {15, 18, 19, 20, 21, 35, 36, 39, 40, 41, 46, 47, 48, 62}
OPEN_CLASSES = FARM | {12, 11, 23, 24, 25, 29, 30, 50}
S2_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B8', 'B8A', 'B11']


# ---------- Landsat (30 m) ----------

class _Row:
    """harvest_core expects a pandas row; this is the minimal stand-in."""
    def __init__(self, v): self.v = v
    def to_numpy(self, dtype=float): return self.v.astype(dtype)


def harvest(nbr, asof):
    """nbr: (n, 41) yearly NBR 1985-2025, NaN = no data. Series is cut at the as-of year."""
    keys = ['rh_n_cycles', 'rh_s_std', 'rh_s_frac_below_forest', 'rh_abrupt_start', 'rh_forest_since_1985']
    out = {k: np.full(nbr.shape[0], np.nan) for k in keys}
    keep = YEARS <= asof
    for i in range(nbr.shape[0]):
        f = H.pixel_features(_Row(np.where(keep, nbr[i], np.nan)), CANOPY, OPEN)
        if 'n_cycles' not in f:                                 # fewer than 8 years of data
            continue
        out['rh_n_cycles'][i] = f['n_cycles']
        out['rh_s_std'][i] = f['s_std']
        out['rh_s_frac_below_forest'][i] = f['s_frac_below_forest']
        out['rh_abrupt_start'][i] = f['abrupt_start']
        out['rh_forest_since_1985'][i] = f['forest_since_1985']
    return out


def landsat_history(nbr, ndvi, asof, window=25):
    """NDVI 1985-89, largest NBR drop (vs median of the 2 previous years), years of continuous forest."""
    n = nbr.shape[0]
    out = {k: np.full(n, np.nan) for k in ['nc_D_ndvi_1985_89', 'nc_D_max_nbr_drop', 'nc_D_years_continuous_forest']}
    for i in range(n):
        ok = (YEARS <= asof) & np.isfinite(nbr[i]) & np.isfinite(ndvi[i])
        y, nb, nd = YEARS[ok], nbr[i][ok], ndvi[i][ok]
        early = nd[y <= 1989]
        out['nc_D_ndvi_1985_89'][i] = early.mean() if len(early) else np.nan
        w = y >= asof - (window - 1)
        y, nb, nd = y[w], nb[w], nd[w]
        drops = [np.median(nb[j - 2:j]) - nb[j] for j in range(2, len(y))]
        out['nc_D_max_nbr_drop'][i] = max(drops) if drops else np.nan
        low = y[nd < 0.6]
        out['nc_D_years_continuous_forest'][i] = asof - low.max() if len(low) else window
    return out


def land_history(classes, asof, first_year=1985):
    """classes: (n, years) MapBiomas classes from 1985 (0 or NaN = no data)."""
    last = min(asof, 2023)
    k = last - first_year + 1
    C = np.nan_to_num(classes[:, :k], nan=-1).astype(int)
    natural, open_ = np.isin(C, list(NATURAL)), np.isin(C, list(OPEN_CLASSES))
    run = np.zeros(len(C), int)                                 # years of natural cover ending at the last year
    for j in range(k - 1, -1, -1):
        still = run == (k - 1 - j)
        run = np.where(still & natural[:, j], run + 1, run)
    return {'lh_natural_run_years': run.astype(float),
            'lh_n_changes': (C[:, 1:] != C[:, :-1]).sum(1).astype(float),
            'lh_ever_open': open_.any(1).astype(float)}


def landsat_arrays(table):
    """Yearly NBR and NDVI (scaled x10000, -32768 = no data) and MapBiomas classes from a 30 m export."""
    def series(prefix):
        a = table[[f'{prefix}_{y}' for y in YEARS]].to_numpy(float)
        a[a == -32768] = np.nan
        return a / 1e4
    classes = table[[f'classification_{y}' for y in range(1985, 2024)]].to_numpy(float)
    return series('NBR'), series('NDVI'), classes


def history_features(table, asof):
    """All Landsat and land-history features for one as-of year."""
    nbr, ndvi, classes = landsat_arrays(table)
    f = harvest(nbr, asof)
    f.update(landsat_history(nbr, ndvi, asof))
    f.update(land_history(classes, asof))
    return f


# ---------- Sentinel-2 (10 m), from 36 monthly medians ----------

def _sag_angle(blue, green, red):
    """Cropin's SAG: angle at the green band between the blue-green and red-green vectors (reflectance 0-1)."""
    dx1, dx2 = 0.4966 - 0.560, 0.6645 - 0.560
    dy1, dy2 = blue - green, red - green
    cos = (dy1 * dy2 + dx1 * dx2) / (np.sqrt(dy1 ** 2 + dx1 ** 2) * np.sqrt(dy2 ** 2 + dx2 ** 2))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def sag(table, prefix):
    """SAG from a season composite (columns <prefix>B2/B3/B4, reflectance x10000)."""
    return _sag_angle(table[prefix + 'B2'] / 1e4, table[prefix + 'B3'] / 1e4, table[prefix + 'B4'] / 1e4)


def _monthly(table, asof):
    """Columns m01_B2 ... m36_B11 (reflectance 0-1, Jan of asof-2 to Dec of asof) -> (n, 36) index arrays."""
    B = {b: np.stack([table[f'm{i + 1:02d}_{b}'].to_numpy(float) for i in range(36)], axis=1) for b in S2_BANDS}
    nd = lambda a, b: (B[a] - B[b]) / (B[a] + B[b])
    idx = {'NDVI': nd('B8', 'B4'), 'NDMI': nd('B8', 'B11'), 'NDRE': nd('B8A', 'B5'), 'SWIR': B['B11'],
           'SAG': _sag_angle(B['B2'], B['B3'], B['B4']), 'B8A': B['B8A'], 'B6': B['B6']}
    year = np.array([asof - 2 + i // 12 for i in range(36)])
    month = np.array([i % 12 + 1 for i in range(36)])
    return idx, year, month, year + (month - 0.5) / 12


def _pooled(X, month, months):
    return np.nanmedian(np.where(np.isin(month, months), X, np.nan), axis=1)


def _phase(X, t):
    """Fit y ~ 1 + cos + sin (at least 12 valid months); return sin and cos of the phase."""
    A = np.stack([np.ones_like(t), np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)], axis=1)
    s, c = np.full(len(X), np.nan), np.full(len(X), np.nan)
    for i, y in enumerate(X):
        ok = np.isfinite(y)
        if ok.sum() < 12:
            continue
        coef = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
        amp = np.hypot(coef[1], coef[2])
        s[i], c[i] = coef[2] / amp, coef[1] / amp
    return s, c


def _seasonal(X, year, month, months, season_of, asof):
    """Median of yearly medians over the selected months (a season needs 2+ clear months)."""
    sel = np.isin(month, months) & (year >= asof - 2) & (year <= asof)
    key = np.array([season_of(y, m) for y, m in zip(year, month)])
    meds = []
    for k in sorted(set(key[sel])):
        v = X[:, sel & (key == k)]
        m = np.nanmedian(v, axis=1)
        m[np.isfinite(v).sum(1) < 2] = np.nan
        meds.append(m)
    return np.nanmedian(np.stack(meds, axis=1), axis=1)


def s2_features(table, asof):
    """The 12 Sentinel-2 features of the master table."""
    M, year, month, t = _monthly(table, asof)
    calendar = lambda y, m: y
    summer = lambda y, m: y if m == 12 else y - 1               # Dec-Mar season starts in December
    oct_jan = lambda y, m: y if m >= 10 else y - 1
    winter = [4, 5, 6, 7, 8, 9]
    sag_sin, _ = _phase(M['SAG'], t)
    ndre_sin, _ = _phase(M['NDRE'], t)
    swir_sin, swir_cos = _phase(M['SWIR'], t)
    return pd.DataFrame({
        'nc_B_SAG_SON': _pooled(M['SAG'], month, [9, 10, 11]),
        'nc_B_SAG_phase_sin': sag_sin,
        'mm_SAG_win': _seasonal(M['SAG'], year, month, winter, calendar, asof),
        'nc_wi3_NDMI': _seasonal(M['NDMI'], year, month, winter, calendar, asof),
        'nc_su3_NDMI': _seasonal(M['NDMI'], year, month, [12, 1, 2, 3], summer, asof),
        'nc_sg3_NDVI': _seasonal(M['NDVI'], year, month, [10, 11, 12, 1], oct_jan, asof),
        'mm_NDVI_win': _seasonal(M['NDVI'], year, month, winter, calendar, asof),
        'mm_B6_win': _seasonal(M['B6'], year, month, winter, calendar, asof),
        'mm_B8A_win': _seasonal(M['B8A'], year, month, winter, calendar, asof),
        'nc_B_NDRE_phase_sin': ndre_sin,
        'nc_B_SWIR_phase_sin': swir_sin,
        'nc_B_SWIR_phase_cos': swir_cos}, index=table.index)


# ---------- Hansen ----------

def hansen_loss_pixels(histogram, asof):
    """Loss pixels within 150 m in the 20 years ending at the as-of year, from a GEE lossyear histogram string."""
    d = {int(k): float(v) for k, v in re.findall(r'(\d+)=([\d.Ee-]+)', str(histogram))}
    return sum(v for k, v in d.items() if k > 0 and asof - 19 <= 2000 + k <= asof)
