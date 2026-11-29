"""Harvest-cycle core, copied verbatim from the team's harvest_cycles/harvest_cycles_findings.ipynb (cells 8 and 10,
commit 05bc61e, 12 Nov 2026). Only YEARS is changed to 1985-2025 so a series can run to its as-of year (later years = NaN).
Thresholds (cut size 0.20, 3-year cut, half regrowth within 10 years, abrupt start 3 + 5 years) are the notebook defaults."""
import numpy as np
YEARS = np.arange(1985, 2026)

DROP, MAX_CUT_YEARS, MAX_REGROW_YEARS = 0.20, 3, 10


def despike(y, thr=0.9, min_spike=0.05):
    # replace one-year spikes by the mean of their two neighbours, largest first
    y = np.asarray(y, float).copy()
    if len(y) < 3:
        return y
    for _ in range(len(y)):
        mid = (y[:-2] + y[2:]) / 2
        s = y[1:-1] - mid
        spike = (np.abs(s) >= min_spike) & (np.abs(y[2:] - y[:-2]) < (1 - thr) * np.abs(s))
        if not spike.any():
            break
        k = int(np.argmax(np.where(spike, np.abs(s), -1)))
        y[k + 1] = mid[k]
    return y


def segment(t, y, max_segments=18):
    # best straight-line fit through yearly points for 1..max_segments segments; keep the one with the lowest BIC
    y = despike(y)
    n = len(t)
    if n < 6:
        return t[[0, -1]], y[[0, -1]], np.interp(t, t[[0, -1]], y[[0, -1]])
    cost = np.zeros((n, n))                         # error of one straight line from year i to year j
    for i in range(n - 1):
        for j in range(i + 1, n):
            line = y[i] + (y[j] - y[i]) * (t[i:j + 1] - t[i]) / (t[j] - t[i])
            cost[i, j] = np.sum((y[i:j + 1] - line) ** 2)
    kmax = min(max_segments, n - 2)
    best_cost = np.full((kmax + 1, n), np.inf)
    back = np.full((kmax + 1, n), -1)
    best_cost[0, 0] = 0.0
    for k in range(1, kmax + 1):                     # dynamic programming over segment ends
        for j in range(1, n):
            cand = best_cost[k - 1, :j] + cost[:j, j]
            i = int(np.argmin(cand))
            best_cost[k, j], back[k, j] = cand[i], i
    best = None
    for k in range(1, kmax + 1):
        if not np.isfinite(best_cost[k, n - 1]):
            continue
        ends, j = [n - 1], n - 1
        for kk in range(k, 0, -1):
            j = back[kk, j]
            ends.append(j)
        ends = sorted(ends)
        basis = np.column_stack([np.interp(t, t[ends], np.eye(len(ends))[m]) for m in range(len(ends))])
        values = np.linalg.lstsq(basis, y, rcond=None)[0]      # refit the segment-end values
        fit = basis @ values
        bic = n * np.log(np.sum((y - fit) ** 2) / n + 1e-6) + 2 * k * np.log(n)
        if best is None or bic < best[0]:
            best = (bic, ends, values, fit)
    _, ends, values, fit = best
    return t[ends], values, fit


def time_to_reach(t, fit, start, target):
    # first year >= start at which the fitted line reaches target (linear interpolation), or None
    idx = np.where(t >= start)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if fit[a] >= target:
            return t[a]
        if fit[b] >= target:
            return t[a] + (target - fit[a]) / (fit[b] - fit[a]) * (t[b] - t[a])
    if len(idx) and fit[idx[-1]] >= target:
        return t[idx[-1]]
    return None


def find_cuts(tv, vv, t, fit, drop=DROP):
    # cuts = falls >= drop between consecutive segment ends at most 3 years apart; cycle = regrows half within 10 years
    events = []
    for t0, t1, v0, v1 in zip(tv[:-1], tv[1:], vv[:-1], vv[1:]):
        if v0 - v1 >= drop and t1 - t0 <= MAX_CUT_YEARS:
            fall = v0 - v1
            half = time_to_reach(t, fit, t1, v1 + 0.5 * fall)
            most = time_to_reach(t, fit, t1, v1 + 0.8 * fall)
            events.append(dict(cut_year=t0 + 1, low_year=t1, drop=fall,
                               cycle=half is not None and half - t1 <= MAX_REGROW_YEARS,
                               regrow_years=None if most is None else most - t1))
    return events


def abrupt_start(t, y, canopy, open_level, min_open_years=3, fast_rise_years=5):
    # planting on open land: >= 3 open-land years, then closed canopy within 5 years. Returns (0/1, canopy year)
    y = despike(y)
    low = y <= open_level
    for e in range(len(y)):
        if y[e] < canopy:
            continue
        before = np.where(low[:e])[0]
        if len(before) < min_open_years:
            continue
        last_open = before[-1]
        if np.sum(low[max(0, last_open - 7):last_open + 1]) < min_open_years:
            continue
        return int(t[e] - t[last_open] <= fast_rise_years), float(t[e])
    return 0, np.nan

def pixel_features(row, canopy, open_level, drop=DROP, max_segments=18):
    v = row.to_numpy(float)
    t, y = YEARS[np.isfinite(v)].astype(float), v[np.isfinite(v)]
    if len(t) < 8:                                   # too few years to read a history
        return dict(n_years=len(t), events=[], seg=None)
    tv, vv, fit = segment(t, y, max_segments)
    events = find_cuts(tv, vv, t, fit, drop)
    cycles = [e for e in events if e["cycle"]]
    regrow = [e["regrow_years"] for e in cycles if e["regrow_years"] is not None]
    ys = despike(y)
    below = int(np.sum(ys < canopy))
    abrupt, canopy_year = abrupt_start(t, y, canopy, open_level)
    fall3 = [ys[max(0, i - 3):i].max() - ys[i] for i in range(1, len(ys))]
    return dict(n_years=len(t), events=events, seg=(tv, vv, t, fit),
                n_cuts=len(events), n_cycles=len(cycles),
                last_cut_year=max((e["cut_year"] for e in events), default=np.nan),
                max_drop=max((e["drop"] for e in events), default=0.0),
                regrow_years=min(regrow) if regrow else np.nan,
                years_below_forest=below, forest_since_1985=int(not events and below == 0),
                abrupt_start=abrupt, canopy_year=canopy_year,
                s_std=ys.std(), s_min=ys.min(), s_max_drop3=max(fall3), s_frac_below_forest=np.mean(ys < canopy))


