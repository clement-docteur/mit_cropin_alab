"""Segment-level and point-level CCDC features from the ccdc_<run>_<set>.csv exports. Definitions: docs/ccdc_protocol.md.

A CCDC curve at time t (fractional years) is  c0 + c1*t + sum_h [ a_h cos(2*pi*h*t) + b_h sin(2*pi*h*t) ],  h = 1,2,3;
Earth Engine stores it per band and segment as 8 numbers [c0, c1, a1, b1, a2, b2, a3, b3].
"""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

BANDS = ["NDVI", "NBR", "swir1"]
W = 2 * np.pi


def arr(x):
    """Earth Engine array text -> list. Handles '1.2E-4' and NaN/empty."""
    if not isinstance(x, str) or not x.strip():
        return []
    return json.loads(re.sub(r"\bNaN\b", "null", x))


def curve(c, t):
    c, t = np.asarray(c, float), np.asarray(t, float)
    y = c[0] + c[1] * t
    for h in (1, 2, 3):
        y = y + c[2 * h] * np.cos(W * h * t) + c[2 * h + 1] * np.sin(W * h * t)
    return y


def wave(c, t):
    """Yearly wave only: no level, no trend."""
    return curve([0, 0, *np.asarray(c, float)[2:]], t)


def linear(c, t0, t1):
    """Mean of level + trend over [t0, t1] (the waves average out over whole years)."""
    return c[0] + c[1] * (t0 + t1) / 2


def parse_row(r):
    """One exported row -> list of segments (dicts) in time order."""
    ts, te, tb = arr(r["tStart"]), arr(r["tEnd"]), arr(r["tBreak"])
    nobs = arr(r["numObs"])
    coefs = {b: arr(r[b + "_coefs"]) for b in BANDS}
    rm = {b: arr(r[b + "_rmse"]) for b in BANDS}
    mag = {b: arr(r[b + "_magnitude"]) for b in BANDS}
    return [{"start": ts[i], "end": te[i], "break": tb[i] if tb[i] > 0 else np.nan, "nobs": nobs[i],
             **{f"{b}_c": np.array(coefs[b][i], float) for b in BANDS}, **{f"{b}_rmse": rm[b][i] for b in BANDS},
             **{f"{b}_mag": mag[b][i] for b in BANDS}} for i in range(len(ts))]


PHASE = np.linspace(0, 1, 48, endpoint=False)


def compare(A, B):
    """Segment A before a break vs B after it."""
    out = {"t_break": A["break"], "lenA": A["end"] - A["start"], "lenB": B["end"] - B["start"], "gap": B["start"] - A["end"]}
    d2, sh, amp = [], [], []
    for b in BANDS:
        jump = linear(B[f"{b}_c"], B["start"], B["start"] + 1) - linear(A[f"{b}_c"], A["end"] - 1, A["end"])
        err = np.sqrt((A[f"{b}_rmse"] ** 2 + B[f"{b}_rmse"] ** 2) / 2)
        out[f"jump_{b}"] = jump
        d2.append((jump / err) ** 2 if err > 0 else np.nan)
        wa, wb = wave(A[f"{b}_c"], PHASE), wave(B[f"{b}_c"], PHASE)
        sh.append(np.corrcoef(wa, wb)[0, 1] if wa.std() > 1e-9 and wb.std() > 1e-9 else np.nan)
        amp.append(wb.std() - wa.std())
        out[f"mag_{b}"] = A[f"{b}_mag"]
    out["distance"] = float(np.sqrt(np.nanmean(d2)))
    out["shape_match"] = float(np.nanmean(sh)) if np.isfinite(sh).any() else np.nan
    out["shape_NDVI"], out["amp_diff_NDVI"] = sh[0], amp[0]
    return out


def classify(br, cut=0.10, mag=0.20, dist=2.0):
    if br["jump_NBR"] <= -cut or br["mag_NBR"] <= -mag:
        return "clearing"
    if br["jump_NBR"] >= cut:
        return "recovery"
    return "spurious" if br["distance"] < dist else "other"


def breaks_of(segs, **kw):
    """All breaks followed by another segment, plus a final break with no segment after it (magnitude only)."""
    out = []
    for A, B in zip(segs[:-1], segs[1:]):
        if np.isfinite(A["break"]):
            x = compare(A, B); x["last_open"] = False
            x["type"] = classify(x, **kw); out.append(x)
    if segs and np.isfinite(segs[-1]["break"]):
        A = segs[-1]
        x = {"t_break": A["break"], "lenA": A["end"] - A["start"], "lenB": np.nan, "gap": np.nan, "last_open": True, "distance": np.nan,
             "shape_match": np.nan, "shape_NDVI": np.nan, "amp_diff_NDVI": np.nan}
        for b in BANDS:
            x[f"mag_{b}"], x[f"jump_{b}"] = A[f"{b}_mag"], np.nan
        x["type"] = "clearing" if x["mag_NBR"] <= -kw.get("mag", .20) else ("recovery" if x["mag_NBR"] >= kw.get("cut", .10) else "open")
        out.append(x)
    return out


def point_features(segs, asof, win=20, **kw):
    """Features for one point: breaks in the last `win` years up to 31 Dec of the as-of year, plus the current segment."""
    t1 = asof + 1.0; t0 = t1 - win
    br = [b for b in breaks_of(segs, **kw) if t0 <= b["t_break"] < t1]
    f = {"n_breaks": len(br), "n_clear": sum(b["type"] == "clearing" for b in br), "n_spurious": sum(b["type"] == "spurious" for b in br),
         "n_recovery": sum(b["type"] == "recovery" for b in br), "n_segments": len(segs)}
    drops = [min(b["jump_NBR"], 9) if np.isfinite(b["jump_NBR"]) else b["mag_NBR"] for b in br]
    f["max_drop"] = max(0.0, -min(drops)) if drops else 0.0
    ds = [b["distance"] for b in br if np.isfinite(b["distance"])]
    sm = [b["shape_match"] for b in br if np.isfinite(b["shape_match"])]
    f["max_distance"] = max(ds) if ds else 0.0
    f["mean_shape_match"] = float(np.mean(sm)) if sm else np.nan
    cl = sorted(b["t_break"] for b in br if b["type"] == "clearing")
    f["yrs_since_clear"] = t1 - cl[-1] if cl else float(win)
    f["mean_gap_clear"] = float(np.mean(np.diff(cl))) if len(cl) > 1 else np.nan
    cur = None
    for s in segs:
        if s["start"] < t1:
            cur = s
    if cur is None:
        return {**f, **{k: np.nan for k in ["cur_len", "cur_nobs", "cur_ndvi_rmse"]}}
    end = min(cur["end"], t1)
    f["cur_len"], f["cur_nobs"], f["cur_ndvi_rmse"] = end - cur["start"], cur["nobs"], cur["NDVI_rmse"]
    f["no_curve_yrs"] = t1 - end
    for b in BANDS:
        c, n = cur[f"{b}_c"], b.lower()
        f[f"cur_{n}_level"] = linear(c, end - 1, end)
        f[f"cur_{n}_slope"] = c[1]
        a = np.hypot(c[2], c[3]); f[f"cur_{n}_amp"] = a
        f[f"cur_{n}_amp2"] = np.hypot(c[4], c[5])
        ph = np.arctan2(c[3], c[2])                                 # peak date = ph / 2pi of a year
        f[f"cur_{n}_peak_cos"], f[f"cur_{n}_peak_sin"] = (np.cos(ph), np.sin(ph)) if a > 0 else (np.nan, np.nan)
    return f


def load(run, set_, folder):
    d = pd.read_csv(Path(folder) / f"ccdc_{run}_{set_}.csv")
    d["uid"] = set_ + "_" + d.id.astype(int).astype(str)
    return d


def build(run, folder, win=20, **kw):
    """(point features, one row per break) for both sets."""
    P, B = [], []
    for s in ("mb", "qc"):
        for _, r in load(run, s, folder).iterrows():
            segs = parse_row(r) if isinstance(r["tStart"], str) else []
            P.append({"uid": r.uid, "asof": r.asof, "n_seg_raw": len(segs), **point_features(segs, r.asof, win, **kw)})
            B += [{"uid": r.uid, "asof": r.asof, **b} for b in breaks_of(segs, **kw)]
    return pd.DataFrame(P), pd.DataFrame(B)


def selftest():
    def seg(t0, t1, lvl, amp, ph, brk=0, mag=0.):
        c = np.array([lvl, 0, amp * np.cos(ph), amp * np.sin(ph), 0, 0, 0, 0])
        return {"start": t0, "end": t1, "break": brk or np.nan, "nobs": 50, **{f"{b}_c": c for b in BANDS}, **{f"{b}_rmse": .02 for b in BANDS},
                **{f"{b}_mag": mag for b in BANDS}}
    # 1. identical curves -> spurious, distance 0, shape match 1
    x = breaks_of([seg(2000, 2010, .7, .05, 1, 2010.2), seg(2010.5, 2023, .7, .05, 1)])[0]
    assert x["type"] == "spurious" and x["distance"] < 1e-9 and abs(x["shape_match"] - 1) < 1e-9
    # 2. harvest: level drop of .4 -> clearing; distance = .4/.02 = 20
    x = breaks_of([seg(2000, 2010, .7, .05, 1, 2010.2), seg(2010.5, 2023, .3, .05, 1)])[0]
    assert x["type"] == "clearing" and abs(x["distance"] - 20) < 1e-6
    # 3. opposite season -> shape match -1 but still spurious level-wise
    x = breaks_of([seg(2000, 2010, .7, .05, 0, 2010.2), seg(2010.5, 2023, .7, .05, np.pi)])[0]
    assert abs(x["shape_match"] + 1) < 1e-9
    # 4. window + cycle: clearings in 2005 and 2012 -> gap 7; a break after as-of year ignored
    S = [seg(2000, 2005, .7, .05, 1, 2005.), seg(2005.5, 2012, .3, .05, 1, 2012., -.5), seg(2012.5, 2024, .7, .05, 1, 2024.0, -.5), seg(2024.5, 2026, .2, .05, 1)]
    S[1]["NBR_mag"] = -.5
    f = point_features(S, 2022)
    assert f["n_clear"] == 2 and abs(f["mean_gap_clear"] - 7) < 1e-9 and f["n_breaks"] == 2, f
    assert abs(f["cur_ndvi_level"] - .7) < 1e-9 and abs(f["cur_ndvi_amp"] - .05) < 1e-9
    # 5. current-segment wave peaks where we put it
    assert abs(np.arctan2(f["cur_ndvi_peak_sin"], f["cur_ndvi_peak_cos"]) - 1) < 1e-9
    # 6. parse text like Earth Engine's
    r = {k: "[1.0E0, 2.0]" for k in ["tStart", "tEnd", "numObs"]} | {"tBreak": "[0.0,0]"}
    for b in BANDS:
        r |= {b + "_coefs": json.dumps([[1.] * 8] * 2), b + "_rmse": "[0.1,0.1]", b + "_magnitude": "[0,0]"}
    assert len(parse_row(r)) == 2 and np.isnan(parse_row(r)[0]["break"])
    print("self-test passed")


if __name__ == "__main__":
    selftest() if len(sys.argv) < 2 else print(build(sys.argv[1], "data/gee_exports")[0].describe().T.round(3))
