"""Does winter add anything on top of the team's Lean 4 model?

The team's Lean 4 (feature_exploration, Phase 7) already tracks the season: SAG Sep-Nov, the timing of SAG's yearly
cycle (first-harmonic phase, sine), summer NDMI (Dec-Mar) and Oct-Jan NDVI. Nathan's post-hoc test found that winter
NDMI added nothing to it. Our winter gain (notebook 04) was measured against SAG Oct-Jan only, a weaker baseline.
This script rebuilds Lean 4 from the SAME monthly Sentinel-2 medians as our features (gee/05, 2019-2022), so both
models get identical data and points, and asks:
  1. Lean 4 vs our 6 features, head to head.
  2. Lean 4 + our 5 winter measurements: does winter add beyond the seasonal-timing features?
  3. Control: Lean 4 + the same 5 measurements in Oct-Jan. If this gains as much, the gain is "more bands", not winter.
  4. Lean 4 + winter NDMI only (Nathan's test), and + the winter red-edge pair (B6, B8A) only.
  5. Winter on top of spring SAG (Sep-Nov), which the team found beats Oct-Jan.
Scored three ways: reference points (spatial CV, 20 blocks, seeds 0-19, nested <= 5% forest cutoff); QC polygons alone
(same); and trained on reference, tested on QC (cutoff hides 5% of reference forest, out-of-fold seed 0).
Gains are paired: the same seeds, or the same bootstrap resamples. Output is aggregate only.
Note: our rebuild uses 2019-2022 monthly medians, not the team's 3-year as-of windows, so Lean 4 numbers will differ
slightly from theirs (their MapBiomas CV AUC was 0.913).
Run:  .venv/bin/python src/winter_vs_lean4.py
"""
import glob
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_analysis import (DATA, auc_ci, cv_evaluate, dedupe, load_qc, make_model, spatial_groups,  # noqa: E402
                         threshold_hiding_at_most)

warnings.filterwarnings("ignore", category=RuntimeWarning)  # spurious macOS matmul warnings (see CLAUDE.md)
SEED, SEEDS, N_BOOT = 0, range(20), 2000
col = lambda b, m: f"{b}_{m:02d}"
SEASONS = {"octjan": [10, 11, 12, 1], "winter": [4, 5, 6, 7, 8, 9], "son": [9, 10, 11], "su": [12, 1, 2, 3]}
W5 = ["B6_winter", "B8A_winter", "SAG_winter", "NDMI_winter", "NDVI_winter"]
S5 = [c.replace("winter", "octjan") for c in W5]
SHORT = ["SAG_octjan"] + W5
L4 = ["SAG_phase_sin", "SAG_son", "NDMI_su", "NDVI_octjan"]
SETS = {
    "SAG Oct-Jan only": ["SAG_octjan"],
    "Our 6 features": SHORT,
    "Lean 4 (team)": L4,
    "Lean 4 + our 5 winter": L4 + W5,
    "Lean 4 + same 5 in Oct-Jan (control)": L4 + S5,
    "Lean 4 + winter NDMI only": L4 + ["NDMI_winter"],
    "Lean 4 + winter red-edge pair": L4 + ["B6_winter", "B8A_winter"],
    "SAG Sep-Nov only": ["SAG_son"],
    "SAG Sep-Nov + our 5 winter": ["SAG_son"] + W5,
}
BASE = "Lean 4 (team)"


def harmonic_sin_phase(v):
    """First-harmonic fit to the 12 monthly values (least squares on the months present); returns sin(phase)."""
    ang = 2 * np.pi * (np.arange(12)) / 12
    out = np.full(len(v), np.nan)
    for i, row in enumerate(v):
        ok = np.isfinite(row)
        if ok.sum() < 6:
            continue
        A = np.column_stack([np.ones(ok.sum()), np.cos(ang[ok]), np.sin(ang[ok])])
        _, a, b = np.linalg.lstsq(A, row[ok], rcond=None)[0]
        out[i] = b / np.hypot(a, b)
    return out


def features(d):
    d = d.copy()
    for name, (a, b) in {"NDVI": ("B8", "B4"), "NDMI": ("B8", "B11")}.items():
        for m in range(1, 13):
            d[col(name, m)] = (d[col(a, m)] - d[col(b, m)]) / (d[col(a, m)] + d[col(b, m)])
    f = pd.DataFrame(index=d.index)
    for b in ["SAG", "B6", "B8A", "NDMI", "NDVI"]:
        for s, months in SEASONS.items():
            f[f"{b}_{s}"] = d[[col(b, m) for m in months]].mean(axis=1)
    f["SAG_phase_sin"] = harmonic_sin_phase(d[[col("SAG", m) for m in range(1, 13)]].values)
    return f


def load():
    ref = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(str(DATA / "gee_exports/ref_s2_bands_by_month_*.csv")))])
    ref = ref.set_index("id").join(pd.read_csv(DATA / "processed/mapbiomas_ref_south.csv").set_index("id")[["lat", "lon"]])
    fr = features(ref).assign(y=(ref.label == "plantation").astype(int), lat=ref.lat, lon=ref.lon)
    raw = pd.read_csv(DATA / "gee_exports/qc_s2_bands_by_month.csv")
    qc = load_qc()[["id", "qc_label", "lat", "lon", "area_m2"]].merge(raw.drop(columns="qc_label"), on="id", validate="one_to_one")
    qc = dedupe(qc).set_index("id")
    fq = features(qc).assign(y=(qc.qc_label == "plantation").astype(int), lat=qc.lat, lon=qc.lon)
    need = sorted(set(sum(SETS.values(), [])))
    return fr.dropna(subset=need), fq.dropna(subset=need)


def main():
    fr, fq = load()
    print(f"reference points: {len(fr)} ({fr.y.sum()} plantation) | QC polygons: {len(fq)} ({fq.y.sum()} plantation, "
          f"{(fq.y == 0).sum()} forest)")
    g_r, g_q = spatial_groups(fr, k=20, seed=SEED), spatial_groups(fq, k=20, seed=SEED)
    yq, nf = fq.y.values, int((fq.y == 0).sum())

    R, Q, T, rows = {}, {}, {}, []
    for name, cols in SETS.items():
        R[name], _ = cv_evaluate(fr[cols].values, fr.y.values, groups=g_r, kind="group", seeds=SEEDS)
        Q[name], _ = cv_evaluate(fq[cols].values, yq, groups=g_q, kind="group", seeds=SEEDS)
        _, oof = cv_evaluate(fr[cols].values, fr.y.values, groups=g_r, kind="group", seeds=[SEED])
        t = threshold_hiding_at_most(oof[SEED][fr.y.values == 0], 0.05)
        p = make_model().fit(fr[cols].values, fr.y.values).predict_proba(fq[cols].values)[:, 1]
        T[name] = p
        flag = p >= t
        rows.append({"model": name, "n": len(cols),
                     "ref AUC": R[name].auc.mean(), "ref caught %": R[name].nest_caught.mean(),
                     "QC AUC": Q[name].auc.mean(), "QC caught %": Q[name].nest_caught.mean(),
                     "QC hidden %": Q[name].nest_hidden.mean(),
                     "ref->QC AUC": roc_auc_score(yq, p), "ref->QC caught %": 100 * flag[yq == 1].mean(),
                     "ref->QC hidden": f"{int(flag[yq == 0].sum())}/{nf}"})
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.precision", 3)
    print("\n" + pd.DataFrame(rows).set_index("model").round(3).to_string())

    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(yq), len(yq)) for _ in range(N_BOOT)]
    boots = [s for s in boots if yq[s].min() != yq[s].max()]

    def qc_diff(a, b):
        d = [roc_auc_score(yq[s], T[b][s]) - roc_auc_score(yq[s], T[a][s]) for s in boots]
        return roc_auc_score(yq, T[b]) - roc_auc_score(yq, T[a]), *np.percentile(d, [2.5, 97.5])

    print("\nGAINS (paired). ref and QC-only: mean over 20 seeds, and how many seeds went up. ref->QC: bootstrap 95% CI.")
    for a, b in [("SAG Oct-Jan only", "Our 6 features"), (BASE, "Our 6 features"),
                 (BASE, "Lean 4 + our 5 winter"), (BASE, "Lean 4 + same 5 in Oct-Jan (control)"),
                 (BASE, "Lean 4 + winter NDMI only"), (BASE, "Lean 4 + winter red-edge pair"),
                 ("SAG Sep-Nov only", "SAG Sep-Nov + our 5 winter")]:
        dr = R[b].auc.values - R[a].auc.values
        dq = Q[b].auc.values - Q[a].auc.values
        cr = R[b].nest_caught.values - R[a].nest_caught.values
        x, lo, hi = qc_diff(a, b)
        print(f"  {b:38s} vs {a:18s} | ref {dr.mean():+.3f} ({(dr > 0).sum()}/20 up), caught {cr.mean():+.0f} pts | "
              f"QC-only {dq.mean():+.3f} ({(dq > 0).sum()}/20 up) | ref->QC {x:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
