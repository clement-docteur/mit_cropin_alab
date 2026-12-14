"""Baseline rows of the report's results tables, on the master v5 test sets.

Baselines need no model, so scoring them does not touch our model's one-time test:
  - SAG alone (nc_A_SAG, one Oct-Jan season). Plantation if SAG >= cutoff. The cutoff is set on
    the QC *training* forests only (at most 5% called plantation), the same rule as our model.
  - MapBiomas 10 m (nc_H_mapbiomas10m_plantation == 1 in the as-of year). No cutoff.
  - Cropin's SAG posterior is NOT in v5; it exists only for the old QC polygons
    (data/gee_exports/qc_cropin_layers.csv), so it is left out here.

For each test set: AUC with bootstrap 95% CI (SAG only), and the four outcomes with Wilson 95% CIs:
plantations caught / missed, forests kept / called plantation. mb_test and region_test use
filter_pass == True, as the v5 README says. Missing SAG is filled with the training median and
counted. Output is aggregate only (no rows, no coordinates).

Input : data/processed/master_features_v5.csv  (team Drive "Master Data"; local only, gitignored)
Usage : .venv/bin/python src/report_baselines.py [path/to/master_features_v5.csv]
Writes: data/processed/report_baselines.csv (local only)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_analysis import ROOT, auc_ci, threshold_hiding_at_most  # noqa: E402

warnings.filterwarnings("ignore", message=".*matmul.*")
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/processed/master_features_v5.csv"
OUT = ROOT / "data/processed/report_baselines.csv"


def share(k, n):
    if n == 0:
        return "n/a"
    z, p = 1.96, k / n  # Wilson score interval
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    lo, hi = max(0.0, c - h), min(1.0, c + h)
    return f"{k}/{n} = {k / n:.1%} [{lo:.1%}, {hi:.1%}]"


def outcomes(y, flag):
    y, flag = np.asarray(y), np.asarray(flag).astype(bool)
    pl, fo = y == 1, y == 0
    return {"plantations caught": share(int((flag & pl).sum()), int(pl.sum())),
            "plantations missed": share(int((~flag & pl).sum()), int(pl.sum())),
            "forests kept": share(int((~flag & fo).sum()), int(fo.sum())),
            "forests called plantation": share(int((flag & fo).sum()), int(fo.sum()))}


def main():
    d = pd.read_csv(SRC, low_memory=False)
    print(f"{SRC.name}: {len(d):,} rows x {d.shape[1]} columns")
    train = d[d["role"] == "train"]
    qc_train = train[train["uid"].astype(str).str.match(r"^(qc|nov)_")]
    print(f"QC training rows: {len(qc_train)} ({(qc_train['label'] == 0).sum()} forests)")

    med = train["nc_A_SAG"].median()
    fo_sag = qc_train.loc[qc_train["label"] == 0, "nc_A_SAG"].fillna(med)
    cut = threshold_hiding_at_most(fo_sag, 0.05)
    print(f"SAG cutoff (<= 5% of {len(fo_sag)} QC training forests called plantation): {cut:.2f} degrees")

    tests = {"qc_test": d[d["role"] == "qc_test"],
             "mb_test": d[(d["role"] == "mb_test") & (d["filter_pass"] == True)],  # noqa: E712
             "region_test": d[(d["role"] == "region_test") & (d["filter_pass"] == True)]}  # noqa: E712
    for r in sorted(tests["region_test"]["region"].dropna().unique()):
        t = tests["region_test"]
        tests[f"region_test: {r}"] = t[t["region"] == r]

    rows = []
    for name, t in tests.items():
        y = t["label"].astype(int).values
        miss = int(t["nc_A_SAG"].isna().sum())
        sag = t["nc_A_SAG"].fillna(med).values
        auc = auc_ci(y, sag) if 0 < y.sum() < len(y) else (np.nan, np.nan, np.nan)
        rows.append({"test set": name, "method": "SAG alone (nc_A_SAG)",
                     "AUC [95% CI]": f"{auc[0]:.3f} [{auc[1]:.3f}, {auc[2]:.3f}]" if not np.isnan(auc[0]) else "n/a",
                     **outcomes(y, sag >= cut), "SAG imputed": miss})
        mb = t["nc_H_mapbiomas10m_plantation"]
        ok = mb.notna()
        rows.append({"test set": name, "method": "MapBiomas 10 m (as-of year)", "AUC [95% CI]": "n/a",
                     **outcomes(y[ok.values], mb[ok].astype(int).values == 1),
                     "SAG imputed": f"{int((~ok).sum())} rows without MapBiomas 10 m dropped"})
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    with pd.option_context("display.max_colwidth", 40, "display.width", 250):
        print(res.to_string(index=False))
    print("\nNotes: the MapBiomas rows on mb_test and region_test are circular (MapBiomas scored on its own"
          " reference points); quote them only for qc_test. Wrote", OUT)


if __name__ == "__main__":
    main()
