"""Report figures built from the team's frozen v5 test results (aggregate CSVs in the repo).

r05_headline_tradeoff   Plantations caught vs forests called plantation, with 95% CIs, on qc_test and
                        mb_test: our model (13-feature ridge) vs SAG alone, MapBiomas 10 m and XGBoost.
r06_feature_weights     Weights of the 13 features in the final ridge model, in plain language.
r07_region_forest_error Forests called plantation per 1,000, by region never trained on.
r08_plantations_missed  Share of held-out Cropin plantation alerts each method calls forest.

Inputs (committed, aggregate only):
  models_trained_new_data/results_test/test_results.csv           (Julia: linear models, baselines)
  models_trained_new_data/results_validation/red_features_model/red_models_coefficients.csv
  models/v5_tree_results/test_results.csv                         (Clement: tree models)
Usage: .venv/bin/python src/report_results_figures.py   -> figures/report/r05..r08
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_analysis import PAL, ROOT, set_style  # noqa: E402

OUT = ROOT / "figures" / "report"
JULIA = ROOT / "models_trained_new_data/results_test/test_results.csv"
COEF = ROOT / "models_trained_new_data/results_validation/red_features_model/red_models_coefficients.csv"
CLEM = ROOT / "models/v5_tree_results/test_results.csv"

OURS, SAG, MB, XGB = "Our model (13-feature ridge)", "SAG alone", "MapBiomas 10 m", "XGBoost (black box)"
NAMES = {"Red features: ridge LR": OURS, "SAG alone (Cropin)": SAG, "SAG alone": SAG,
         "MapBiomas 10 m map": MB, "XGBoost | all": XGB}
STYLE = {OURS: dict(color=PAL["plantation"], ms=11, zorder=5),
         XGB: dict(color="#5A5A5A", ms=8, zorder=4),
         SAG: dict(color=PAL["grey"], ms=8, zorder=3),
         MB: dict(color="#B5B5B5", ms=8, zorder=2)}
PCT = re.compile(r"([\d.]+)% \(([\d,]+)/([\d,]+)\) \[([\d.]+)%–([\d.]+)%\]")


def parse(s):
    m = PCT.match(str(s))
    p, k, n, lo, hi = m.groups()
    return float(p), int(k.replace(",", "")), int(n.replace(",", "")), float(lo), float(hi)


def results():
    d = pd.concat([pd.read_csv(JULIA), pd.read_csv(CLEM)])
    d["method"] = d["model"].map(NAMES)
    d = d.dropna(subset=["method"]).drop_duplicates(["test set", "method"])
    for col, tag in [("plantations caught", "caught"), ("forests called plantation", "fcp")]:
        parsed = d[col].map(parse)
        for i, f in enumerate(["", "_k", "_n", "_lo", "_hi"]):
            d[tag + f] = parsed.map(lambda t: t[i])
    return d.set_index(["test set", "method"])


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------------------------ r05 headline
OFFSETS = {("qc", OURS): (-8, 32), ("qc", XGB): (10, -2), ("qc", SAG): (10, -4), ("qc", MB): (10, 0),
           ("mb", OURS): (10, 10), ("mb", XGB): (10, -2), ("mb", SAG): (10, 0), ("mb", MB): (10, -16)}


def headline(d):
    sets = [("qc_test (all)", "Cropin's held-out alerts (hard cases)\n110 plantations, 59 forests"),
            ("mb_test (south+southeast)", "Held-out MapBiomas points (typical cases)\n175 plantations, 757 forests")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (ts, title) in zip(axes, sets):
        ax.axvspan(5, 20, color="#F2F2F2", zorder=0)
        ax.axvline(5, color="#999999", ls="--", lw=1)
        ax.text(5.2, 3, "5% rule", fontsize=8.5, color="#777777")
        for m in [MB, SAG, XGB, OURS]:
            r = d.loc[(ts, m)]
            st = STYLE[m]
            ax.errorbar(r["fcp"], r["caught"],
                        xerr=[[r["fcp"] - r["fcp_lo"]], [r["fcp_hi"] - r["fcp"]]],
                        yerr=[[r["caught"] - r["caught_lo"]], [r["caught_hi"] - r["caught"]]],
                        fmt="o", color=st["color"], ms=st["ms"], elinewidth=1.2, capsize=0,
                        alpha=0.95, zorder=st["zorder"])
            lab = m + (" (circular here)" if m == MB and ts.startswith("mb") else "")
            off = OFFSETS.get((ts[:2], m), (8, -4))
            ax.annotate(f"{lab}\n{r['caught']:.1f}% caught, {r['fcp']:.1f}% forests",
                        (r["fcp"], r["caught"]), xytext=off, va="center",
                        textcoords="offset points", fontsize=8.5, color=st["color"],
                        fontweight="bold" if m == OURS else "normal")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlim(0, 20 if ts.startswith("qc") else 6)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Real forests called plantation (%)  ← better")
    axes[0].set_ylabel("Plantation alerts caught (%)  ↑ better")
    fig.suptitle("Our model catches more plantations than SAG alone while hiding fewer real forests",
                 x=0.01, y=1.05, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, -0.03, "Points: frozen cutoff, scored once. Bars: 95% intervals. Shaded: above the 5% "
             "working rule. MapBiomas on MapBiomas points is circular (scored against its own labels).",
             fontsize=8, color=PAL["grey"])
    save(fig, "r05_headline_tradeoff")


# ------------------------------------------------------------------ r06 feature weights
LABEL = {"mm_SAG_win": "Winter SAG (shape of visible colour)",
         "nc_wi3_NDMI": "Winter moisture (NDMI)",
         "nc_su3_NDMI": "Summer moisture (NDMI)",
         "mm_NDVI_win": "Winter greenness (NDVI)",
         "mm_B8A_win": "Winter near-infrared (B8A)",
         "nc_E_eth_sd50": "Spread of canopy height within 50 m",
         "nc_D_years_continuous_forest": "Years of continuous forest (Landsat)",
         "nc_D_h_total_loss_px": "Hansen tree loss within 150 m",
         "nc_nfw": "Natural-forest probability (NFW map)",
         "rh_s_std": "Burn ratio swings year to year",
         "rh_s_frac_below_forest": "Share of years below forest level",
         "nc_hansen_tc2000": "Tree cover in 2000 (Hansen)",
         "lh_natural_run_years": "Years natural in MapBiomas history"}


def weights():
    c = pd.read_csv(COEF, index_col=0)["ridge LR"]
    w = (-c).sort_values()  # file is log-odds of FOREST per SD; flip so + = toward plantation
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    cols = [PAL["plantation"] if v > 0 else PAL["forest"] for v in w]
    ax.barh([LABEL.get(i, i) for i in w.index], w.values, color=cols, height=0.65)
    for y, v in enumerate(w.values):
        ax.text(v + (0.04 if v > 0 else -0.04), y, f"{v:+.2f}", va="center",
                ha="left" if v > 0 else "right", fontsize=8.5, color=PAL["ink"])
    ax.axvline(0, color="#999999", lw=1)
    lim = np.abs(w).max() * 1.3
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Weight: change in log-odds of plantation per 1 standard deviation of the feature")
    ax.text(lim * 0.98, -0.9, "pushes toward plantation →", ha="right", fontsize=9, color=PAL["plantation"])
    ax.text(-lim * 0.98, -0.9, "← pushes toward forest", ha="left", fontsize=9, color=PAL["forest"])
    ax.set_ylim(-1.4, len(w) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_title("What the final model looks at: winter colour, winter moisture and the land's history",
                 loc="left", fontsize=11, fontweight="bold")
    fig.text(0.01, -0.04, "Ridge logistic regression, 13 features, standardised. Each weight holds the "
             "others fixed, so correlated features (e.g. the two burn-ratio features) can pull in opposite "
             "directions.", fontsize=8, color=PAL["grey"])
    save(fig, "r06_feature_weights")


# ------------------------------------------------------------------ r07 regions
def regions(d):
    regs = [("region_test: north", "North"), ("region_test: centerwest", "Centre-west"),
            ("region_test: northeast", "Northeast")]
    meths = [SAG, OURS, XGB]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(regs))
    wbar = 0.26
    for j, m in enumerate(meths):
        vals, ns = [], []
        for ts, _ in regs:
            r = d.loc[(ts, m)]
            vals.append(1000 * r["fcp_k"] / r["fcp_n"])
            ns.append(r["fcp_n"])
        b = ax.bar(x + (j - 1) * wbar, vals, wbar * 0.92, color=STYLE[m]["color"], label=m)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [f"{lab}\n({int(d.loc[(ts, SAG)]['fcp_n']):,} forests)" for ts, lab in regs])
    ax.set_ylabel("Forests called plantation\n(per 1,000 forests)")
    ax.set_ylim(0, 72)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set_title("In regions it never trained on, the model almost never calls a forest plantation",
                 loc="left", fontsize=11, fontweight="bold")
    save(fig, "r07_region_forest_error")


# ------------------------------------------------------------------ r08 missed
def missed(d):
    ts = "qc_test (all)"
    meths = [MB, SAG, OURS]
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    for y, m in enumerate(meths):
        r = d.loc[(ts, m)]
        miss, lo, hi = 100 - r["caught"], 100 - r["caught_hi"], 100 - r["caught_lo"]
        ax.barh(y, miss, color=STYLE[m]["color"], height=0.6)
        ax.errorbar(miss, y, xerr=[[miss - lo], [hi - miss]], color="#333333", capsize=3, lw=1)
        ax.text(hi + 1.5, y, f"{miss:.0f}%  (forests called plantation: {r['fcp']:.1f}%)",
                va="center", fontsize=9)
    ax.set_yticks(range(len(meths)), meths)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Plantation alerts still called forest, i.e. false alarms left for analysts (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("On Cropin's held-out alerts, MapBiomas misses 4 in 5 plantations; our model about 1 in 3",
                 loc="left", fontsize=11, fontweight="bold")
    save(fig, "r08_plantations_missed")


if __name__ == "__main__":
    set_style()
    d = results()
    headline(d)
    weights()
    regions(d)
    missed(d)
