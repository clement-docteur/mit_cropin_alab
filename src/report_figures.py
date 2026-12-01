"""Report figures that do not depend on the final model results.

r01_region_map      MapBiomas reference points by macro-region: training (south + southeast)
                    vs region_test (north, centre-west, northeast). Public MapBiomas points only,
                    no Cropin alerts.
r02_test_protocol   How we kept the test honest: train -> 5 spatial folds -> freeze -> score once.
r03_alert_workflow  How Cropin would use the layer: alert -> probability -> three lanes.
                    Lane shares are placeholders until qc_test is scored.

Usage (from the repo root):  .venv/bin/python src/report_figures.py
Writes PNGs to figures/report/.
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_analysis import PAL, ROOT, set_style  # noqa: E402

OUT = ROOT / "figures" / "report"
RAW = ROOT / "data/raw/mapbiomas_validation/mapbiomas_85k_points_validation.shp"

# IBGE macro-regions by state abbreviation
REGION = {
    **dict.fromkeys(["PR", "SC", "RS"], "South"),
    **dict.fromkeys(["SP", "RJ", "MG", "ES"], "Southeast"),
    **dict.fromkeys(["MS", "MT", "GO", "DF"], "Centre-west"),
    **dict.fromkeys(["AC", "AM", "AP", "PA", "RO", "RR", "TO"], "North"),
    **dict.fromkeys(["MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE", "BA"], "Northeast"),
}
TRAIN = {"South", "Southeast"}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------------------------ r01 region map
def region_map():
    pts = gpd.read_file(RAW, columns=["SIGLA", "CLASS_2022", "COUNT_2022"])
    pts["region"] = pts["SIGLA"].map(REGION)
    pts["x"], pts["y"] = pts.geometry.x, pts.geometry.y
    # Same spirit as the v5 filter: forest formation (3) or plantation (9), >= 2 interpreters agree.
    tree = pts[pts["CLASS_2022"].isin([3, 9]) & (pts["COUNT_2022"] >= 2)]

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.scatter(pts["x"], pts["y"], s=0.6, color="#E4E4E4", linewidths=0, rasterized=True)
    for is_train in (False, True):
        sub = tree[tree["region"].isin(TRAIN) == is_train]
        a = 0.9 if is_train else 0.28
        fo, pl = sub[sub["CLASS_2022"] == 3], sub[sub["CLASS_2022"] == 9]
        ax.scatter(fo["x"], fo["y"], s=1.2, color=PAL["forest"], alpha=a, linewidths=0,
                   rasterized=True)
        ax.scatter(pl["x"], pl["y"], s=4, color=PAL["plantation"], alpha=min(1, a + 0.1),
                   linewidths=0, rasterized=True)

    labels = {"North": (-61, -2.5), "Northeast": (-41.5, -7.5), "Centre-west": (-55.5, -14),
              "Southeast": (-45.5, -19.5), "South": (-54.5, -27.5)}
    for r, (x, y) in labels.items():
        role = "training" if r in TRAIN else "test only"
        ax.text(x, y, f"{r}\n{role}", ha="center", va="center", fontsize=10,
                fontweight="bold" if r in TRAIN else "normal",
                color=PAL["ink"] if r in TRAIN else PAL["grey"],
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.75))

    h = [plt.Line2D([], [], ls="", marker="o", ms=6, color=PAL["plantation"]),
         plt.Line2D([], [], ls="", marker="o", ms=6, color=PAL["forest"]),
         plt.Line2D([], [], ls="", marker="o", ms=6, color=PAL["forest"], alpha=0.3)]
    ax.legend(h, ["Plantation point", "Natural forest point (training regions)",
                  "Natural forest point (test-only regions)"], loc="lower left", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.grid(False)
    ax.set_title("The model trains on the south and southeast and is tested on the rest of Brazil\n"
                 "MapBiomas reference points (grey: other land cover)", loc="left")
    save(fig, "r01_region_map")


# ------------------------------------------------------------------ diagram helpers
def box(ax, x, y, w, h, text, fc, tc="white", fs=10, bold=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="none"))
    ax.text(x, y, text, ha="center", va="center", color=tc, fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color="#999999"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=color,
                                 shrinkA=2, shrinkB=2))


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------ r02 test protocol
def test_protocol():
    fig, ax = blank((10, 5.0), (0, 10), (0, 5.0))
    box(ax, 1.2, 2.6, 2.0, 1.5, "Training rows\n\n3,662 MapBiomas\npoints\n+ 392 Cropin alerts",
        "#5A5A5A", fs=9.5)
    # five folds
    for i in range(5):
        y = 3.6 - i * 0.5
        box(ax, 3.8, y, 2.2, 0.4, f"Fold {i + 1}: train on 4, score 1", PAL["forest"], fs=8.5, bold=False)
    ax.text(3.8, 4.25, "5 fixed spatial folds", ha="center", fontsize=10, fontweight="bold")
    ax.text(3.8, 0.85, "Choose features, model settings\nand the cutoff (≤ 5% of alert\nforests called plantation)",
            ha="center", va="center", fontsize=8.5, color=PAL["ink"])
    arrow(ax, (2.25, 2.6), (2.65, 2.6))
    box(ax, 6.2, 2.6, 1.5, 1.1, "Freeze\nmodel and\ncutoff", PAL["plantation"], fs=10)
    arrow(ax, (4.95, 2.6), (5.42, 2.6))
    tests = [("qc_test", "169 held-out Cropin alerts\n≥ 1.4 km from training alerts"),
             ("mb_test", "1,010 held-out MapBiomas\npoints, south + southeast"),
             ("region_test", "25,757 MapBiomas points in\nregions never trained on")]
    for i, (name, desc) in enumerate(tests):
        y = 3.75 - i * 1.15
        box(ax, 8.6, y, 2.5, 0.95, f"{name}\n", "#EFE6E8", tc=PAL["plantation"], fs=10)
        ax.text(8.6, y - 0.17, desc, ha="center", va="center", fontsize=8, color=PAL["ink"])
        arrow(ax, (6.98, 2.6), (7.33, y))
    ax.text(8.6, 0.25, "Each scored once, at the end", ha="center", fontsize=9, style="italic",
            color=PAL["grey"])
    ax.text(0.2, 4.95, "How we kept the test honest", fontsize=12, fontweight="bold", va="top")
    save(fig, "r02_test_protocol")


# ------------------------------------------------------------------ r03 alert workflow
def alert_workflow():
    fig, ax = blank((10, 4.2), (0, 10), (0, 4.2))
    box(ax, 1.1, 2.1, 1.7, 1.0, "New clearing\nalert", "#5A5A5A")
    box(ax, 3.6, 2.1, 2.1, 1.2, "Plantation\nprobability\n(10 m layer)", PAL["plantation"])
    arrow(ax, (1.98, 2.1), (2.52, 2.1))
    lanes = [("Clearly plantation", "Close or deprioritise", "#750014", "white"),
             ("Unsure", "Analyst checks it", "#D8C3C7", PAL["ink"]),
             ("Likely forest", "Keep as a deforestation alert", PAL["forest"], "white")]
    for i, (title, act, fc, tc) in enumerate(lanes):
        y = 3.35 - i * 1.25
        box(ax, 7.3, y, 3.6, 0.95, f"{title}  ·  [x]% of alerts\n", fc, tc=tc, fs=10)
        ax.text(7.3, y - 0.18, act, ha="center", va="center", fontsize=9, color=tc)
        arrow(ax, (4.68, 2.1), (5.47, y))
    ax.text(0.2, 4.05, "How Cropin would use the layer", fontsize=12, fontweight="bold", va="top")
    ax.text(0.2, 0.2, "Lane shares to be filled from qc_test once the model is frozen.",
            fontsize=8.5, style="italic", color=PAL["grey"])
    save(fig, "r03_alert_workflow")


# ------------------------------------------------------------------ r04 NBR history
NBR_CSV = ROOT / "data/gee_exports/report_nbr_yearly.csv"


def nbr_history():
    """Yearly NBR since 1985: plantations swing (cut, regrow), forests stay flat.
    Needs data/gee_exports/report_nbr_yearly.csv from gee/10 (Part A)."""
    import numpy as np
    import pandas as pd
    if not NBR_CSV.exists():
        print("skip r04_nbr_history: run gee/10 Part A and download", NBR_CSV.name)
        return
    d = pd.read_csv(NBR_CSV)
    ycols = [c for c in d.columns if c.startswith("y") and c[1:].isdigit()]
    years = np.array([int(c[1:]) for c in ycols])
    v = d[ycols].astype(float)
    sd = v.std(axis=1)  # same idea as rh_s_std

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, lab in zip(axes, ["plantation", "forest"]):
        m = d["label"] == lab
        for _, row in v[m].iterrows():
            ax.plot(years, row.values, color=PAL[lab], alpha=0.12, lw=1)
        # the typical point: median spread within its class
        idx = (sd[m] - sd[m].median()).abs().idxmin()
        ax.plot(years, v.loc[idx].values, color=PAL[lab], lw=2.4, marker="o", ms=3)
        ax.set_title(f"{'Plantation' if lab == 'plantation' else 'Natural forest'}: "
                     f"{'cut, regrow, cut' if lab == 'plantation' else 'stays flat'}", loc="left")
        ax.set_xlabel("Year")
        ax.text(0.02, 0.04, f"{m.sum()} MapBiomas points (thin); one typical point (bold)\n"
                f"median year-to-year spread (SD of NBR): {sd[m].median():.2f}",
                transform=ax.transAxes, fontsize=8.5, color=PAL["grey"])
    axes[0].set_ylabel("Burn ratio, NBR (unitless)")
    save(fig, "r04_nbr_history")


if __name__ == "__main__":
    set_style()
    region_map()
    test_protocol()
    alert_workflow()
    nbr_history()
