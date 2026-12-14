"""AUC comparison chart, drawn from model_comparison/auc_comparison.csv (written by compare_models_auc.py).
Used by compare_models_auc.py and model_comparison_deck.py; also runs alone:  python plot_auc_comparison.py"""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["Ridge LR", "Lasso LR", "Neural net", "History + spectral avg", "Random forest", "Optimal tree"]
AUTHOR = {"Ridge LR": "Julia", "Lasso LR": "Julia", "Neural net": "Julia", "History + spectral avg": "Julia",
          "Random forest": "Clement", "Optimal tree": "Clement"}
COL = {"All features": "#3B6EA8", "Selected features": "#750014"}


def plot(res, path):
    models = [m for m in MODELS if (res.model == m).any()]
    sets = [f for f in COL if (res.features == f).any()]
    sag = res[res.model == "SAG alone"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), sharey=True)
    panels = [("CV AUC (413 QC)", "CV lo", "CV hi", "Cross-validation: 413 original QC polygons"),
              ("Nov AUC (153)", "Nov lo", "Nov hi", "November test set: 153 new QC polygons")]
    ypos = np.arange(len(models))
    for ax, (col, lo, hi, title) in zip(axes, panels):
        ax.axvspan(sag[lo], sag[hi], color="#D9D9D9", alpha=0.6, lw=0, zorder=0)
        ax.axvline(sag[col], color="#6E6E6E", ls="--", lw=1.5, zorder=1)
        ax.text(sag[col], -0.72, f"SAG alone {sag[col]:.3f}", ha="center", va="center", fontsize=9, color="#4D4D4D", zorder=4, bbox=dict(fc="white", ec="none", pad=1.5))
        for j, fs in enumerate(sets):
            r = res[res.features == fs].set_index("model").loc[models]
            yy = ypos + (j - (len(sets) - 1) / 2) * 0.38
            n = int(r["n features"].iloc[0])
            ax.barh(yy, r[col] - 0.5, left=0.5, height=0.34, color=COL[fs], label=f"{fs} ({n})",
                    edgecolor="white", linewidth=1.5, zorder=2)
            ax.errorbar(r[col], yy, xerr=[r[col] - r[lo], r[hi] - r[col]], fmt="none", ecolor="#404040", lw=1, capsize=2, zorder=3)
            for v, yv, h in zip(r[col], yy, r[hi]):
                ax.text(h + 0.004, yv, f"{v:.3f}", va="center", fontsize=8.5, color="#333333")
        ax.set_xlim(0.5, 1.0); ax.set_ylim(len(models) - 0.4, -0.9)
        ax.set_xlabel("AUC (plantation vs natural forest); whiskers = 95% spatial block bootstrap CI")
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#EBEBEB", lw=0.8); ax.set_axisbelow(True)
    axes[0].set_yticks(ypos, [f"{m}\n({AUTHOR[m]})" for m in models])
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#6E6E6E", ls="--", lw=1.5)); l.append("SAG alone (Cropin, Oct–Jan), grey band = its 95% CI")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_comparison")
    plot(pd.read_csv(os.path.join(out, "auc_comparison.csv")), os.path.join(out, "auc_comparison.png"))
