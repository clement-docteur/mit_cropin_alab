"""Builds model_comparison/model_comparison.pptx from the outputs of compare_models_auc.py:
1. the AUC chart (auc_comparison.png);
2. the AUC table: every model x feature set, CV and November AUC with 95% spatial block bootstrap CIs, gain over SAG;
3. the feature table of the best model (highest CV AUC on the 413 QC polygons, chosen without looking at November):
   share of model = drop in held-out QC AUC when the feature is shuffled (5 spatial folds x 5 shuffles), rescaled
   to 100%; direction = sign of the feature's Spearman correlation with plantation on the training rows.
The best model is refit here with the setting and QC weight recorded in run_config.json (ridge/lasso LR or RF; the nets and
the tree are not refit, so if one of them wins the best LR/RF model is used and the slide says so).
Run from models/ after compare_models_auc.py:  python model_comparison_deck.py
"""
import json, os, re, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "model_comparison")
res = pd.read_csv(os.path.join(OUT, "auc_comparison.csv"))
from plot_auc_comparison import plot
plot(res, os.path.join(OUT, "auc_comparison.png"))   # redraw the chart from the CSV

# ---------------------------------------------------------------- same rows, folds and feature sets as compare_models_auc.py
df = pd.read_csv(os.path.join(HERE, "..", "Master Data", "master_features_v4.csv"))
X32 = list(df.loc[:, "nc_B_SAG_SON":"lh_ever_open"].columns)
train = df[df.role == "train"].dropna(subset=X32).reset_index(drop=True)
is_qc = (train.set == "qc").to_numpy(); y = train.label.to_numpy()
FOLDS = list(GroupKFold(n_splits=5, shuffle=True, random_state=0).split(train, groups=train.block))
CFG = json.load(open(os.path.join(OUT, "run_config.json"), encoding="utf-8"))
SETS = CFG["feature_sets"]
assert all(res.loc[res.features == k, "n features"].eq(len(v)).all() for k, v in SETS.items())

# Julia's recipe, as in compare_models_auc.py: target = forest, weights = QC weight w (chosen per feature set)
# x class balance computed on the fitting rows, median-impute + standardise fitted on those rows
y_f = 1 - y

def sample_weights(idx, w):
    yy = y_f[idx]
    cls = np.where(yy == 1, len(yy) / (2 * (yy == 1).sum()), len(yy) / (2 * (yy == 0).sum()))
    return np.where(is_qc[idx], w, 1.0) * cls

def make(model, setting):
    if model in ("Ridge LR", "Lasso LR"):
        C = float(re.search(r"C=([\d.e+-]+)", setting).group(1))
        return "lr", (LogisticRegression(C=C, max_iter=5000) if model == "Ridge LR" else
                      LogisticRegression(penalty="l1", C=C, solver="saga", max_iter=20000, tol=1e-3))
    mf, msl = setting.split("/")
    mf = mf if mf == "sqrt" else float(mf)
    return "rf", RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1, max_features=mf, min_samples_leaf=int(msl))

def fit(kind, m, X, idx, w):
    """Returns a function giving P(plantation)."""
    if kind == "lr":
        med = np.nanmedian(X[idx], axis=0)
        fill = lambda Z: np.where(np.isnan(Z), med, Z)
        sc = StandardScaler().fit(fill(X[idx]))
        m.fit(sc.transform(fill(X[idx])).astype(np.float32), y_f[idx], sample_weight=sample_weights(idx, w))
        return lambda Z: 1 - m.predict_proba(sc.transform(fill(Z)).astype(np.float32))[:, 1]
    m.fit(X[idx], y[idx]); return lambda Z: m.predict_proba(Z)[:, 1]

ranked = res[res.model != "SAG alone"].sort_values("CV AUC (413 QC)", ascending=False)
overall_best = ranked.iloc[0]
best = ranked[ranked.model.isin(["Ridge LR", "Lasso LR", "Random forest"])].iloc[0]
cols = SETS[best.features]; X = train[cols].to_numpy(np.float64); w_best = CFG["qc_weight"][best.features]
print(f"Best by CV AUC: {overall_best.model} ({overall_best.features}); feature table for {best.model} ({best.features})")

rng = np.random.default_rng(0); drop = pd.Series(0.0, index=cols); oof_check = np.zeros(len(y))
for tr, va in FOLDS:
    kind, m = make(best.model, best.setting); f = fit(kind, m, X, tr, w_best); q = va[is_qc[va]]
    oof_check[va] = f(X[va])
    base = roc_auc_score(y[q], f(X[q]))
    for j, c in enumerate(cols):
        d = []
        for _ in range(5):
            Xs = X[q].copy(); Xs[:, j] = rng.permutation(Xs[:, j]); d.append(base - roc_auc_score(y[q], f(Xs)))
        drop[c] += np.mean(d) / len(FOLDS)
# the refit must reproduce the CV AUC of compare_models_auc.py, or the shares describe a different model
auc_check = roc_auc_score(y[is_qc], oof_check[is_qc])
print(f"Refit check: CV AUC {auc_check:.4f} here vs {best['CV AUC (413 QC)']:.4f} in auc_comparison.csv")
assert abs(auc_check - best["CV AUC (413 QC)"]) < 0.002, "refit does not reproduce the compared model"
share = 100 * drop.clip(lower=0) / drop.clip(lower=0).sum()
sign = {c: np.sign(train[c].corr(pd.Series(y), method="spearman")) for c in cols}

DESC = {
    "nc_B_SAG_SON": ("SAG Sep–Nov", "SAG in Sep–Nov: higher = flatter, darker green spectrum"),
    "nc_B_SAG_phase_sin": ("SAG seasonal timing", "Timing of the SAG seasonal peak (sine of its phase)"),
    "mm_SAG_win": ("SAG winter", "SAG in winter (Apr–Sep)"),
    "nc_wi3_NDMI": ("NDMI winter", "Moisture index NDMI in winter (Apr–Sep)"),
    "nc_su3_NDMI": ("NDMI summer", "Moisture index NDMI in summer"),
    "nc_sg3_NDVI": ("NDVI growing season", "Vegetation index NDVI over the growing season"),
    "mm_NDVI_win": ("NDVI winter", "Vegetation index NDVI in winter (Apr–Sep)"),
    "mm_B6_win": ("B6 red-edge winter", "Red-edge reflectance (B6) in winter (Apr–Sep)"),
    "mm_B8A_win": ("B8A near-infrared winter", "Near-infrared reflectance (B8A) in winter; useful mainly as a correction to winter SAG"),
    "nc_B_NDRE_phase_sin": ("Red-edge seasonal timing", "Timing of the red-edge index (NDRE) seasonal peak"),
    "nc_B_SWIR_phase_sin": ("SWIR seasonal timing (sin)", "Timing of the shortwave-infrared seasonal cycle (sine)"),
    "nc_B_SWIR_phase_cos": ("SWIR seasonal timing (cos)", "Timing of the shortwave-infrared seasonal cycle (cosine)"),
    "nc_E_eth_h": ("ETH canopy height", "ETH canopy height in 2020 at the point"),
    "nc_E_eth_sd50": ("ETH height spread (50 m)", "Spread of ETH canopy height within 50 m"),
    "nc_F_VHminusVV_median": ("Radar VH − VV", "Sentinel-1 radar VH minus VV backscatter (median): canopy structure"),
    "nc_F_VH_median": ("Radar VH", "Sentinel-1 radar VH backscatter (median)"),
    "nc_D_max_nbr_drop": ("Largest NBR drop", "Largest year-to-year drop in the Landsat burn ratio (NBR): a clearing"),
    "nc_D_cc_n_breaks": ("Canopy-cover breaks", "Number of breaks in the Landsat canopy-cover time series"),
    "nc_D_years_continuous_forest": ("Years of continuous forest", "Years the point has stayed forest without interruption (Landsat)"),
    "nc_D_lt_n_vertices": ("LandTrendr segments", "Number of LandTrendr trend changes in the Landsat history"),
    "nc_D_ndvi_1985_89": ("NDVI 1985–89", "Landsat NDVI at the start of the record (1985–89)"),
    "nc_D_h_total_loss_px": ("Hansen loss pixels (150 m)", "Hansen tree-cover-loss pixels within 150 m, up to the as-of year"),
    "nc_nfw": ("Natural Forests map 2020", "Probability of natural forest in the Natural Forests of the World 2020 map"),
    "rh_n_cycles": ("Harvest cycles since 1985", "Number of cut-and-regrow cycles detected in the Landsat record"),
    "rh_s_std": ("NBR variability since 1985", "Year-to-year spread of the Landsat burn ratio (NBR) since 1985; cutting and regrowing makes it swing"),
    "rh_s_frac_below_forest": ("Share of years below forest", "Share of years the NBR was below a typical forest level"),
    "rh_abrupt_start": ("Abrupt start", "The history starts with an abrupt change (clearing)"),
    "nc_hansen_tc2000": ("Hansen tree cover 2000", "Hansen tree cover in 2000 at the point"),
    "lh_natural_run_years": ("Years natural (MapBiomas)", "Longest run of years mapped as natural vegetation by MapBiomas"),
    "lh_n_changes": ("Land-use changes (MapBiomas)", "Number of class changes in the MapBiomas history"),
    "lh_ever_open": ("Ever open (MapBiomas)", "Mapped as open land at least once in the MapBiomas history"),
}
feat = pd.DataFrame({"code": cols, "name": [DESC[c][0] for c in cols], "what": [DESC[c][1] for c in cols],
                     "dir": ["Plantation" if sign[c] > 0 else "Forest" for c in cols],
                     "share": share.values}).sort_values("share", ascending=False).reset_index(drop=True)
feat.round(2).to_csv(os.path.join(OUT, "best_model_feature_table.csv"), index=False)
print(feat[["code", "dir", "share"]].round(1).to_string(index=False))

# ---------------------------------------------------------------- deck (python-pptx), project palette
BURG, BLUE, GREY, INK, WHITE, TINT = (RGBColor(0x75, 0, 0x14), RGBColor(0x3B, 0x6E, 0xA8), RGBColor(0x59, 0x59, 0x59),
                                     RGBColor(0x26, 0x26, 0x26), RGBColor(255, 255, 255), RGBColor(0xF6, 0xEC, 0xEE))
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
prs.core_properties.title = "Model comparison: AUC and drivers"

def new_slide(title, sub):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tf = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(1.0)).text_frame; tf.word_wrap = True
    r = tf.paragraphs[0].add_run(); r.text = title; r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = BURG; r.font.name = "Calibri"
    p = tf.add_paragraph(); r = p.add_run(); r.text = sub; r.font.size = Pt(12); r.font.color.rgb = GREY; r.font.name = "Calibri"
    return s

def note(s, text, top):
    tf = s.shapes.add_textbox(Inches(0.5), Inches(top), Inches(12.3), Inches(0.8)).text_frame; tf.word_wrap = True
    r = tf.paragraphs[0].add_run(); r.text = text; r.font.size = Pt(11); r.font.color.rgb = GREY; r.font.name = "Calibri"

def table(s, data, widths, top, row_h, highlight=(), right=()):
    t = s.shapes.add_table(len(data), len(data[0]), Inches(0.5), Inches(top), Inches(sum(widths)), Inches(row_h * len(data))).table
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(data):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = ""; c.margin_top = c.margin_bottom = Inches(0.03)
            p = c.text_frame.paragraphs[0]
            if j in right: p.alignment = PP_ALIGN.RIGHT
            for k, (txt, o) in enumerate(v if isinstance(v, list) else [(v, {})]):
                if o.get("newline"):
                    p = c.text_frame.add_paragraph()
                r = p.add_run(); r.text = txt; r.font.name = "Calibri"; r.font.size = Pt(o.get("size", 12))
                r.font.bold = o.get("bold", i == 0); r.font.color.rgb = WHITE if i == 0 else o.get("color", INK)
            c.fill.solid(); c.fill.fore_color.rgb = BURG if i == 0 else (TINT if i in highlight else WHITE)

# 1. chart
s = new_slide("Models beat SAG alone clearly in CV, narrowly on November",
              "Same 2,113 training rows, same 5 spatial folds, same features for every model. Blue = all 31 features, burgundy = selected 10.")
s.shapes.add_picture(os.path.join(OUT, "auc_comparison.png"), Inches(0.75), Inches(1.3), height=Inches(6.0))

# 2. AUC table
sag = res[res.model == "SAG alone"].iloc[0]
fmt = lambda r, a, lo, hi: f"{r[a]:.3f} [{r[lo]:.2f}–{r[hi]:.2f}]"
AUTHOR = {"Ridge LR": "Julia", "Lasso LR": "Julia", "Neural net": "Julia", "History + spectral avg": "Julia",
          "Random forest": "Clement", "Optimal tree": "Clement", "SAG alone": "Cropin"}
data = [["Model", "Features", "CV AUC, 413 QC [95% CI]", "Gain vs SAG", "November AUC, 153 [95% CI]", "Gain vs SAG"]]
hl = []
order = [("SAG alone", "-")] + [(m, f) for f in SETS for m in AUTHOR if m != "SAG alone" and ((res.model == m) & (res.features == f)).any()]
for m, f in order:
    r = res[(res.model == m) & (res.features == f)].iloc[0]
    sag_row = m == "SAG alone"
    data.append([[(m, {"bold": True}), (f"  ({AUTHOR[m]})", {"color": GREY, "size": 10})],
                 "1 (nc_A_SAG)" if sag_row else f"{f.split()[0]} ({int(r['n features'])})",
                 fmt(r, "CV AUC (413 QC)", "CV lo", "CV hi"),
                 "" if sag_row else f"{r['CV AUC (413 QC)'] - sag['CV AUC (413 QC)']:+.3f}",
                 fmt(r, "Nov AUC (153)", "Nov lo", "Nov hi"),
                 "" if sag_row else f"{r['Nov AUC (153)'] - sag['Nov AUC (153)']:+.3f}"])
    if m == overall_best.model and f == overall_best.features:
        hl.append(len(data) - 1)
s = new_slide("AUC by model and feature set",
              "AUC = chance a random plantation scores higher than a random forest (0.5 = coin flip, 1 = perfect). "
              "CV = out-of-fold on the 413 original QC polygons; November = 153 new QC polygons, scored once.")
table(s, data, [3.4, 1.7, 2.3, 1.2, 2.5, 1.2], 1.35, 0.36, hl, right=(2, 3, 4, 5))
tied = ranked[ranked["CV AUC (413 QC)"].round(3) == round(overall_best["CV AUC (413 QC)"], 3)]
tie = "" if len(tied) == 1 else " (tied at 3 decimals with " + ", ".join(f"{t.model}, {t.features.lower()}" for t in tied.iloc[1:].itertuples()) + ")"
note(s, f"Shaded = best model by CV AUC ({overall_best.model}, {overall_best.features.lower()}){tie}, chosen before looking at November. "
        "All = the 32 v4 features minus the circular MapBiomas 10 m map (Julia's 31); Selected = the 10 kept by the V2 notebook's rules. "
        "Settings tuned in CV per model (LR: C and QC weight; nets: Optuna, 30 trials; RF: grid; tree: depth 1–5).", 6.65)

# 3. feature table
TOP = 9 if len(feat) > 10 else len(feat)
title_model = f"{best.model}, {best.features.lower()} ({len(cols)})"
s = new_slide(f"What drives the best model: {title_model}",
              "Share of model = drop in held-out QC AUC when the feature is shuffled, rescaled to 100%. "
              "Higher value means = direction of the feature's correlation with plantation.")
data = [["Feature", "What it measures", "Higher value means", "Share of model"]]
for _, r in feat.head(TOP).iterrows():
    data.append([[(r["name"], {"bold": True, "size": 12}), (r.code, {"newline": True, "size": 10, "color": GREY})], r.what,
                 [(r.dir, {"bold": True, "color": BURG if r.dir == "Plantation" else BLUE})],
                 "< 1%" if r.share < 0.5 else f"{r.share:.0f}%"])
if len(feat) > TOP:
    rest = feat.iloc[TOP:]
    data.append([[(f"{len(rest)} other features", {"bold": True, "size": 12})],
                 "Each below " + ("1%" if rest.share.max() < 0.5 else f"{rest.share.max():.0f}%") + "; 0% means shuffling it did not lower AUC",
                 "", f"{rest.share.sum():.0f}%"])
table(s, data, [3.3, 6.0, 1.7, 1.3], 1.35, 0.5, right=(3,))
if best.model != overall_best.model or best.features != overall_best.features:
    note(s, f"The overall best by CV AUC was {overall_best.model} ({overall_best.features.lower()}); "
            f"this table uses the best ridge/lasso/RF model, which can be refit here.", 6.8)

path = os.path.join(OUT, "model_comparison.pptx"); prs.save(path); print("saved", path)
