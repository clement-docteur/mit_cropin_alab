# Final model search: protocol (locked 2026-11-18, before any run)

Meera Mehta, with Claude. This extends Nathan's combined-model search (`combined_model/docs/Combined Model Search Protocol.md`)
and doesn't replace it. Everything here is fixed **before** the search runs. The finalists are written to
`docs/final_search/finalists.json` before the held-back half is scored, and the held-back half is scored once.

## Why another search
Nathan's search trained on, and chose models with, MapBiomas points only. Two findings since then:
- Some signals, such as the winter red-edge contrast and winter NDMI, are weak on MapBiomas points but useful at Cropin's alerts. A search
  judged on MapBiomas can't find them (`src/i2_redge_test.py`).
- A cutoff set on MapBiomas hides about 10% of alert forest, not 5%.

So this search **judges every candidate at the alerts (QC dev)** and lets the QC dev polygons **into training, with a weight**,
using cross-validation over QC dev blocks so that no polygon is ever scored by a model that trained on it.

## Data
`master_features_v3.csv` (team Drive; local only, gitignored). It holds the same rows, windows and features as Nathan's search.
- **MapBiomas training:** `train_eligible` (1,700 dev points). The MapBiomas lockbox is not touched.
- **QC dev:** 207 polygons (58 forest), 55 blocks of 0.25°. Used for training (weighted) and for every choice.
- **QC held-back:** 207 polygons (59 forest). **Scored once, for the finalists only.** Note: the team and Meera have each
  looked at this half before, so it's no longer pristine. Cropin's own held-back alerts would be the real test.

## Feature pools
Every pool includes one added feature, the winter red-edge ratio `RE_win = (B8A − B6) / (B8A + B6)`.
- **ALL**: Nathan's 32-feature interpretable pool, plus Cropin's SAG Oct–Jan (`nc_A_SAG`), plus `RE_win`.
- **NO_MB**: ALL without the MapBiomas-derived features (`nc_H_mapbiomas10m_plantation`, `lh_*`). These are circular on MapBiomas points.
- **S2**: Sentinel-2 colour and season features only: SAG Oct–Jan, SAG Sep–Nov, SAG phase, SAG winter, NDMI winter and summer, NDVI Oct–Jan
  and winter, B6 and B8A winter, `RE_win`, and the NDRE and SWIR phases. These are all 10–20 m and need no history. This is Deepak's stated preference.

## Fixed reference models (no feature selection)
- **SAG** (`nc_A_SAG` alone).
- **Lean 4** (Nathan).
- **I2's 14 features** (L1, as in the team's search).
- **Meera's 6**, in team windows: `nc_A_SAG`, `mm_SAG_win`, `mm_B6_win`, `mm_B8A_win`, `nc_wi3_NDMI`, `mm_NDVI_win`. L2 logistic.

## Model families
Interpretable:
- **L1 logistic** (sparse), C ∈ {0.02, 0.05, 0.1, 0.3};
- **elastic net** (l1_ratio 0.5), C ∈ {0.05, 0.1, 0.3};
- **spline GAM**: additive cubic splines (4 knots) + L2 logistic on the features an L1 fit keeps, C ∈ {0.1, 1};
- **decision tree**, depth ∈ {3, 4}, min leaf 20.

Black box, as a ceiling:
- **random forest** (300 trees, min leaf 5);
- **gradient boosting** (HistGB, depth 3, learning rate 0.05, early stopping).

All models use median imputation, then scaling where relevant. Hyperparameters are chosen by inner grouped CV (4 folds) on each training set.
EBM (explainable boosting) was considered, but the `interpret` package isn't installed, so the spline GAM fills that role.

## QC weight in training
r = total QC-dev weight ÷ total MapBiomas weight, r ∈ {0, 0.25, 1}. r = 0 is Nathan's setup (MapBiomas only).

## Evaluation on QC dev (used for all choices)
- **Outer CV:** StratifiedGroupKFold(5) over QC dev blocks, seeds 0, 1, 2.
- **Each fold:** train on all MapBiomas training points plus the other QC dev folds (weighted), and score the held-out QC dev fold.
- **Primary metric:** out-of-fold QC dev AUC, averaged over seeds.
- **Secondary metric:** plantation recall at a cutoff that lets ≤ 5% of QC dev out-of-fold forest scores through (2 of 58), averaged over seeds.
  It's noisy, so it's used only as a check.

## Selection rule
- **Best interpretable** = the highest mean QC dev AUC among interpretable candidates. Among candidates within 0.01 of the best, the one with the
  fewest features used wins. It must also have recall at least as high as SAG's.
- **Best black box** = the highest mean QC dev AUC among RF and HGB.

## Held-back scoring (once)
- **Models:** finalists, plus SAG, plus I2 as the team ran it.
- **Fit:** each is fit on all MapBiomas training points plus all QC dev (its chosen r).
- **Two cutoffs, both reported:**
  - **(a) Team rule:** 5% forest error on MapBiomas out-of-fold scores.
  - **(b) Alert rule:** 5% forest error on the QC dev out-of-fold scores from the search.
- **Reported:** AUC with a 0.25° block-bootstrap 95% CI (2,000 resamples, seed 2026), forest errors with a Wilson CI, recall, and paired AUC
  differences against SAG and against I2.

## What would change our conclusions
- If no interpretable finalist beats SAG on held-back AUC with a CI above zero, we report "no clear gain over SAG" and recommend
  collecting more labelled alerts.
- If r > 0 wins on QC dev but not on held-back, training on alerts is overfitting.
