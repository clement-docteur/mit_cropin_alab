# Models

Each model scores a point as natural forest or plantation from the features in `master_features_v5.csv`. Every
model is trained and evaluated the same way, so the results can be compared directly.

| Folder | Notebooks |
|---|---|
| `logistic_regression/` | `ridge_lasso_lr.ipynb`: ridge (L2) and lasso (L1) logistic regression · `reduced_features_lr.ipynb`: the same on a reduced feature set chosen by backward elimination |
| `neural_network/` | `neural_network.ipynb`: small fully connected network tuned with Optuna |
| `random_forest/` | `random_forest.ipynb` |
| `xgboost/` | `xgboost.ipynb` |
| `optimal_classification_tree/` | `optimal_classification_tree.ipynb`: a single interpretable tree (Interpretable AI) · `budget_aware_oct.ipynb`: the same tree tuned for plantations caught at the 5% forest-error limit · `train_oct.jl`: the Julia script that fits the trees |
| `common.py` | Shared code: data loading, folds, sample weights, the cutoff rule, metrics and plots |
| `data/` | `master_features_v5.csv`, the feature table |
| `final_model/` | The final model as plain numbers (`final_model.json`), `predict.py` to score new points, and a README on how to use them |

Each model folder has `results/` (aggregate CSVs) and `figures/` (PNGs), both written by its notebooks. Running a
notebook also writes `saved_models/` with the trained models (see below); it is not in the repository.

## How every model is trained and evaluated
- **Target:** `label_forest` (1 = natural forest, 0 = plantation). Every model outputs a forest score.
- **Training rows:** 4,054 (3,662 MapBiomas points in the south and southeast, 392 Cropin QC polygons).
- **Sample weights:** both classes weigh the same, and the QC polygons together carry half of the training weight.
- **Cross-validation:** 5 fixed spatial folds. Each fold validates on one fifth of the QC polygons, and trains on all
  other rows except MapBiomas points in the same 0.5° cell. All tuning uses these folds only.
- **Feature sets:** all 29 features, and the 26 without the MapBiomas-derived `lh_` features (these are circular on
  MapBiomas points).
- **Cutoff:** a point is called plantation when its forest score is below the cutoff. The cutoff is the highest
  value at which at most 5% of the QC training forests are called plantation, chosen in cross-validation and then
  frozen.
- **Test sets, scored once at the end:** `qc_test` (169 QC polygons, spatially separated from training), `mb_test`
  (932 MapBiomas points in the south and southeast) and `region_test` (24,680 MapBiomas points in regions never
  used in training).
- **Baselines:** SAG alone (Cropin's plantation index) and the MapBiomas 10 m map.

**Metrics.** *AUC*: the chance that a randomly chosen forest scores higher than a randomly chosen plantation (0.5 =
coin flip, 1 = perfect). *Plantations caught*: share of real plantations called plantation (on Cropin's alerts, the false alarms that
would be cleared).
*Forest error*: share of real forests called plantation (deforestation that would be hidden).

## Results
Validation is cross-validation on the 392 QC training polygons. Test numbers use the cutoff frozen in validation.

**Final model:** the reduced-feature ridge LR (13 features, chosen by backward elimination) is the model in our final
report. On `qc_test` it catches 71 of 110 plantations (64.5%) and calls 2 of 59 forests plantation (3.4%); its AUC is
0.899 on `qc_test`, 0.996 on `mb_test`, and 0.997 on `region_test`. The final report gives the plantation count as 70
of 110; the code gives 71, and the numbers here come straight from the code
(`logistic_regression/results/reduced_features_test_results.csv`).

| Model (29 features unless noted) | Val AUC | Val caught | qc_test caught | qc_test forest error | mb_test caught | mb_test forest error | region_test forest error |
|---|---|---|---|---|---|---|---|
| Ridge LR | 0.925 | 63% | 58% | 5.1% | 89% | 0.9% | 0.1% |
| Lasso LR | 0.924 | 64% | 62% | 5.1% | 89% | 1.1% | 0.1% |
| **Reduced-feature ridge LR (13 features, final model)** | 0.917 | 68% | 64% | 3.4% | 93% | 1.1% | 0.1% |
| Neural net | 0.923 | 55% | 61% | 0.0% | 71% | 0.4% | 0.0% |
| Random forest | 0.916 | 64% | 72% | 6.8% | 87% | 1.1% | 0.0% |
| XGBoost | 0.921 | 55% | 63% | 3.4% | 85% | 0.7% | 0.0% |
| Optimal classification tree | 0.848 | 34% | 31% | 8.5% | 43% | 1.3% | 0.0% |
| SAG alone (baseline) | 0.850 | 36% | 54% | 6.8% | 34% | 2.9% | 3.6% |
| MapBiomas 10 m map (baseline) | – | 15% | 18% | 5.1% | 86% | 3.3% | 0.0% |

The budget-aware tree (26 features, no `lh_`) catches 66% of plantations in validation and 66% on `qc_test`, but with
8.5% forest error on `qc_test` and 3.4% on `mb_test`. Results without the `lh_` features and confidence intervals
are in each folder's `results/`.

**Caveats.** Every model except the single tree beats SAG alone and the MapBiomas map in cross-validation, and the
linear, neural, random forest and boosted models are within about 0.01 AUC of each other. The QC test set is
small (59 forests), so one forest is 1.7 percentage points of forest error, and zero errors still allow a true rate of up to about 6%. SAG may have played a part
in how some QC alerts were flagged or checked, which could favour SAG on QC data. The MapBiomas test sets give a
second view, but the `lh_` features and the MapBiomas map are circular there.

## Saved models
**The final model** is committed in `final_model/` as plain numbers (feature medians, means, standard deviations,
coefficients, intercept and cutoff) with `predict.py`, which needs only NumPy and pandas. It is the
`for_mb_region` fit of the reduced-feature ridge LR (all training rows, C = 0.1). Refitting it from these numbers
reproduces the `mb_test` and `region_test` results above exactly (93.1% and 88.0% of plantations caught; 1.1% and
0.1% of forests called plantation). The `qc_test` numbers come from a separate fit that leaves out the 207
MapBiomas rows next to `qc_test`, so they are not reproduced by this file.

**Every model** can also be saved by its notebook. Each notebook ends by saving its final models and frozen
cutoffs to `saved_models/` in its folder. Every model has two fits: `for_qc_test` and `for_mb_region` (all training rows). Use `for_mb_region` to score new polygons:
```python
import joblib
saved = joblib.load("saved_models/ridge_lasso_models.pkl")   # first run the notebook's setup and model-class cells
model, cutoff = saved["models"]["Ridge LR | all"]["for_mb_region"], saved["cutoffs"]["Ridge LR | all"]
is_plantation = model.predict(new_polygons) < cutoff          # new_polygons: a DataFrame with the feature columns
```
The trees are saved as Interpretable AI `.json` files (load in Julia with `IAI.read_json`), with the median fill
values and cutoffs in a `.pkl`. These pickles are not committed: they are large and need the notebook's own
classes to load.

## Running
From a model folder, run its notebook top to bottom, e.g.
`jupyter nbconvert --to notebook --execute --inplace random_forest.ipynb`. Approximate times on a laptop:
ridge/lasso 1–2 min, reduced features 4 min, random forest 6 min, XGBoost 5 min, neural net 15 min, OCT 15 min,
budget-aware OCT about 1 hour.

The optimal classification trees need Julia 1.11 with the Interpretable AI system image and a licence
(`julia +1.11.6/IAI/3.2.2`). Set the `IAI_JULIA` environment variable if your command is different.
