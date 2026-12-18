# Telling plantations from natural forest in southern Brazil

Under the EU Deforestation Regulation (EUDR), land that was forest in December 2020 and is cleared later cannot
enter EU supply chains. Cropin's forest layer raises an alert when forest is cleared, but many of these alerts are
routine **plantation harvests** (eucalyptus and pine), not deforestation.

This project builds models that score each alert as plantation or natural forest from satellite features, for
Paraná, Santa Catarina and Rio Grande do Sul. The goal is to remove as many plantation false alarms as possible
while calling **at most 5% of real forests plantation**, so that real deforestation is not hidden.

## Repository
| Folder | Contents |
|---|---|
| [`Feature_Extraction/`](Feature_Extraction/) | Earth Engine scripts and Python scripts that build the feature table, plus the data dictionary ([`Master feature table v5 - Data Dictionary.pdf`](Feature_Extraction/Master%20feature%20table%20v5%20-%20Data%20Dictionary.pdf)) |
| [`Models/`](Models/) | One folder per model (logistic regression, neural network, random forest, XGBoost, optimal classification tree), with code, results and figures |

## Final model
The model in our final report is the **reduced-feature ridge logistic regression** (13 features), in
[`Models/logistic_regression/reduced_features_lr.ipynb`](Models/logistic_regression/reduced_features_lr.ipynb).
Its features and coefficients are in `Models/logistic_regression/results/reduced_features_selected_features.csv`.
The other models are kept for comparison. See [`Models/README.md`](Models/README.md) for all results.

To score new points without rerunning any notebook, use [`Models/final_model/`](Models/final_model/): the fitted
model is stored as plain numbers in `final_model.json`, and `predict.py` needs only NumPy and pandas:
```bash
python Models/final_model/predict.py my_points.csv my_points_scored.csv
```
The input needs the model's 13 feature columns, built as described in [`Feature_Extraction/`](Feature_Extraction/).

## Data
All models use `master_features_v5.csv`: 4,054 training rows (3,662 MapBiomas points in the south and southeast,
392 Cropin QC polygons) and three test sets. It is in [`Models/data/`](Models/data/), so every notebook runs as
is. Rebuilding the table itself needs the inputs listed in
[`Feature_Extraction/README.md`](Feature_Extraction/README.md).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The optimal classification tree also needs Julia with the Interpretable AI system image and licence
(see [`Models/README.md`](Models/README.md)).

## Running
Each model is a notebook that runs top to bottom from its own folder, for example:
```bash
cd Models/logistic_regression
jupyter nbconvert --to notebook --execute --inplace ridge_lasso_lr.ipynb
```
Seeds are fixed, so rerunning a notebook reproduces its results and figures.
