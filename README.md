# Telling plantation harvests from deforestation in southern Brazil

MIT Analytics Lab × Cropin, fall 2026. Meera Mehta, Julia Hansen, Clement Docteur, and Nathan Chu.

Under the EU Deforestation Regulation (EUDR), land that was forest on December 31, 2020, and was cleared later
cannot supply the EU. Cropin's forest layer raises an alert when forest is cleared, but most alerts in southern
Brazil are legal harvests of eucalyptus and pine plantations. Of the 433 alerts in Cropin's first QC batch, 72%
were plantations.

This repository scores each alert with the probability that the trees were a plantation, for Paraná, Santa
Catarina, and Rio Grande do Sul. The model is tuned to clear as many plantation alerts as possible while calling
at most 5% of real forests plantation, so that real deforestation is not hidden.

## Start here
- **To score alerts:** [`Models/final_model/`](Models/final_model/) has the final model and a short script that
  needs only NumPy and pandas. Its README explains the output, the cutoff, and the 13 features.
- **To see how the models compare:** [`Models/README.md`](Models/README.md).
- **To see what each column of the data means:** the
  [data dictionary](Feature_Extraction/Master%20feature%20table%20v5%20-%20Data%20Dictionary.pdf).

## Results in brief
On Cropin's 169 held-out QC alerts, the final model, at its frozen cutoff, called 71 of 110 plantations plantation
(65%) and 2 of 59 natural forests plantation (3%). Cropin's SAG index, at the same 5% rule, called 59 of 110
plantations and 4 of 59 forests plantation. On 932 MapBiomas reference points in the south and southeast, the
model caught 93% of plantations and called 1% of forests plantation; SAG caught 34% and called 3%.

The held-out set has only 59 forests, so one forest moves the error rate by 1.7 points. The final report gives the
plantation count as 70 of 110; the code gives 71, and this repository follows the code.

## What is in the repository
| Folder | Contents |
|---|---|
| [`Models/`](Models/) | The final model, the code for every model we compared (logistic regression, neural network, random forest, XGBoost, optimal classification tree), and their results and figures |
| [`Models/data/`](Models/data/) | `master_features_v5.csv`, the feature table every model uses |
| [`Feature_Extraction/`](Feature_Extraction/) | The Earth Engine and Python scripts that built the feature table, and the data dictionary |

## Rerunning the models
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd Models/logistic_regression
jupyter nbconvert --to notebook --execute --inplace reduced_features_lr.ipynb
```
Each notebook runs top to bottom from its own folder, and seeds are fixed, so a rerun reproduces its results and
figures. The final model is in `reduced_features_lr.ipynb`. The optimal classification tree notebooks also need
Julia and an Interpretable AI licence (see [`Models/README.md`](Models/README.md)).
