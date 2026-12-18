# Data

`master_features_v5.csv` is the feature table every model uses: 35,389 rows (575 Cropin QC alerts and 34,814
MapBiomas validation points) × 72 columns. Pick rows with the `role` column (`train`, `qc_test`, `mb_test`,
`region_test`, or an `excluded_` reason).

The target is `label` (1 = plantation, 0 = natural forest). The model code uses `label_forest`, the same target
coded the other way (1 = natural forest), so model scores are forest scores.

Every column is defined in the
[data dictionary](../../Feature_Extraction/Master%20feature%20table%20v5%20-%20Data%20Dictionary.pdf).
