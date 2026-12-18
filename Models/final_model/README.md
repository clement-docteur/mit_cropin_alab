# Final model

The model from our final report: a ridge logistic regression on 13 features. It is stored as plain numbers in
`final_model.json`, so scoring needs only NumPy and pandas (`predict.py`).

```bash
python predict.py alerts_with_features.csv alerts_scored.csv
```

## What it returns
For each row, `predict.py` adds three columns:

| Column | Meaning |
|---|---|
| `plantation_probability` | Probability that the trees were a plantation |
| `forest_probability` | 1 − `plantation_probability` |
| `is_plantation` | `True` when `plantation_probability` is above 0.927 |

The 0.927 cutoff is strict on purpose. It was set so that at most 5% of the natural forests among Cropin's QC
training alerts were called plantation. On Cropin's held-out alerts, it called 71 of 110 plantations plantation and
2 of 59 natural forests plantation. Alerts below the cutoff should go through manual QC as they do today.

The cutoff is a choice, not part of the model. A higher cutoff calls fewer alerts plantation and misses fewer
forests; a lower one does the opposite.

## The 13 features
Sorted by weight. A negative weight pushes toward plantation, a positive weight toward natural forest. Weights are
per standard deviation, so they can be compared with each other.

| Feature | Column | Source | Weight |
|---|---|---|---|
| Canopy darkness in winter (SAG, Apr–Sep) | `mm_SAG_win` | Sentinel-2 | −1.75 |
| Year-to-year variation in canopy (NBR), since 1985 | `rh_s_std` | Landsat | −1.71 |
| Leaf moisture in winter (NDMI, Apr–Sep) | `nc_wi3_NDMI` | Sentinel-2 | −1.71 |
| Natural Forests of the World 2020 probability | `nc_nfw` | Natural Forests of the World | +0.92 |
| Near-infrared reflectance in winter (B8A, Apr–Sep) | `mm_B8A_win` | Sentinel-2 | −0.84 |
| Share of years with a thinner canopy than closed forest | `rh_s_frac_below_forest` | Landsat | +0.80 |
| Hansen forest-loss pixels within 150 m | `nc_D_h_total_loss_px` | Hansen GFC | −0.76 |
| Years of continuous natural woody cover | `lh_natural_run_years` | MapBiomas Collection 9 | +0.44 |
| Leaf moisture in summer (NDMI, Dec–Mar) | `nc_su3_NDMI` | Sentinel-2 | +0.43 |
| Tree cover in 2000 | `nc_hansen_tc2000` | Hansen GFC | +0.34 |
| Greenness in winter (NDVI, Apr–Sep) | `mm_NDVI_win` | Sentinel-2 | +0.32 |
| Years of continuous closed forest | `nc_D_years_continuous_forest` | Landsat | −0.31 |
| Variation in canopy height within 50 m | `nc_E_eth_sd50` | ETH canopy height 2020 | −0.27 |

Exact definitions are in the
[data dictionary](../../Feature_Extraction/Master%20feature%20table%20v5%20-%20Data%20Dictionary.pdf), section 6.
Some weights look odd on their own (for example, more years of continuous closed forest pushes slightly toward
plantation). These features overlap, and the model splits their effect, so read the weights together rather than
one at a time.

## Building the features for a new alert
Every feature must use imagery only up to the **as-of year**: the year before the clearing. The Sentinel-2
features are medians over the three years up to and including the as-of year. Features computed after the
clearing describe bare ground and give wrong scores.

This repository does not include a script that builds features for new alerts. The closest starting point is the QC pipeline in
[`Feature_Extraction/`](../../Feature_Extraction/) (`step3_qc_nov_script.py`, `qc_nov_template.js`, and
`step4_build_qc_nov.py`), which built these features for Cropin's November QC alerts. To use it for new alerts:

- drop the label, overlap, and consistency checks against the older `master_features_v3.csv`;
- add the as-of years you need to `qc_nov_template.js`, which exports features only for 2024 and 2025;
- update the clearing-date window in `step4_build_qc_nov.py`, which currently looks for clearings from 2022 to 2026;
- keep only the 13 columns above.

The MapBiomas history (Collection 9) ends in 2023, so for later as-of years the code stops at 2023. Switching to
a newer MapBiomas collection would change this feature slightly.

Missing values are filled with the training medians, so a row with a few gaps still gets a score. A row with
many gaps gets a score close to the training average and should go to manual QC.

## Where it was tested
Southern Brazil only (Paraná, Santa Catarina, Rio Grande do Sul), trained on MapBiomas points in the south and
southeast and on Cropin's QC alerts. Several features (winter season, Natural Forests of the World, MapBiomas
history) are specific to Brazil or to this climate. Test it before using it elsewhere.

This file holds the fit on all 4,054 training rows. The held-out alert numbers above (71/110 and 2/59) come from a
second fit that left out the 207 MapBiomas points next to those alerts, so this file reproduces the MapBiomas test
results exactly but not the alert numbers. See [`../README.md`](../README.md) for all results.
