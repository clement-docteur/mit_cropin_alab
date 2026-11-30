# CCDC: does it help tell plantations from forest?

Nathan Chu, 23–25 November 2026. Requested by Deepak on 18 Nov "for the sake of completeness". Development data only (southern Brazil): 1,700 MapBiomas training points (1,365 forest, 335 plantation) and 207 Cropin QC polygons (58 forest, 149 plantation).

**Answer: no, so CCDC is not in the final model.** On its own it separates plantation from forest well on MapBiomas points but weakly at Cropin's alerts. It adds nothing once NBR variability (`rh_s_std`) is in the model, and its break counts change when the fit gets more data. Deepak had the same worry: the feature "is not robust" (18 Nov meeting, 01:02:06).

## What CCDC is

CCDC (Zhu & Woodcock 2014, [doi:10.1016/j.rse.2014.01.011](https://doi.org/10.1016/j.rse.2014.01.011)) fits a seasonal curve to each Landsat band of a pixel:

$$\hat{x}(t) = a_0 + b\,t + \sum_{k=1}^{3}\left[a_k \cos(2\pi k t) + c_k \sin(2\pi k t)\right]$$

When about 6 clear images in a row fall outside the curve (chi-square test), it declares a **break** and starts a new curve. A clear-cut drops NBR sharply, so harvests should show up as breaks. Our feature `nc_D_cc_n_breaks` counts breaks in the 20 years before the as-of year.

Settings: Landsat 5/7/8/9 Collection 2 Level 2 from 2000; breakpoint bands green, red, NIR, SWIR1, SWIR2; minObservations 6, chiSquareProbability 0.99, minNumOfYearsScaler 1.33, lambda 0.002. Each fit ends at the point's as-of year, so no future data leaks in. Earth Engine code: `changeCounts()` in `master_v5/step2_export_brazil.js`.

## 1. One feature at a time (AUC; 0.5 = chance)

| Feature | MapBiomas points | Cropin QC [95% CI] |
|---|---|---|
| NBR variability (`rh_s_std`) | 0.96 | 0.75 [0.67–0.82] |
| CCDC break count | 0.88 | 0.61 [0.54–0.69] |
| CCDC peak-greenness timing (phase of the yearly NDVI curve) | 0.79 | 0.70 [0.62–0.77] |
| LandTrendr turning points | 0.72 | 0.54 [0.45–0.62] |

Every history feature drops at Cropin's alerts; CCDC drops the most. Its most useful output there is the timing of the yearly NDVI peak, which our Sentinel-2 timing features already partly capture (correlation about 0.4).

## 2. Does it add anything to a model?

Plantations caught at a fixed number of QC forests called plantation (3 of 58 = 5%, and 8 of 58 = 14%). Spatially blocked CV on the QC polygons, mean of 5 seeds.

| Model | AUC | Caught, 3 forests wrong | Caught, 8 forests wrong |
|---|---|---|---|
| SAG only | 0.79 | 33% | 54% |
| SAG + CCDC breaks | 0.80 | 49% | 62% |
| SAG + NBR variability | 0.83 | 43% | 58% |
| Team lasso, 22 features | 0.900 | 59% | 82% |
| Same, without CCDC | 0.898 | 59% | 82% |
| Same, without CCDC and LandTrendr | 0.899 | 59% | 82% |
| Same, better break definitions instead | 0.899 | 58% | 81% |
| Same, plus CCDC harmonic coefficients | 0.896 | 56% | 80% |

Next to SAG alone, CCDC catches more plantations than NBR variability at these two cutoffs but has the lower AUC. With 58 forests, one forest is 1.7 points of forest error, so gaps at a single cutoff are fragile. In the full model, CCDC makes no difference.

## 3. Why it struggles at the alerts

| Group | n | Share with at least one break in 20 years |
|---|---|---|
| MapBiomas forest | 1,365 | 18% |
| MapBiomas plantation | 335 | 86% |
| QC forest | 58 | 26% |
| QC plantation | 149 | 46% |

- **It misses harvests at the alerts.** Most QC polygons are 0.01–0.03 ha, smaller than one Landsat pixel (0.09 ha), so a harvest is mixed with roads and neighbouring stands. A partial harvest or fast eucalyptus regrowth may not give 6 deviating images in a row. *(Our explanation; not tested.)*
- **It rewrites its own history.** Counting the same 2003–2022 window from a fit ending in 2022 and one ending in 2025 changed the break count for 17.6% of plantations (about 1 in 6) and 10.8% of forests. In production, the feature would drift as new data arrives.
- **"Seasonal" breaks are not the problem.** Breaks between similar segments (level within 0.05 NDVI, amplitude within 0.03) are rare in forest: 3% on MapBiomas points, 5% at the alerts.
- **NBR variability covers the same history better.** It uses Landsat from 1985 (several rotations, not 20 years), and has no yes/no test: every dip adds a little. The two are correlated 0.67 on MapBiomas points but only 0.29 at the QC polygons.

## Limits

- Southern Brazil only, development data only.
- Our CCDC settings may differ from Cropin's. Deepak offered Uddesh's scripts (18 Nov); worth rerunning with them.
- The "similar segment" thresholds were our choice and not tuned.
- None of this measures forest that Cropin's layer misses.

The analysis scripts and per-point CCDC fits are not in the repo because they read the confidential QC rows (ask Nathan).
