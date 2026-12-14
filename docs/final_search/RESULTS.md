# Final model search: results (2026-11-18)

Rules: [`docs/final_search_protocol.md`](../final_search_protocol.md), written before the search ran. Code: `src/final_search.py`.
Data: the team's `master_features_v3` (Nathan's windows and split). The search tried 64 candidates:
- 6 model families × 3 feature pools × 3 QC weights;
- plus fixed references.

Every candidate was judged by cross-validation on QC dev blocks. The two finalists were recorded at 19:46 in `finalists.json`, then the
held-back half was scored **once**.

## Held-back results (207 alerts: 59 forest, 148 plantation)
| Model | Features | AUC [95% CI] | Team cutoff¹: forest errors / caught | Alert cutoff²: forest errors / caught |
|---|---|---|---|---|
| Cropin's SAG | 1 | 0.825 [0.76–0.89] | 3/59 / 53% | – |
| I2 (team, as run) | 14 | 0.875 [0.82–0.92] | 2/59 / 50% | – |
| Meera's 6 (team windows, MapBiomas-only training) | 6 | 0.871 [0.81–0.93] | 6/59 / 76% | – |
| **Best interpretable: spline GAM, Sentinel-2 only** | 12 | **0.910 [0.86–0.95]** | 4/59 / 71% | **1/59 / 55%** |
| **Best black box: random forest, no MapBiomas-derived features** | 30 | **0.925 [0.90–0.96]** | 3/59 / 78% | **1/59 / 63%** |

¹ 5% forest error on MapBiomas out-of-fold scores (the team's rule). ² 5% forest error on QC dev out-of-fold scores (alert-based).
For comparison, the team's B5 (random forest + AlphaEarth) scored 0.928 with 2/59 and 62%.

Paired AUC differences (0.25° block bootstrap):
- **GAM vs SAG: +0.086 [+0.044, +0.126]**. Random forest vs SAG: +0.101 [+0.050, +0.157]. Meera's 6 vs SAG: +0.046 [+0.001, +0.094].
- GAM vs I2: +0.036 [−0.022, +0.094], not significant. Random forest vs I2: **+0.051 [+0.012, +0.096]**.

## What the interpretable finalist uses
A spline GAM is a logistic model where each feature gets its own smooth curve. That means you can plot exactly how each one pushes a pixel
towards "plantation". It kept 12 of the 14 Sentinel-2 features; the L1 step dropped B8A winter and the red-edge ratio.
- **Cropin's SAG** (Oct–Jan), **spring SAG** (Sep–Nov), **SAG's seasonal timing**;
- **winter SAG, winter NDMI, winter NDVI, winter B6**;
- summer NDMI, Oct–Jan NDVI;
- NDRE timing, SWIR timing (sine and cosine).

## What it means
1. **This is the first interpretable model that clearly beats SAG at the alerts** (+0.086, CI well above zero). It also meets the 5% forest rule
   on held-back when the cutoff is set on alerts: 1 of 59 forests hidden, against 3 for SAG, while catching about the same share of plantations (55% vs 53%).
2. **Two choices made the difference, and both follow from the earlier findings:**
   - **judging and training on alerts**: QC dev weighted equally with MapBiomas;
   - **Sentinel-2 colour and season features only**: no history, no MapBiomas-derived inputs.
3. **Winter features are in the best model.** Four of its 12 features are winter measurements.
4. **The black-box ceiling, about 0.925, needs neither AlphaEarth nor MapBiomas-derived features.**

## Caveats
- **The held-back half has been looked at before**, both in the team's final test and in our earlier checks. These numbers are optimistic to some degree.
  Cropin's own held-back alerts are the real test.
- **59 forests is small.** "1 of 59" has a 95% range of 0–9%, and the alert cutoff rests on 58 QC dev forests.
- **QC dev was used for training.** This was done inside cross-validation, so no polygon was scored by a model that trained on it. But if Cropin's
  alerts change, the model would need retraining on new labelled alerts.
- The GAM's curves still need plotting and a sanity check before it's presented as "interpretable".

## Correction: apples-to-apples comparison (post-hoc, `src/apples_to_apples.py`)
The table above isn't a fair comparison: the GAM got QC dev in training and an alert cutoff, while the team's models were trained on MapBiomas only.
Here every model gets the same setup. All held-back AUCs, with forest errors out of 59 and the share of plantations caught:

| Model | A: MapBiomas only, MapBiomas cutoff | B: + QC dev (r = 0.25), alert cutoff | B: + QC dev (r = 1), alert cutoff |
|---|---|---|---|
| SAG | 0.825 (3, 53%) | – | – |
| Lean 4 | 0.839 (1, 49%) | 0.858 (1, 45%) | 0.862 (1, 45%) |
| I2 (L1 on team pool) | 0.875 (2, 50%) | **0.930 (0, 49%)** | **0.933 (0, 49%)** |
| GAM on team pool (like I3) | 0.888 (1, 43%) | **0.937 (0, 50%)** | **0.937 (0, 40%)** |
| Meera's 6 | 0.871 (6, 76%) | 0.886 (2, 44%) | 0.896 (1, 45%) |
| GAM, Sentinel-2 only | 0.881 (4, 63%) | 0.901 (1, 52%) | 0.910 (1, 55%) |
| Random forest, team pool | **0.914 (1, 55%)** | 0.922 (0, 47%) | 0.929 (0, 45%) |
| Random forest, no MapBiomas-derived | 0.907 (2, 65%) | 0.924 (0, 53%) | 0.925 (1, 63%) |

**Reading:**
1. **The biggest lever is training on alerts, not the feature pool.** I2 goes from 0.875 to 0.930–0.933 just by adding QC dev to training.
2. **On equal terms, the team's full pool beats the Sentinel-2-only pool.** I2 with QC beats the Sentinel-2 GAM by 0.023 [−0.052, −0.000].
   The earlier "GAM beats everything" came mostly from its training setup, not its features.
3. **Once alerts are in training, I2 picks the winter features itself.** At r = 1, winter SAG is its largest weight and winter NDMI is third,
   with winter B8A and B6 also kept. At r = 0 it keeps none of them. This confirms that winter signals are alert-specific.
4. Every setup-B model hides 0–1 of 59 forests at the alert cutoff, catching 40–63%.

**Candidate for the final interpretable model:** I2-style L1 logistic on the full team pool, trained on MapBiomas + QC dev at light weight
(r = 0.25): 19 features including 3 winter ones, 0.930, 0/59, 49% caught. This is post-hoc; it needs Cropin's held-back alerts to confirm.
