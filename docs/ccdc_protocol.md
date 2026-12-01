# CCDC segment analysis: protocol (written 2026-11-23, before any new CCDC data)

Meera Mehta, with Claude. Deepak's request (11/19): does CCDC help, are its breaks robust, and when it splits a series
into two segments, how similar are the two? Uddesh's idea (10/21): classify from the fitted curves, not just the number of breaks.

**Already known before this was written** (so not new findings): the break count `nc_D_cc_n_breaks` has AUC 0.88 on MapBiomas points
and 0.61 at Cropin's alerts; 55% of QC plantations have no break (14% of MapBiomas plantations); Nathan tested CCDC NDVI level
and wave size. QC alerts are tiny: 80% of whole alerts are smaller than one 30 m Landsat pixel (0.09 ha).

## Questions, each with the answer we'd report either way
1. **Is CCDC fitting properly here?** Enough clear images? Does the curve match the raw images (recomputed error = exported error)?
2. **Are the breaks real?** Share that are clearings, recoveries, or neither (curves nearly identical). By class, set, state, season.
3. **How similar are the segments on either side of a break**, and does that separate plantation from forest better than the count?
4. **Do the current segment's harmonics separate the classes**, including points with no break at all?
5. **Is there a planting cycle?** Gap between real clearings: ~6-8 years (eucalyptus) or ~15-20 (pine).
6. **Why is CCDC weak at the alerts?** Candidates: no earlier harvest in the record; record too short; alert smaller than a pixel; settings too strict.
7. **Does it transfer and does it add** anything to SAG, Clement's lasso and I2 + alerts?
8. **How robust** is all this to settings (break threshold, minimum observations, record start)?

## Data and rules
- Points: the team's `master_features_v3` (MapBiomas dev/lockbox; QC dev/held-back), same coordinates and as-of years.
- **History stops at each point's as-of year** (MapBiomas 2022; QC the year before the estimated clearing). Nothing later enters a feature.
  The only exception is the run labelled "post" (QC to Nov 2026), which is descriptive (does CCDC see the alert?) and never a feature.
- **Equal windows:** base features use breaks in the last 20 years up to the as-of year; the long run uses the last 35.
- Landsat 5/7/8/9 Collection 2 surface reflectance, cloud and shadow masked, green/red/NIR/SWIR1/SWIR2.
- Runs: **base** 2000+, chi-square 0.99, 6 observations (Nathan's settings); **long** 1985+; **loose** (0.95, 4); **strict** (0.999, 8).

## Definitions (fixed now)
For a break between segment A and segment B, in NDVI, NBR and SWIR1:
- **level jump:** B's fitted value averaged over its first year, minus A's averaged over its last year. Whole years, so season cancels.
- **distance:** root-mean-square over the three bands of |jump| / pooled fit error. "How many noise-widths apart."
- **shape match:** correlation of the two fitted one-year waves without level or trend, plus the difference in wave size.
- **clearing:** NBR level jump <= -0.10, or a CCDC NBR magnitude at the break <= -0.20. **recovery:** jump >= +0.10. **spurious:** neither, and distance < 2.
  **other:** everything else. Sensitivity: 0.05 and 0.15 in place of 0.10, and distance 1 and 3.

**Pre-set features (signs: + means more plantation-like)**
- Breaks: `n_breaks` (+), `n_clear` (+), `n_spurious` (0), `max_drop` (+), `yrs_since_clear` (-), `max_distance` (+), `mean_shape_match` (-).
- Cycle: `mean_gap_clear` (years; < 2 clearings = missing; descriptive).
- Current segment (as-of date): `len`, `ndvi_level`, `nbr_level`, `swir1_level`, slopes, first-harmonic size and timing (sin, cos) of NDVI, NBR, SWIR1,
  `ndvi_rmse`. Signs are not pre-set: direction is read on MapBiomas training and must match at QC dev.
- Neighbourhood: share of the 3x3 and 150 m surroundings with a break (+).

## Evaluation
- Same splits and metrics as the team: MapBiomas training 1,700 (blocked 5-fold CV), QC dev 207. AUC with 95% block-bootstrap CI; Holm across all tests.
- Models: SAG, Clement's lasso and I2 + alerts (r = 0.25), each **with and without** the CCDC block, blocked CV on QC dev (as in `final_search_protocol.md`).
- **Held-back QC: used once, at the end, for the single chosen variant,** and reported as already-used. Lockbox only for the cutoff rule.
- The real test is Cropin's blind points. Nothing here is tuned on them.
- A CCDC block "helps" only if QC-dev AUC rises by >= 0.01 on the seed average and forests hidden at the matched recall don't rise.
- Maps: example points are drawn at random within strata (fixed seed) and looked at **before** opening the model output or label; labelled by eye.
