# Master feature table v5 – data dictionary

*Nathan Chu, 26 Nov 2026 · Built by `combined_model/master_v5/` (see its README; seed 2026) · Files: `master_features_v5.csv` (35,389 rows × 72 columns), `master_alphaearth_v5.csv` (64 AlphaEarth dimensions, as-of year; join on `uid`)*

**What changed from v4.**

- **MapBiomas points for all of Brazil** (34,814; v4 had the 2,253 in PR/SC/RS). The south rows keep their exact v4 values. New regions were extracted with the same definitions; a re-extraction of the south matched v4 (rank correlation ≥ 0.988 on every feature, train-eligible flag 100%).
- **Old QC (414) and November QC (161) are pooled**, and 30% is held out as a spatially blocked test set (`qc_test`). The November set is no longer the test set on its own (25 Nov meeting).
- **Training is limited to the south and southeast** (option A, 26 Nov); the other regions are a test set (`region_test`).
- **New columns:** `label_forest`, `filter_pass`, `region`, `biome`, `chunk`, `qc_group`, `cell05`, `mb_near_qc_test`, `cv_fold`. `role` has new values.

**The data files are confidential:** they hold Cropin's QC labels and locations, so they live on the team Drive (Master Data), never on GitHub.

## 1. Rows: select with `role`

Training uses the **south and southeast only** (option A, 26 Nov). MapBiomas points in the north, centerwest, and northeast are an out-of-region test set.

| `role` | `set` | Rows | Forest | Plantation | Use |
|---|---|---|---|---|---|
| `train` | mb (south, southeast) | 3,662 | 3,034 | 628 | Training |
| `train` | qc, qcnov | 392 (286 old, 106 November) | 136 | 256 | Training |
| `qc_test` | qc, qcnov | 169 (128 old, 41 November) | 59 | 110 | **Test only: score once, after the model and threshold are fixed** |
| `mb_test` | mb (south, southeast) | 1,010 | 787 | 223 | **Test only.** Former lockbox. Use `filter_pass == True` to match training |
| `region_test` | mb (north, centerwest, northeast) | 25,757 | 25,535 | 222 | **Test only:** forest error outside the training regions. Use `filter_pass == True` |
| `excluded_filter` | mb | 4,385 | 4,153 | 232 | Dev points failing the agreement or summer-NDVI filter |
| `excluded_duplicate` | qcnov | 8 | 8 | 0 | Shares a centroid with another November polygon (identical features) |
| `excluded_conflict` | qcnov | 6 | 6 | 0 | Forest within 50 m of an old plantation polygon: likely edges |

## 2. Key columns

| Column | Meaning |
|---|---|
| `uid` | Unique key: `mb_<TARGETID>`, `qc_<GeoJSON index>`, or `nov_<index in the November GeoJSON>` |
| `label` | **1 = plantation, 0 = natural forest** |
| `label_forest` | The same target coded the other way: **1 = natural forest, 0 = plantation** (always `1 - label`). Use it if your model treats forest as the positive class, and say in results which one you used. Never use either column as a feature |
| `role` | **The column to select rows by** (section 1) |
| `cv_fold` | **New.** Fixed spatial CV fold 0–4 for `train` rows (empty otherwise). QC folds are assigned by `qc_group` and balanced on forests (25–29 forests per fold); MapBiomas folds by `block` (111–137 plantations per fold) |
| `split` | Kept for traceability (`dev`, `lockbox`, `heldback`, `test_nov`). Do not use it to choose rows |
| `train_eligible` | MapBiomas dev point with ≥ 2 interpreters agreeing and summer NDVI > 0.6. `False` for QC rows (they are training through `role`) |
| `filter_pass` | **New.** Same filter as `train_eligible` but for every MapBiomas row, including `mb_test` |
| `region`, `biome` | **New.** IBGE macro-region and biome (biome blank for QC rows) |
| `chunk` | **New.** Extraction batch (`qc` for QC rows) |
| `block` | Spatial block: 0.5° for MapBiomas, 0.25° for QC |
| `qc_group` | **New.** QC spatial group used for the test split and folds: the 0.25° block, except a November polygon within 50 m of an old one takes the old one's block, so the pair is never split |
| `cell05` | **New.** 0.5° cell for every row |
| `mb_near_qc_test` | **New.** MapBiomas row in the same 0.5° cell as a QC test polygon (207 training rows). Drop these before the final fit that is scored on `qc_test` |
| `asof_year` | Last year features may use: 2022 for MapBiomas; year before the estimated clearing for QC |
| `clear_month`, `area_ha`, `team_pid`, `border`, `agree` | As in v4 |
| `overlap_train_50m`, `near_old_m`, `near_old_uid`, `label_conflict`, `dup_group`, `dup_first`, `clearing_detected` | November-QC flags from v4, kept for traceability. The overlap with old QC is now handled by `qc_group` |
| `nc_wc_dist_nontree_m` | Distance to non-tree land (south only): for the edge error category, not a model feature |

## 3. How the QC test set was chosen

- Unit: `qc_group`, giving 30 test groups. Random draws of whole groups were tried (seeds 2026 onward), and the draw closest to 30% of forests and 30% of plantations was kept: 30.3% and 30.1%.
- Separation: every `qc_test` polygon is at least 1.4 km from every QC training polygon (median 10 km; 18 within 5 km).
- Workflow: tune and compare models with `cv_fold` only. Pick the threshold in CV (at most 5% of QC forests called plantation). Then score `qc_test` and `mb_test` once.

## 4. Feature columns

Unchanged from v3: same definitions, prefixes, roles, and single-feature MapBiomas AUCs. Prefixes: `nc_` Nathan · `mm_` Meera's measurements (rebuilt) · `rh_` harvest cycles (rebuilt on our Landsat) · `lh_` land history (rebuilt from MapBiomas). **Roles:** `feature` = in the search's feature pool · `benchmark` = Cropin's baseline inputs · `veto` = tested as a rule, did not help.

| Column | Role | Definition | AUC MapBiomas | MapBiomas-derived |
|---|---|---|---|---|
| `nc_B_SAG_SON` | feature | SAG median Sep–Nov, 3 yrs | 0.88 | |
| `nc_B_SAG_phase_sin` | feature | SAG seasonal timing (sine of harmonic phase), monthly S2, 3 yrs to as-of year | 0.85 | |
| `mm_SAG_win` | feature | SAG Apr–Sep, median of 3 yearly medians (Meera) | 0.73 | |
| `nc_wi3_NDMI` | feature | NDMI winter Apr–Sep, median of 3 yearly medians (3-yr window) | 0.71 | |
| `nc_su3_NDMI` | feature | NDMI summer Dec–Mar, median of 3 yearly medians (3-yr window) | 0.68 | |
| `nc_sg3_NDVI` | feature | NDVI Oct–Jan, median of 3 yearly medians | 0.66 | |
| `mm_NDVI_win` | feature | NDVI Apr–Sep, median of 3 yearly medians (Meera) | 0.55 | |
| `mm_B6_win` | feature | B6 red-edge reflectance Apr–Sep, median of 3 yearly medians (Meera; batch M1) | 0.5 | |
| `mm_B8A_win` | feature | B8A near-infrared reflectance Apr–Sep, 3 years (Meera) | 0.51 | |
| `nc_B_NDRE_phase_sin` | feature | NDRE seasonal timing (sine), 3 yrs | 0.67 | |
| `nc_B_SWIR_phase_sin` | feature | SWIR1 seasonal timing (sine), 3 yrs | 0.67 | |
| `nc_B_SWIR_phase_cos` | feature | SWIR1 seasonal timing (cosine), 3 yrs | 0.7 | |
| `nc_E_eth_h` | feature | ETH canopy height 2020 at point | 0.68 | |
| `nc_E_eth_sd50` | feature | ETH canopy height SD within 50 m | 0.67 | |
| `nc_F_VHminusVV_median` | feature | Sentinel-1 VH−VV median dB, 3 yrs | 0.77 | |
| `nc_F_VH_median` | feature | Sentinel-1 VH median dB, 3 yrs | 0.67 | |
| `nc_D_max_nbr_drop` | feature | Landsat: largest NBR drop, 25 yrs | 0.88 | |
| `nc_D_cc_n_breaks` | feature | CCDC breaks (Landsat, fit to as-of year) | 0.88 | |
| `nc_D_years_continuous_forest` | feature | Landsat: years of continuous closed forest before as-of year | 0.85 | |
| `nc_D_lt_n_vertices` | feature | LandTrendr vertices (fit to as-of year) | 0.71 | |
| `nc_D_ndvi_1985_89` | feature | Landsat NDVI 1985–89 | 0.7 | |
| `nc_D_h_total_loss_px` | feature | Hansen loss pixels within 150 m, to as-of year | 0.79 | |
| `nc_nfw` | feature | Natural Forests of the World 2020 probability (B0/250) | 0.96 | |
| `nc_H_mapbiomas10m_plantation` | feature | MapBiomas 10 m map = plantation in as-of year (MAPBIOMAS-DERIVED) | 0.89 | **yes** |
| `rh_n_cycles` | feature | Cut-and-regrow cycles (NBR fall ≥ 0.20 within 3 yrs that regrows half within 10 yrs), 1985 to as-of year | 0.8 | |
| `rh_s_std` | feature | SD of yearly NBR, 1985 to as-of year | 0.96 | |
| `rh_s_frac_below_forest` | feature | Share of years with NBR below the closed-canopy level | 0.8 | |
| `rh_abrupt_start` | feature | ≥ 3 years at open-land NBR, then closed canopy within 5 years (planting on open land) | 0.63 | |
| `nc_hansen_tc2000` | feature | Hansen tree cover 2000 at the point | 0.75 | |
| `lh_natural_run_years` | feature | Years of continuous natural woody cover (MapBiomas classes 3, 4, 5, 6, 49) ending at the as-of year | 0.91 | **yes** |
| `lh_n_changes` | feature | Number of MapBiomas class changes, 1985 to as-of year (max 2023) | 0.79 | **yes** |
| `lh_ever_open` | feature | Ever farmland, grassland, or other open land in MapBiomas history before the as-of year | 0.71 | **yes** |
| `nc_A_SAG` | benchmark | SAG Oct–Jan composite, ONE season (Cropin-style) | 0.85 | |
| `nc_chm_mean_r15` | benchmark | Meta canopy height mean, 15 m radius (~2019-20) — south only | 0.52 | |
| `nc_chm_stdDev_r15` | benchmark | Meta canopy height SD, 15 m radius — south only | 0.54 | |
| `rh_forest_since_1985` | veto (tested, did not help) | No cut and NBR never below closed canopy | 0.68 | |

Feature gaps outside the south are listed in section 5. In the south, all model features have values for every row except one original QC point without radar.

## 5. Why training uses the south and southeast only (decision of 26 Nov)

**Decision.** MapBiomas training rows come from the south and southeast only. The north, centerwest, and northeast are the `region_test` set. `TRAIN_REGIONS` in `master_v5/step5_make_master_v5.py` sets this, and it can be changed in one line.

**Why we considered it.** Outside the south and southeast, the regions add many forests and few plantations: north 16 plantations vs 14,105 forests, centerwest 69 vs 3,983, northeast 64 vs 1,499. Their forests (Amazon, Cerrado, Caatinga) look very different from Cropin's region. The concern was that the model would learn "looks like the Amazon, so forest" instead of the hard southern cases.

**How we tested it** (`combined_model/model_checks/model_checks.py regions`, results in `model_checks/results/region_compare.csv`). Ridge logistic regression with the same features (excluding CCDC, LandTrendr, and SAG, which is the benchmark), the same QC folds (`cv_fold`), and QC rows carrying half the training weight. Three MapBiomas training sets: A = south + southeast; C = all regions as is; B = all regions, each region weighted equally. The threshold was set in CV so that 6 of the 136 QC training forests (about 5%) are called plantation.

| | A: south + southeast | C: all regions | B: all regions, equal weight per region |
|---|---|---|---|
| QC CV AUC | 0.928 | 0.923 | 0.928 |
| QC plantations caught, 6 of 136 forests wrong | 72% | 60% | 69% |
| QC plantations caught, 13 of 136 forests wrong | 82% | 81% | 82% |
| South/southeast lockbox: forests called plantation | 13 of 757 (1.7%) | 13 of 757 (1.7%) | 15 of 757 (2.0%) |
| South/southeast lockbox: plantations caught | 90% | 83% | 89% |
| Other-region lockbox: forests called plantation | 3 of 4,893 | 1 of 4,893 | 2 of 4,893 |
| Other-region lockbox: plantations caught | 49 of 51 | 47 of 51 | 47 of 51 |

**What it shows.**

- **The three setups tie.** The AUCs are within 0.005 of each other. The gap at 6 forest errors depends on a handful of forests; without the MapBiomas-derived features the order flips (A 68%, C 70%).
- **A transfers to regions it never saw.** Trained without any north, centerwest, or northeast point, it called 3 of 4,893 forests there plantation.

**Why A, given the tie.** It answers the project scope (PR, SC, RS) with training data from the same kind of landscape (Atlantic Forest with eucalyptus and pine). It gives a stronger claim for Cropin's long-term global layer: the model works in regions it was never trained on, not only on new points in regions it trained on. And it trains about 6× faster.

**If Cropin expands to the rest of Brazil.** Retrain on all regions (B or C). The comparison above shows this costs nothing in the south. Before relying on it elsewhere, Cropin would need:

- QC alerts from the new regions (all hard cases today are southern);
- more plantation examples (about 220 MapBiomas plantations outside the south and southeast);
- a region-by-region check of features tuned to southern seasons (SAG, seasonal timing) and of cloud gaps;
- a check of the forest definition. We train only on MapBiomas class 3 (forest formation); in the Cerrado, some class 4 (savanna formation) may meet the EUDR forest definition *(inference, untested)*.

**Limits.** One model type (ridge); tree models such as XGBoost may use the extra regions differently. Scores on MapBiomas points are inflated by the MapBiomas-derived features. None of these tests measures forest that Cropin's layer misses.

## 6. Known issues

**Gaps outside the south.** Share of rows in use (`train` and the three test sets) that are empty:

| Column | Centerwest | North | Northeast | South | Southeast |
|---|---|---|---|---|---|
| `nc_wc_dist_nontree_m` | 100% | 100% | 100% | 0% | 100% |
| `nc_D_cc_n_breaks`, `nc_D_lt_n_vertices` | 0% | 39% | 100% | 0% | 0% |
| `nc_su3_NDMI` | 0.9% | 11.8% | 3.2% | 0% | 0.3% |
| `nc_A_SAG` | 0.2% | 1.5% | 2.9% | 0% | 0.5% |
| `nc_sg3_NDVI` | 0% | 1.2% | 1.9% | 0% | 0.3% |
| `nc_chm_mean_r15`, `nc_chm_stdDev_r15` | 100% | 100% | 100% | 5.5% | 100% |

CCDC and LandTrendr were dropped from the last three 30 m exports, which kept failing; CCDC is not in the final model.

**Other issues.**

1. **Class balance differs by region.** The north has 23 plantations against 18,557 forests. This is why it is a test set, not training (option A). `region_test` measures forests called plantation well; plantation recall there rests on few points.
2. **QC labels lean toward SAG** (Cropin's QC process uses SAG; Deepak, 25 Nov, 00:13:54). Comparisons with SAG on QC rows favour SAG. MapBiomas test points are the fairer comparison.
3. **MapBiomas-derived features** (`nc_H_mapbiomas10m_plantation`, `lh_`) are circular on MapBiomas points. Report models with and without them.
4. **History features look much better on MapBiomas points than at Cropin's alerts** (for example, `rh_s_std` 0.96 vs 0.75). Judge models on the QC numbers.
5. **The QC test is small and biased:** 59 forests, southern Brazil only, and only clearings inside Cropin's forest layer. Zero forest errors still means a 95% upper bound of about 6%. Nothing here measures forest that Cropin's layer misses.
6. **November-row extraction notes from v4 still apply:** about 18% of November points sit one pixel off the original grid, and `nc_hansen_tc2000` for November rows is sampled at 10 m.
7. **Mixed blocks in the expanded split:** 4 of 2,767 MapBiomas blocks contain both training and test points (split made before blocking). Minor.
8. **Multipart QC polygons** use the first part, as in v4.
