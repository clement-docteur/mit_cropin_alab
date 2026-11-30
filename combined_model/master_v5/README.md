# Master feature table v5: how it is built

Nathan Chu, November 2026

v5 is the table the final models use. It adds MapBiomas points from the rest of Brazil to the southern table (v3), and pools Cropin's original and November QC polygons with a fixed 30% test split. Column definitions, row roles and known gaps are in [`../docs/Master feature table v5 - Data Dictionary.md`](../docs/Master%20feature%20table%20v5%20-%20Data%20Dictionary.md).

The data files themselves are on the team Drive (Master Data folder), not here: they contain Cropin's QC labels and locations.

## Pipeline

```
MapBiomas 85k points (.dbf)  ──> step1_prepare_points.py ──> points_upload.csv ──> step2_export_brazil.js (Earth Engine)
                                                         └─> points_brazil.csv              │
                                                                                            v
                                                                         step4_build_brazil.py ──> brazil_features.csv
November QC geojson ──> step3_qc_nov_script.py ──> qc_nov_gee.js (Earth Engine)                              │
                                               └─> qc_nov_points.csv                                         │
                                                            │                                                │
                                                            v                                                v
                                             step4_build_qc_nov.py ──> qc_nov_features.csv ──> step5_make_master_v5.py ──> v5
                                                                                                       ^
                                                         master_features_v3.csv (south + original QC) ─┘
```

| File | What it does |
|---|---|
| `step1_prepare_points.py` | Picks the stable forest (class 3) and plantation (class 9) points, 2013–2022, from the MapBiomas validation set; removes near-duplicates; splits by 0.5° block; makes the label-free upload file |
| `step2_export_brazil.js` | Earth Engine: samples monthly Sentinel-2, static layers, Landsat history and Hansen loss at every point |
| `step3_qc_nov_script.py` + `qc_nov_template.js` | One point per November QC polygon, and the Earth Engine script that samples it |
| `step4_build_brazil.py` | Turns the MapBiomas exports into feature rows |
| `step4_build_qc_nov.py` | Dates each clearing, turns the QC exports into feature rows, and checks the extraction against v3 |
| `step5_make_master_v5.py` | Joins everything, assigns `role` and `cv_fold`, and writes v5 |
| `features.py` | Feature definitions computed in Python (Sentinel-2 seasonal features, Landsat history, harvest cycles, land history, SAG) |
| `harvest_core.py` | The team's harvest-cycle code, copied unchanged from `harvest_cycles/harvest_cycles_findings.ipynb` |

## Rerunning

```bash
cd combined_model/master_v5
python step1_prepare_points.py <mapbiomas_85k_points_validation.dbf> <feature_exploration phase0 mb_points_all.csv> work/
# upload work/points_upload.csv as a table asset, set POINTS in step2_export_brazil.js, run it in the Code Editor,
# then download the exports from Drive into work/exports/
python step3_qc_nov_script.py <cropin_qc_data_forest_plantation_nov.geojson> <master_features_v3.csv> work/qc/
# paste work/qc/qc_nov_gee.js into the Code Editor, run it, download the 8 exports into work/qc/exports/
python step4_build_brazil.py work/exports work/points_brazil.csv work/
python step4_build_qc_nov.py work/qc/exports <master_features_v3.csv> work/qc/qc_nov_points.csv work/qc/
python step5_make_master_v5.py <master_features_v3.csv> <master_alphaearth_v3.csv> work/qc/qc_nov_features.csv \
    work/brazil_features.csv work/brazil_alphaearth.csv work/points_brazil.csv work/
```

Keep `work/` out of git: every file in it holds labels or QC locations. Packages: pandas, numpy, scikit-learn (for `model_checks`).

**Earth Engine time.** Two tasks run at a time. The MapBiomas exports took about 15 hours in total; each QC export takes 5–40 minutes.

## Checks we ran

- Step 1 reproduces our points file exactly (34,814 points).
- Steps 3–5 reproduce the v5 on the Drive value for value, from the same Earth Engine exports. The only difference: `dup_first` is now empty for MapBiomas rows (it was `True` for southern ones, which meant nothing).
- `features.s2_features` matches the Sentinel-2 features of v3 on all 2,254 southern points.
- Re-extracting the south through this pipeline matched v3: rank correlation ≥ 0.988 on every feature, and the same training filter for every point.
- The November extraction, applied to the 414 original QC points, matched v3 for about 82% of points exactly; the rest took a neighbouring pixel (rank correlation 0.94–0.99).

## Things to know

- **The 30 m Earth Engine task with CCDC failed** for north_1, north_5 and northeast_1, even in smaller cells. We reran them with `WITH_CCDC = false`. CCDC is not in the final model, so its two columns are just empty there.
- **The scripts in this folder replace the versions we actually ran** (one file per chunk, several reruns). The computations are the same; the Python steps were checked against the files we built.
- **Hansen tree cover for the November QC rows** is the 10 m sample: our first Hansen export lacked the 30 m column. The template now exports it; `step4_build_qc_nov.py` uses it when present.
- **Biome names** come out of the `.dbf` garbled (`AMAZÃ\x94NIA`); step 5 fixes them.
