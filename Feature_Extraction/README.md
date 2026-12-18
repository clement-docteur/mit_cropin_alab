# Feature extraction

This folder documents how `master_features_v5.csv`, the table every model is trained on, was built. Each row is a
labelled point (natural forest or plantation) with 29 model features.

- To rerun the models, you do not need this folder: the table is already in [`Models/data/`](../Models/data/).
- To build features for new alerts, start from the QC pipeline here (steps 3 and 4); see
  [`Models/final_model/README.md`](../Models/final_model/README.md) for what to change.

Every column, how the rows and test sets were chosen, and known issues are described in the
[data dictionary](Master%20feature%20table%20v5%20-%20Data%20Dictionary.pdf). The
[one-page README](Master%20feature%20table%20v5%20-%20README.pdf) is a short guide to the table.

| Folder | Contents |
|---|---|
| `gee_scripts/` | Google Earth Engine scripts that sample the satellite data at each point |
| `build_master_table/` | Python scripts that turn the Earth Engine exports into features and assemble the table |

## Where the points come from
- **MapBiomas validation points** (34,814 across Brazil): forest (class 3) or plantation (class 9) in every year
  2013–2022, according to MapBiomas's interpreters.
- **Cropin QC polygons** (575): forest-loss alerts that Cropin checked by hand as plantation or natural forest.
  Each polygon is represented by one point (the mean of its outer-ring vertices).

## How the features were extracted from Earth Engine
Both scripts run in the [Earth Engine Code Editor](https://code.earthengine.google.com). They sample images at the
points and export CSVs to Google Drive. Images are only built over small cells around the points, to keep tasks
within Earth Engine's memory limits.

**`step2_export_brazil.js`** (MapBiomas points, as-of year 2022). Upload `points_upload.csv` from step 1 as a table
asset, set `POINTS` to it, click Run, then "Run all" in the Tasks tab. Per chunk of about 5,000 points it exports:
- `m10_<chunk>`: 36 monthly Sentinel-2 medians, 2020–2022, with Cloud Score+ ≥ 0.6. The seasonal Sentinel-2
  features (SAG, NDMI, NDVI, red-edge and SWIR timing) are computed from these in Python;
- `static_<chunk>`: ETH canopy height, Sentinel-1 radar (VH, VH − VV), Natural Forests of the World 2020, the
  MapBiomas 10 m map, and the season composites used for Cropin's SAG and the summer-NDVI filter;
- `l30_<chunk>`: yearly Landsat NBR and NDVI (1985–2025), MapBiomas Collection 9 classes (1985–2023) and Hansen
  tree cover 2000. The Landsat history (`nc_D_`), harvest-cycle (`rh_`) and land-history (`lh_`) features are
  computed from these in Python;
- `hansen`: Hansen forest-loss pixels within 150 m.

**`qc_nov_template.js`** (Cropin QC polygons). `step3_qc_nov_script.py` fills in the point list and writes
`qc_nov_gee.js`; paste it into the Code Editor and run its tasks. It exports the same inputs for the as-of years
2024 and 2025, plus monthly NDVI from 2022 on, which is used to date each clearing. A QC polygon's as-of year is the
year before its clearing, so no feature can see the clearing itself.

The full set of MapBiomas exports took about 15 hours (Earth Engine runs two tasks at a time).

## Building the table
```bash
cd Feature_Extraction/build_master_table
python step1_prepare_points.py <mapbiomas_85k_points_validation.dbf> <mb_points_all.csv> work/
# run gee_scripts/step2_export_brazil.js, download the exports to work/exports/
python step3_qc_nov_script.py <cropin_qc_data_forest_plantation_nov.geojson> <master_features_v3.csv> work/qc/
# run work/qc/qc_nov_gee.js, download the exports to work/qc/exports/
python step4_build_brazil.py work/exports work/points_brazil.csv work/
python step4_build_qc_nov.py work/qc/exports <master_features_v3.csv> work/qc/qc_nov_points.csv work/qc/
python step5_make_master_v5.py <master_features_v3.csv> <master_alphaearth_v3.csv> work/qc/qc_nov_features.csv \
    work/brazil_features.csv work/brazil_alphaearth.csv work/points_brazil.csv work/
```

| Script | What it does |
|---|---|
| `step1_prepare_points.py` | Picks the stable forest and plantation points, removes near-duplicates, splits by 0.5° block, writes the label-free upload file |
| `step3_qc_nov_script.py` | One point per QC polygon, and the Earth Engine script that samples them |
| `step4_build_brazil.py` | Turns the MapBiomas exports into feature rows |
| `step4_build_qc_nov.py` | Dates each clearing and turns the QC exports into feature rows |
| `step5_make_master_v5.py` | Joins everything, assigns each row's `role` (train or a test set) and its CV fold, writes v5 |
| `features.py`, `harvest_core.py` | Feature definitions shared by both builds |

## Files needed to re-run (not in this repository)
These are too large to commit. Ask the MIT team for them (the Earth Engine exports are in the Google Drive folders
`cropin_expanded` and `cropin_qcnov`). Keep `work/` out of git.

| File | Used by |
|---|---|
| `mapbiomas_85k_points_validation.dbf` (MapBiomas validation points) | step 1 |
| `mb_points_all.csv` (southern MapBiomas points from the earlier build) | step 1 |
| `cropin_qc_data_forest_plantation_nov.geojson` (November QC polygons) | step 3 |
| `master_features_v3.csv` (earlier table: southern MapBiomas points and the first 414 QC polygons) | steps 3, 4 (QC), 5 |
| `master_alphaearth_v3.csv` (AlphaEarth embeddings for v3) | step 5 |
| `m10_<chunk>.csv`, `static_<chunk>.csv`, `l30_<chunk>.csv` for every chunk, and `hansen.csv` (from `step2_export_brazil.js`, Drive folder `cropin_expanded`) | step 4 (Brazil) |
| `qcnov_gee_features.csv`, `qcold_check_gee_features.csv`, `qcnov_s2_seasons.csv`, `qcnov_ndvi_monthly.csv`, `qcnov_landsat_mbhist.csv`, `qcnov_hist.csv`, `qcnov_ae_mb10.csv`, `qcnov_hansen.csv` (from `qc_nov_gee.js`, Drive folder `cropin_qcnov`) | step 4 (QC) |

To reproduce v5 exactly, use the original Earth Engine exports rather than re-running the scripts: some source
collections (Sentinel-2, AlphaEarth, recent NDVI) have been updated since. `step2_export_brazil.js` reads the points
from a project asset; outside that project, upload `points_upload.csv` as your own asset and change `POINTS`.

**Checks.** On the same Earth Engine exports, steps 3–5 reproduce v5 value for value. Re-extracting the south with
this pipeline matched v3 (rank correlation ≥ 0.988 on every feature).
