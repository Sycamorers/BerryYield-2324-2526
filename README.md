# BerryYield 2324/2526

This repository contains the complete canopy, YOLO counting, data quality, yield-model, and report code for the 2023–24 and 2025–26 strawberry seasons. The [companion Hugging Face dataset](https://huggingface.co/datasets/Sycamorers/BerryYield-2324-2526) contains the original RGB images, plant masks, detector weights, source spreadsheets, complete saved results, and manifests. The two repositories use the same relative paths.

## Current forecast · Full scientific benchmark

The [December 2 scientific comparison](yolo_yield/README.md#full-december-2-scientific-comparison)
evaluates 16 predictive models, three baselines, 7/14/21-day horizons,
season transfer in both directions, within-season rolling fits, and
early/middle/late harvest periods. The workbook and report include paired
with/without roundness comparisons. The [published scientific release](https://huggingface.co/datasets/Sycamorers/BerryYield-2324-2526/tree/main/analysis/yolo_yield_20261202)
contains the data, models, all metrics, report, and slides.

### Count-only forecast workflow

The updated [YOLO yield model](yolo_yield/) predicts the mass of a single
future harvest in **g/m²** at 7, 14, or 21 days. The reference areas are
2 m² for 2324 and 1 m² for 2526. Divide 2324 harvest masses and YOLO stage
counts by two. Use the recorded 2526 values directly. Model inputs come from
YOLO stage counts and their histories. The training workflow uses measured
harvest masses as labels.

From the repository root, the source files needed for this model are already
in the checkout:

```bash
python -m pip install -r yolo_yield/requirements.txt
python -m yolo_yield.train --out analysis/yolo_yield_20261201
python -m yolo_yield.predict --counts analysis/yolo_recount_2526/yolo_counts_2526.csv \
  --models analysis/yolo_yield_20261201/models --out forecasts.csv
```

Validation walks forward through 2526 and ranks count models by mean
origin-level MAE. The untouched late-2526 evaluation uses models frozen
before 2026-02-09. The `latest_h*.joblib` files refit the selected
configurations on all eligible labeled data for future use.
The [release data, metrics, report, and weights](https://huggingface.co/datasets/Sycamorers/BerryYield-2324-2526/tree/main/analysis/yolo_yield_20261201)
can also be downloaded directly. See the [forecast guide](yolo_yield/README.md)
for input columns and fit details.

## November 2026 canopy and count study

The earlier report used FL, G, W, P, canopy size, and roundness and selected
a lag random forest. Its source inputs, code, and outputs are documented below.

## Get a usable local copy

```bash
git clone https://github.com/Sycamorers/BerryYield-2324-2526.git
cd BerryYield-2324-2526
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/verify_handoff.py
```

The download script places the original images, masks, weights, and complete derived results into the checkout. Hugging Face access is required if the dataset is private. The manifest check expects **30,681 original RGB images**, **862 canopy plot records**, **504 image-derived 2526 YOLO plot records**, and all three detector/segmentation weights.

## Reproduce the November 2026 analysis

The November processed dataset is `reports/weekly_20261110/analysis/verified_counts/healthy_plot_dates.csv`. It contains 318 matched plot-dates from 2324 and 439 from 2526. The complete model matrix is `reports/weekly_20261110/analysis/verified_counts/full_models/full_comparison.xlsx`. These are included in the GitHub checkout for immediate inspection.

Run the following from the repository root after downloading the dataset:

```bash
python reports/weekly_20261110/build_verified_counts_dataset.py
python reports/weekly_20261110/run_simple_verified_model.py
python reports/weekly_20261110/analyze_verified_counts.py
python reports/weekly_20261110/run_full_verified_comparison.py --count-source manual
python reports/weekly_20261110/run_full_verified_comparison.py --count-source yolo
python reports/weekly_20261110/analyze_full_verified_comparison.py
python reports/weekly_20261110/build_verified_boss_report.py
```

For an image-derived recount from the raw 2526 RGB frames, run:

```bash
python canopy_pipeline/count_berries_from_canopy_tracks.py --image-root data/GNV --device cpu --force
```

The canopy pipeline uses the relocated image tree when `BERRYYIELD_GNV_ROOT=$PWD/data/GNV` is set. It can be run for either analyzed season with `--season 2324` or `--season 2526`. The saved plant records retain their original `/mnt/SB2324` paths for provenance. The recount command uses `--image-root data/GNV` to resolve those paths locally.

## Data and results

- `canopy_pipeline/`: plant detection, tracking, SAM masks, roundness, and image-derived fruit recount.
- `data/real_data/2324_GNV_processed/`: original 2324 count and yield CSV sources.
- `check-in & data-col 2526.xlsx`: 2526 manual count and yield source.
- `analysis/yolo_recount_2526/`: 2526 YOLO detections linked to source RGB frames.
- `reports/weekly_20261110/`: date-level quality control, manual-versus-YOLO analyses, model runs, and report generation.
- `raw_rgb_manifest.csv`: source path, packaged path, size, and SHA-256 for every original RGB image.
- `Jing-2026-1110-yield prediction new data-revised.pdf`: final report.

The GitHub checkout includes code and compact processed results. Large original files and fitted model bundles live in the Hugging Face dataset. The 2024–25 season is excluded from this study.

`environment_versions.json` records the software versions used for the completed model analysis. The canopy pipeline additionally installs Meta's Segment Anything package from its official repository through `requirements.txt`.
