# Strawberry yield forecasts from YOLO counts

Use this package to train and apply 7-, 14-, and 21-day forecasts of the
mass of one recorded harvest, in g/m². The 2526 season is the 1 m² reference.
The 2324 plot represents twice that area, so its harvest mass and each YOLO
stage count are divided by two. This is the project's reference-area
convention. Counts may be fractional after normalization.

## Training and inference

Run from the repository root with Python 3.11.

```bash
python -m pip install -r yolo_yield/requirements.txt
python -m yolo_yield.train --out analysis/yolo_yield_20261201
python -m yolo_yield.predict --counts analysis/yolo_recount_2526/yolo_counts_2526.csv \
  --models analysis/yolo_yield_20261201/models --out forecasts.csv
```

Provide raw counts with columns `season,date,plot,FL,G,W,P,R`. Dates use
YYYY-MM-DD. The `season` values 2324 and 2526 select the normalization for
the two plot layouts. To apply the model to new scans with the 2526 layout,
use 2526 as the layout identifier. Supply up to two earlier counts per
plot if available. The CLI returns forecasts for every valid input row.
Optional detector fields `status` and `plant_count` activate scan checks.
The documented duplicate-track scan on 2026-02-23 is excluded even when
those fields are absent. Raw input and normalized output tables include
area and QC fields so the conversion can be audited.

Training matches an image to the nearest future recorded harvest within
two days of each horizon. An exact tie goes to the earlier harvest.
Recorded zeros remain valid labels. Incomplete detector rows are excluded.
The 2026-02-23 scan has a median of 47 tracked plants for a 10-plant plot.
The workbook contributes measured mass only, read from its Yield (g) row.

## Validation and files

The forecast search compares current counts, three-scan history, and
stage aggregates and changes. It also tests whether mature-red counts
help. Candidate families are ridge, log-target ridge, Tweedie, extra trees,
and histogram boosting. For each candidate, 2324 training rows receive
weight 1, 0.25, or 0 relative to 2526. Weight 0 starts using 2526 alone
when two earlier 2526 harvest dates are available. Before then, it uses
both seasons, allowing comparison on the same validation origins.
Learned models and the training-median comparator are ranked separately.

The selected configuration is the learned candidate with the lowest
validation MAE averaged over forecast origins. Only earlier completed
harvests enter each fold, and its validation labels predate 2026-02-09.
Evaluation models are frozen before 2026-02-09 and scored on subsequent
2526 forecasts. Published `latest_h*.joblib` bundles refit the selected
configurations on all eligible labeled data. Use `--evaluation` for the
frozen bundles when reproducing the holdout results. Load model bundles
from this project's trusted release using the pinned versions.

[Hugging Face release files](https://huggingface.co/datasets/Sycamorers/BerryYield-2324-2526/tree/main/analysis/yolo_yield_20261201)
include the normalized count and yield CSVs, forecast samples, QC,
validation rankings, holdout predictions, model bundles, and report.
Source hashes and the split date are recorded in `audit.json`.

To regenerate the Word report, PDF, and slides from the training output,
install the optional report packages and run the report script. The PDF
export additionally uses LibreOffice.

```bash
python -m pip install python-docx==1.2.0 python-pptx==1.0.2 matplotlib==3.8.3
python -m yolo_yield.report --analysis analysis/yolo_yield_20261201 --out report
```

## Full December 2 scientific comparison

The [December 2 release](https://huggingface.co/datasets/Sycamorers/BerryYield-2324-2526/tree/main/analysis/yolo_yield_20261202)
contains the scientific report, short meeting slides, full comparison workbook,
prediction-level data, and selected forecasts. It repeats the 12 November
learned models, adds Huber, Extra trees, absolute-loss boosting, and Tweedie,
and includes three constant baselines. The grid crosses both season
transfer directions, rolling within-season evaluation, 7/14/21-day leads,
and early/middle/late harvest periods. Roundness and other canopy features are
tested on matched samples. The two sources of counts in the historical study
are represented here by the YOLO detector outputs. Canopy pixel totals are
also divided by the reference area for the trait ablation. Roundness is
dimensionless.

Run from the repository root with the pinned scientific environment. The
supplied Word template is used for the report. The slides use editable PowerPoint
text, tables, and a native forecast chart. LibreOffice can export the Word document to PDF.

```bash
python -m pip install -r yolo_yield/scientific_requirements.txt
python -m yolo_yield.benchmark --out analysis/yolo_yield_20261202 --workers 8
python -m yolo_yield.deployment --analysis analysis/yolo_yield_20261202
python -m yolo_yield.november_protocol --analysis analysis/yolo_yield_20261202
python -m yolo_yield.roundness --analysis analysis/yolo_yield_20261202
python -m yolo_yield.scientific_report --analysis analysis/yolo_yield_20261202 --out report \
  --word-template /path/to/report-template.docx
python -m yolo_yield.meeting_slides --analysis analysis/yolo_yield_20261202 --out report/BerryYield_Meeting_2026-12-02.pptx
python -m yolo_yield.deployment --counts analysis/yolo_recount_2526/yolo_counts_2526.csv \
  --models analysis/yolo_yield_20261202/deployment/models --forecast forecasts.csv
```

To reproduce the late-2526 evaluation outputs, use the same inference command
with `--evaluation`. The matched-roundness CSV reports 2,000 target-date
cluster resamples for each model, setting, and lead. Model wins from reused
plots and dates are descriptive. The reverse season transfer is retrospective.
The historical protocols are evaluated on previously analyzed seasons.
