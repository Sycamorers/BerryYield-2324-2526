# Strawberry yield forecasts from YOLO counts

The [revised scientific release](https://huggingface.co/datasets/Sycamorers/BerryYield-2324-2526/tree/main/analysis/yolo_yield_20261202)
compares 14 prediction algorithms using the same four YOLO stages, date
splits, and training and test samples. Every input is derived from YOLO
flower (FL), green (G), white (W), and pink (P) counts. The separate roundness
feature trial produced a small and inconsistent change in MAE. The final
comparison accordingly uses only the four count stages.

The 2526 layout is the 1 m² reference. The 2324 layout is twice that area,
so 2324 counts and harvest masses are divided by two. Predictions are
grams per square metre for one harvest. A scan is paired with a future
measured harvest within ±2 days of the 7-, 14-, or 21-day lead.

## Train the comparison and generate the report

Use Python 3.11 from the repository root. The benchmark and roundness
commands generate the dated sample and paired-feature inputs to the
scientific comparison. The release already contains those inputs if you
want to run only the model comparison or report generation.

```bash
python -m pip install -r yolo_yield/scientific_requirements.txt
python -m yolo_yield.benchmark --out analysis/yolo_yield_20261202 --workers 8
python -m yolo_yield.roundness --analysis analysis/yolo_yield_20261202
python -m yolo_yield.algorithm_comparison train --analysis analysis/yolo_yield_20261202
python -m yolo_yield.current_roundness --analysis analysis/yolo_yield_20261202
python -m yolo_yield.scientific_report --analysis analysis/yolo_yield_20261202 --out report \
  --word-template /path/to/report-template.docx
```

To regenerate only the slides, run:

```bash
python -m yolo_yield.meeting_slides --analysis analysis/yolo_yield_20261202 \
  --out report/BerryYield_Meeting_2026-12-02.pptx
```

The ranking weights available validation scan dates equally within each
horizon, then weights the three horizons equally. Only earlier measured
harvests enter training. Test-model fits are frozen before 2026-02-09.
Log-target ridge was selected across all three leads because it had the
lowest pre-cutoff validation MAE. LSTM had the lowest observed late-season
test MAE. The late test covers two target dates per horizon and the study
uses two previously analyzed seasons.

## Apply the proposed model

```bash
python -m yolo_yield.algorithm_comparison predict \
  --counts analysis/yolo_recount_2526/yolo_counts_2526.csv \
  --models analysis/yolo_yield_20261202/algorithm_comparison/models \
  --out forecasts.csv
```

Provide raw detector counts with columns `season,date,plot,FL,G,W,P`.
Dates use YYYY-MM-DD. The season codes 2324 and 2526 select the two area
normalizations. Inference uses the current scan and up to two previous
valid scans for the plot. Optional `status` and `plant_count` fields
are used for scan QC. The duplicate-track scan on 2026-02-23 is excluded
under the 2526 layout. The CLI uses the latest bundles, refitted on all
eligible labels. Add `--evaluation` to reproduce the pre-cutoff fits'
predictions. Use model files from this project's trusted release.

The release also records both cross-season directions, rolling
within-season fits, phase-specific diagnostics, predictions and fit
membership. Analysis folders and scripts from the earlier reports
document their historical protocols.
