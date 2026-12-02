# Strawberry yield prediction from YOLO counts and canopy roundness

The current report uses a single fixed split. Training includes 2324 and
earlier 2526 harvests recorded before February 9, 2026. Validation uses
the February 9 and 16 scans and the same target harvest pairs for all
methods. The January block and both whole-season transfer directions are
reported separately. The reverse transfer is retrospective.

The 2526 layout is the 1 m² reference. The 2324 plots represent twice the
area, so 2324 counts and harvest masses are halved. The targets are in
g/m² per harvest at 7, 14, and 21 days. Each scan is matched to the
nearest later recorded harvest within ±2 days of the intended lead.

All algorithms use the same image-derived flower, green, white, and pink
count histories. The paired feature test adds roundness. The correlation
analysis reports Pearson r, Spearman rho, and Pearson r after centering
predictors and yields within each harvest date and season. This uses the
matched training and validation data from the fixed split.

The proposed model is LSTM on YOLO counts and roundness. This
configuration led the roundness comparison at 7 and 21 days. Results
are reported for each forecast lead.
The count-only LSTM and the other algorithms provide matched comparisons.
Each horizon has only two validation harvest dates. The separate split
checks reuse the same two seasons.

## Reproduce the fixed validation report

Run in Python 3.11 from the repository root. The source files for both
seasons are available in the checkout and companion dataset.

```bash
python -m pip install -r yolo_yield/scientific_requirements.txt
python -m yolo_yield.fixed_validation --analysis analysis/yolo_yield_20261202 --workers 8
python -m yolo_yield.scientific_report --analysis analysis/yolo_yield_20261202 --out report \
  --word-template /path/to/report-template.docx
```

Regenerate the editable slides separately:

```bash
python -m yolo_yield.meeting_slides --analysis analysis/yolo_yield_20261202 \
  --out report/BerryYield_Meeting_2026-12-02.pptx
```

## Run the proposed model

```bash
python -m yolo_yield.algorithm_comparison predict \
  --counts analysis/yolo_yield_20261202/fixed_validation/model_inputs.csv \
  --models analysis/yolo_yield_20261202/fixed_validation/proposed_model \
  --out forecasts.csv
```

Provide raw detector columns `season,date,plot,FL,G,W,P,roundness` with
dates in YYYY-MM-DD and dimensionless roundness between 0 and 1. The
`season` codes 2324 and 2526 select the two area conversions. Provide up
to two earlier valid scans per plot when they are available. Inference
uses the latest bundles refitted on all eligible labeled data. Use
`--evaluation` to load the fit used in the February validation. Load
bundles supplied by this trusted release.

The [published report, paired predictions, correlations, and model bundles](https://huggingface.co/datasets/Sycamorers/BerryYield-2324-2526/tree/main/analysis/yolo_yield_20261202)
are available from the companion data repository.
