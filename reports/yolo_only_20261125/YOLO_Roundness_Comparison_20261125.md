# Does Canopy Roundness Improve YOLO Based Yield Forecasting?

**Matched sample, matched model ablation · 25 November 2026**

## Summary and decision

This ablation adds `mean_roundness` to the existing YOLO FL/G/W/P forecasts while keeping the same sample IDs, harvest targets, scaling, model settings, and validation schedule. The selected final input remains **YOLO counts without canopy roundness**. Chronological validation in the 2023–24 development season selected the no roundness variants at 7 and 14 days; no eligible validation existed at 21 days. In the held out 2025–26 season, adding roundness lowered MAE by only 1.29 and 1.85 g for those two selected architectures. Harvest date clustered 95% bootstrap intervals cross zero, and corresponding within season forward errors increased slightly. The evidence does not establish a stable predictive contribution from roundness.

## 1. Question and feature definition

Does average **plant canopy mask roundness** improve a forecast of the weight at one future strawberry harvest beyond four YOLO stage counts? The feature averages per plant mask circularity within a plot, with each mask's circularity computed as `4π × mask pixel area / contour perimeter²`. It describes a segmented canopy outline, **not berry shape**. Camera angle, mask quality, and plant overlap may affect the measurement.

## 2. Matched design and data split

The base study provides 278/239/199 development pairs and 264/264/320 held out pairs at 7/14/21 days. Every YOLO sample has matched roundness for its season, plot, and image date; historical models use roundness at the same three image dates as the YOLO history. There is no additional sample exclusion. The source is `canopy_pipeline/final_results/gnv_canopy_traits_3years.csv`. Roundness is dimensionless and is not scaled by plant count. The 2023–24 yield and YOLO counts retain their 0.5 conversion to the ten plant equivalent target. The 23 February 2026 image exclusion follows the base study.

Both feature sets use the same nine learned candidate methods plus mean and median baselines. Each pair has identical hyperparameters and training rows; scaling is fitted on training rows only. For each 2023–24 validation origin, training requires `target_date < origin_date` and at least two completed harvest dates. Model and feature set are selected by development MAE only if they beat the median baseline. The selected model is refitted on all 2023–24 samples and evaluated on the held out 2025–26 season. Within 2025–26 forward updating is a separate diagnostic scenario.

For identical model, horizon, and sample IDs, `ΔMAE = MAE(YOLO + roundness) − MAE(YOLO)`; negative favors roundness. Intervals use 2,000 bootstrap resamples of target harvest dates. There are only seven or eight held out date clusters, so the intervals are unstable. The 21 day Ridge history comparison is exploratory because the official 21 day forecast is the median fallback.

## 3. Results

### 3.1 Selected architecture pairs

Arrows show **YOLO → YOLO plus roundness**. The 7 and 14 day architectures were selected on the development season. The 21 day Ridge row shows an exploratory feature effect, not an official 21 day model.

| Horizon | Architecture | Development MAE (g) | Held out MAE (g) | ΔMAE (g) | Clustered 95% interval (g) |
| --- | --- | ---: | ---: | ---: | ---: |
| 7 days | RF history | 88.03 → 88.10 | 75.21 → 73.93 | −1.29 | [−4.45, +1.57] |
| 14 days | ExtraTrees current | 55.43 → 55.66 | 81.24 → 79.39 | −1.85 | [−4.29, +0.54] |
| 21 days* | Ridge history | — | 72.74 → 77.17 | +4.43 | [−6.80, +13.65] |

Development validation slightly worsened with roundness for both selected architectures. The held out MAE reductions at 7 and 14 days are small and their intervals cross zero. For the 7 day model, RMSE increases from 99.71 to 99.76 g and R² decreases from −0.024 to −0.025. Within season forward MAE for the corresponding methods changes from 85.02 to 86.28 g and from 81.83 to 82.46 g. At 21 days, roundness worsens the exploratory Ridge history result; the official median forecast is unaffected by this feature.

![Paired selected model errors](roundness_comparison/paired_selected_mae.png)

*Figure 1. Held out MAE on matched samples; 21 day Ridge history is exploratory.*

### 3.2 Candidate coverage and post hoc rankings

Across the nine learned methods, adding roundness numerically lowers held out MAE for 8/9, 9/9, and 3/9 methods at 7, 14, and 21 days. Most 7 and 14 day reductions are only around 1–2 g. The post hoc lowest held out MAEs are 67.43 g for 7 day ExtraTrees current plus roundness and 63.49 g for 14 day Ridge history plus roundness, versus 69.30 and 65.08 g without roundness. These values were selected **after viewing test labels** and are not confirmatory performance estimates.

| Evaluation scenario | Horizon | Learned methods improved | Median ΔMAE (g) |
| --- | ---: | ---: | ---: |
| Development forward | 7 days | 3/9 | +0.11 |
| Development forward | 14 days | 6/9 | −0.90 |
| Test season forward | 7 days | 6/9 | −2.44 |
| Test season forward | 14 days | 0/9 | +1.04 |
| Test season forward | 21 days | 2/9 | +4.27 |
| Cross season transfer | 7 days | 8/9 | −0.91 |
| Cross season transfer | 14 days | 9/9 | −1.85 |
| Cross season transfer | 21 days | 3/9 | +0.72 |

![All learned model MAE changes](roundness_comparison/all_models_delta_mae.png)

*Figure 2. Held out MAE change after adding roundness; negative values indicate lower error.*

### 3.3 Feature distribution and association

The second correlation is calculated after subtracting each image date's mean from roundness and yield. Correlation does not establish forecast improvement or causation.

| Season | Horizon | Pairs | Roundness mean ± SD | Pooled Pearson r | Within image date r |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023–24 | 7 days | 278 | 0.247 ± 0.070 | −0.070 | −0.096 |
| 2023–24 | 14 days | 239 | 0.246 ± 0.072 | −0.127 | −0.096 |
| 2023–24 | 21 days | 199 | 0.247 ± 0.075 | −0.082 | −0.059 |
| 2025–26 | 7 days | 264 | 0.346 ± 0.084 | −0.397 | −0.191 |
| 2025–26 | 14 days | 264 | 0.331 ± 0.083 | −0.206 | −0.296 |
| 2025–26 | 21 days | 320 | 0.303 ± 0.082 | −0.064 | −0.206 |

The 7 day paired roundness mean shifts from 0.247 to 0.346 between seasons. This may reflect canopy biology, imaging, segmentation, or all three. The mostly negative within date correlations do **not** imply that a rounder canopy reduces yield.

## 4. Decision, limits, and reproduction

The final forecast uses the four YOLO stage counts without canopy roundness. This decision follows the development season selection, the small and uncertain held out differences, slightly worse corresponding within season results, and the absence of 21 day validation. It does not rule out canopy morphology as a useful feature under other data collection conditions or targets.

Only two seasons and few target dates are available. The 2023–24 divide by two conversion assumes roughly 20 planted plants per plot and does not correct for missing or dead plants. Cross season imaging and segmentation changes may confound the feature. Future evaluation should record actual live plant counts and image quality, freeze the feature and model selection procedure, and test once on a new complete season. Fruit shape would require fruit instance measurements rather than canopy mask roundness.

`roundness_comparison/` stores the paired predictions, model metrics, fit audit, feature distribution, bootstrap intervals, and source hash. Recomputed YOLO predictions differ from the original by at most 5.7×10⁻¹⁴ g due to floating point arithmetic. Reproduce with `python -m reports.yolo_only_20261125.roundness_comparison` and `python -m reports.yolo_only_20261125.build_roundness_report`.
