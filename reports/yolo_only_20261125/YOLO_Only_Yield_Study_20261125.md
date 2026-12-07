# YOLO Based Strawberry Harvest Yield Forecasting

**Cross season study on a ten plant equivalent basis · 25 November 2026**  
**Training season:** 2023–24 · **Held out season:** 2025–26 · **Target:** grams per ten planted plants at one future observed harvest

## Abstract

This study tests whether image derived counts of flowers (FL), green (G), white (W), and pink (P) fruit predict the weight of a single strawberry harvest about 7, 14, or 21 days later. The approximately 20 plant plots in 2023–24 were scaled by 0.5 for both counts and yield; the approximately 10 plant plots in 2025–26 were unchanged. There were 278/239/199 development pairs and 264/264/320 held out pairs at the three horizons. Model selection used chronological validation within 2023–24, followed by cross season evaluation on 2025–26. The selected 7 and 14 day models achieved mean absolute errors (MAE) of 75.2 and 81.2 g, compared with median baselines of 76.2 and 89.9 g. No eligible chronological validation existed at 21 days, so the fixed median fallback achieved 103.8 g. The apparently better 21 day historical Ridge result (72.7 g) is exploratory. Harvest date clustered intervals for the selected models include zero improvement. These results establish a reproducible benchmark, but do not establish reliable superiority over a simple baseline or field ready accuracy.

**Keywords:** strawberry; YOLO; yield forecasting; temporal validation; cross season transfer.

## 1. Objective and prediction target

At an image date, predict the measured weight of **one future harvest** in the same plot using only information available by that date. The target is neither seasonal cumulative yield nor yield per area. Predictions from multiple origins cannot simply be added to estimate a season total.

## 2. Data and experimental design

### 2.1 Sources, units, and quality control

The 2023–24 counts and harvest records come from `data/real_data/2324_GNV_processed/*/consolidated_summary_with_yield.csv`. The 2025–26 counts come from `analysis/yolo_recount_2526/yolo_counts_2526.csv`; measured harvest weights come from the `Yield (g)` rows of `check-in & data-col 2526.xlsx`. The 2024–25 season was not used. Row level source and conversion information is retained in `artifacts/yolo_observations.csv`, `yield_audit.csv`, and `workbook_audit.csv`.

For an assumed plot size of N plants, both yield and counts were converted as `value_10 = value_raw × 10/N`: N=20 for 2023–24 and N=10 for 2025–26. This creates a **ten plant equivalent**, not a direct measurement on exactly ten surviving plants. The linear scaling assumption requires plot specific plant counts for full verification.

| Season | Recorded harvests | Raw mean (g/plot) | Multiplier | Mean (g/10 plants) | Median (g/10 plants) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023–24 | 320 | 264.6 | 0.5 | 132.3 | 111.8 |
| 2025–26 | 480 | 115.5 | 1.0 | 115.5 | 88.0 |

An image record needs complete, nonnegative FL/G/W/P counts. The 24 valid plots on 12 January 2026 were retained. The 23 February 2026 image date was excluded from the primary analysis because its median tracked plant count was 47, more than twice the approximately ten planted plants per plot; a sensitivity run includes it. This rule uses image metadata, not future yield. Two incomplete 2023–24 YOLO records were excluded. Missing yield is never treated as zero; a recorded zero is retained.

### 2.2 Pairing and feature timing

For each image origin and plot, the nearest **future observed harvest** to 7, 14, or 21 days ahead was paired when its lead was within ±2 days. No target was interpolated. Each origin uses the current and up to two previous YOLO observations for that plot; if fewer than three exist, the earliest available observation pads the history. All candidate methods at a given horizon use the same samples. Features come from image dates at or before the origin. Labels enter fitting only after their harvest date.

| Season | Horizon | Pairs | Image dates | Target harvest dates |
| --- | ---: | ---: | ---: | ---: |
| 2023–24 | 7 days | 278 | 7 | 7 |
| 2023–24 | 14 days | 239 | 6 | 6 |
| 2023–24 | 21 days | 199 | 5 | 5 |
| 2025–26 | 7 days | 264 | 7 | 7 |
| 2025–26 | 14 days | 264 | 7 | 7 |
| 2025–26 | 21 days | 320 | 8 | 8 |

### 2.3 Forecast architecture and candidate methods

The pipeline is: source audit → plot size normalization → image quality control → future harvest pairing → current/history/delta feature construction → chronological model selection → full development season refit → held out season prediction. Current features are `log1p` of the four stage counts; history concatenates three observations (12 features); delta combines current values with the difference from the oldest of those observations (8 features). These are tabular regressors, **not** recurrent or Transformer networks. Fixed hyperparameters are recorded in `artifacts/audit.json`.

Candidates are training mean and median; Ridge on current, history, and delta features; current feature Ridge with a log target; Huber on current features; random forest on current and history features; ExtraTrees on current features; and histogram gradient boosting on current features. Ridge and Huber pipelines fit `StandardScaler` on each training subset only. Predictions are clipped at zero. Main models exclude red fruit, manual counts, canopy traits, weather, plot identity, numeric date, and earlier harvest weights. A red fruit ablation is reported separately.

| Candidate family | Input design | Fixed configuration |
| --- | --- | --- |
| Mean / median baselines | Training labels only | Recomputed at each fit |
| Ridge | Current / history / delta | `alpha=10 / 30 / 20`; training only scaling |
| Ridge, log target | Current | `alpha=20`; `log1p(y)` fit, inverse at prediction |
| Huber | Current | `epsilon=1.35`, `alpha=10`, 500 iterations |
| Random forest | Current / history | 160 trees, minimum leaf 5, feature fraction 0.8 |
| ExtraTrees | Current | 160 trees, minimum leaf 5, feature fraction 0.8 |
| Histogram gradient boosting | Current | 100 iterations, learning rate 0.05, 7 leaves, minimum leaf 15, L2=10 |

Tree methods use a fixed random seed of 42. The experiment does not include a sequence neural network; the word *history* denotes a fixed vector of three observations. No hyperparameters were tuned on the held out season.

### 2.4 Data split, selection, and uncertainty

The **outer split is by season**: 2023–24 is development data, and 2025–26 is held out. There is no random plot or row split. Within 2023–24, each validation origin is predicted using only labels with `target_date < origin_date`; fitting starts after at least two complete target harvest dates. This yields four eligible validation origins at 7 days, two at 14 days, and none at 21 days. For each horizon, the lowest validation MAE among learned candidates is selected only when it beats the training median. With no eligible validation, the median fallback is fixed. The chosen method is refitted using all 2023–24 pairs for that horizon and evaluated on the full 2025–26 test set.

An additional **within 2025–26 forward update** uses only labels already harvested in that same season. It represents a different deployment setting and has fewer test dates; it is diagnostic, not a substitute for the independent cross season test. Candidate rankings observed on the 2025–26 labels are explicitly exploratory.

MAE, root mean squared error (RMSE), mean signed bias, and R² use g per ten plants per observed harvest where applicable. Paired MAE differences versus the median baseline have 2,000 bootstrap resamples clustered by target harvest date. Only seven or eight target date clusters exist in the held out data, so these intervals are fragile and cannot establish equivalence.

## 3. Results and prediction plausibility

### 3.1 Selected cross season results

The difference interval is **selected model MAE minus median baseline MAE**; negative values favor the selected model. R² below zero means the model has greater squared error than predicting the held out set's own mean, an optimistic reference unavailable at deployment.

| Days | Method | Dev MAE | Test MAE | Test R² | Median MAE | 95% CI ΔMAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 7 days | RF history | 88.0 | 75.2 | −0.02 | 76.2 | [−9.2, 5.9] |
| 14 days | ExtraTrees current | 55.4 | 81.2 | −0.07 | 89.9 | [−33.8, 8.7] |
| 21 days | Train median | — | 103.8 | −0.22 | 103.8 | [0.0, 0.0] |

The corresponding held out RMSEs are 99.7, 101.5, and 132.1 g. The 7 day gain is only 1.0 g, about 1.3% of baseline MAE. The 14 day gain is 8.7 g, about 9.6%, but its interval crosses zero and selection rested on two validation dates. At 21 days the selected predictor is a constant 174 g; its positive bias is 56.5 g because the held out mean is 117.5 g. The 7/14/21 day observed means are 123.3/101.5/117.5 g, while selected model means are 128.7/143.0/174.0 g. Predictions are nonnegative harvest weights but poorly calibrated, especially at longer horizons. No claim of agronomic deployment readiness follows from these errors.

![Distribution of observed harvest yield](artifacts/fig1_yield_distribution.png)

*Figure 1. Recorded harvest yield on a ten plant equivalent basis. The displayed range shows the main distribution; complete observations are in the CSV audit.*

### 3.2 Architecture comparison on the held out season

The following fixed candidate results use the same test samples. Their ranking was inspected **after** the held out labels were known, so the lowest value is not a valid post selection generalization estimate. In particular, 21 day Ridge history's 72.7 g is a hypothesis for a new season, not the official 21 day forecast result.

| Horizon | Candidate | MAE (g) | R² | Mean bias (g) |
| --- | --- | ---: | ---: | ---: |
| 7 days | Ridge current | 71.4 | 0.034 | +0.1 |
| 7 days | Ridge history | 73.1 | −0.064 | −15.0 |
| 7 days | RF history | 75.2 | −0.024 | +5.4 |
| 7 days | ExtraTrees current | 69.3 | 0.088 | −1.3 |
| 14 days | Ridge current | 80.1 | −0.105 | +40.7 |
| 14 days | Ridge history | 65.1 | 0.167 | +17.2 |
| 14 days | RF history | 79.9 | −0.017 | +44.1 |
| 14 days | ExtraTrees current | 81.2 | −0.074 | +41.5 |
| 21 days | Ridge current | 78.8 | 0.072 | +14.6 |
| 21 days | Ridge history | 72.7 | 0.147 | +4.8 |
| 21 days | RF history | 89.6 | −0.015 | +38.6 |
| 21 days | ExtraTrees current | 88.1 | −0.006 | +37.1 |

![Held out model MAE](artifacts/fig2_cross_season_mae.png)

*Figure 2. Fixed candidate MAE on the held out season. Architecture comparisons in this figure are exploratory.*

### 3.3 Within season update and sensitivity analyses

The lowest within 2025–26 MAE per horizon was identified after observing those forward test labels and is diagnostic only. The tested origins differ from the cross season test.

| Horizon | Post hoc lowest MAE method | Test pairs | Harvest dates | MAE (g) | Median MAE (g) | R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 7 days | Train mean | 144 | 4 | 81.9 | 90.5 | −0.237 |
| 14 days | RF history | 144 | 4 | 79.5 | 96.0 | −0.040 |
| 21 days | RF history | 200 | 5 | 80.8 | 98.7 | −0.065 |

Including the excluded 23 February 2026 image date increases 7 and 14 day test pairs from 264 to 304; the 21 day sample stays at 320. For the selected models, MAE changes from 75.2 to 77.5 g at 7 days and from 81.2 to 83.6 g at 14 days. Because the test set changes, these are robustness diagnostics rather than same sample improvements. In a separate current Ridge ablation, adding red fruit changes 7/14/21 day MAE from 71.4/80.1/78.8 to 74.7/79.7/80.5 g. The inconsistent effect does not support adding red fruit to the primary input.

![Mean observed and predicted harvest yield by date](artifacts/fig3_date_means.png)

*Figure 3. Mean observed and selected model predicted yield by target harvest date; individual errors are in `artifacts/predictions.csv` and `date_errors.csv`.*

The 7 day selected model's MAE is 90.4 g on 26 January 2026 and 91.8 g on 16 February 2026. The 14 day model reaches 112.2 g on 9 February 2026. The 21 day median overpredicts 1 December 2025 by 155.8 g on average. Errors are concentrated on some dates rather than uniform through the season.

## 4. Interpretation and limitations

Normalization changes the cross season raw means of 264.6 versus 115.5 g/plot to 132.3 versus 115.5 g/ten plants. It cannot correct differences in image view, detector recall, tracking quality, crop management, or actual surviving plant numbers. Across all YOLO dates, average scaled FL/G/W/P counts are approximately 2.15/12.41/3.56/1.09 in 2023–24 versus 0.75/7.31/2.78/1.00 in 2025–26, indicating substantial input shift.

The apparent sample sizes represent only seven or eight held out harvest dates within **one** test season. Plots harvested on the same date share conditions; the bootstrap addresses this dependence only approximately. The development season provides very little chronological validation, especially at 14 and 21 days. The plot size conversion assumes yield and detected counts scale linearly with planted population. Early zero yields, omitted image dates, and missed detections also affect accuracy. The February image quality exclusion was defined from tracking metadata, and the included date sensitivity is available for inspection.

**Conclusion.** The verified 7 and 14 day selected models have held out MAE of 75.2 and 81.2 g per ten plants per harvest, with no convincing evidence of stable superiority to the median baseline. The official 21 day result remains the 103.8 g median fallback. Historical Ridge at 21 days is promising exploratory evidence requiring a newly collected, untouched season and a frozen selection rule.

## Reproducibility

Run `python -m reports.yolo_only_20261125.run_study`, then `python -m reports.yolo_only_20261125.build_report`. `artifacts/` contains source hashes, row level records, sample and fit audits, all predictions and metrics, clustered bootstrap results, sensitivity analyses, and the selected models. `model_reload_qa.csv` confirms exact predictions after loading the saved models. `python -m reports.yolo_only_20261125.predict --counts INPUT.csv --out OUTPUT.csv` expects `season,date,plot,FL,G,W,P` and returns g per ten plants per observed future harvest. No manual count labels were used. Software versions and fixed candidate settings are in `artifacts/audit.json`.
