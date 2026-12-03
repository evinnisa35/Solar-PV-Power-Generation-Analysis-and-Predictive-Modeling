# Solar PV Generation Analysis and Prediction

A Python project exploring solar generation data and comparing regression models for predicting inverter AC power from weather and time features.

## Questions explored

- How does average AC power vary by hour?
- How are irradiation and temperature associated with AC power?
- How do average outputs differ across inverter sources?
- How do Linear Regression and Random Forest compare on a held-out split?

## Results reported by the Stage 2 experiment

The original analysis reports 68,774 merged observations and these model metrics:

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 26.33 | 55.36 | 0.9801 |
| Random Forest | 16.37 | 45.67 | 0.9865 |

These are the results recorded for the original shuffled experiment, not a guarantee of performance on new plants or future time periods. Nearby timestamps can appear in both parts of a shuffled split, so those values may overstate future forecasting performance.

### Random Forest error breakdown

I also inspected the walk-forward predictions by inverter, hour, and irradiation. The largest errors occur in higher-irradiance conditions: MAE rises from 19.43 at irradiance 0.10–0.30 to 75.68 at 0.60–1.00, and 107.98 above 1.00. There are 484 records above 1.00, so interpret that group's score cautiously. The model tends to underpredict in most productive irradiance ranges (negative mean error).

By inverter, INV_01 and INV_12 have the highest MAE (35.28 and 35.82); these two also show positive mean errors, meaning overprediction on average. Across hours, the largest MAE is around noon (85.61 at 12:00) and 11:00 (77.13), while nighttime errors are zero because actual and predicted AC output are zero. These are patterns in this dataset, not evidence of inverter faults.

Detailed summaries: [by inverter](results/stage2_walk_forward/random_forest_errors_by_inverter.csv), [by hour](results/stage2_walk_forward/random_forest_errors_by_hour.csv), and [by irradiance band](results/stage2_walk_forward/random_forest_errors_by_irradiance.csv). Re-running `python src/walk_forward_validation.py` regenerates these breakdowns.

### Expanding-window walk-forward backtest

To check whether the chronological result holds across several future windows, [walk_forward_validation.py](src/walk_forward_validation.py) uses an expanding training window and three disjoint, seven-day test folds. Its combined out-of-fold results cover 43,350 records:

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 30.18 | 63.57 | 0.9732 |
| Random Forest | 22.55 | 59.46 | 0.9766 |

Random Forest again has lower error across these folds. The folds are from the same plant and the same short May–June 2020 dataset, so this still does not establish performance on a new plant or season. Per-fold results and the complete configuration are in [fold metrics](results/stage2_walk_forward/walk_forward_fold_metrics.csv), [aggregate metrics](results/stage2_walk_forward/walk_forward_aggregate_metrics.csv), and [summary](results/stage2_walk_forward/walk_forward_summary.json).

Run the backtest with the same CSVs in `data/`:

```bash
python src/walk_forward_validation.py
```

### Chronological Stage 2 validation

[temporal_validation.py](src/temporal_validation.py) holds out complete calendar dates: it trains on 2020-05-15 through 2020-06-06 and evaluates on the later period, 2020-06-07 through 2020-06-17. This keeps every timestamp date entirely on one side of the split.

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Training-mean baseline | 334.97 | 379.66 | -0.0056 |
| Linear Regression | 27.97 | 69.92 | 0.9659 |
| Random Forest | 24.45 | 69.54 | 0.9663 |

On this same-plant future-period holdout, Random Forest has the lowest error, with about 12.6% lower MAE than Linear Regression. This is evidence of useful prediction on this time period, not proof of performance on another plant or season. The train and test contain 45,586 and 23,188 merged rows respectively. Reproducible outputs are [the metrics CSV](results/stage2_temporal/temporal_validation_metrics.csv) and [the split summary](results/stage2_temporal/temporal_validation_summary.json).

## Analysis figures

![Daily generation profile](figures/daily_generation_profile.png)

![Irradiation and AC power](figures/irradiation_vs_ac_power.png)

More plots are available in [figures/](figures/), including temperature relationships and inverter comparison.

## Dataset

The source data is the [Solar Power Generation Data dataset on Kaggle](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data). The CSV files are not included in this repository.

For the Stage 2 analysis, download the source files and place them at:

- `data/Generation.csv`
- `data/Weather.csv`

The Stage 3 script defaults to Kaggle's original filenames:

- `data/Plant_1_Generation_Data.csv`
- `data/Plant_1_Weather_Sensor_Data.csv`

You can pass different filenames with `--generation` and `--weather`.

## Run Stage 1 and Stage 2

Requires Python and the packages listed in [requirements.txt](requirements.txt).

```bash
python -m venv .venv
```

Activate the virtual environment, then install dependencies and run from the repository root:

```bash
python -m pip install -r requirements.txt
python src/analysis.py
python src/temporal_validation.py
```

The Stage 2 script reads `data/Generation.csv` and `data/Weather.csv`, then writes plots into `figures/`. The chronological validation script reads the same files and writes its CSV and JSON outputs to `results/stage2_temporal/`.

## Stage 3: Operational anomaly detection

[anomaly_detection.py](src/anomaly_detection.py) adds three analyses:

| Analysis | Method |
| --- | --- |
| Zero AC power with positive irradiance | Rule-based flags with irradiance-threshold sensitivity and inverter/plant-wide summaries |
| Sudden AC power drop | Flags a large drop between consecutive records when irradiance remains comparable |
| Multivariate unusual records | Isolation Forest on electrical, environmental, and time features |

The script writes figures to `figures/anomaly_detection/` and CSV/Markdown/JSON summaries to `results/anomaly_detection/`. These folders are generated when the script runs.

### Run Stage 3

Place the original Kaggle files in `data/`, then run:

```bash
python src/anomaly_detection.py
```

For the Stage 2 filenames instead, use:

```bash
python src/anomaly_detection.py --generation Generation.csv --weather Weather.csv
```

### Real-data SVG charts and review set

The following charts were generated from the supplied real CSV files and committed to this repository. The Isolation Forest chart shows every flagged daytime record and a reproducible sample of unflagged records for readability.

![High-irradiance zero-AC records by inverter](figures/anomaly_detection/real_zero_ac_by_inverter.svg)

![Stage 3 event counts over time](figures/anomaly_detection/real_events_by_date.svg)

![Isolation Forest flags on real daytime records](figures/anomaly_detection/real_isolation_forest_scatter.svg)

[stage3_svg_charts.py](src/stage3_svg_charts.py) recreates these SVGs and the [63-row high-irradiance zero-AC review sheet](results/anomaly_detection/high_irradiance_zero_ac_review.csv). The sheet includes event context and blank expert-review columns; no fault labels have been inferred.

Run the full Stage 3 analysis and refresh its standard figures and summaries:

```bash
python src/anomaly_detection.py --generation Generation.csv --weather Weather.csv
```

Refresh the lightweight real-data SVG charts and review sheet:

```bash
python src/stage3_svg_charts.py --generation Generation.csv --weather Weather.csv
```

Both commands read the files from `data/`. Their thresholds and Isolation Forest settings are documented in the scripts and this README.

### Synthetic smoke-test data

[make_synthetic_demo_data.py](src/make_synthetic_demo_data.py) creates small artificial CSV files so the pipeline can be exercised without downloading the real dataset:

```bash
python src/make_synthetic_demo_data.py
python src/anomaly_detection.py --data-dir data_synthetic_demo --generation SYNTHETIC_generation.csv --weather SYNTHETIC_weather.csv --fig-dir demo_figures --results-dir demo_results
```

Synthetic data is only for checking the pipeline. Results from it say nothing about real photovoltaic system behavior.

### Recorded run on the provided dataset

The following results were reported from one run using `Generation.csv` and `Weather.csv`. The source CSV files are not stored in this repository.

**Data coverage:** 68,774 valid merged records from 22 inverters, covering 2020-05-15 through 2020-06-17. The input files contained 68,778 generation rows and 3,182 weather rows. No duplicates, missing values, or negative power/irradiance measurements were removed. No records had AC power more than 5% above DC power. The maximum irradiation value was 1.222; confirm the dataset's unit before interpreting thresholds physically.

#### A. Zero AC power with positive irradiation

There were 31,951 zero-AC records (46.46% of all records). Of these, 1,553 also had irradiation above zero. Every one of those 1,553 records had zero DC power. Only 63 remained at irradiation `>= 0.10`, or 0.21% of records at that threshold.

| Irradiation threshold | Records at threshold | Zero AC records | Share |
| --- | ---: | ---: | ---: |
| > 0 | 38,376 | 1,553 | 4.05% |
| >= 0.02 | 35,428 | 77 | 0.22% |
| >= 0.05 | 33,266 | 63 | 0.19% |
| >= 0.10 | 30,718 | 63 | 0.21% |
| >= 0.20 | 26,590 | 63 | 0.24% |

At irradiation `>= 0.10`, the 63 records were classified as 45 isolated and 18 partial events, with no plant-wide events. At irradiation > 0, the corresponding counts were 59 isolated, 56 partial, and 1,438 plant-wide. These classifications describe simultaneous records; they do not identify causes.

#### B. Sudden AC power drops

With a 30% drop threshold and at most 10% irradiation change between consecutive 15-minute samples, 96 records were flagged (0.313% of daytime records). Nine dropped to zero AC power; all nine overlapped with the strict zero-power rule. The median relative drop was 37.2%. Scope counts were 51 isolated, 28 partial, and 17 plant-wide.

| Drop threshold | Records flagged | Share of daytime records |
| --- | ---: | ---: |
| >= 20% | 253 | 0.824% |
| >= 30% | 96 | 0.313% |
| >= 50% | 14 | 0.046% |

#### C. Isolation Forest

The model used 30,718 daytime records and flagged 308 (1.00%), matching the configured contamination assumption of 0.01. Among the flagged records, 59 had zero AC power, 9 had non-zero AC power below half the daytime median AC/irradiance ratio, and 240 were in other categories. A total of 134 flagged records were above the 95th percentile of irradiation. There were 61 records also flagged by a strict rule-based detector.

| Contamination setting | Records flagged | Jaccard overlap with 1% run | Rule-based flags also flagged |
| ---: | ---: | ---: | ---: |
| 0.005 | 153 | 0.50 | 23.3% |
| 0.01 | 308 | 1.00 | 40.7% |
| 0.02 | 615 | 0.50 | 45.3% |
| 0.05 | 1,536 | 0.20 | 50.0% |

In a chronological stability check, a model fitted before 2020-06-07 flagged 1.00% of its training records and 2.31% of later records. This is a difference in flag rate, not a measured accuracy score.

### What these results say about model performance

The Stage 3 results are **not sufficient to establish that Isolation Forest successfully detects equipment faults**. The dataset has no verified fault labels, so precision, recall, F1, and false-alarm rate cannot be calculated. The 308 flagged records are largely determined by the 1% contamination setting; the 61-record overlap with rule-based detections shows partial agreement, not correctness. The later-period 2.31% flag rate may indicate a distribution shift, but it does not prove failures or measure predictive accuracy.

A stronger evaluation needs reviewed events or maintenance/alarm labels, followed by a time-based validation and metrics such as precision, recall, F1, and a precision-recall curve. The synthetic demo can check that the pipeline runs and responds to injected patterns, but it cannot establish performance on real PV operations.

The Stage 2 regression metrics above do measure errors on a held-out split, but the split is shuffled across timestamps. They are useful baseline results; they are not enough to claim reliable future forecasting. A chronological holdout, and ideally validation on a separate plant or time period, is needed.

### Interpretation and limitations

An anomaly means an observation that is unusual under a rule or relative to the data distribution. It is **not a confirmed equipment fault**: the dataset has no fault labels, maintenance records, or alarm logs.

- The irradiance and power-drop thresholds are documented heuristics, not values calibrated against labelled events.
- Isolation Forest's contamination setting (default 1%) is an assumption; the model flags a proportion based on this setting.
- A flagged record may reflect a measurement or logging issue, curtailment, shading, or normal operating conditions.
- The results above represent one reported run. Re-run the script after changing the data or analysis code.

## Methods

- Pandas and NumPy for data preparation and analysis
- Matplotlib for plots
- Scikit-learn for regression, Isolation Forest, and evaluation metrics
- Timestamp-derived month, day-of-year, and hour features in Stage 2

The inverter comparison is descriptive; average AC output alone does not establish inverter efficiency because operating conditions and system characteristics also affect output.

## Project completion and scope

The project is complete for the supplied dataset and its current scope: exploratory generation analysis, chronological regression evaluation, walk-forward error analysis, and unsupervised anomaly exploration are documented.

**Stage 3 is exploratory anomaly detection, not validated fault detection.** The dataset contains no verified fault labels, alarm history, or maintenance records. Therefore, the flagged observations cannot be confirmed as real equipment failures, and fault-detection precision or recall cannot be measured. The Stage 2 metrics measure prediction error on later records from this same plant and period; they do not establish performance on other seasons or plants.

## Project status

- **Stage 1 — Data analysis:** included
- **Stage 2 — Baseline prediction:** included
- **Stage 3 — Operational anomaly detection:** implementation included; one real-dataset run is documented above
- **Dashboard and real-time prediction:** future work

## Author

**Evin Nisa Terat** · Electrical and Electronics Engineering
