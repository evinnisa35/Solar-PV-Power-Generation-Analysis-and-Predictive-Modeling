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

These are the results recorded for that experiment, not a guarantee of performance on new plants or future time periods. Stage 2 uses a shuffled 80/20 train-test split with `random_state=42`; nearby timestamps can appear in both sets, so this evaluation may overstate forecasting performance. A chronological or plant-based split would be a stronger next validation step.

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
```

The Stage 2 script reads `data/Generation.csv` and `data/Weather.csv`, then writes plots into `figures/`.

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

### Synthetic smoke-test data

[make_synthetic_demo_data.py](src/make_synthetic_demo_data.py) creates small artificial CSV files so the pipeline can be exercised without downloading the real dataset:

```bash
python src/make_synthetic_demo_data.py
python src/anomaly_detection.py --data-dir data_synthetic_demo --generation SYNTHETIC_generation.csv --weather SYNTHETIC_weather.csv --fig-dir demo_figures --results-dir demo_results
```

Synthetic data is only for checking the pipeline. Results from it say nothing about real photovoltaic system behavior.

### Interpretation and limitations

An anomaly means an observation that is unusual under a rule or relative to the data distribution. It is **not a confirmed equipment fault**: the dataset has no fault labels, maintenance records, or alarm logs.

- The irradiance and power-drop thresholds are documented heuristics, not values calibrated against labelled events.
- Isolation Forest's contamination setting (default 1%) is an assumption; the model flags a proportion based on this setting.
- A flagged record may reflect a measurement or logging issue, curtailment, shading, or normal operating conditions.
- The Stage 3 outputs have not been generated from the real dataset in this repository; run the script to produce case-specific results.

## Methods

- Pandas and NumPy for data preparation and analysis
- Matplotlib for plots
- Scikit-learn for regression, Isolation Forest, and evaluation metrics
- Timestamp-derived month, day-of-year, and hour features in Stage 2

The inverter comparison is descriptive; average AC output alone does not establish inverter efficiency because operating conditions and system characteristics also affect output.

## Project status

- **Stage 1 — Data analysis:** included
- **Stage 2 — Baseline prediction:** included
- **Stage 3 — Operational anomaly detection:** implementation included; run it with the dataset to generate results
- **Dashboard and real-time prediction:** future work

## Author

**Evin Nisa Terat** · Electrical and Electronics Engineering
