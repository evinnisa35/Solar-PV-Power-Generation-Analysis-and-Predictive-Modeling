# Solar PV Generation Analysis and Prediction

A Python project exploring solar generation data and comparing regression models for predicting inverter AC power from weather and time features.

## Questions explored

- How does average AC power vary by hour?
- How are irradiation and temperature associated with AC power?
- How do average outputs differ across inverter sources?
- How do Linear Regression and Random Forest compare on a held-out split?

## Results reported by the project

The analysis reports 68,774 merged observations and these model metrics:

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 26.33 | 55.36 | 0.9801 |
| Random Forest | 16.37 | 45.67 | 0.9865 |

These are the results recorded for the current experiment, not a guarantee of performance on new plants or future time periods. The code uses a shuffled 80/20 train-test split with `random_state=42`; because nearby timestamps can appear in both sets, this evaluation may overstate performance for forecasting. A chronological or plant-based split would be a stronger next validation step.

## Analysis figures

![Daily generation profile](figures/daily_generation_profile.png)

![Irradiation and AC power](figures/irradiation_vs_ac_power.png)

More plots are available in [figures/](figures/), including temperature relationships and inverter comparison.

## Dataset

The source data is the [Solar Power Generation Data dataset on Kaggle](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data). The CSV files are not included in this repository. Download the source files and place them at:

- `data/Generation.csv`
- `data/Weather.csv`

The script expects the dataset columns shown in the source data, including timestamps, plant identifiers, generation measurements, and weather measurements.

## Run the analysis

Requires Python and the packages listed in [requirements.txt](requirements.txt).

```bash
python -m venv .venv
```

Activate the virtual environment, then install dependencies and run:

```bash
python -m pip install -r requirements.txt
python src/analysis.py
```

Run from the repository root. The script reads the two CSV files from `data/` and writes plots into `figures/`.

## Methods

- Pandas and NumPy for data preparation and analysis
- Matplotlib for plots
- Scikit-learn for Linear Regression, Random Forest, and MAE/RMSE/R² evaluation
- Timestamp-derived month, day-of-year, and hour features

The inverter comparison is descriptive; average AC output alone does not establish inverter efficiency because operating conditions and system characteristics also affect output.

## Project status

The exploratory analysis and baseline model comparison are implemented in [src/analysis.py](src/analysis.py). Advanced PV analysis, anomaly detection, and dashboard work remain future extensions.

## Author

**Evin Nisa Terat** · Electrical and Electronics Engineering

