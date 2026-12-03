from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronological PV AC power model evaluation")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--generation", default="Generation.csv")
    parser.add_argument("--weather", default="Weather.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("results/stage2_temporal"))
    parser.add_argument("--train-fraction", type=float, default=0.70)
    args = parser.parse_args()

    generation = pd.read_csv(args.data_dir / args.generation)
    weather = pd.read_csv(args.data_dir / args.weather)
    generation["DATE_TIME"] = pd.to_datetime(generation["DATE_TIME"], dayfirst=True)
    weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"])
    data = generation.merge(weather, on=["DATE_TIME", "PLANT_ID"], how="inner")
    data = data.drop(columns=["SOURCE_KEY_y"]).rename(columns={"SOURCE_KEY_x": "SOURCE_KEY"})
    data["MONTH"] = data["DATE_TIME"].dt.month
    data["DAY_OF_YEAR"] = data["DATE_TIME"].dt.dayofyear
    data["HOUR"] = data["DATE_TIME"].dt.hour

    dates = np.sort(data["DATE_TIME"].dt.normalize().unique())
    if len(dates) < 3 or not 0.5 <= args.train_fraction < 1:
        raise ValueError("Need at least three dates and train-fraction in [0.5, 1).")
    split_index = int(len(dates) * args.train_fraction)
    cutoff = pd.Timestamp(dates[split_index])
    train = data[data["DATE_TIME"] < cutoff]
    test = data[data["DATE_TIME"] >= cutoff]

    features = ["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION",
                "MONTH", "DAY_OF_YEAR", "HOUR"]
    x_train, y_train = train[features], train["AC_POWER"]
    x_test, y_test = test[features], test["AC_POWER"]

    models = {
        "Train mean baseline": np.full(len(test), float(y_train.mean())),
    }
    linear = LinearRegression().fit(x_train, y_train)
    models["Linear Regression"] = linear.predict(x_test)
    forest = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    forest.fit(x_train, y_train)
    models["Random Forest"] = forest.predict(x_test)

    metrics = []
    for name, prediction in models.items():
        metrics.append({
            "model": name,
            "mae": float(mean_absolute_error(y_test, prediction)),
            "rmse": float(mean_squared_error(y_test, prediction) ** 0.5),
            "r2": float(r2_score(y_test, prediction)),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(args.output_dir / "temporal_validation_metrics.csv", index=False)
    summary = {
        "merge_rows": int(len(data)),
        "unique_dates": int(len(dates)),
        "train_fraction_by_date": args.train_fraction,
        "train_start": str(pd.Timestamp(dates[0]).date()),
        "train_end": str((cutoff - pd.Timedelta(days=1)).date()),
        "test_start": str(cutoff.date()),
        "test_end": str(pd.Timestamp(dates[-1]).date()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "features": features,
        "metrics": metrics,
        "note": "Rows are split by whole calendar dates; no timestamp date appears in both train and test.",
    }
    (args.output_dir / "temporal_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

