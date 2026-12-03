"""Expanding-window, chronological backtest for the PV regression baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION",
            "MONTH", "DAY_OF_YEAR", "HOUR"]


def metrics(y_true, y_pred):
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
            "r2": float(r2_score(y_true, y_pred))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--generation", default="Generation.csv")
    p.add_argument("--weather", default="Weather.csv")
    p.add_argument("--output-dir", type=Path, default=Path("results/stage2_walk_forward"))
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--initial-train-fraction", type=float, default=0.40)
    a = p.parse_args()
    if a.folds < 2 or not 0.2 <= a.initial_train_fraction < 0.8:
        raise ValueError("Use at least 2 folds and an initial train fraction in [0.2, 0.8).")

    gen = pd.read_csv(a.data_dir / a.generation)
    wx = pd.read_csv(a.data_dir / a.weather)
    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], dayfirst=True)
    wx["DATE_TIME"] = pd.to_datetime(wx["DATE_TIME"])
    wx = wx[["DATE_TIME", "PLANT_ID", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]]
    df = gen.merge(wx, on=["DATE_TIME", "PLANT_ID"], how="inner")
    df["MONTH"] = df.DATE_TIME.dt.month
    df["DAY_OF_YEAR"] = df.DATE_TIME.dt.dayofyear
    df["HOUR"] = df.DATE_TIME.dt.hour
    df["DATE"] = df.DATE_TIME.dt.normalize()
    dates = np.sort(df.DATE.unique())
    initial = int(len(dates) * a.initial_train_fraction)
    later_dates = dates[initial:]
    if initial < 3 or len(later_dates) < a.folds:
        raise ValueError("Not enough dates for the requested expanding-window folds.")
    windows = [x for x in np.array_split(later_dates, a.folds) if len(x)]

    fold_rows, oof = [], {name: {"actual": [], "predicted": []} for name in ["Train mean baseline", "Linear Regression", "Random Forest"]}
    previous_test_end = None
    for i, window in enumerate(windows, 1):
        start, end = pd.Timestamp(window[0]), pd.Timestamp(window[-1])
        train = df[df.DATE < start]
        test = df[df.DATE.isin(window)]
        if previous_test_end is not None and start <= previous_test_end:
            raise RuntimeError("Test windows overlap or are out of order.")
        previous_test_end = end
        x_train, y_train = train[FEATURES], train.AC_POWER
        x_test, y_test = test[FEATURES], test.AC_POWER
        pred = {
            "Train mean baseline": np.full(len(test), float(y_train.mean())),
            "Linear Regression": LinearRegression().fit(x_train, y_train).predict(x_test),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(x_train, y_train).predict(x_test),
        }
        for name, values in pred.items():
            fold_rows.append({"fold": i, "model": name, "train_start": str(pd.Timestamp(train.DATE.min()).date()),
                              "train_end": str((start - pd.Timedelta(days=1)).date()), "test_start": str(start.date()),
                              "test_end": str(end.date()), "train_rows": len(train), "test_rows": len(test), **metrics(y_test, values)})
            oof[name]["actual"].extend(y_test.tolist())
            oof[name]["predicted"].extend(np.asarray(values).tolist())

    aggregate = [{"model": name, "test_rows": len(v["actual"]), **metrics(v["actual"], v["predicted"])} for name, v in oof.items()]
    a.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(a.output_dir / "walk_forward_fold_metrics.csv", index=False)
    pd.DataFrame(aggregate).to_csv(a.output_dir / "walk_forward_aggregate_metrics.csv", index=False)
    report = {"merge_rows": len(df), "unique_dates": len(dates), "initial_train_fraction": a.initial_train_fraction,
              "folds": a.folds, "features": FEATURES, "fold_metrics": fold_rows, "aggregate_out_of_fold_metrics": aggregate,
              "method": "Expanding training window; each test fold contains later complete calendar dates; test folds are disjoint.",
              "scope": "Same plant and inverter population; this does not measure transfer to another plant or season."}
    (a.output_dir / "walk_forward_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"folds": a.folds, "aggregate_out_of_fold_metrics": aggregate,
                      "test_windows": [{"fold": r["fold"], "start": r["test_start"], "end": r["test_end"]} for r in fold_rows if r["model"] == "Random Forest"]}, indent=2))


if __name__ == "__main__":
    main()

