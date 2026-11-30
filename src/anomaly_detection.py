"""
Stage 3 - Operational Anomaly Detection for PV power generation data
====================================================================

Research question
-----------------
Can abnormal photovoltaic power generation behaviour be identified using
electrical and environmental measurements?

Scope
-----
General operational anomaly detection only. This script does NOT estimate
soiling losses, panel dirtiness or cleaning events.

An "anomaly" in this script means "an observation that is unusual with respect
to a rule or to the bulk of the data". It does NOT mean a confirmed equipment
fault: no maintenance logs or fault labels exist, so no flagged record can be
confirmed as a failure.

Analyses
--------
A. Zero AC power while irradiance is positive (rule-based)
B. Sudden AC power drops under comparable irradiance (rule-based)
C. Isolation Forest on electrical + environmental features (unsupervised)
D. Visualisations and aggregated summary tables

This file is self-contained and does not import or modify the Stage 1 / Stage 2
code. It reads the Kaggle "Solar Power Generation Data" CSV files from `data/`
(the CSV files are intentionally not part of the repository).

Usage
-----
    python src/anomaly_detection.py
    python src/anomaly_detection.py --generation Plant_1_Generation_Data.csv \
                                    --weather Plant_1_Weather_Sensor_Data.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: figures are written to disk only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# --------------------------------------------------------------------------
# Configuration (all thresholds are documented assumptions, not tuned values)
# --------------------------------------------------------------------------
RANDOM_STATE = 42  # same seed as Stage 2

# Column names exactly as in the Kaggle dataset / existing README.
IF_FEATURES = [
    "AC_POWER",
    "DC_POWER",
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "HOUR",
]

# Units as displayed in figure labels. Verify against the dataset description:
# IRRADIATION values of roughly 0-1.2 are consistent with kW/m^2.
UNITS = {
    "AC_POWER": "kW",
    "DC_POWER": "kW",
    "IRRADIATION": "kW/m$^2$",
    "AMBIENT_TEMPERATURE": "\u00b0C",
    "MODULE_TEMPERATURE": "\u00b0C",
}

# "Meaningful" irradiance: below this, inverters legitimately produce ~0
# (start-up threshold, dawn/dusk). 0.10 kW/m^2 = 100 W/m^2.
IRR_DAYTIME_MIN = 0.10
# Sensitivity thresholds for analysis A (0.0 means strictly "> 0").
IRR_SENSITIVITY = [0.0, 0.02, 0.05, 0.10, 0.20]

# Analysis B: a "drop" is a fall of >= DROP_FRACTION of the previous AC value
# between consecutive measurements while irradiance changed by <= IRR_STABLE_REL.
DROP_FRACTION = 0.30
DROP_SENSITIVITY = [0.20, 0.30, 0.50]
IRR_STABLE_REL = 0.10          # +-10 % relative irradiance change = "comparable"
MIN_PREV_AC_FRACTION = 0.05    # ignore drops starting below 5 % of the p99 AC power

# Analysis C: Isolation Forest.
# Contamination is an ASSUMPTION about the share of unusual daytime records,
# not an estimate (there are no labels). See README for the reasoning.
CONTAMINATION = 0.01
CONTAMINATION_SENSITIVITY = [0.005, 0.01, 0.02, 0.05]
N_ESTIMATORS = 200
HOLDOUT_FRACTION = 0.30        # last 30 % of days, used only for a stability check

# Plant-wide vs isolated classification (share of inverters flagged at a timestamp).
ISOLATED_MAX = 0.25
PLANT_WIDE_MIN = 0.75

DATE_FORMATS = ["%d-%m-%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"]

COLORS = {
    "normal": "#9aa5b1",
    "iforest": "#d62728",
    "zero": "#1f77b4",
    "drop": "#ff7f0e",
}


# --------------------------------------------------------------------------
# Loading and cleaning
# --------------------------------------------------------------------------
def parse_datetime(series: pd.Series) -> pd.Series:
    """Parse timestamps with explicit formats (avoids silent day/month mix-ups)."""
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        if parsed.notna().sum() == series.notna().sum():
            return parsed
    raise ValueError(
        f"Could not parse DATE_TIME with any of {DATE_FORMATS}. "
        f"Example value: {series.iloc[0]!r}"
    )


def load_data(gen_path: Path, weather_path: Path):
    """Load, merge and clean the Generation and Weather files.

    The merge mirrors the existing project description: DATE_TIME + PLANT_ID.
    Returns the cleaned frame and a dictionary of data-quality counts.
    """
    gen = pd.read_csv(gen_path)
    weather = pd.read_csv(weather_path)

    need_gen = {"DATE_TIME", "PLANT_ID", "SOURCE_KEY", "DC_POWER", "AC_POWER"}
    need_wx = {"DATE_TIME", "PLANT_ID", "AMBIENT_TEMPERATURE",
               "MODULE_TEMPERATURE", "IRRADIATION"}
    if not need_gen.issubset(gen.columns):
        raise ValueError(f"Generation file is missing: {need_gen - set(gen.columns)}")
    if not need_wx.issubset(weather.columns):
        raise ValueError(f"Weather file is missing: {need_wx - set(weather.columns)}")

    gen["DATE_TIME"] = parse_datetime(gen["DATE_TIME"])
    weather["DATE_TIME"] = parse_datetime(weather["DATE_TIME"])

    # The weather file has one sensor per plant; its SOURCE_KEY is not an inverter id.
    weather = weather[["DATE_TIME", "PLANT_ID", "AMBIENT_TEMPERATURE",
                       "MODULE_TEMPERATURE", "IRRADIATION"]]

    quality = {"generation_rows": int(len(gen)), "weather_rows": int(len(weather))}

    df = gen.merge(weather, on=["DATE_TIME", "PLANT_ID"], how="inner")
    df = df.rename(columns={"SOURCE_KEY": "INVERTER"})
    quality["merged_rows"] = int(len(df))

    # Duplicate inverter/timestamp rows would distort consecutive-step logic.
    n_dup = int(df.duplicated(["DATE_TIME", "INVERTER"]).sum())
    df = df.drop_duplicates(["DATE_TIME", "INVERTER"])
    quality["duplicate_rows_removed"] = n_dup

    # Missing values in any column used by this stage.
    used = ["AC_POWER", "DC_POWER", "IRRADIATION",
            "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
    n_missing = int(df[used].isna().any(axis=1).sum())
    df = df.dropna(subset=used)
    quality["rows_removed_missing"] = n_missing

    # Physically invalid measurements (negative power or irradiance).
    invalid = (df["AC_POWER"] < 0) | (df["DC_POWER"] < 0) | (df["IRRADIATION"] < 0)
    quality["rows_removed_negative"] = int(invalid.sum())
    df = df[~invalid]

    # Informational only (not removed): AC clearly above DC is physically
    # inconsistent for an inverter and points to a measurement/logging issue.
    quality["rows_ac_above_dc_by_5pct"] = int(
        (df["AC_POWER"] > 1.05 * df["DC_POWER"] + 1e-9).sum()
    )

    df = df.sort_values(["INVERTER", "DATE_TIME"]).reset_index(drop=True)
    df["HOUR"] = df["DATE_TIME"].dt.hour
    df["DATE"] = df["DATE_TIME"].dt.normalize()

    # Short, readable inverter labels (the raw SOURCE_KEYs are long random strings).
    keys = sorted(df["INVERTER"].unique())
    label_map = {k: f"INV_{i + 1:02d}" for i, k in enumerate(keys)}
    df["INV_LABEL"] = df["INVERTER"].map(label_map)
    quality["final_rows"] = int(len(df))
    quality["n_inverters"] = len(keys)
    quality["date_min"] = str(df["DATE_TIME"].min())
    quality["date_max"] = str(df["DATE_TIME"].max())
    quality["max_irradiation"] = float(df["IRRADIATION"].max())
    return df, quality, label_map


def pct(part, whole) -> float:
    return float(100.0 * part / whole) if whole else float("nan")


# --------------------------------------------------------------------------
# Analysis A - zero AC power with positive irradiance
# --------------------------------------------------------------------------
def flag_zero_power(df: pd.DataFrame, irr_min: float) -> pd.Series:
    """AC_POWER == 0 while irradiance is above `irr_min` (strictly > 0 if 0)."""
    sun = df["IRRADIATION"] > 0 if irr_min <= 0 else df["IRRADIATION"] >= irr_min
    return (df["AC_POWER"] == 0) & sun


def event_scope(df: pd.DataFrame, flag: pd.Series) -> dict:
    """Is a flagged record isolated to one inverter or shared by many at once?

    Plant-wide simultaneous zeros hint at causes outside a single inverter
    (grid/curtailment, communication or logging gaps); isolated ones hint at
    inverter-level causes. This is a hint only, not a diagnosis.
    """
    share = flag.groupby(df["DATE_TIME"]).transform("mean")[flag]
    if share.empty:
        return {"isolated": 0, "partial": 0, "plant_wide": 0}
    return {
        "isolated": int((share <= ISOLATED_MAX).sum()),
        "partial": int(((share > ISOLATED_MAX) & (share < PLANT_WIDE_MIN)).sum()),
        "plant_wide": int((share >= PLANT_WIDE_MIN).sum()),
    }


def analyse_zero_power(df: pd.DataFrame, flag: pd.Series, flag_strict: pd.Series) -> dict:
    zero = df["AC_POWER"] == 0
    n_all, n_zero, n_flag = len(df), int(zero.sum()), int(flag.sum())
    n_pos_irr = int((df["IRRADIATION"] > 0).sum())

    sens = []
    for t in IRR_SENSITIVITY:
        f = flag_zero_power(df, t)
        sun = df["IRRADIATION"] > 0 if t <= 0 else df["IRRADIATION"] >= t
        sens.append({
            "irradiance_threshold": t,
            "records_with_irradiance": int(sun.sum()),
            "zero_ac_records": int(f.sum()),
            "pct_of_records_with_irradiance": pct(f.sum(), sun.sum()),
        })

    dc_pos = df["DC_POWER"] > 0
    return {
        "total_records": n_all,
        "zero_ac_records": n_zero,
        "pct_zero_of_all": pct(n_zero, n_all),
        "positive_irradiance_records": n_pos_irr,
        "zero_ac_and_positive_irr": n_flag,
        "pct_of_zero_ac_records": pct(n_flag, n_zero),
        "pct_of_all_records": pct(n_flag, n_all),
        "pct_of_positive_irr_records": pct(n_flag, n_pos_irr),
        "strict_threshold": IRR_DAYTIME_MIN,
        "zero_ac_and_irr_ge_strict": int(flag_strict.sum()),
        "pct_of_daytime_records_strict": pct(
            flag_strict.sum(), (df["IRRADIATION"] >= IRR_DAYTIME_MIN).sum()),
        "with_dc_positive": int((flag & dc_pos).sum()),
        "with_dc_zero": int((flag & ~dc_pos).sum()),
        "scope_all_positive_irr": event_scope(df, flag),
        "scope_strict": event_scope(df, flag_strict),
        "sensitivity": sens,
    }


# --------------------------------------------------------------------------
# Analysis B - unexpected power drop under comparable irradiance
# --------------------------------------------------------------------------
def detect_power_drops(df: pd.DataFrame, drop_fraction: float,
                       step: pd.Timedelta, ac_p99: float) -> pd.DataFrame:
    """Flag AC drops between consecutive measurements of the same inverter.

    A record is flagged when ALL of the following hold:
      * the previous record is exactly one sampling step earlier (no data gap);
      * irradiance is >= IRR_DAYTIME_MIN at both times (so night / dawn / dusk
        ramps are not treated as anomalies);
      * irradiance changed by <= IRR_STABLE_REL relative to the previous record
        ("comparable irradiance"), so a drop caused by a cloud edge is excluded;
      * the previous AC power was not negligible;
      * AC fell by >= drop_fraction of its previous value.
    Data are sorted by inverter and time (done in load_data).
    """
    g = df.groupby("INVERTER", sort=False)
    prev_ac = g["AC_POWER"].shift(1)
    prev_irr = g["IRRADIATION"].shift(1)
    prev_t = g["DATE_TIME"].shift(1)

    consecutive = (df["DATE_TIME"] - prev_t) == step
    daytime = (df["IRRADIATION"] >= IRR_DAYTIME_MIN) & (prev_irr >= IRR_DAYTIME_MIN)
    irr_rel = (df["IRRADIATION"] - prev_irr).abs() / prev_irr
    comparable = irr_rel <= IRR_STABLE_REL
    sizable = prev_ac >= MIN_PREV_AC_FRACTION * ac_p99
    rel_drop = (prev_ac - df["AC_POWER"]) / prev_ac

    flag = consecutive & daytime & comparable & sizable & (rel_drop >= drop_fraction)
    out = pd.DataFrame({"flag": flag.fillna(False), "rel_drop": rel_drop.where(flag)})
    return out


def analyse_power_drops(df: pd.DataFrame, step: pd.Timedelta, ac_p99: float,
                        flag_zero_strict: pd.Series) -> tuple[dict, pd.Series]:
    main = detect_power_drops(df, DROP_FRACTION, step, ac_p99)
    flag = main["flag"]
    n_day = int((df["IRRADIATION"] >= IRR_DAYTIME_MIN).sum())

    sens = []
    for d in DROP_SENSITIVITY:
        f = detect_power_drops(df, d, step, ac_p99)["flag"]
        sens.append({"drop_fraction": d, "records": int(f.sum()),
                     "pct_of_daytime_records": pct(f.sum(), n_day)})

    to_zero = flag & (df["AC_POWER"] == 0)
    return ({
        "sampling_step_minutes": step.total_seconds() / 60.0,
        "drop_fraction": DROP_FRACTION,
        "irradiance_stable_rel": IRR_STABLE_REL,
        "daytime_records": n_day,
        "drops": int(flag.sum()),
        "pct_of_daytime_records": pct(flag.sum(), n_day),
        "drops_to_zero": int(to_zero.sum()),
        "overlap_with_zero_power_strict": int((flag & flag_zero_strict).sum()),
        "median_relative_drop": float(main["rel_drop"].median()) if flag.any() else float("nan"),
        "scope": event_scope(df, flag),
        "sensitivity": sens,
    }, flag)


# --------------------------------------------------------------------------
# Analysis C - Isolation Forest
# --------------------------------------------------------------------------
def fit_iforest(X: pd.DataFrame, contamination: float) -> IsolationForest:
    model = IsolationForest(n_estimators=N_ESTIMATORS, contamination=contamination,
                            random_state=RANDOM_STATE, n_jobs=-1)
    return model.fit(X)


def analyse_iforest(df: pd.DataFrame, contamination: float,
                    rule_flag: pd.Series) -> tuple[dict, pd.Series, pd.Series]:
    """Isolation Forest on daytime records only.

    Night-time records (IRRADIATION < IRR_DAYTIME_MIN) are about half of the
    data and are trivially "all zeros"; including them would make the model
    learn night as normal and fill the tails with dawn/dusk ramps. No scaling is
    needed because tree splits are invariant to monotone feature scaling.
    """
    day_mask = df["IRRADIATION"] >= IRR_DAYTIME_MIN
    day = df.loc[day_mask]
    X = day[IF_FEATURES]

    model = fit_iforest(X, contamination)
    is_anom = pd.Series(model.predict(X) == -1, index=day.index)
    score = pd.Series(model.score_samples(X), index=day.index)  # lower = more abnormal

    flag = pd.Series(False, index=df.index)
    flag.loc[day.index] = is_anom
    full_score = pd.Series(np.nan, index=df.index)
    full_score.loc[day.index] = score

    # --- Characterise (not validate) the flagged records --------------------
    ratio = (day["AC_POWER"] / day["IRRADIATION"])
    med_ratio = float(ratio.median())
    a = day.loc[is_anom]
    a_ratio = ratio.loc[is_anom]
    zero_ac = a["AC_POWER"] == 0
    low_yield = (~zero_ac) & (a_ratio < 0.5 * med_ratio)
    char = {
        "median_ac_per_irradiance_daytime": med_ratio,
        "flagged_zero_ac": int(zero_ac.sum()),
        "flagged_low_yield_nonzero": int(low_yield.sum()),
        "flagged_other": int((~zero_ac & ~low_yield).sum()),
        "flagged_irr_above_p95": int((a["IRRADIATION"] > day["IRRADIATION"].quantile(0.95)).sum()),
        "overlap_with_rule_based": int((flag & rule_flag).sum()),
    }

    # --- Chronological stability check (no random split, no leakage) --------
    dates = np.sort(day["DATE"].unique())
    cut = dates[int(len(dates) * (1 - HOLDOUT_FRACTION))]
    train, test = day[day["DATE"] < cut], day[day["DATE"] >= cut]
    holdout = {"cutoff_date": str(pd.Timestamp(cut).date()),
               "train_rows": int(len(train)), "test_rows": int(len(test))}
    if len(train) > 100 and len(test) > 100:
        m2 = fit_iforest(train[IF_FEATURES], contamination)
        holdout["train_flag_pct"] = pct((m2.predict(train[IF_FEATURES]) == -1).sum(), len(train))
        holdout["test_flag_pct"] = pct((m2.predict(test[IF_FEATURES]) == -1).sum(), len(test))

    # --- Contamination sensitivity -----------------------------------------
    sens = []
    for c in CONTAMINATION_SENSITIVITY:
        m = fit_iforest(X, c)
        f = pd.Series(m.predict(X) == -1, index=day.index)
        inter, union = int((f & is_anom).sum()), int((f | is_anom).sum())
        rule_in_day = rule_flag.loc[day.index]
        sens.append({
            "contamination": c,
            "flagged": int(f.sum()),
            "jaccard_with_main": float(inter / union) if union else float("nan"),
            "pct_of_rule_based_flags_also_flagged": pct((f & rule_in_day).sum(), rule_in_day.sum()),
        })

    res = {
        "features": IF_FEATURES,
        "contamination": contamination,
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_STATE,
        "daytime_records_modelled": int(len(day)),
        "excluded_night_records": int((~day_mask).sum()),
        "flagged": int(is_anom.sum()),
        "pct_of_daytime_records": pct(is_anom.sum(), len(day)),
        "pct_of_all_records": pct(is_anom.sum(), len(df)),
        "characterisation": char,
        "chronological_check": holdout,
        "sensitivity": sens,
    }
    return res, flag, full_score


# --------------------------------------------------------------------------
# Aggregated tables
# --------------------------------------------------------------------------
def count_by(df: pd.DataFrame, flag: pd.Series, col: str, index) -> pd.Series:
    return df.loc[flag].groupby(col).size().reindex(index, fill_value=0)


def build_tables(df, flags: dict, label_map: dict):
    hours = range(24)
    labels = sorted(label_map.values())
    dates = sorted(df["DATE"].unique())
    by_hour = pd.DataFrame({k: count_by(df, f, "HOUR", hours) for k, f in flags.items()})
    by_inv = pd.DataFrame({k: count_by(df, f, "INV_LABEL", labels) for k, f in flags.items()})
    by_date = pd.DataFrame({k: count_by(df, f, "DATE", dates) for k, f in flags.items()})
    by_inv["records"] = df.groupby("INV_LABEL").size().reindex(labels)
    for k in flags:
        by_inv[f"{k}_pct"] = 100 * by_inv[k] / by_inv["records"]
    by_hour.index.name, by_inv.index.name, by_date.index.name = "HOUR", "INV_LABEL", "DATE"
    return by_hour, by_inv, by_date


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True,
        "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.labelsize": 10, "font.size": 9,
    })


def fig_normal_vs_anomalous(df, flags, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    x, y = df["IRRADIATION"], df["AC_POWER"]

    ax = axes[0]
    m = flags["iforest"]
    ax.scatter(x[~m], y[~m], s=3, c=COLORS["normal"], alpha=0.25, label="Not flagged", rasterized=True)
    ax.scatter(x[m], y[m], s=10, c=COLORS["iforest"], label=f"Isolation Forest ({int(m.sum()):,})", rasterized=True)
    ax.set_title("Isolation Forest: normal vs anomalous observations")

    ax = axes[1]
    rule = flags["zero_strict"] | flags["drop"]
    ax.scatter(x[~rule], y[~rule], s=3, c=COLORS["normal"], alpha=0.25, label="Not flagged", rasterized=True)
    ax.scatter(x[flags["drop"]], y[flags["drop"]], s=14, c=COLORS["drop"], marker="^",
               label=f"Sudden power drop ({int(flags['drop'].sum()):,})", rasterized=True)
    ax.scatter(x[flags["zero_strict"]], y[flags["zero_strict"]], s=14, c=COLORS["zero"], marker="x",
               label=f"Zero AC power, irradiance \u2265 {IRR_DAYTIME_MIN} ({int(flags['zero_strict'].sum()):,})",
               rasterized=True)
    ax.set_title("Rule-based: normal vs anomalous observations")

    for ax in axes:
        ax.set_xlabel(f"Irradiation ({UNITS['IRRADIATION']})")
        ax.legend(loc="upper left", markerscale=2, frameon=False)
    axes[0].set_ylabel(f"AC power ({UNITS['AC_POWER']})")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_timeseries(df, flags, path):
    """Full-period and 2-day zoom AC power series for the inverter with most flags."""
    any_flag = flags["iforest"] | flags["zero_strict"] | flags["drop"]
    counts = df.loc[flags["iforest"]].groupby("INV_LABEL").size()
    inv = counts.idxmax() if len(counts) else df["INV_LABEL"].iloc[0]
    d = df[df["INV_LABEL"] == inv]
    f = {k: v.loc[d.index] for k, v in flags.items()}

    day_counts = d.loc[any_flag.loc[d.index]].groupby("DATE").size()
    zoom_day = day_counts.idxmax() if len(day_counts) else d["DATE"].iloc[0]
    zoom = d[(d["DATE"] >= zoom_day) & (d["DATE"] < zoom_day + pd.Timedelta(days=2))]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
    for ax, sub, title in [
        (axes[0], d, f"AC power time series with detected anomalies \u2013 {inv} (full period)"),
        (axes[1], zoom, f"Zoom: {zoom_day.date()} to {(zoom_day + pd.Timedelta(days=1)).date()} \u2013 {inv}"),
    ]:
        ax.plot(sub["DATE_TIME"], sub["AC_POWER"], color=COLORS["normal"], lw=0.7, label="AC power")
        s = {k: v.loc[sub.index] for k, v in f.items()}
        ax.scatter(sub.loc[s["iforest"], "DATE_TIME"], sub.loc[s["iforest"], "AC_POWER"],
                   s=22, c=COLORS["iforest"], label="Isolation Forest", zorder=3)
        ax.scatter(sub.loc[s["zero_strict"], "DATE_TIME"], sub.loc[s["zero_strict"], "AC_POWER"],
                   s=30, c=COLORS["zero"], marker="x", label=f"Zero AC, irradiance \u2265 {IRR_DAYTIME_MIN}", zorder=4)
        ax.scatter(sub.loc[s["drop"], "DATE_TIME"], sub.loc[s["drop"], "AC_POWER"],
                   s=30, c=COLORS["drop"], marker="^", label="Sudden power drop", zorder=4)
        ax.set_title(title)
        ax.set_xlabel("Date and time")
        ax.set_ylabel(f"AC power ({UNITS['AC_POWER']})")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.18)  # headroom so the legend does not cover data
        ax.legend(loc="upper right", frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return inv, zoom_day


def fig_by_hour(by_hour, titles, path):
    fig, axes = plt.subplots(len(titles), 1, figsize=(10, 2.3 * len(titles)), sharex=True)
    for ax, (key, title) in zip(np.atleast_1d(axes), titles.items()):
        ax.bar(by_hour.index, by_hour[key], color=COLORS[title[1]], width=0.8)
        ax.set_title(title[0])
        ax.set_ylabel("Number of records")
        ax.set_xticks(range(0, 24))
    np.atleast_1d(axes)[-1].set_xlabel("Hour of day (local timestamp as recorded)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_by_inverter(by_inv, titles, path):
    n = len(by_inv)
    fig, axes = plt.subplots(1, len(titles), figsize=(4.2 * len(titles), max(5, 0.28 * n + 1.5)),
                             sharey=True)
    for ax, (key, title) in zip(np.atleast_1d(axes), titles.items()):
        ax.barh(by_inv.index, by_inv[key], color=COLORS[title[1]])
        ax.set_title(title[0])
        ax.set_xlabel("Number of records")
        ax.invert_yaxis()
    np.atleast_1d(axes)[0].set_ylabel("Inverter (anonymised label)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_counts(summary_rows, path):
    names = [r[0] for r in summary_rows]
    counts = [r[1] for r in summary_rows]
    pcts = [r[2] for r in summary_rows]
    cols = [r[3] for r in summary_rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, vals, lab, fmt in [(axes[0], counts, "Number of records", "{:,.0f}"),
                               (axes[1], pcts, "Share of all valid records (%)", "{:.2f}%")]:
        bars = ax.bar(range(len(vals)), vals, color=cols)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel(lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Anomaly counts by detection method")
    axes[1].set_title("Anomaly percentages by detection method")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_by_date(by_date, path):
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(by_date))
    w = 0.4
    ax.bar(x - w / 2, by_date["zero_pos"], w, color=COLORS["zero"], alpha=0.45,
           label="Zero AC, irradiance > 0")
    ax.bar(x + w / 2, by_date["zero_strict"], w, color=COLORS["zero"],
           label=f"Zero AC, irradiance \u2265 {IRR_DAYTIME_MIN} {UNITS['IRRADIATION']}")
    ax.set_xticks(x)
    ax.set_xticklabels([pd.Timestamp(d).strftime("%d %b") for d in by_date.index], rotation=60, ha="right")
    ax.set_xlabel("Date")
    ax.set_ylabel("Number of records (all inverters)")
    ax.set_title("Zero AC power with positive irradiance \u2013 distribution over time")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def build_markdown(q, A, B, C, hold_note) -> str:
    L = []
    L.append("# Stage 3 \u2013 Anomaly Detection: generated results\n")
    L.append("_Generated by `src/anomaly_detection.py`. Every number below was computed from the "
             "dataset on the machine that ran the script. Flagged records are **unusual "
             "observations**, not confirmed equipment faults._\n")
    L.append("## Data used\n")
    L.append(f"- Generation rows: {q['generation_rows']:,}; weather rows: {q['weather_rows']:,}; "
             f"merged rows: {q['merged_rows']:,}")
    L.append(f"- Removed: {q['duplicate_rows_removed']:,} duplicates, {q['rows_removed_missing']:,} with missing "
             f"values, {q['rows_removed_negative']:,} with negative power/irradiance")
    L.append(f"- Records analysed: **{q['final_rows']:,}** from {q['n_inverters']} inverters, "
             f"{q['date_min']} to {q['date_max']}")
    L.append(f"- Records with AC power more than 5 % above DC power (measurement inconsistency, kept): "
             f"{q['rows_ac_above_dc_by_5pct']:,}")
    L.append(f"- Maximum IRRADIATION value in the data: {q['max_irradiation']:.3f} "
             f"(check that the unit assumption kW/m\u00b2 is correct)\n")

    L.append("## A. Zero AC power with positive irradiance\n")
    L.append("| Quantity | Value |\n|---|---|")
    L.append(f"| Zero AC power records | {A['zero_ac_records']:,} ({A['pct_zero_of_all']:.2f} % of all records) |")
    L.append(f"| Zero AC power and IRRADIATION > 0 | {A['zero_ac_and_positive_irr']:,} |")
    L.append(f"| \u2026 as % of zero-power records | {A['pct_of_zero_ac_records']:.2f} % |")
    L.append(f"| \u2026 as % of all records | {A['pct_of_all_records']:.2f} % |")
    L.append(f"| \u2026 as % of records with IRRADIATION > 0 | {A['pct_of_positive_irr_records']:.2f} % |")
    L.append(f"| Zero AC power and IRRADIATION \u2265 {A['strict_threshold']} | {A['zero_ac_and_irr_ge_strict']:,} "
             f"({A['pct_of_daytime_records_strict']:.2f} % of daytime records) |")
    L.append(f"| Of the IRRADIATION > 0 group: DC power > 0 / DC power = 0 | "
             f"{A['with_dc_positive']:,} / {A['with_dc_zero']:,} |")
    s = A["scope_all_positive_irr"]
    L.append(f"| Scope (IRRADIATION > 0): isolated / partial / plant-wide | "
             f"{s['isolated']:,} / {s['partial']:,} / {s['plant_wide']:,} |")
    s = A["scope_strict"]
    L.append(f"| Scope (IRRADIATION \u2265 {A['strict_threshold']}): isolated / partial / plant-wide | "
             f"{s['isolated']:,} / {s['partial']:,} / {s['plant_wide']:,} |\n")
    L.append("Threshold sensitivity:\n")
    L.append("| Irradiance threshold | Records with irradiance | Zero AC records | % |\n|---|---|---|---|")
    for r in A["sensitivity"]:
        t = "> 0" if r["irradiance_threshold"] <= 0 else f"\u2265 {r['irradiance_threshold']}"
        L.append(f"| {t} | {r['records_with_irradiance']:,} | {r['zero_ac_records']:,} | "
                 f"{r['pct_of_records_with_irradiance']:.2f} |")

    L.append("\n## B. Sudden AC power drops under comparable irradiance\n")
    L.append(f"- Sampling step: {B['sampling_step_minutes']:.0f} min; drop \u2265 {B['drop_fraction']:.0%} of the "
             f"previous AC value; irradiance change \u2264 {B['irradiance_stable_rel']:.0%}; irradiance "
             f"\u2265 {IRR_DAYTIME_MIN} at both timestamps")
    L.append(f"- Drops flagged: **{B['drops']:,}** ({B['pct_of_daytime_records']:.3f} % of "
             f"{B['daytime_records']:,} daytime records)")
    L.append(f"- Of which drops to exactly zero: {B['drops_to_zero']:,}; overlapping with analysis A (strict): "
             f"{B['overlap_with_zero_power_strict']:,}")
    L.append(f"- Median relative drop of flagged records: {B['median_relative_drop']:.1%}")
    s = B["scope"]
    L.append(f"- Scope: isolated {s['isolated']:,} / partial {s['partial']:,} / plant-wide {s['plant_wide']:,}\n")
    L.append("| Drop threshold | Flagged records | % of daytime records |\n|---|---|---|")
    for r in B["sensitivity"]:
        L.append(f"| \u2265 {r['drop_fraction']:.0%} | {r['records']:,} | {r['pct_of_daytime_records']:.3f} |")

    L.append("\n## C. Isolation Forest\n")
    L.append(f"- Features: {', '.join(C['features'])}")
    L.append(f"- Fitted on {C['daytime_records_modelled']:,} daytime records (IRRADIATION \u2265 {IRR_DAYTIME_MIN}); "
             f"{C['excluded_night_records']:,} night/dawn/dusk records excluded")
    L.append(f"- n_estimators = {C['n_estimators']}, random_state = {C['random_state']}, "
             f"contamination = {C['contamination']} (assumption, see README)")
    L.append(f"- Flagged: **{C['flagged']:,}** ({C['pct_of_daytime_records']:.2f} % of daytime records, "
             f"{C['pct_of_all_records']:.2f} % of all records)")
    ch = C["characterisation"]
    L.append(f"- Flagged records with zero AC power: {ch['flagged_zero_ac']:,}; non-zero but AC/irradiance "
             f"below 50 % of the daytime median: {ch['flagged_low_yield_nonzero']:,}; other: {ch['flagged_other']:,}")
    L.append(f"- Flagged records at irradiance above the 95th percentile (tail of the distribution, "
             f"not necessarily abnormal): {ch['flagged_irr_above_p95']:,}")
    L.append(f"- Flagged by Isolation Forest and by a rule-based detector (A strict or B): {ch['overlap_with_rule_based']:,}")
    if hold_note:
        L.append(f"- Chronological stability check: {hold_note}")
    L.append("\n| Contamination | Flagged | Jaccard overlap with main run | % of rule-based flags also flagged |"
             "\n|---|---|---|---|")
    for r in C["sensitivity"]:
        L.append(f"| {r['contamination']} | {r['flagged']:,} | {r['jaccard_with_main']:.2f} | "
                 f"{r['pct_of_rule_based_flags_also_flagged']:.1f} |")
    L.append("\nNote: with Isolation Forest the number flagged is set by the contamination value by "
             "construction, so the count itself is not evidence that anomalies exist.\n")
    return "\n".join(L)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args():
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Stage 3 - PV operational anomaly detection")
    p.add_argument("--data-dir", type=Path, default=root / "data")
    p.add_argument("--generation", default="Plant_1_Generation_Data.csv")
    p.add_argument("--weather", default="Plant_1_Weather_Sensor_Data.csv")
    p.add_argument("--fig-dir", type=Path, default=root / "figures" / "anomaly_detection")
    p.add_argument("--results-dir", type=Path, default=root / "results" / "anomaly_detection")
    p.add_argument("--contamination", type=float, default=CONTAMINATION)
    return p.parse_args()


def main():
    args = parse_args()
    _style()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    df, quality, label_map = load_data(args.data_dir / args.generation,
                                       args.data_dir / args.weather)
    print(f"Loaded {quality['final_rows']:,} valid records "
          f"({quality['n_inverters']} inverters, {quality['date_min']} -> {quality['date_max']})")

    # Sampling step = most common gap between consecutive records of an inverter.
    step = df.groupby("INVERTER")["DATE_TIME"].diff().dropna().mode().iloc[0]
    ac_p99 = float(df["AC_POWER"].quantile(0.99))

    # A
    f_zero_pos = flag_zero_power(df, 0.0)
    f_zero_strict = flag_zero_power(df, IRR_DAYTIME_MIN)
    A = analyse_zero_power(df, f_zero_pos, f_zero_strict)
    # B
    B, f_drop = analyse_power_drops(df, step, ac_p99, f_zero_strict)
    # C (rule-based flags are used only for post-hoc comparison, never as model input)
    C, f_if, _score = analyse_iforest(df, args.contamination, f_zero_strict | f_drop)

    flags = {"zero_pos": f_zero_pos, "zero_strict": f_zero_strict,
             "drop": f_drop, "iforest": f_if}
    by_hour, by_inv, by_date = build_tables(df, flags, label_map)

    # D - figures (new sub-folder only; existing Stage 1/2 figures are never touched)
    fd = args.fig_dir
    fig_normal_vs_anomalous(df, flags, fd / "01_normal_vs_anomalous.png")
    inv, zoom_day = fig_timeseries(df, flags, fd / "02_ac_power_timeseries_anomalies.png")
    fig_by_hour(by_hour, {
        "zero_pos": ("Zero AC power, irradiance > 0 \u2013 by hour", "zero"),
        "zero_strict": (f"Zero AC power, irradiance \u2265 {IRR_DAYTIME_MIN} \u2013 by hour", "zero"),
        "drop": ("Sudden power drop \u2013 by hour", "drop"),
        "iforest": ("Isolation Forest anomalies \u2013 by hour", "iforest"),
    }, fd / "03_anomalies_by_hour.png")
    fig_by_inverter(by_inv, {
        "zero_strict": (f"Zero AC, irradiance \u2265 {IRR_DAYTIME_MIN}", "zero"),
        "drop": ("Sudden power drop", "drop"),
        "iforest": ("Isolation Forest", "iforest"),
    }, fd / "04_anomalies_by_inverter.png")
    n = len(df)
    fig_counts([
        ("Zero AC, irradiance > 0", int(f_zero_pos.sum()), pct(f_zero_pos.sum(), n), COLORS["zero"]),
        (f"Zero AC, irradiance \u2265 {IRR_DAYTIME_MIN}", int(f_zero_strict.sum()), pct(f_zero_strict.sum(), n), COLORS["zero"]),
        ("Sudden power drop", int(f_drop.sum()), pct(f_drop.sum(), n), COLORS["drop"]),
        ("Isolation Forest", int(f_if.sum()), pct(f_if.sum(), n), COLORS["iforest"]),
    ], fd / "05_anomaly_counts_and_percentages.png")
    fig_by_date(by_date, fd / "06_zero_power_by_date.png")

    # Tables and summary
    rd = args.results_dir
    by_hour.to_csv(rd / "anomalies_by_hour.csv")
    by_inv.to_csv(rd / "anomalies_by_inverter.csv")
    by_date.to_csv(rd / "anomalies_by_date.csv")
    hc = C["chronological_check"]
    hold_note = ""
    if "test_flag_pct" in hc:
        hold_note = (f"model fitted on days before {hc['cutoff_date']} flags {hc['train_flag_pct']:.2f} % "
                     f"of its training records and {hc['test_flag_pct']:.2f} % of the later days "
                     f"(expected about {args.contamination * 100:.2f} % if behaviour were unchanged)")
    summary = {"data_quality": quality, "A_zero_power": A, "B_power_drop": B,
               "C_isolation_forest": C,
               "figure_inverter_shown": inv, "figure_zoom_start": str(zoom_day.date())}
    (rd / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    md = build_markdown(quality, A, B, C, hold_note)
    (rd / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nFigures: {fd}\nTables:  {rd}")


if __name__ == "__main__":
    main()

