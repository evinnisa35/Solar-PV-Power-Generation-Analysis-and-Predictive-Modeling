"""
SYNTHETIC DEMO DATA - NOT REAL MEASUREMENTS
===========================================
Creates small fake files with the same column layout as the Kaggle
"Solar Power Generation Data" files so that src/anomaly_detection.py can be
smoke-tested without the real dataset.

Results obtained from these files say NOTHING about real PV behaviour.
Output goes to data_synthetic_demo/ (never to data/).

    python src/make_synthetic_demo_data.py
    python src/anomaly_detection.py --data-dir data_synthetic_demo \
        --generation SYNTHETIC_generation.csv --weather SYNTHETIC_weather.csv \
        --fig-dir /tmp/demo_figs --results-dir /tmp/demo_results
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
out = Path(__file__).resolve().parent.parent / "data_synthetic_demo"
out.mkdir(exist_ok=True)

times = pd.date_range("2020-05-15", periods=10 * 96, freq="15min")
hour = np.asarray(times.hour + times.minute / 60, dtype=float)
sun = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
cloud = np.clip(1 - np.repeat(rng.uniform(0, 0.4, 10), 96) * rng.random(len(times)), 0.3, 1)
irr = 1.0 * sun * cloud
amb = 25 + 8 * sun + rng.normal(0, 0.5, len(times))
mod = amb + 22 * irr + rng.normal(0, 0.5, len(times))

weather = pd.DataFrame({"DATE_TIME": times.strftime("%Y-%m-%d %H:%M:%S"), "PLANT_ID": 1000001,
                        "SOURCE_KEY": "SYNTHETIC_SENSOR", "AMBIENT_TEMPERATURE": amb,
                        "MODULE_TEMPERATURE": mod, "IRRADIATION": irr})

rows = []
for i in range(8):
    dc = 1300 * irr * (1 + rng.normal(0, 0.01, len(times)))
    ac = dc * 0.98
    ac[irr < 0.02] = 0.0
    dc[irr < 0.02] = 0.0
    idx = rng.choice(np.where(irr > 0.3)[0], 6, replace=False)
    ac[idx] = 0.0                                  # injected: zero AC, positive irradiance
    idx2 = rng.choice(np.where(irr > 0.3)[0], 6, replace=False)
    ac[idx2] *= 0.4                                # injected: sudden drops
    rows.append(pd.DataFrame({"DATE_TIME": times.strftime("%d-%m-%Y %H:%M"), "PLANT_ID": 1000001,
                              "SOURCE_KEY": f"SYNTHETIC_INV_{i:02d}", "DC_POWER": dc, "AC_POWER": ac,
                              "DAILY_YIELD": 0.0, "TOTAL_YIELD": 0.0}))
pd.concat(rows).to_csv(out / "SYNTHETIC_generation.csv", index=False)
weather.to_csv(out / "SYNTHETIC_weather.csv", index=False)
print(f"Synthetic demo files written to {out}")

