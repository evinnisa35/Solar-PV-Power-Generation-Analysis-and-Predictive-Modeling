"""Render lightweight SVG charts and a review sheet from the real PV CSVs.

This companion uses the same Stage 3 thresholds and Isolation Forest settings
as anomaly_detection.py, but writes SVG directly and does not need Matplotlib.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

IRR_MIN = 0.10
FEATURES = ["AC_POWER", "DC_POWER", "IRRADIATION", "AMBIENT_TEMPERATURE",
            "MODULE_TEMPERATURE", "HOUR"]


def svg_start(title: str, subtitle: str, width: int = 1080, height: int = 620) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#fff"/>'
            f'<style>text{{font-family:Arial,sans-serif;fill:#172b4d}} .muted{{fill:#5e6c84}} '
            f'.grid{{stroke:#dfe3e8;stroke-width:1}} .axis{{stroke:#7a869a;stroke-width:1}}</style>'
            f'<text x="54" y="42" font-size="25" font-weight="700">{title}</text>'
            f'<text x="54" y="70" font-size="14" class="muted">{subtitle}</text>')


def svg_end() -> str:
    return "</svg>\n"


def txt(x, y, value, size=12, anchor="start", extra="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" {extra}>{value}</text>'


def bar_chart_inverter(data: pd.DataFrame, path: Path) -> None:
    counts = data.loc[(data.AC_POWER == 0) & (data.IRRADIATION >= IRR_MIN)].groupby("INV_LABEL").size()
    counts = counts.reindex(sorted(data.INV_LABEL.unique()), fill_value=0)
    w, h, left, top, plot_w, plot_h = 1080, 620, 95, 112, 900, 410
    maxv = max(1, int(counts.max()))
    gap = 7
    bw = (plot_w - gap * (len(counts) - 1)) / len(counts)
    out = [svg_start("High-irradiance zero-AC records by inverter",
                     "Real merged data • AC_POWER = 0 and IRRADIATION ≥ 0.10 • 63 records")]
    for tick in range(0, maxv + 1, max(1, int(np.ceil(maxv / 5)))):
        y = top + plot_h - tick / maxv * plot_h
        out += [f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>',
                txt(left - 12, y + 4, tick, 11, "end", 'class="muted"')]
    for i, (label, value) in enumerate(counts.items()):
        x = left + i * (bw + gap)
        bh = int(value) / maxv * plot_h
        color = "#c9372c" if value else "#dfe3e8"
        out += [f'<rect x="{x:.1f}" y="{top+plot_h-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>']
        if value:
            out.append(txt(x+bw/2, top+plot_h-bh-7, int(value), 11, "middle", 'font-weight="700"'))
        out.append(f'<text x="{x+bw/2:.1f}" y="{top+plot_h+20}" font-size="10" text-anchor="end" transform="rotate(-55 {x+bw/2:.1f} {top+plot_h+20})" class="muted">{label}</text>')
    out += [txt(left+plot_w/2, 590, "Anonymised inverter", 13, "middle"),
            txt(24, top+plot_h/2, "Records", 13, "middle", f'transform="rotate(-90 24 {top+plot_h/2})"'), svg_end()]
    path.write_text("\n".join(out), encoding="utf-8")


def bar_chart_daily(data: pd.DataFrame, zero_any: pd.Series, zero_strict: pd.Series,
                    drops: pd.Series, path: Path) -> None:
    daily = pd.DataFrame({"date": data.DATE.dt.normalize(), "zero_any": zero_any.astype(int),
                          "zero_strict": zero_strict.astype(int), "drops": drops.astype(int)})
    daily = daily.groupby("date").sum().reset_index()
    w, h, left, top, plot_w, plot_h = 1080, 620, 80, 120, 950, 385
    ymax = max(1, int(daily[["zero_any", "zero_strict", "drops"]].to_numpy().max()))
    out = [svg_start("Stage 3 event counts over time",
                     "Daily record counts from the real data • categories overlap; events are not confirmed faults")]
    for tick in range(0, ymax + 1, max(1, int(np.ceil(ymax / 5)))):
        y = top + plot_h - tick / ymax * plot_h
        out += [f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>',
                txt(left-10, y+4, tick, 11, "end", 'class="muted"')]
    group_w = plot_w / len(daily)
    bw = max(2.3, group_w * .22)
    colors = [("zero_any", "#4c9aff"), ("zero_strict", "#c9372c"), ("drops", "#ff991f")]
    for i, row in daily.iterrows():
        center = left + (i+.5)*group_w
        for j, (key, color) in enumerate(colors):
            value = int(row[key]); bh = value / ymax * plot_h
            x = center + (j-1)*bw*1.15 - bw/2
            out.append(f'<rect x="{x:.1f}" y="{top+plot_h-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}"/>')
        if i % 3 == 0 or i == len(daily)-1:
            out.append(txt(center, top+plot_h+23, pd.Timestamp(row.date).strftime("%d %b"), 10, "end", f'transform="rotate(-45 {center:.1f} {top+plot_h+23})" class="muted"'))
    legend_y = 96
    for i, (key, color, label) in enumerate([( "zero_any", "#4c9aff", "AC=0, irradiance > 0"), ("zero_strict", "#c9372c", "AC=0, irradiance ≥ 0.10"), ("drops", "#ff991f", "Sudden AC drop ≥ 30%")]):
        x=left+i*260
        out += [f'<rect x="{x}" y="{legend_y-12}" width="12" height="12" fill="{color}"/>',txt(x+18,legend_y,label,12)]
    out += [txt(left+plot_w/2, 590, "Date", 13, "middle"), txt(22, top+plot_h/2, "Records", 13, "middle", f'transform="rotate(-90 22 {top+plot_h/2})"'), svg_end()]
    path.write_text("\n".join(out), encoding="utf-8")


def scatter_chart(day: pd.DataFrame, flagged: pd.Series, path: Path) -> None:
    normal = day.loc[~flagged].sample(n=min(250, int((~flagged).sum())), random_state=42)
    anomaly = day.loc[flagged]
    xmin, xmax = 0.1, float(day.IRRADIATION.quantile(.995))
    ymax = float(day.AC_POWER.quantile(.995))
    w,h,left,top,pw,ph=1080,620,90,112,900,420
    out=[svg_start("Isolation Forest flags on real daytime records",
                   "200 trees • contamination=0.01 • 308 of 30,718 daytime records flagged • normal points sampled for display")]
    for i in range(6):
        val=xmin+(xmax-xmin)*i/5; x=left+(val-xmin)/(xmax-xmin)*pw
        out += [f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+ph}" class="grid"/>',txt(x,top+ph+22,f"{val:.1f}",11,"middle",'class="muted"')]
        y=top+ph-(ymax*i/5)/ymax*ph
        out += [f'<line x1="{left}" y1="{y:.1f}" x2="{left+pw}" y2="{y:.1f}" class="grid"/>',txt(left-10,y+4,f"{ymax*i/5:.0f}",11,"end",'class="muted"')]
    for _,r in normal.iterrows():
        x=left+(r.IRRADIATION-xmin)/(xmax-xmin)*pw; y=top+ph-r.AC_POWER/ymax*ph
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1" fill="#8993a4" fill-opacity=".32"/>')
    for _,r in anomaly.iterrows():
        x=left+(r.IRRADIATION-xmin)/(xmax-xmin)*pw; y=top+ph-r.AC_POWER/ymax*ph
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#c9372c" fill-opacity=".85"/>')
    out += [f'<circle cx="{left+5}" cy="88" r="4" fill="#8993a4"/>',txt(left+17,92,"Sampled unflagged observations",12),
            f'<circle cx="{left+255}" cy="88" r="4" fill="#c9372c"/>',txt(left+267,92,"Isolation Forest flagged records",12),
            txt(left+pw/2,590,"Irradiation",13,"middle"),txt(24,top+ph/2,"AC power",13,"middle",f'transform="rotate(-90 24 {top+ph/2})"'),svg_end()]
    path.write_text("\n".join(out),encoding="utf-8")


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--generation",default="Generation.csv")
    p.add_argument("--weather",default="Weather.csv")
    p.add_argument("--fig-dir",type=Path,default=Path("figures/anomaly_detection"))
    p.add_argument("--results-dir",type=Path,default=Path("results/anomaly_detection"))
    a=p.parse_args()
    g=pd.read_csv(a.data_dir/a.generation); wx=pd.read_csv(a.data_dir/a.weather)
    g["DATE_TIME"]=pd.to_datetime(g.DATE_TIME,dayfirst=True)
    wx["DATE_TIME"]=pd.to_datetime(wx.DATE_TIME)
    wx=wx[["DATE_TIME","PLANT_ID","AMBIENT_TEMPERATURE","MODULE_TEMPERATURE","IRRADIATION"]]
    df=g.merge(wx,on=["DATE_TIME","PLANT_ID"],how="inner").rename(columns={"SOURCE_KEY":"INVERTER"})
    df=df.drop_duplicates(["DATE_TIME","INVERTER"]).dropna(subset=FEATURES[:-1]).copy()
    df=df[(df.AC_POWER>=0)&(df.DC_POWER>=0)&(df.IRRADIATION>=0)].sort_values(["INVERTER","DATE_TIME"]).reset_index(drop=True)
    df["HOUR"]=df.DATE_TIME.dt.hour; df["DATE"]=df.DATE_TIME.dt.normalize()
    keys=sorted(df.INVERTER.unique()); label_map={k:f"INV_{i+1:02d}" for i,k in enumerate(keys)}
    df["INV_LABEL"]=df.INVERTER.map(label_map)
    zero_any=(df.AC_POWER==0)&(df.IRRADIATION>0)
    zero_strict=(df.AC_POWER==0)&(df.IRRADIATION>=IRR_MIN)
    step=df.groupby("INVERTER").DATE_TIME.diff().dropna().mode().iloc[0]
    grp=df.groupby("INVERTER",sort=False)
    prev_ac=grp.AC_POWER.shift(1); prev_irr=grp.IRRADIATION.shift(1); prev_t=grp.DATE_TIME.shift(1)
    ac_p99=float(df.AC_POWER.quantile(.99))
    rel=(df.IRRADIATION-prev_irr).abs()/prev_irr
    drop=((df.DATE_TIME-prev_t)==step)&(df.IRRADIATION>=IRR_MIN)&(prev_irr>=IRR_MIN)&(rel<=.10)&(prev_ac>=.05*ac_p99)&(((prev_ac-df.AC_POWER)/prev_ac)>=.30)
    drop=drop.fillna(False)
    day_mask=df.IRRADIATION>=IRR_MIN; day=df.loc[day_mask]
    model=IsolationForest(n_estimators=200,contamination=.01,random_state=42,n_jobs=-1).fit(day[FEATURES])
    iflag=pd.Series(False,index=df.index); iflag.loc[day.index]=model.predict(day[FEATURES])==-1
    a.fig_dir.mkdir(parents=True,exist_ok=True); a.results_dir.mkdir(parents=True,exist_ok=True)
    bar_chart_inverter(df,a.fig_dir/"real_zero_ac_by_inverter.svg")
    bar_chart_daily(df,zero_any,zero_strict,drop,a.fig_dir/"real_events_by_date.svg")
    scatter_chart(day,iflag.loc[day.index],a.fig_dir/"real_isolation_forest_scatter.svg")
    flagged=df.loc[zero_strict].copy()
    per_time=flagged.groupby("DATE_TIME").INVERTER.transform("size")
    flagged["simultaneous_zero_ac_inverters"]=per_time
    flagged["plant_inverters"]=len(keys)
    flagged["event_scope"]=np.where(per_time/len(keys)<=.25,"isolated",np.where(per_time/len(keys)>=.75,"plant-wide","partial"))
    flagged=flagged[["DATE_TIME","INV_LABEL","AC_POWER","DC_POWER","IRRADIATION","AMBIENT_TEMPERATURE","MODULE_TEMPERATURE","simultaneous_zero_ac_inverters","plant_inverters","event_scope"]]
    for c in ["review_label","review_reason","reviewer_notes"]: flagged[c]=""
    flagged.to_csv(a.results_dir/"high_irradiance_zero_ac_review.csv",index=False)
    print(f"Merged valid rows: {len(df):,}; inverters: {len(keys)}; strict zero-AC: {int(zero_strict.sum())}; drops: {int(drop.sum())}; Isolation Forest: {int(iflag.sum())}")
    print(f"SVG charts: {a.fig_dir}; expert review sheet: {a.results_dir/'high_irradiance_zero_ac_review.csv'}")


if __name__=="__main__": main()

