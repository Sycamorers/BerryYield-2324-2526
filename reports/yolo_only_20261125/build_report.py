"""Render the English YOLO report and its figures from audited results."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/berry_yolo_report_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import markdown
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ART = BASE / "artifacts"
STEM = "YOLO_Only_Yield_Study_20261125"


def plots():
    yields = pd.read_csv(ART / "yield_audit.csv", dtype={"season": str})
    metrics = pd.read_csv(ART / "metrics.csv")
    dates = pd.read_csv(ART / "date_errors.csv")

    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    for season, label, color in (("2324", "2023–24 (×0.5)", "#325f96"),
                                 ("2526", "2025–26", "#c76b36")):
        values = yields[yields.season.eq(season)].yield_g_10plants.dropna()
        ax.hist(values, bins=np.arange(0, 650, 25), alpha=.55, label=label, color=color)
    ax.set(xlabel="Yield (g per 10 plants per harvest)", ylabel="Observations",
           title="Observed harvest yield")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ART / "fig1_yield_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1, 3.7))
    horizons = [7, 14, 21]
    for j, (name, color) in enumerate((("Train median", "#a1a8ae"),
                                       ("Ridge history", "#325f96"),
                                       ("ExtraTrees current", "#c76b36"))):
        values = [metrics[(metrics.scenario == "transfer_2324_to_2526") &
                          (metrics.horizon_days == h) & (metrics.model == name)
                         ].iloc[0].MAE_g_10plants for h in horizons]
        ax.bar(np.arange(3) + (j-1)*.23, values, .23, label=name, color=color)
    ax.set_xticks(range(3), ["7 days", "14 days", "21 days"])
    ax.set(ylabel="MAE (g per 10 plants per harvest)",
           title="Held out season: fixed candidate methods")
    ax.legend(ncol=3, frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ART / "fig2_cross_season_mae.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.5))
    for ax, horizon in zip(axes, horizons):
        part = dates[dates.horizon_days.eq(horizon)].sort_values("target_date")
        x = np.arange(len(part))
        ax.plot(x, part.observed_mean_g_10plants, marker="o", label="Observed mean", color="#1d3855")
        ax.plot(x, part.predicted_mean_g_10plants, marker="s", label="Predicted mean", color="#c76b36")
        ax.set_xticks(x, pd.to_datetime(part.target_date).dt.strftime("%m-%d"), rotation=30)
        ax.set_ylabel("g per 10 plants")
        ax.set_title(f"{horizon} days: {part.model.iloc[0]}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncol=2)
    fig.suptitle("Held out predictions by target harvest date", fontsize=12)
    fig.tight_layout()
    fig.savefig(ART / "fig3_date_means.png", dpi=180)
    plt.close(fig)


def main():
    plots()
    source = BASE / f"{STEM}.md"
    body = markdown.markdown(source.read_text(encoding="utf-8"), extensions=["tables"])
    css = """body{font-family:Arial,Helvetica,sans-serif;color:#24303a;font-size:10pt;line-height:1.48;margin:18mm;}
    h1{font-size:20pt;color:#173b5e;}h2{font-size:14pt;color:#173b5e;border-bottom:1px solid #a9bbca;margin-top:20pt;}
    h3{font-size:11.5pt;color:#245177;}p{margin:6pt 0 9pt;}table{border-collapse:collapse;width:100%;font-size:8pt;margin:10pt 0 14pt;}
    th,td{border:1px solid #afbdc8;padding:4pt;}th{background:#e2ecf3;}tr:nth-child(even){background:#f6f8fa;}
    img{max-width:95%;height:auto;}"""
    page = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>YOLO Yield Study</title><style>{css}</style></head><body>{body}</body></html>'
    (BASE / f"{STEM}.html").write_text(page, encoding="utf-8")
    print(source)


if __name__ == "__main__":
    main()
