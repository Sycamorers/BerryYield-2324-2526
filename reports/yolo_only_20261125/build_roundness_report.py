"""Render the English matched roundness ablation report."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/berry_roundness_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import markdown
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEM = "YOLO_Roundness_Comparison_20261125"
OUT = HERE / "roundness_comparison"


def plot_comparison():
    differences = pd.read_csv(OUT / "paired_mae.csv")
    cross = differences[differences.scenario.eq("transfer_2324_to_2526")]
    names = ((7, "RF history"), (14, "ExtraTrees current"), (21, "Ridge history"))
    rows = [cross[(cross.horizon_days == horizon) & (cross.model == name)].iloc[0]
            for horizon, name in names]
    fig, ax = plt.subplots(figsize=(7.3, 3.5))
    x = np.arange(3)
    ax.bar(x - .18, [r.MAE_yolo for r in rows], .36, label="YOLO", color="#245177")
    ax.bar(x + .18, [r.MAE_yolo_roundness for r in rows], .36,
           label="YOLO + roundness", color="#ce765d")
    ax.set_xticks(x, ["7 days", "14 days", "21 days*"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("MAE (g per 10 plants per harvest)")
    ax.set_title("Held out season: paired models")
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0, -.21, "*21 day Ridge history is exploratory; no development validation.",
            transform=ax.transAxes, fontsize=8, color="#4a5966")
    fig.tight_layout()
    fig.savefig(OUT / "paired_selected_mae.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    learned = cross[~cross.model.isin(["Train mean", "Train median"])]
    pivot = learned.pivot(index="model", columns="horizon_days",
                          values="delta_roundness_minus_yolo_g")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    image = ax.imshow(pivot.to_numpy(), cmap="RdBu_r", vmin=-12, vmax=12, aspect="auto")
    ax.set_xticks(range(3), ["7 days", "14 days", "21 days"])
    ax.set_yticks(range(len(pivot)), pivot.index, fontsize=8)
    ax.set_title("MAE change after adding canopy roundness (negative = better)")
    for i in range(len(pivot)):
        for j in range(3):
            ax.text(j, i, f"{pivot.iloc[i, j]:+.1f}", ha="center", va="center",
                    fontsize=8, color="white" if abs(pivot.iloc[i, j]) > 6 else "#142536")
    fig.colorbar(image, ax=ax, label="ΔMAE (g per 10 plants per harvest)",
                 fraction=.035, pad=.03)
    fig.tight_layout()
    fig.savefig(OUT / "all_models_delta_mae.png", dpi=180)
    plt.close(fig)


def main():
    plot_comparison()
    source = HERE / f"{STEM}.md"
    body = markdown.markdown(source.read_text(encoding="utf-8"), extensions=["tables"])
    css = """body{font-family:Arial,Helvetica,sans-serif;color:#24303a;font-size:10pt;line-height:1.48;margin:18mm;}
    h1{font-size:20pt;color:#173b5e;}h2{font-size:14pt;color:#173b5e;border-bottom:1px solid #a9bbca;margin-top:20pt;}
    h3{font-size:11.5pt;color:#245177;}p{margin:6pt 0 9pt;}table{border-collapse:collapse;width:100%;font-size:8pt;margin:10pt 0 14pt;}
    th,td{border:1px solid #afbdc8;padding:5pt;}th{background:#e2ecf3;}tr:nth-child(even){background:#f6f8fa;}
    img{max-width:95%;height:auto;}"""
    page = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Roundness Ablation</title><style>{css}</style></head><body>{body}</body></html>'
    (HERE / f"{STEM}.html").write_text(page, encoding="utf-8")
    print(source)


if __name__ == "__main__":
    main()
