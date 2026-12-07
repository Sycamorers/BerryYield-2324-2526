"""Replace LibreOffice HTML export's blank first page with a report cover."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/berry_yolo_report_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

BASE = Path(__file__).resolve().parent
PDF = BASE / "YOLO_Only_Yield_Study_20261125.pdf"


def main():
    first = subprocess.check_output(["pdftotext", "-f", "1", "-l", "1", str(PDF), "-"])
    if first.strip():
        print("First page contains text; no replacement needed.")
        return
    font_path = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = ["DejaVu Sans", font_manager.FontProperties(fname=font_path).get_name()]
    metrics = pd.read_csv(BASE / "artifacts/metrics.csv")
    selected = pd.read_csv(BASE / "artifacts/selection.csv")
    lines = []
    for row in selected.itertuples(index=False):
        metric = metrics[(metrics.scenario == "transfer_2324_to_2526") &
                         (metrics.horizon_days == row.horizon_days) &
                         (metrics.model == row.selected_model)].iloc[0]
        lines.append((row.horizon_days, row.selected_model, metric.MAE_g_10plants))
    with tempfile.TemporaryDirectory(prefix="berry_yolo_pdf_") as temporary:
        folder = Path(temporary)
        cover = folder / "cover.pdf"
        fig = plt.figure(figsize=(8.5, 11), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        ax.add_patch(plt.Rectangle((.08, .78), .02, .13, color="#234d75", transform=ax.transAxes))
        ax.text(.13, .88, "YOLO 草莓产量预测研究", fontsize=24, weight="bold", color="#173b5e", transform=ax.transAxes)
        ax.text(.13, .82, "基于每 10 株统一口径的跨季收获产量预测", fontsize=14, color="#375f80", transform=ax.transAxes)
        ax.plot([.13, .87], [.75, .75], color="#a7bacb", linewidth=1.5, transform=ax.transAxes)
        ax.text(.13, .68, "独立研究报告  ·  2026 年 11 月 25 日", fontsize=12, color="#273c4c", transform=ax.transAxes)
        ax.text(.13, .63, "2023–24 年训练  ·  2025–26 年独立跨季测试", fontsize=11, color="#273c4c", transform=ax.transAxes)
        ax.text(.13, .54, "训练季预选模型的跨季 MAE", fontsize=14, weight="bold", color="#173b5e", transform=ax.transAxes)
        for i, (horizon, model, mae) in enumerate(lines):
            ax.text(.13, .48-i*.07, f"{horizon} 天   {mae:.1f} g/10 株   ·   {model}", fontsize=12, color="#273c4c", transform=ax.transAxes)
        ax.text(.13, .21, "目标：未来一次实测收获，不是全季累计产量。", fontsize=11, color="#273c4c", transform=ax.transAxes)
        ax.text(.13, .17, "2023–24 年产量与 YOLO 计数均除以二。", fontsize=11, color="#273c4c", transform=ax.transAxes)
        ax.text(.13, .10, "BerryYield  ·  可复现分析与完整审计见随附 artifacts 目录", fontsize=10, color="#637687", transform=ax.transAxes)
        fig.savefig(cover, format="pdf"); plt.close(fig)
        info = subprocess.check_output(["pdfinfo", str(PDF)], text=True)
        n_pages = int(next(line.split(":", 1)[1].strip() for line in info.splitlines() if line.startswith("Pages:")))
        subprocess.run(["pdfseparate", "-f", "2", "-l", str(n_pages), str(PDF), str(folder / "body-%d.pdf")], check=True)
        body = [folder / f"body-{i}.pdf" for i in range(2, n_pages+1)]
        assembled = folder / "assembled.pdf"
        subprocess.run(["pdfunite", str(cover), *map(str, body), str(assembled)], check=True)
        PDF.write_bytes(assembled.read_bytes())
    print(PDF)


if __name__ == "__main__":
    main()
