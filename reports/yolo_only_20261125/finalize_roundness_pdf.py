"""Replace LibreOffice's empty first page with a concise roundness report cover."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/berry_roundness_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
PDF = HERE / "YOLO_Roundness_Comparison_20261125.pdf"


def main():
    first = subprocess.check_output(["pdftotext", "-f", "1", "-l", "1", str(PDF), "-"])
    if first.strip():
        print("First page already contains text.")
        return
    path = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    font_manager.fontManager.addfont(path)
    plt.rcParams["font.family"] = ["DejaVu Sans", font_manager.FontProperties(fname=path).get_name()]
    with tempfile.TemporaryDirectory(prefix="berry_roundness_pdf_") as temp:
        folder = Path(temp)
        cover = folder / "cover.pdf"
        fig = plt.figure(figsize=(8.5, 11), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        ax.add_patch(plt.Rectangle((.08, .80), .02, .12, color="#a23b38", transform=ax.transAxes))
        ax.text(.13, .88, "YOLO 模型中的株冠圆度", fontsize=24, weight="bold", color="#173b5e", transform=ax.transAxes)
        ax.text(.13, .82, "同样本、同模型的产量预测增量检验", fontsize=15, color="#41617a", transform=ax.transAxes)
        ax.plot([.13, .87], [.75, .75], color="#adbcc7", transform=ax.transAxes)
        ax.text(.13, .68, "独立研究报告  ·  2026 年 11 月 25 日", fontsize=12, transform=ax.transAxes)
        ax.text(.13, .60, "最终决定", fontsize=16, weight="bold", color="#173b5e", transform=ax.transAxes)
        ax.text(.13, .53, "保持 YOLO 四阶段计数，不加入株冠圆度。", fontsize=17, weight="bold", color="#a23b38", transform=ax.transAxes)
        ax.text(.13, .42, "7 天和 14 天训练季验证均未选中圆度。", fontsize=12, transform=ax.transAxes)
        ax.text(.13, .37, "跨季小幅改善的区间跨零；季内更新略差。", fontsize=12, transform=ax.transAxes)
        ax.text(.13, .22, "株冠掩膜圆度 ≠ 果实形状。", fontsize=12, color="#40586b", transform=ax.transAxes)
        ax.text(.13, .11, "BerryYield  ·  完整逐样本对照与审计见随附数据目录", fontsize=10, color="#667986", transform=ax.transAxes)
        fig.savefig(cover, format="pdf"); plt.close(fig)
        info = subprocess.check_output(["pdfinfo", str(PDF)], text=True)
        count = int(next(line.split(":", 1)[1].strip() for line in info.splitlines() if line.startswith("Pages:")))
        subprocess.run(["pdfseparate", "-f", "2", "-l", str(count), str(PDF), str(folder / "body-%d.pdf")], check=True)
        assembled = folder / "assembled.pdf"
        subprocess.run(["pdfunite", str(cover), *[str(folder / f"body-{i}.pdf") for i in range(2, count+1)], str(assembled)], check=True)
        PDF.write_bytes(assembled.read_bytes())
    print(PDF)


if __name__ == "__main__":
    main()
