"""Build the English Word report and slide deck from the saved evaluation."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as SlideColor
from pptx.util import Inches as SlideInches
from pptx.util import Pt as SlidePt

TITLE = "Strawberry yield forecasting from YOLO counts"
STEM = "BerryYield_YOLO_Yield_2026-12-01"
INK = "#183449"
TEAL = "#117A72"
MUTED = "#506375"
PAPER = "#F2F6F6"
UNIT = "g/m²"

AREA = ("The 2526 layout uses 1 m² as the area reference. The 2324 plots had twice the "
        "area and twice the planted plants (20 versus 10), so each 2324 harvest mass "
        "and YOLO stage count was divided by two. The 2526 values were used directly. "
        "All yield, prediction, and absolute error values use g/m² for a single harvest.")
SELECTION = ("For each horizon, configurations were ranked by mean MAE across 2526 "
             "walk-forward validation origins. Each fit used harvests completed before "
             "its forecast date. Validation labels were restricted to dates before "
             "February 9, 2026. The selected models were frozen before February 9 "
             "and scored on the February 9 and 16 scan dates.")
INTERPRETATION = ("Each horizon was evaluated on two late-season forecast dates, "
                  "so the results characterize late 2526. The final bundles refit the "
                  "selected specifications on all eligible labeled data for future use. "
                  "The evaluation scores come from the frozen bundles.")


def model_label(name):
    estimator, representation = name.split(" / ")
    features = {
        "current_immature": "current FL/G/W/P",
        "current_all": "current FL/G/W/P/R",
        "history": "three scans of FL/G/W/P/R",
        "phenology": "stage totals, mix, and changes",
    }
    return f"{estimator} + {features[representation]}"


def score_statement(metrics, key):
    better = metrics.loc[metrics[f"{key}_g_m2"] < metrics[f"baseline_{key}_g_m2"], "horizon_days"]
    if better.empty:
        return f"The training median had the lowest holdout {key.upper()} at all horizons."
    days = [str(h) for h in better]
    horizons = ", ".join(days[:-1]) + " and " + days[-1] if len(days) > 1 else days[0]
    return f"The YOLO models had lower holdout {key.upper()} at {horizons} days."


def chart(metrics, path):
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.9), sharey=True)
    for ax, key in zip(axes, ("mae", "rmse")):
        x = np.arange(len(metrics))
        model = ax.bar(x - .18, metrics[f"{key}_g_m2"], width=.34, color=TEAL, label="YOLO model")
        baseline = ax.bar(x + .18, metrics[f"baseline_{key}_g_m2"], width=.34, color="#ACB9C4",
                          label="Training median")
        for bars in (model, baseline):
            ax.bar_label(bars, fmt="%.1f", padding=3, color=INK, fontsize=9)
        ax.set_title(key.upper(), color=INK, loc="left", fontweight="bold")
        ax.set_xticks(x, [f"{h} days" for h in metrics["horizon_days"]])
        ax.set_ylim(0, max(metrics["baseline_rmse_g_m2"].max(), metrics["rmse_g_m2"].max()) * 1.12)
        ax.yaxis.grid(True, color="#E1E8EB")
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel(UNIT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.075, right=.985, top=.87, bottom=.25, wspace=.17)
    fig.savefig(path, dpi=210, facecolor="white")
    plt.close(fig)


def table(doc, headers, rows):
    grid = doc.add_table(rows=1, cols=len(headers))
    grid.style = "Light Shading Accent 1"
    for cell, label in zip(grid.rows[0].cells, headers):
        cell.text = label
    for row in rows:
        for cell, value in zip(grid.add_row().cells, row):
            cell.text = str(value)


def build_word(metrics, counts, samples, figure, out):
    doc = Document()
    section = doc.sections[0]
    section.top_margin, section.bottom_margin = Inches(.64), Inches(.62)
    section.left_margin = section.right_margin = Inches(.78)
    body = doc.styles["Normal"]
    body.font.name, body.font.size = "Calibri", Pt(11)
    body.font.color.rgb = RGBColor.from_string(INK[1:])
    body.paragraph_format.space_after = Pt(8)
    for name in ("Title", "Heading 1", "Heading 2"):
        doc.styles[name].font.color.rgb = RGBColor.from_string(TEAL[1:])
    section.footer.paragraphs[0].text = "BerryYield  |  2324 and 2526  |  December 2026"

    doc.add_heading(TITLE, 0)
    doc.add_paragraph("December 2, 2026 meeting  •  7-, 14-, and 21-day forecasts")
    doc.add_heading("Late-season performance", 1)
    doc.add_paragraph(score_statement(metrics, "mae") + " " + score_statement(metrics, "rmse"))
    table(doc, ("Lead", "Model MAE", "Median MAE", "Model RMSE", "Median RMSE", "Model R²"),
          [(f"{r.horizon_days} d", f"{r.mae_g_m2:.2f}", f"{r.baseline_mae_g_m2:.2f}",
            f"{r.rmse_g_m2:.2f}", f"{r.baseline_rmse_g_m2:.2f}", f"{r.r2:.3f}")
           for r in metrics.itertuples()])
    doc.add_paragraph(f"MAE and RMSE are in {UNIT}, with 80 plot–harvest pairs per lead.")
    doc.add_picture(str(figure), width=Inches(6.9))
    doc.add_paragraph(INTERPRETATION)

    doc.add_heading("Area conversion", 1)
    doc.add_paragraph(AREA)

    doc.add_page_break()
    doc.add_heading("Data and model selection", 0)
    doc.add_paragraph(
        "The inputs were detector counts for flowers (FL), green (G), white (W), pink (P), "
        "and red (R) fruit. The measured harvest weights supplied the labels. "
        "A forecast pairs a scan with the nearest later recorded harvest within two days "
        "of the requested lead. Recorded zero-yield harvests were retained."
    )
    valid_counts = counts[counts["qc"].eq("valid")].groupby("season").size()
    doc.add_paragraph(
        f"Quality checks retained {valid_counts.loc[2324]} 2324 and {valid_counts.loc[2526]} "
        "2526 plot-scans. Two incomplete 2324 count rows were removed. The February 23 "
        "2526 scan was excluded because the median was 47 tracked plants for a "
        "10-plant plot. Its measured harvest weights remained eligible."
    )
    sizes = samples.groupby(["season", "horizon_days"]).size()
    table(doc, ("Season", "Valid plot-scans", "7-day pairs", "14-day pairs", "21-day pairs"),
          [(s, valid_counts.loc[s], *(sizes.loc[s, h] for h in (7, 14, 21)))
           for s in (2324, 2526)])
    doc.add_heading("Selection and final training", 1)
    doc.add_paragraph(SELECTION)
    doc.add_paragraph(
        "The search compared ridge, log-target ridge, Tweedie, extra trees, and "
        "histogram boosting. Features were derived from current counts or up to three "
        "scans. The search evaluated full weight, quarter weight, and 2526-only training "
        "after two local harvest dates. Validation MAE below is the mean across origins."
    )
    table(doc, ("Lead", "Selected configuration", "2324 weight", f"Validation MAE ({UNIT})"),
          [(f"{r.horizon_days} d", model_label(r.candidate), f"{r.old_season_weight:g}",
            f"{r.validation_mae_g_m2:.2f}") for r in metrics.itertuples()])
    doc.save(out / f"{STEM}.docx")


def slide_text(slide, content, x, y, w, h, size=18, color=INK, bold=False):
    box = slide.shapes.add_textbox(*(SlideInches(v) for v in (x, y, w, h)))
    box.text_frame.word_wrap = True
    box.text_frame.margin_left = SlideInches(0)
    first, *remaining = content.split("\n")
    box.text_frame.paragraphs[0].text = first
    for line in remaining:
        box.text_frame.add_paragraph().text = line
    for paragraph in box.text_frame.paragraphs:
        paragraph.font.name = "Calibri"
        paragraph.font.size = SlidePt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = SlideColor.from_string(color[1:])
        paragraph.space_after = SlidePt(8)
    return box


def build_slides(metrics, figure, out):
    prs = Presentation()
    prs.slide_width, prs.slide_height = SlideInches(13.333), SlideInches(7.5)

    def slide(title, subtitle):
        page = prs.slides.add_slide(prs.slide_layouts[6])
        page.background.fill.solid()
        page.background.fill.fore_color.rgb = SlideColor.from_string(PAPER[1:])
        slide_text(page, subtitle, .75, .42, 11.8, .4, 15, TEAL, True)
        slide_text(page, title, .75, .92, 11.85, .8, 33, INK, True)
        return page

    page = slide("YOLO strawberry yield forecasts", "BERRYYIELD   /   DECEMBER 2, 2026")
    slide_text(page, "7-, 14-, and 21-day forecasts for one strawberry harvest",
               .75, 1.92, 11.8, .75, 23)
    slide_text(page, f"2324  ·  Divide YOLO counts and harvest weight by two\n"
               f"2526  ·  Use the 1 m² area reference\n"
               f"Output  ·  Grams per square metre ({UNIT})",
               .75, 3.03, 11.55, 2.4, 26, TEAL, True)

    page = slide("Three forecast leads, selected by date", "TRAINING AND VALIDATION")
    for i, row in enumerate(metrics.itertuples()):
        y = 2 + (1.05 * i)
        slide_text(page, f"{row.horizon_days} days", .75, y, 1.85, .55, 23, TEAL, True)
        slide_text(page, model_label(row.candidate), 2.7, y, 7.0, .55, 23)
        slide_text(page, f"2324 weight  {row.old_season_weight:g}", 9.85, y, 2.8, .55, 18, MUTED)
    slide_text(page, "Training used earlier completed harvests. Models were frozen before "
               "February 9 and tested on the February 9 and 16, 2026 scans.",
               .75, 5.68, 11.4, 1.05, 19)

    page = slide("Late-season forecast errors", "2526 HOLDOUT   /   80 PLOT–HARVEST PAIRS PER LEAD")
    page.shapes.add_picture(str(figure), SlideInches(.75), SlideInches(1.92), width=SlideInches(11.1))
    slide_text(page, score_statement(metrics, "mae") + "\n" + score_statement(metrics, "rmse"),
               .8, 5.9, 11.6, 1.25, 19)
    prs.save(out / f"{STEM}.pptx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(args.analysis / "metrics.csv")
    counts = pd.read_csv(args.analysis / "yolo_observations.csv")
    samples = pd.read_csv(args.analysis / "forecast_samples.csv")
    with tempfile.TemporaryDirectory(prefix="berry_yield_report_") as temporary:
        folder = Path(temporary)
        figure = folder / "holdout_errors.png"
        chart(metrics, figure)
        build_word(metrics, counts, samples, figure, args.out)
        build_slides(metrics, figure, args.out)
        subprocess.run(["libreoffice", f"-env:UserInstallation={(folder / 'lo').as_uri()}",
                        "--headless", "--convert-to", "pdf", "--outdir", str(args.out.resolve()),
                        str((args.out / f"{STEM}.docx").resolve())], check=True)
        if not (args.out / f"{STEM}.pdf").is_file():
            raise RuntimeError("LibreOffice did not write the report PDF")


if __name__ == "__main__":
    main()
