"""Build the fixed-validation report, workbook, and meeting deck."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from openpyxl.styles import Font, PatternFill

from .comparison_results import FixedResults, HORIZONS, OTHER_SPLITS, ROUNDNESS, YOLO
from .meeting_slides import build_slides

TITLE = "Canopy roundness and YOLO strawberry yield forecasting"
STEM = "BerryYield_Scientific_Report_2026-12-02"
UNIT = "g/m²"
INK = "#000000"
FEATURES = ["Flower", "Green", "White", "Pink", "Roundness"]


def fmt(value, digits=2):
    return "—" if pd.isna(value) else f"{value:,.{digits}f}"


def save_figure(fig, path):
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean_axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, labelsize=9)
    ax.set_axisbelow(True)


def plot_roundness(results, path):
    data = results.roundness_leads
    fig, ax = plt.subplots(figsize=(8.8, 2.75), layout="constrained")
    x = np.arange(len(data))
    for offset, var, hatch in ((-.18, YOLO, ""), (.18, ROUNDNESS, "///")):
        bars = ax.bar(x+offset, data[var], width=.32, facecolor="white", edgecolor=INK,
                      hatch=hatch, label=var)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8, color=INK)
    ax.set_xticks(x, [f"{lead} days" for lead in data["horizon_days"]])
    ax.set_ylabel(f"Validation MAE ({UNIT})")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", color="#dddddd")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    clean_axes(ax)
    save_figure(fig, path)


def plot_correlations(results, path):
    columns = [("pearson_r", "Pearson r"), ("within_harvest_date_pearson_r", "Within-harvest-date r")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1), sharey=True, layout="constrained")
    for i, (ax, (column, title)) in enumerate(zip(axes, columns)):
        p = results.validation_corr.pivot(index="feature", columns="horizon_days", values=column)
        p = p.reindex(index=FEATURES, columns=HORIZONS)
        chart = ax.imshow(np.abs(p.to_numpy()), cmap="Greys", vmin=0, vmax=.7, aspect="auto")
        ax.set_xticks(np.arange(len(HORIZONS)), [f"{h} days" for h in HORIZONS])
        ax.set_yticks(np.arange(len(FEATURES)), FEATURES)
        ax.tick_params(length=0, labelsize=9, labelleft=i == 0)
        for y, values in enumerate(p.to_numpy()):
            for x, value in enumerate(values):
                ax.text(x, y, f"{value:+.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(value) > .42 else INK)
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    fig.colorbar(chart, ax=axes, shrink=.8, label="Absolute correlation |r|")
    save_figure(fig, path)


def plot_models(results, path):
    scores = results.validation_by_lead
    models = [f"{m} ★" if m == results.winner else m for m in scores.index]
    y = np.arange(len(scores))
    fig, axes = plt.subplots(1, len(HORIZONS), sharey=True, figsize=(9.2, 5.0), layout="constrained")
    for ax, h in zip(axes, HORIZONS):
        a, b = scores[h][YOLO], scores[h][ROUNDNESS]
        ax.hlines(y, a, b, color="#999999", linewidth=.8)
        ax.scatter(a, y, marker="o", facecolors="white", edgecolors=INK, s=18, label=YOLO)
        ax.scatter(b, y, marker="D", color=INK, s=10, label=ROUNDNESS)
        ax.set_title(f"{h} days")
        ax.set_xlim(55, 115)
        ax.set_xticks([60, 75, 90, 105])
        ax.set_xlabel(f"MAE ({UNIT})")
        ax.grid(axis="x", color="#dddddd")
        clean_axes(ax)
    axes[0].set_yticks(y, models)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="outside lower center", ncol=2)
    save_figure(fig, path)


class Report:
    def __init__(self, template):
        self.doc = Document(template)
        body = self.doc.element.body
        for child in list(body)[5:]:
            if child.tag != qn("w:sectPr"):
                body.remove(child)
        references = set(body.xpath(".//@r:embed") + body.xpath(".//@r:id"))
        for rid, rel in list(self.doc.part.rels.items()):
            if rel.reltype.endswith(("/image", "/hyperlink", "/comments", "/commentsExtended")) and rid not in references:
                self.doc.part.drop_rel(rid)
        self.doc.core_properties.title = TITLE
        self.doc.core_properties.author = "Jing"
        self.doc.core_properties.subject = "Area-normalized strawberry yield forecasting"
        self.doc.core_properties.comments = ""
        self.doc.styles["Body Text"].font.name = "Times New Roman"
        self.doc.styles["Body Text"].font.size = Pt(10.5)
        self.doc.styles["Body Text"].paragraph_format.space_after = Pt(5)
        self.doc.styles["Heading 2"].paragraph_format.space_before = Pt(10)
        cover = self.doc.tables[0]
        for row, text in enumerate(("Real-time Automated Strawberry Yield Prediction System",
                                    "2023–24 and 2025–26 data, December 2026 reanalysis",
                                    "Jing", "December 2, 2026")):
            p = cover.cell(row, 1).paragraphs[0]
            if p.runs:
                p.runs[0].text = text
                for run in p.runs[1:]:
                    run.text = ""
            else:
                p.add_run(text)

    def page(self, title):
        self.doc.add_page_break()
        self.heading(title)

    def heading(self, value):
        p = self.doc.add_heading(value, 2)
        for run in p.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(13)
            run.font.color.rgb = RGBColor.from_string(INK[1:])
        return p

    def body(self, value):
        return self.doc.add_paragraph(value, style="Body Text")

    def caption(self, value):
        p = self.body(value)
        for run in p.runs:
            run.italic = True
            run.font.size = Pt(9)
        return p

    def figure(self, path, caption, width=6.3):
        self.doc.add_picture(str(path), width=Inches(width))
        p = self.doc.paragraphs[-1]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        self.caption(caption)

    def table(self, headers, rows, sizes=None, font=9):
        t = self.doc.add_table(rows=1, cols=len(headers))
        t.autofit = False
        if sizes:
            for col, width in zip(t.columns, sizes):
                col.width = Inches(width)
        for index, values in enumerate([headers, *rows]):
            row = t.rows[0] if not index else t.add_row()
            properties = row._tr.get_or_add_trPr()
            properties.append(OxmlElement("w:cantSplit"))
            if not index:
                properties.append(OxmlElement("w:tblHeader"))
            for ci, (cell, value) in enumerate(zip(row.cells, values)):
                if sizes:
                    cell.width = Inches(sizes[ci])
                if not index:
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:fill"), "EDEDED")
                    cell._tc.get_or_add_tcPr().append(shade)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.0
                run = p.add_run(str(value))
                run.font.name, run.font.size = "Times New Roman", Pt(font)
                run.bold = not index
        self.doc.add_paragraph().paragraph_format.space_after = Pt(0)


def build_report(template, destination, results, figures):
    r = Report(template)
    winner = results.winner
    leads = results.roundness_leads.set_index("horizon_days")
    r.heading(TITLE)
    r.heading("Abstract")
    r.body("The primary question was whether adding canopy roundness improves yield prediction "
           "from YOLO stage counts. We compared four YOLO stage counts with the same counts plus "
           "roundness on one fixed training and validation split. The same 14 algorithms, dates, "
           "and plot–harvest pairs were used for both feature sets.")
    errors = ", ".join(fmt(leads.loc[h, ROUNDNESS]) for h in HORIZONS)
    r.body(f"With roundness, {winner} validation MAE was {errors} {UNIT} at 7, 14, and 21 days, "
           "respectively. Adding roundness lowered its MAE at all three lead times. "
           "Each lead covers two harvest dates.")
    corr14 = results.validation_corr.query("feature == 'Roundness' and horizon_days == 14").iloc[0]
    r.body(f"Roundness was negatively correlated with later observed yield on the validation set, "
           f"with its largest absolute Pearson correlation at 14 days (r = {corr14.pearson_r:+.2f}). "
           f"The single proposed model is {winner} with YOLO counts and canopy roundness."
           " Other date splits are reported in the appendix.")
    r.caption("Keywords. strawberry, canopy roundness, YOLO, correlation, fixed validation, harvest yield.")

    r.page("1. Data and fixed validation design")
    r.body("The analysis uses the latest consolidated 2324 YOLO summaries and the 2526 YOLO RGB "
           "recount. Recorded harvest masses come from 2324 yield tables and the 2526 workbook. "
           "The four detector channels represent flower, green, white, and pink stages. "
           "The harvest target is g/m² for one measured harvest.")
    r.body("The stated plot design uses 2526 as the 1 m² reference and 2324 as 2 m². We divided "
           "all 2324 stage counts and recorded harvest masses by two. Reference areas are used "
           "consistently for comparisons. Plot-specific area measurements were unavailable.")
    r.body("Two incomplete 2324 detector rows were removed. The February 23 scan was excluded "
           "because the median of 47 retained tracks exceeded the 10 planted strawberries per "
           "plot. Its recorded harvest weights remain eligible as labels. The valid January 12 "
           "plots and numerical zero harvests were retained.")
    r.body("Models were trained on the same 2324 and 2526 harvests recorded before February 9, "
           "2026. The February 9 and 16 scan origins define the fixed 2526 validation set. "
           "Each scan–plot pair was matched with the closest recorded future harvest within two "
           "days of the requested 7-, 14-, or 21-day lead. A tie goes to the earlier harvest.")
    audit = results.read("split_audit")
    design = audit[audit["split"].eq(results.main)].sort_values("horizon_days")
    r.caption("Table 1. Fixed validation membership by prediction lead.")
    r.table(("Lead", "2324 train pairs", "2526 train pairs", "Validation pairs", "Validation harvest dates"),
            [(f"{d.horizon_days} days", d.train_n_2324, d.train_n_2526, d.val_n,
              d.val_harvest_dates.replace("2026-", "").replace("|", " / "))
             for d in design.itertuples(index=False)], [.85,1.25,1.25,1.24,1.91], font=9)
    r.body("The current scan and up to two earlier valid YOLO scans form the input history. "
           "Short histories are padded on the left with the first available scan. Counts use "
           "log(1 + count). Roundness retains its dimensionless scale. Standardization is fit "
           "using training data only. All model and feature comparisons share the same validation IDs.")

    r.page("2. Does roundness improve prediction?")
    r.body("Canopy roundness is the average per-plant mask circularity within a plot, calculated "
           "as 4π × mask area divided by squared contour perimeter. We appended the roundness "
           "history to the four YOLO count channels and refit each algorithm on the same "
           "training pairs. Each feature comparison holds the algorithm and validation pairs fixed.")
    r.figure(figures["roundness"], f"Figure 1. {winner} validation errors with and without roundness.")
    rows = [(f"{h} days", fmt(off), fmt(on), f"{delta:+.2f}")
            for h, off, on, delta in results.roundness_leads[
                ["horizon_days", YOLO, ROUNDNESS, "delta_mae_g_m2"]
            ].itertuples(index=False, name=None)]
    r.caption(f"Table 2. Paired {winner} validation MAE in {UNIT}. Negative ΔMAE favors roundness.")
    r.table(("Lead", "YOLO only", "YOLO + roundness", "ΔMAE"), rows, [1.3,1.65,2.15,1.4])
    r.body("The largest reduction for LSTM occurred at 7 days. Predictions share only two harvest "
           "dates per lead, which limits the independent evidence. See the appendix for the same "
           "feature comparison under other date splits.")

    r.page("3. Correlation with future yield")
    r.body("Current-scan area-normalized YOLO stage counts and canopy roundness were correlated "
           "with measured future yield on the same plot–harvest pairs. Pearson r describes "
           "linear association, and Spearman ρ describes rank association. A within-date Pearson "
           "correlation subtracts group means from predictor and yield within each season and "
           "target harvest date before pooling the residuals.")
    r.figure(figures["correlation"], "Figure 2. Validation Pearson correlations before and after "
             "within-harvest-date centering. Positive coefficients associate higher feature "
             "values with higher recorded yield.")
    r.caption("Table 3. Roundness correlation across the fixed training and validation partitions.")
    subsets = [("Training pooled", "Training pooled"), ("Training 2324", "Training 2324"),
               ("Training 2526", "Training 2526"), ("Fixed validation 2526", "Validation 2526")]
    rounds = results.correlations[results.correlations["feature"].eq("Roundness")].set_index(
        ["subset", "horizon_days"]
    )
    rows = [(label, *(f"{rounds.loc[(key,h),'pearson_r']:+.2f} / "
                     f"{rounds.loc[(key,h),'spearman_rho']:+.2f}" for h in HORIZONS))
            for key, label in subsets]
    r.table(("Subset", "7 d r / ρ", "14 d r / ρ", "21 d r / ρ"), rows, [1.76,1.58,1.58,1.58])
    green_14 = results.validation_corr.query("feature == 'Green' and horizon_days == 14").iloc[0]
    r.body(f"On validation, the strongest 14-day stage association was green count "
           f"(r = {green_14.pearson_r:+.2f}). "
           f"Roundness r was {corr14.pearson_r:+.2f} and remained "
           f"{corr14.within_harvest_date_pearson_r:+.2f} after centering. "
           "The uncentered 2526 training associations differ in sign at some leads. Date, "
           "canopy imaging, and season can influence these comparisons. The correlations "
           "describe association, while the paired model errors quantify the added forecast value.")

    r.page("4. Current model results")
    r.body("We evaluated OLS, quadratic ridge, spline ridge, ridge, log-target ridge, Huber, "
           "SVR, Tweedie, random forest, Extra trees, gradient boosting, RNN, LSTM, and Transformer. "
           "Tabular algorithms receive the same history flattened into a vector. Neural networks "
           "receive it as a sequence, and predictions average fixed seeds 42, 123, and 2026. "
           "All fits are made once per method, feature set, and lead for this validation split. "
           "The LSTM uses one recurrent layer with 16 hidden units, AdamW, and 80 training epochs.")
    r.figure(figures["models"], "Figure 3. Validation MAE for each prediction lead. Open circles "
             "indicate YOLO alone. Solid diamonds indicate YOLO with roundness. The star marks the proposed model.")
    r.body(f"We propose {winner} with YOLO stage counts and roundness. It led the roundness comparison "
           "at 7 and 21 days. Tweedie had the lowest 14-day MAE on this validation set. "
           "An independent season is needed to establish performance on future data.")

    r.page("4.1 Complete validation scores and proposed model")
    r.caption(f"Table 4. Fixed validation MAE by algorithm and lead ({UNIT}). +R adds roundness.")
    values = results.validation_by_lead
    headers = ("Algorithm", *(label for h in HORIZONS for label in (f"{h} d YOLO", f"{h} d +R")))
    r.table(headers, [(model, *(fmt(v) for v in scores))
                      for model, scores in zip(values.index, values.to_numpy())],
            [1.6, *([.8167] * 6)], font=9)
    metrics = results.metrics[results.metrics["split"].eq(results.main)
                              & results.metrics["model"].eq(winner)
                              & results.metrics["features"].eq(ROUNDNESS)]
    r.caption(f"Table 5. Lead-specific errors for the proposed {winner} model with roundness.")
    r.table(("Lead", "MAE (g/m²)", "RMSE (g/m²)", "Signed bias (g/m²)", "R²"),
            [(f"{d.horizon_days} days", fmt(d.mae_g_m2), fmt(d.rmse_g_m2), fmt(d.bias_g_m2), fmt(d.r2))
             for d in metrics.sort_values("horizon_days").itertuples(index=False)],
            [1.04,1.31,1.34,1.86,.95])
    r.body("The complete workbook includes model-level and harvest-date errors together with "
           "correlation coefficients for the same splits. The fitted release includes "
           "separate 7-, 14-, and 21-day bundles for the single proposed architecture.")

    r.page("Appendix. Other date splits")
    r.body("Additional date partitions were processed independently of the main February validation. "
           "The January block trains on harvests before January 12 and validates on eligible "
           "scans dated January 12–26. Whole-season transfer uses one season for training and the "
           "other for validation. The 2526 → 2324 direction is a retrospective distribution check.")
    other = results.roundness_by_split
    rows = [(label, *(f"{fmt(other.loc[(key,h),YOLO])} → {fmt(other.loc[(key,h),ROUNDNESS])}"
                      for h in HORIZONS)) for key, label in OTHER_SPLITS.items()]
    r.caption(f"Table A1. {winner} MAE at each lead ({UNIT}), from YOLO only to YOLO + roundness.")
    r.table(("Split", "7 days", "14 days", "21 days"), rows, [2.28,1.40,1.40,1.42], font=9)
    r.body("In the January block, MAE fell at 7 and 14 days and rose at 21 days. "
           "In the retrospective transfer, 7-day MAE rose. These partitions reuse the same two seasons "
           "and describe sensitivity to how the data are divided.")
    r.body("The release includes normalized sources, paired prediction errors, fold membership, "
           "the results table, and fixed-validation correlation outputs. Use the evaluation "
           "bundles to reproduce reported predictions. The latest bundles refit the same "
           "proposed LSTM on all eligible labeled pairs.")
    r.doc.save(destination)


def workbook(results, path):
    sources = {
        "Validation comparisons": None, "Paired MAE by lead": "paired_mae",
        "All algorithm metrics": "metrics",
        "Feature correlations": "correlations", "Harvest date errors": "mae_by_harvest_date",
        "Train and validation IDs": "split_audit",
    }
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        wide = results.validation_by_lead.copy()
        wide.columns = [f"{lead} d {features}" for lead, features in wide.columns]
        for name, file in sources.items():
            data = wide.reset_index() if file is None else results.read(file)
            data.to_excel(writer, sheet_name=name, index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for cells in sheet.columns:
                first = cells[0]
                first.font = Font(bold=True, color="FFFFFF")
                first.fill = PatternFill("solid", fgColor="000000")
                width = max(len(str(c.value or "")) for c in cells[:50])
                sheet.column_dimensions[first.column_letter].width = min(42, max(13, width + 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--word-template", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = FixedResults(args.analysis)
    folder = args.out / "figures"
    folder.mkdir(exist_ok=True)
    figures = {"roundness": folder / "fixed_validation_roundness_mae.png",
               "correlation": folder / "fixed_validation_correlations.png",
               "models": folder / "fixed_validation_algorithms_mae.png"}
    plot_roundness(results, figures["roundness"])
    plot_correlations(results, figures["correlation"])
    plot_models(results, figures["models"])
    build_report(args.word_template, args.out / f"{STEM}.docx", results, figures)
    workbook(results, args.out / "BerryYield_Full_Model_Comparison_2026-12-02.xlsx")
    build_slides(args.analysis, args.out / "BerryYield_Meeting_2026-12-02.pptx")


if __name__ == "__main__":
    main()
