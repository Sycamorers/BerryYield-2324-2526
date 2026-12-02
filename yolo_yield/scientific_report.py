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

from .comparison_results import FixedResults
from .meeting_slides import build_slides

TITLE = "Canopy roundness and YOLO strawberry yield forecasting"
STEM = "BerryYield_Scientific_Report_2026-12-02"
UNIT = "g/m²"
INK, BLUE, ORANGE = "#173552", "#2C648C", "#BD6928"
HORIZONS = (7, 14, 21)
YOLO = "YOLO only"
ROUNDNESS = "YOLO + roundness"
FEATURES = ["Flower", "Green", "White", "Pink", "Roundness"]
OTHER_SPLITS = {
    "January block": "January fixed block",
    "2324 to 2526": "2324 → 2526",
    "2526 to 2324": "2526 → 2324 (retrospective)",
}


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
    for offset, var, color in ((-.18, YOLO, BLUE), (.18, ROUNDNESS, ORANGE)):
        bars = ax.bar(x+offset, data[var], width=.32, color=color, label=var)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8, color=INK)
    ax.set_xticks(x, [f"{lead} days" for lead in data["horizon_days"]])
    ax.set_ylabel(f"Validation MAE ({UNIT})")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", color="#E2EAF0")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    clean_axes(ax)
    save_figure(fig, path)


def plot_correlations(results, path):
    columns = [("pearson_r", "Pearson r"), ("within_harvest_date_pearson_r", "Within-harvest-date r")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.1), sharey=True, layout="constrained")
    for i, (ax, (column, title)) in enumerate(zip(axes, columns)):
        p = results.validation_corr.pivot(index="feature", columns="horizon_days", values=column)
        p = p.reindex(index=FEATURES, columns=HORIZONS)
        chart = ax.imshow(p.to_numpy(), cmap="RdBu_r", vmin=-.65, vmax=.65, aspect="auto")
        ax.set_xticks(np.arange(len(HORIZONS)), [f"{h} days" for h in HORIZONS])
        ax.set_yticks(np.arange(len(FEATURES)), FEATURES)
        ax.tick_params(length=0, labelsize=9, labelleft=i == 0)
        for y, values in enumerate(p.to_numpy()):
            for x, value in enumerate(values):
                ax.text(x, y, f"{value:+.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(value) > .42 else INK)
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    fig.colorbar(chart, ax=axes, shrink=.8, label="Correlation")
    save_figure(fig, path)


def plot_models(results, path):
    d = results.validation.sort_values(ROUNDNESS)
    labels = [f"{m} ★" if m == results.winner else m for m in d["model"]]
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9.1, 5.0), layout="constrained")
    ax.barh(y-.18, d[YOLO], height=.32, color=BLUE, label=YOLO)
    ax.barh(y+.18, d[ROUNDNESS], height=.32, color=ORANGE, label=ROUNDNESS)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(d[YOLO].max(), d[ROUNDNESS].max()) * 1.28)
    ax.set_xlabel(f"Mean validation MAE ({UNIT})")
    ax.grid(axis="x", color="#E2EAF0")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    clean_axes(ax)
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
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "DDE9F2" if not index else ("F1F5F8" if index % 2 else "FFFFFF"))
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
    selected = results.best
    summary = results.split_summary()
    main = summary.loc[results.main]
    winner = results.winner
    r.heading(TITLE)
    r.heading("Abstract")
    r.body("The primary question was whether adding canopy roundness improves yield prediction "
           "from YOLO stage counts. We compared four YOLO stage counts with the same counts plus "
           "roundness on one fixed training and validation split. The same 14 algorithms, dates, "
           "and plot–harvest pairs were used for both feature sets.")
    r.body(f"{winner} had the lowest mean validation MAE with either feature set. Adding roundness "
           f"reduced its mean MAE from {selected[YOLO]:.2f} to {selected[ROUNDNESS]:.2f} {UNIT}. "
           f"The median improvement across algorithms was {abs(main.median_delta):.2f} {UNIT}. "
           "The reductions describe this validation split and should be interpreted with its "
           "limited harvest-date coverage.")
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
    rows.append(("Lead mean", fmt(selected[YOLO]), fmt(selected[ROUNDNESS]),
                 f"{selected['delta_mae_g_m2']:+.2f}"))
    r.caption(f"Table 2. Paired {winner} validation MAE in {UNIT}. Negative ΔMAE favors roundness.")
    r.table(("Lead", "YOLO only", "YOLO + roundness", "ΔMAE"), rows, [1.3,1.65,2.15,1.4])
    r.body(f"The {winner} mean improvement was {abs(selected['delta_mae_g_m2']):.2f} {UNIT} "
           f"({abs(selected['delta_mae_g_m2'])/selected[YOLO]*100:.1f}%). The mean MAE decreased in "
           f"{int(main.models_improved)} of {len(results.validation)} algorithms on the February "
           "split. Predictions share only two harvest dates per lead, so method wins and plot pairs "
           "are descriptive and represent limited independent date evidence. See the appendix for "
           "the same feature comparison under other date splits.")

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
    r.figure(figures["models"], "Figure 3. Fixed validation model comparison. The star marks the "
             "proposed model. Mean MAE gives 7, 14, and 21 days equal weight.")
    r.body(f"We propose {winner} with YOLO stage counts and roundness. It produced the lowest "
           f"mean validation MAE among the compared fits ({selected[ROUNDNESS]:.2f} {UNIT}). "
           "Choosing on this validation set provides a current benchmark. These outcomes "
           "share seasons and dates across comparisons, and an independent season is needed "
           "to establish the size of the benefit for future data.")

    r.page("4.1 Complete validation scores and proposed model")
    order = results.validation.sort_values(ROUNDNESS)
    r.caption(f"Table 4. All prediction algorithms on the fixed validation set. Errors are mean MAE in {UNIT}.")
    r.table(("Algorithm", "YOLO only", "YOLO + roundness", "ΔMAE"),
            [(m, fmt(off), fmt(on), f"{delta:+.2f}") for m, off, on, delta
             in order[["model", YOLO, ROUNDNESS, "delta_mae_g_m2"]].itertuples(index=False, name=None)],
            [2.15,1.40,1.70,1.25], font=9.3)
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
    rows = [(label, fmt(summary.loc[key, YOLO]), fmt(summary.loc[key, ROUNDNESS]),
             f"{summary.loc[key, 'delta_mae_g_m2']:+.2f}",
             f"{int(summary.loc[key, 'models_improved'])}/{len(results.validation)}") for key, label in OTHER_SPLITS.items()]
    r.caption(f"Table A1. Mean {winner} MAE across horizons ({UNIT}) for the separate date splits.")
    r.table(("Split", "YOLO only", "YOLO + roundness", "ΔMAE", "Models improved"), rows,
            [1.86,1.05,1.43,.78,1.38], font=9)
    r.body(f"Roundness reduced {winner} mean MAE in these checks. Across all algorithms, the "
           "reverse direction showed the most variable effect, with a positive median change "
           f"of {summary.loc['2526 to 2324', 'median_delta']:.2f} {UNIT}. "
           "These splits reuse the same two seasons. They help describe sensitivity to how the "
           "data are divided and do not provide an independent season evaluation.")
    r.body("The release includes normalized sources, paired prediction errors, fold membership, "
           "the results table, and fixed-validation correlation outputs. Use the evaluation "
           "bundles to reproduce reported predictions. The latest bundles refit the same "
           "proposed LSTM on all eligible labeled pairs.")
    r.doc.save(destination)


def workbook(results, path):
    sources = {
        "Validation comparisons": None, "Paired MAE by lead": "paired_mae",
        "All algorithm metrics": "metrics", "Means by split": "mean_metrics",
        "Feature correlations": "correlations", "Harvest date errors": "mae_by_harvest_date",
        "Train and validation IDs": "split_audit",
    }
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, file in sources.items():
            data = results.validation.sort_values(ROUNDNESS) if file is None else results.read(file)
            data.to_excel(writer, sheet_name=name, index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for cells in sheet.columns:
                first = cells[0]
                first.font = Font(bold=True, color="FFFFFF")
                first.fill = PatternFill("solid", fgColor="2C648C")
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
