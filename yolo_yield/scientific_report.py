"""Build the unified YOLO-input scientific report and comparison workbook."""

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

from .comparison_results import Comparison
from .meeting_slides import build_slides

TITLE = "Strawberry yield forecasting from YOLO counts"
STEM = "BerryYield_Scientific_Report_2026-12-02"
UNIT = "g/m²"
INK, BLUE, ORANGE, GRAY = "#173552", "#2C648C", "#BD6928", "#738593"
SCENARIOS = {
    "2324_to_2526": "2324 → 2526",
    "2526_to_2324": "2526 → 2324",
    "within_2324": "Within 2324",
    "within_2526": "Within 2526",
}
HORIZONS = (7, 14, 21)


def fmt(value, digits=2):
    return "—" if pd.isna(value) else f"{value:,.{digits}f}"


def save_figure(fig, path):
    fig.savefig(path, dpi=225, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, labelsize=9)
    ax.set_axisbelow(True)


def plot_comparison(results, path):
    data = results.ranking
    labels = [f"{name} ★" if name == results.proposed else name for name in data["model"]]
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
    bars = ax.barh(y-.18, data["validation_mae_g_m2"], height=.32, color=BLUE, label="Rolling validation")
    ax.barh(y+.18, data["test_mae_g_m2"], height=.32, color=ORANGE, label="Late-2526 test")
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(f"Equal-lead mean MAE ({UNIT})")
    ax.set_xlim(0, max(data["validation_mae_g_m2"].max(), data["test_mae_g_m2"].max()) * 1.10)
    ax.grid(axis="x", color="#E2EAF0")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    style(ax)
    save_figure(fig, path)


def plot_measured(results, path):
    means = results.daily(results.strongest_test)
    fig, ax = plt.subplots(figsize=(9.2, 3.0), layout="constrained")
    x = np.arange(len(means))
    for i, (name, values) in enumerate(means.items()):
        bars = ax.bar(x + (i-1)*.25, values, width=.23, label=name,
                      color=(INK, ORANGE, GRAY)[i])
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
    ax.set_xticks(x, [f"{h} d\n{d:%b} {d.day}" for h, d in means.index])
    ax.set_ylabel(f"Mean harvest yield ({UNIT})")
    ax.set_ylim(0, means.max().max() * 1.22)
    ax.legend(frameon=False, ncol=len(means.columns), loc="upper right")
    ax.grid(axis="y", color="#E2EAF0")
    style(ax)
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


def report(template, destination, results, figures):
    r = Report(template)
    proposed = results.proposed
    first = results.picked
    rival = results.strongest_test
    late = results.ranking.set_index("model").loc[rival]
    by_lead = results.by_lead
    picked = by_lead[by_lead["model"].eq(proposed)].sort_values("horizon_days")
    other = by_lead[by_lead["model"].eq(rival)].set_index("horizon_days")
    r.heading(TITLE)
    r.heading("Abstract")
    r.body(f"We evaluated {len(results.ranking)} strawberry yield-prediction algorithms with identical "
           "YOLO fruit-stage counts, sample IDs, and time splits. Each model predicts the mass of one "
           "future harvest in g/m² at 7, 14, or 21 days. The study first tested whether canopy roundness "
           "added predictive information, then compared yield algorithms using YOLO counts alone.")
    r.body(f"Roundness lowered MAE in {results.roundness_wins} of {len(results.roundness)} paired "
           f"model–setting comparisons. The median change was {results.roundness_delta:+.2f} {UNIT}. "
           "Limited and inconsistent gains led us to use four YOLO stages alone for model selection.")
    r.body(f"We propose {proposed}. It had the lowest mean rolling-validation MAE "
           f"({first.validation_mae_g_m2:.2f} {UNIT}) across the three forecast leads. On the later "
           f"2526 test, its mean MAE was {first.test_mae_g_m2:.2f} {UNIT}. {rival} had the lowest "
           f"observed test MAE ({late.test_mae_g_m2:.2f} {UNIT}). The late test covered two harvest "
           "dates per lead. This limits conclusions about performance in future seasons.")
    r.caption("Keywords. strawberry, YOLO, canopy roundness, temporal validation, harvest prediction.")

    r.page("1. Data, units, and feature decision")
    r.body("The 2324 data come from image-based detector summaries and measured harvest masses. "
           "The 2526 count data come from the RGB YOLO recount. The 2526 workbook supplied measured "
           "harvest masses. The area reference is 1 m² for 2526 and 2 m² for 2324, reflecting the "
           "stated 2:1 field design. We divided 2324 harvest mass and each stage count by two and "
           "used 2526 values directly. Yield therefore uses grams per reference square metre per "
           "recorded harvest. Plot-level area measurements were unavailable in the input files.")
    r.body("The inputs are YOLO flower, green, white, and pink counts. Two 2324 records with "
           "incomplete detector counts were excluded. The February 23, 2026 scan was flagged for "
           "duplicate tracking, with 47 median retained tracks for 10 planted strawberries per plot. "
           "The 24 valid January 12 plot-scans and recorded zero harvest masses were retained.")
    samples = pd.read_csv(results.analysis / "samples_yolo.csv.gz", dtype={"season": str})
    r.caption("Table 1. Paired samples and distinct target harvest dates (pairs / dates).")
    rows = [(s, *(f"{len(sub)} / {sub['target_date'].nunique()}"
                  for h in HORIZONS for sub in [g[g["horizon_days"].eq(h)]]))
            for s, g in samples.groupby("season")]
    r.table(("Season", "7 days", "14 days", "21 days"), rows)
    r.heading("Roundness decision")
    r.body("Canopy roundness is the plot mean of per-plant mask circularity (4π × mask area divided "
           "by squared perimeter). It was added to the same YOLO counts on identical train and "
           "test pairs. Across the archived matched experiment, roundness helped "
           f"{results.roundness_wins}/{len(results.roundness)} comparisons and changed median MAE by "
           f"{results.roundness_delta:+.2f} {UNIT}. "
           "The effect changed with test season, horizon, and algorithm. These comparisons share "
           "harvest dates. Given the small median change and inconsistent gains, the proposed "
           "model uses the four YOLO count stages.")
    paired = results.read("roundness_comparison_overall").set_index("model").loc[proposed]
    r.body(f"In a paired repeat under the current comparison protocol, adding roundness changed "
           f"{proposed} mean MAE by {paired.validation_mae_g_m2_delta:+.2f} {UNIT} in rolling validation "
           f"and {paired.test_mae_g_m2_delta:+.2f} {UNIT} in the late test. "
           "The workbook reports errors for both feature sets by algorithm and lead.")

    r.page("2. Matched algorithm comparison")
    r.body("Every algorithm receives the same four YOLO stage counts for the current and up to two "
           "earlier valid scans. Histories are ordered by time and padded on the left with the "
           "first available observation. Counts are transformed with log(1 + count). Tabular "
           "algorithms take the 12 values as a vector. Neural algorithms take the same values as "
           "a three-step sequence. Scaling is fit on the training data for each fold.")
    r.body("A scan pairs to the nearest recorded future harvest within two days of the requested "
           "lead. A tie goes to the earlier harvest. Every model for a given lead uses the same "
           "training and testing sample IDs. Both seasons contribute to the training pool, "
           "restricted to harvest labels available before the forecast origin.")
    r.caption("Table 2. Fourteen algorithms compared on the common YOLO history.")
    r.table(("Family", "Algorithms"),
            [("Regression","OLS, quadratic ridge, spline ridge, ridge, log-target ridge, Huber, SVR, Tweedie"),
             ("Tree ensembles","Random forest, Extra trees, gradient boosting"),
             ("Sequence models","RNN, LSTM, Transformer")], [2.0,4.5], font=10)
    r.body("Rolling validation uses available 2526 forecast origins before the February 9 cutoff. "
           "Only 2526 validation harvests completed before the cutoff enter ranking. Within each "
           "lead, the MAE is averaged equally across origins. The three lead averages then receive "
           "equal weight. The algorithm with the smallest resulting MAE is selected for all leads, "
           "with separate fitted coefficients or weights for each horizon.")
    r.body("For the late test, every algorithm was fit using only harvests recorded before February 9, "
           "2026. Those fits forecast the February 9 and 16 scan dates. Each lead has 80 test pairs "
           "from two harvest dates. The late results are shown for all methods as a check of the "
           "earlier selection rule. Each neural forecast averages fixed seeds 42, 123, and 2026.")

    r.page("3. Algorithm comparison and proposed model")
    r.figure(figures["comparison"], "Figure 1. Every algorithm uses the same YOLO counts and sample IDs. "
             "The star marks the algorithm selected on rolling validation. Bars show mean MAE across leads.")
    r.body(f"{proposed} had validation MAE {first.validation_mae_g_m2:.2f} {UNIT}. "
           f"The second-ranked method was {results.ranking.iloc[1]['model']} "
           f"({results.ranking.iloc[1]['validation_mae_g_m2']:.2f} {UNIT}). The proposed fit uses "
           "L2-regularized linear regression of log(1 + harvest yield) on the standardized count history. "
           "Predictions are transformed back to g/m² and clipped at zero.")
    r.body(f"Late-season ranking differed. {rival} had mean MAE {late.test_mae_g_m2:.2f} {UNIT}, "
           f"compared with {first.test_mae_g_m2:.2f} {UNIT} for the proposed model. The late results "
           "describe a short seasonal interval and are reported alongside the selection criterion.")

    r.page("3.1 Full comparison and test errors")
    r.caption("Table 3. All algorithms ranked by rolling-validation MAE. Errors are reported in g/m².")
    r.table(("Rank", "Algorithm", "Validation MAE", "Late test MAE", "Late test RMSE"),
            [(d.validation_rank, d.model, fmt(d.validation_mae_g_m2), fmt(d.test_mae_g_m2),
              fmt(d.test_rmse_g_m2)) for d in results.ranking.itertuples(index=False)],
            [.55,2.00,1.32,1.27,1.36], font=9.3)
    r.caption(f"Table 4. Lead-specific validation and late test MAE for {proposed} and {rival}.")
    r.table(("Lead", "Proposed validation", "Proposed test", f"{rival} test", "Test pairs"),
            [(f"{d.horizon_days} d", fmt(d.validation_mae_g_m2), fmt(d.test_mae_g_m2),
              fmt(other.loc[d.horizon_days, "test_mae_g_m2"]), d.test_n)
             for d in picked.itertuples(index=False)], [.7,1.65,1.4,1.4,1.35])
    r.body("The validation estimates average MAE over 5, 4, and 4 origins for the 7-, 14-, and 21-day "
           "leads, respectively. These origin counts and the late test dates limit how precisely "
           "the algorithms can be distinguished. The same seasons and late dates appeared in earlier "
           "project analyses. The chronological cutoff separates fitting and evaluation here.")

    r.page("4. Measured and predicted yield")
    r.figure(figures["measured"], f"Figure 2. Observed mean yield and forecasts from {proposed} and "
             f"{rival} for each late test harvest date. Each grouped bar represents the same plots.")
    biases = "/".join(fmt(row.test_bias_g_m2, 1) for row in picked.itertuples(index=False))
    r.body(f"The proposed model had signed mean errors of {biases} {UNIT} at 7, 14, and 21 days. "
           f"It tended to underestimate late-season yield. The complete workbook reports MAE, "
           "RMSE, signed bias, and R² by model and horizon.")
    r.heading("Conclusion")
    r.body(f"Use {proposed} with YOLO count histories as the proposed method from this study. Its "
           "selection follows the pre-cutoff validation results. The late 2526 evaluation set "
           f"favored {rival}. A future, previously unevaluated season is needed to establish which "
           "algorithm generalizes better. Roundness remains a candidate feature for a future "
           "test with consistent imaging and more distinct harvest dates.")

    r.page("Appendix. Robustness and reproducibility")
    r.body("We also refit all algorithms on both cross-season transfer directions and in expanding "
           "within-season windows. Early, middle, and late refer to thirds of a season's observed "
           "harvest dates. The workbook includes scoring by period and fits trained only on the "
           "matched period when enough dates were available. The 2526-to-2324 transfer is retrospective.")
    robustness = results.read("robustness_metrics")
    summary = robustness[robustness["model"].eq(proposed)].pivot(
        index="scenario", columns="horizon_days", values="mae_g_m2")
    r.caption(f"Table A1. {proposed} diagnostic MAE ({UNIT}). A dash indicates insufficient dated fit support.")
    r.table(("Setting", "7 days", "14 days", "21 days"),
            [(label, *(fmt(summary.loc[key, h]) for h in HORIZONS))
             for key, label in SCENARIOS.items()])
    r.body("The workbook includes matched model errors, split membership, predictions, and the "
           "paired roundness analysis. The release includes audit metadata and six fitted bundles. "
           "Three bundles reproduce the pre-cutoff evaluation. The three inference bundles refit "
           "the selected algorithm on all eligible labels for later forecasts.")
    r.doc.save(destination)


def workbook(results, path):
    sources = {
        "Ranked algorithm comparison": "ranking",
        "Errors by horizon": "comparison_by_lead",
        "Validation by origin": "validation_by_origin",
        "Transfer and rolling": "robustness_metrics",
        "Harvest periods": "harvest_phase_metrics",
        "Late test predictions": "late_test_predictions",
        "Training and test IDs": "fold_audit",
        "Roundness by lead": "roundness_comparison_by_lead",
        "Roundness overall": "roundness_comparison_overall",
    }
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, file in sources.items():
            results.read(file).to_excel(writer, sheet_name=name, index=False)
        results.roundness.to_excel(writer, sheet_name="Roundness paired", index=False)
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
    data = Comparison(args.analysis)
    folder = args.out / "figures"
    folder.mkdir(exist_ok=True)
    figures = {"comparison": folder / "yolo_algorithm_comparison.png",
               "measured": folder / "proposed_model_measured_yield.png"}
    plot_comparison(data, figures["comparison"])
    plot_measured(data, figures["measured"])
    report(args.word_template, args.out / f"{STEM}.docx", data, figures)
    workbook(data, args.out / "BerryYield_Full_Model_Comparison_2026-12-02.xlsx")
    build_slides(args.analysis, args.out / "BerryYield_Meeting_2026-12-02.pptx")


if __name__ == "__main__":
    main()
