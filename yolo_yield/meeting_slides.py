"""Build editable meeting slides from the completed benchmark."""

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_DATA_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from .comparison_results import FixedResults

TYPEFACE = "Times New Roman"
BLUE = RGBColor.from_string("1C4059")
PALE_BLUE = RGBColor.from_string("E8F0F5")
ORANGE = RGBColor.from_string("A45D28")
WHITE = RGBColor.from_string("FFFFFF")


def textbox(slide, text, x, y, w, h, size=22, bold=False, centered=False):
    box = slide.shapes.add_textbox(*(Inches(v) for v in (x, y, w, h)))
    box.text_frame.word_wrap = True
    p = box.text_frame.paragraphs[0]
    if centered:
        p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name, run.font.size, run.font.bold = TYPEFACE, Pt(size), bold
    return box


def line(slide, text, y, size=22, bold=False, height=.60):
    return textbox(slide, text, .60, y, 12.1, height, size, bold)


def table(slide, headers, rows, widths, top, *, font=21, row_height=.54, x=.67):
    values_by_row = [headers, *rows]
    shape = slide.shapes.add_table(len(values_by_row), len(headers), Inches(x), Inches(top),
                                   Inches(sum(widths)), Inches(row_height * len(values_by_row)))
    t = shape.table
    for column, width in zip(t.columns, widths):
        column.width = Inches(width)
    for i, values in enumerate(values_by_row):
        for j, value in enumerate(values):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if i == 0 else PALE_BLUE if i % 2 else WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(value)
            run.font.name, run.font.size, run.font.bold = TYPEFACE, Pt(font), i == 0
            run.font.color.rgb = WHITE if i == 0 else BLUE


def add_slide(prs, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    line(slide, title, .22, 28, True)
    return slide


def grouped_bars(slide, labels, series, colors, *, scale, step, height=4.55):
    data = CategoryChartData()
    data.categories = labels
    for label, values in series.items():
        data.add_series(label, values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(.69), Inches(1.73),
                                   Inches(11.90), Inches(height), data).chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    chart.legend.font.name = TYPEFACE
    chart.legend.font.size = Pt(16)
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = scale
    chart.value_axis.major_unit = step
    for axis in (chart.value_axis, chart.category_axis):
        axis.tick_labels.font.name = TYPEFACE
        axis.tick_labels.font.size = Pt(14)
    plot = chart.plots[0]
    plot.has_data_labels = True
    plot.data_labels.position = XL_DATA_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.number_format = "0.0"
    plot.data_labels.font.name = TYPEFACE
    plot.data_labels.font.size = Pt(12)
    for chart_series, color in zip(chart.series, colors):
        chart_series.format.fill.solid()
        chart_series.format.fill.fore_color.rgb = color


HORIZONS = (7, 14, 21)
YOLO = "YOLO only"
ROUNDNESS = "YOLO + roundness"


def roundness_slide(prs, results):
    slide = add_slide(prs, "Does roundness improve yield prediction?")
    line(slide, "Fixed validation set from the February 9 and 16 scans. Both fits use the same plots.",
         1.02, 21)
    leads = results.roundness_leads
    rows = [(f"{h} days", f"{off:.2f}", f"{on:.2f}", f"{delta:+.2f}")
            for h, off, on, delta in leads[["horizon_days", YOLO, ROUNDNESS, "delta_mae_g_m2"]]
            .itertuples(index=False, name=None)]
    best = results.best
    rows.append(("Mean", f"{best[YOLO]:.2f}", f"{best[ROUNDNESS]:.2f}", f"{best['delta_mae_g_m2']:+.2f}"))
    table(slide, ("Lead", "YOLO without roundness", "YOLO with roundness", "ΔMAE"), rows,
          [1.45,4.08,4.08,2.30], 2.03, font=20)
    line(slide, f"{results.winner} validation MAE in g/m². Negative ΔMAE favors adding roundness.",
         4.94, 18)
    change = best["delta_mae_g_m2"]
    line(slide, f"Roundness gave a small improvement: {abs(change):.2f} g/m² lower mean MAE.",
         5.65, 24, True)
    line(slide, "Each lead covers two harvest dates.", 6.43, 18)


def correlation_slide(prs, results):
    slide = add_slide(prs, "Correlation with future harvest yield")
    line(slide, "Pearson r on the same fixed validation set. Predictor values come from the current scan.",
         1.01, 20)
    features = ("Flower", "Green", "White", "Pink", "Roundness")
    values = results.validation_corr.pivot(index="feature", columns="horizon_days", values="pearson_r")
    rows = [(name, *(f"{values.loc[name, h]:+.2f}" for h in HORIZONS)) for name in features]
    table(slide, ("Feature", "7 days", "14 days", "21 days"), rows, [3.15,2.92,2.92,2.92],
          1.88, font=20, row_height=.49)
    fourteen = results.validation_corr.query("horizon_days == 14 and feature == 'Roundness'").iloc[0]
    line(slide, f"At 14 days, roundness r = {fourteen.pearson_r:+.2f}. "
         f"Within harvest dates, r = {fourteen.within_harvest_date_pearson_r:+.2f}.",
         5.18, 22, True)
    line(slide, "A correlation describes an association. The paired error comparison measures predictive gain.",
         6.10, 18)


def models_slide(prs, results, additional=False):
    title = "Current fixed-validation results" if not additional else "Additional algorithm results"
    slide = add_slide(prs, title)
    line(slide, "Validation MAE averaged over 7, 14, and 21 days. Lower is better (g/m²).",
         1.01, 21)
    order = results.validation.sort_values(ROUNDNESS)
    methods = order.iloc[7:] if additional else order.iloc[:7]
    grouped_bars(slide, methods["model"].tolist(),
                 {YOLO: methods[YOLO].tolist(), ROUNDNESS: methods[ROUNDNESS].tolist()},
                 (BLUE, ORANGE), scale=124, step=30, height=4.55)
    if additional:
        line(slide, "These algorithms use the same fixed validation set as the main comparison.",
             6.47, 19)
    else:
        line(slide, f"Proposed model: {results.winner} with YOLO counts and canopy roundness.",
             6.47, 20, True)


def setup_slide(prs):
    slide = add_slide(prs, "Fixed train and validation setup")
    line(slide, "Training", 1.16, 24, True)
    line(slide, "Use 2324 and earlier 2526 harvests recorded before February 9.", 1.73, 22)
    line(slide, "Validation", 2.58, 24, True)
    line(slide, "Hold out the February 9 and 16 scans. For each lead, fit once and evaluate the same pairs.",
         3.15, 22, height=.93)
    line(slide, "Inputs and units", 4.25, 24, True)
    line(slide, "All algorithms use up to three YOLO scans. The feature test adds canopy roundness.",
         4.82, 22)
    line(slide, "Divide 2324 counts and harvest masses by two using 2526 as the 1 m² reference.",
         5.49, 21)
    line(slide, "Roundness describes projected canopy shape as 4π × mask area ÷ perimeter².",
         6.20, 18)


def other_splits_slide(prs, results):
    slide = add_slide(prs, "Appendix · Other date splits")
    line(slide, "These checks are reported separately from the main February validation.",
         1.03, 21)
    summary = results.split_summary()
    names = (("January block", "January block"), ("2324 to 2526", "2324 → 2526"),
             ("2526 to 2324", "2526 → 2324 (retrospective)"))
    rows = [(label, f"{summary.loc[key, YOLO]:.2f}", f"{summary.loc[key, ROUNDNESS]:.2f}",
             f"{summary.loc[key, 'delta_mae_g_m2']:+.2f}", f"{int(summary.loc[key, 'models_improved'])}/14")
            for key, label in names]
    table(slide, ("Split", f"{results.winner} YOLO", f"{results.winner} + roundness", "ΔMAE", "Models improved"),
          rows, [3.17,2.10,2.65,1.45,2.53], 2.03, font=18)
    line(slide, "MAE in g/m². The January check uses a separate fixed block of scan dates.",
         4.56, 18)
    line(slide, "Roundness lowered LSTM MAE in these checks. Effects varied across other algorithms.",
         5.46, 21, True)
    line(slide, "The splits reuse the same two seasons.", 6.30, 18)


def build_slides(analysis, output):
    results = FixedResults(analysis)
    prs = Presentation()
    prs.slide_width = Inches(13 + 1 / 3)
    prs.slide_height = Inches(7.5)
    cover = prs.slides.add_slide(prs.slide_layouts[6])
    title = "Canopy roundness and YOLO yield forecasting"
    prs.core_properties.title = title
    prs.core_properties.author = "Jing"
    textbox(cover, title, .65, 2.7, 12.0, .85, 36, centered=True)
    textbox(cover, "December 2, 2026", .65, 3.75, 12.0, .55, 21, centered=True)
    roundness_slide(prs, results)
    correlation_slide(prs, results)
    models_slide(prs, results)
    setup_slide(prs)
    other_splits_slide(prs, results)
    models_slide(prs, results, additional=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build_slides(args.analysis, args.out)


if __name__ == "__main__":
    main()
