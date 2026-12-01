"""Build editable meeting slides from the completed benchmark."""

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_DATA_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from .comparison_results import Comparison

TYPEFACE = "Times New Roman"
BLUE = RGBColor.from_string("1C4059")
PALE_BLUE = RGBColor.from_string("E8F0F5")
ORANGE = RGBColor.from_string("A45D28")
GRAY = RGBColor.from_string("8A949B")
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


def table(slide, headers, rows, widths, top, *, font=21, row_height=.54):
    values_by_row = [headers, *rows]
    shape = slide.shapes.add_table(len(values_by_row), len(headers), Inches(.67), Inches(top),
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


def features_slide(prs, results):
    slide = add_slide(prs, "Which inputs go into the forecast?")
    line(slide, "Use YOLO flower, green, white, and pink counts from up to three scans.", 1.22, 24, True)
    line(slide, "2324 counts and harvest weights are halved using 2526 as the 1 m² reference.",
         2.05, 22, height=.87)
    line(slide, "Roundness decision", 3.26, 24, True)
    line(slide, f"Adding roundness lowered MAE in {results.roundness_wins} of "
         f"{len(results.roundness)} matched comparisons. The median change was "
         f"{results.roundness_delta:+.2f} g/m².", 3.90, 23, height=1.24)
    line(slide, "The gain was small and varied by setting, so the proposed model uses YOLO counts alone.",
         5.55, 22, True, height=1.10)


def comparison_slide(prs, results):
    slide = add_slide(prs, "Compare yield-prediction algorithms on the same YOLO data")
    line(slide, "MAE in g/m² at 7, 14, and 21 days, averaged across the three forecast leads.",
         1.05, 20)
    leaders = results.ranking.iloc[:6].copy()
    if results.strongest_test not in set(leaders["model"]):
        extra = results.ranking[results.ranking["model"].eq(results.strongest_test)]
        leaders = results.ranking.loc[leaders.index.union(extra.index)]
    grouped_bars(slide, leaders["model"].tolist(),
                 {"Rolling validation": leaders["validation_mae_g_m2"].tolist(),
                  "Late-season test": leaders["test_mae_g_m2"].tolist()},
                 (BLUE, ORANGE), scale=108, step=25, height=4.47)
    line(slide, "Every algorithm uses the same four YOLO stages, history, training rows, and test plots.",
         6.47, 19)


def proposed_slide(prs, results):
    slide = add_slide(prs, f"Proposed forecasting algorithm: {results.proposed}")
    line(slide, f"Lowest rolling-validation MAE among {len(results.ranking)} algorithms "
         f"({results.picked.validation_mae_g_m2:.2f} g/m²).", 1.07, 23, True)
    proposed = results.by_lead[results.by_lead["model"].eq(results.proposed)].set_index("horizon_days")
    rival = results.by_lead[results.by_lead["model"].eq(results.strongest_test)].set_index("horizon_days")
    rows = [(f"{h} days", f"{r.validation_mae_g_m2:.1f}", f"{r.test_mae_g_m2:.1f}",
             f"{rival.loc[h, 'test_mae_g_m2']:.1f}")
            for h, r in proposed.sort_index().iterrows()]
    table(slide, ("Lead", "Validation MAE", f"{results.proposed} test MAE",
                  f"{results.strongest_test} test MAE"),
          rows, [1.55,2.80,4.13,3.42], 2.10, font=19)
    line(slide, "Selection used completed harvests before February 9. The later 2526 test covered "
         "two harvest dates per lead.", 4.51, 19, height=.94)
    test = results.ranking.set_index("model").loc[results.strongest_test]
    line(slide, f"{results.strongest_test} had the lowest late-season test MAE "
         f"({test.test_mae_g_m2:.2f} g/m²).", 5.71, 22, True)


def measured_slide(prs, results):
    slide = add_slide(prs, "Measured versus predicted harvest yield")
    line(slide, "Mean yield by harvest date, in g/m². Both algorithms use the same YOLO inputs.",
         1.03, 20)
    means = results.daily(results.strongest_test)
    dates = [f"{h} d · {d:%b} {d.day}" for h, d in means.index]
    grouped_bars(slide, dates, {name: values.tolist() for name, values in means.items()},
                 (BLUE, ORANGE, GRAY), scale=240, step=60)
    line(slide, "The proposed model underestimated several late-season harvests.",
         6.48, 20, True)


def build_slides(analysis, output):
    results = Comparison(analysis)
    prs = Presentation()
    prs.slide_width = Inches(13 + 1 / 3)
    prs.slide_height = Inches(7.5)
    cover = prs.slides.add_slide(prs.slide_layouts[6])
    title = "Strawberry yield forecasting from YOLO counts"
    prs.core_properties.title = title
    prs.core_properties.author = "Jing"
    textbox(cover, title, .65, 2.7, 12.0, .85, 36, centered=True)
    textbox(cover, "December 2, 2026", .65, 3.75, 12.0, .55, 21, centered=True)
    features_slide(prs, results)
    comparison_slide(prs, results)
    proposed_slide(prs, results)
    measured_slide(prs, results)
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
