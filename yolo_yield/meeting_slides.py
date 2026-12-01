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


def roundness_slide(prs, results):
    slide = add_slide(prs, "With and without canopy roundness")
    line(slide, f"{results.proposed} on identical YOLO counts, training dates, and test plots.",
         .98, 21)
    line(slide, "2324 counts and harvest weights were halved using 2526 as the area reference.",
         1.43, 17, height=.43)
    data = results.read("roundness_comparison_by_lead")
    selected = data[data["model"].eq(results.proposed)].set_index("horizon_days").sort_index()
    overall = results.read("roundness_comparison_overall")
    selected.loc["Mean"] = selected.mean(numeric_only=True)
    for name, metric, x in (("Rolling validation MAE", "validation_mae_g_m2", .67),
                             ("Late-season test MAE", "test_mae_g_m2", 6.75)):
        textbox(slide, name, x, 1.87, 5.8, .55, 22, True)
        cols = [f"{metric}_{variant}" for variant in ("without", "with", "delta")]
        rows = [(f"{lead} d" if lead != "Mean" else "Mean",
                 f"{off:.2f}", f"{on:.2f}", f"{delta:+.2f}")
                for lead, (off, on, delta) in selected[cols].iterrows()]
        table(slide, ("Lead", "Without", "With", "ΔMAE"), rows,
              [1.04,1.53,1.49,1.64], 2.48, font=19, x=x)
    line(slide, "ΔMAE is with roundness minus without. Negative values mean lower error. Units in g/m².",
         5.29, 17)
    median = overall["test_mae_g_m2_delta"].median()
    line(slide, f"Across algorithms, median test change was {median:+.2f} g/m². For the proposed model, "
         "the average gain was small and 21-day test error rose. Use YOLO counts alone.",
         5.99, 21, True, height=1.05)


def comparison_slides(prs, results):
    first, second = results.ranking.iloc[:7], results.ranking.iloc[7:]
    for i, methods in enumerate((first, second), 1):
        slide = add_slide(prs, f"Yield-prediction algorithm comparison ({i}/2)")
        line(slide, "MAE averaged evenly over 7, 14, and 21 days, in g/m². Identical YOLO inputs and splits.",
             1.05, 20)
        grouped_bars(slide, methods["model"].tolist(),
                     {"Rolling validation": methods["validation_mae_g_m2"].tolist(),
                      "Late-season test": methods["test_mae_g_m2"].tolist()},
                     (BLUE, ORANGE), scale=178, step=40, height=4.47)
        line(slide, f"Ranks {methods['validation_rank'].min()}–{methods['validation_rank'].max()} "
             "by rolling-validation MAE.", 6.48, 19)


def proposed_slide(prs, results):
    slide = add_slide(prs, f"Proposed forecasting algorithm: {results.proposed}")
    line(slide, f"Lowest rolling-validation MAE among {len(results.ranking)} algorithms "
         f"({results.picked.validation_mae_g_m2:.2f} g/m²).", 1.06, 23, True)
    proposed = results.by_lead[results.by_lead["model"].eq(results.proposed)].set_index("horizon_days")
    rival = results.by_lead[results.by_lead["model"].eq(results.strongest_test)].set_index("horizon_days")
    rows = [(f"{h} days", f"{r.test_mae_g_m2:.1f}", f"{rival.loc[h, 'test_mae_g_m2']:.1f}",
             f"{r.test_rmse_g_m2:.1f}", f"{rival.loc[h, 'test_rmse_g_m2']:.1f}")
            for h, r in proposed.sort_index().iterrows()]
    table(slide, ("Lead", "Proposed MAE", f"{results.strongest_test} MAE", "Proposed RMSE",
                  f"{results.strongest_test} RMSE"), rows,
          [1.50,2.75,2.35,2.75,2.55], 2.17, font=19)
    line(slide, "Late-2526 test errors, g/m². Both models use YOLO counts alone.",
         4.48, 19)
    test = results.ranking.set_index("model").loc[results.strongest_test]
    line(slide, f"{results.strongest_test} had the lowest average late-season test MAE "
         f"({test.test_mae_g_m2:.2f} g/m²).", 5.44, 22, True)
    line(slide, "Each test horizon covers two harvest dates.", 6.21, 19)


def date_errors_slide(prs, results):
    slide = add_slide(prs, "Forecast error by harvest date")
    line(slide, "Mean absolute error across test plots, in g/m².", 1.03, 21)
    predictions = results.predictions
    errors = predictions.assign(
        absolute_error=(predictions["prediction_g_m2"] - predictions["yield_g_m2"]).abs(),
    )
    daily = errors.groupby(["horizon_days", "target_date", "model"])["absolute_error"].mean().unstack("model")
    dates = [f"{h} d · {d:%b} {d.day}" for h, d in daily.index]
    methods = (results.proposed, results.strongest_test)
    series = {name: daily[name].tolist() for name in methods}
    grouped_bars(slide, dates, series, (ORANGE, BLUE), scale=140, step=35)
    line(slide, "The error changes by harvest date and forecast horizon.", 6.48, 20)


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
    roundness_slide(prs, results)
    comparison_slides(prs, results)
    proposed_slide(prs, results)
    date_errors_slide(prs, results)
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
