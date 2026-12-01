"""Build editable meeting slides from the completed benchmark."""

import argparse
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_DATA_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

TYPEFACE = "Times New Roman"
BLUE = RGBColor.from_string("1C4059")
PALE_BLUE = RGBColor.from_string("E8F0F5")
ORANGE = RGBColor.from_string("A45D28")
GRAY = RGBColor.from_string("8A949B")
WHITE = RGBColor.from_string("FFFFFF")
HORIZONS = (7, 14, 21)
SCENARIOS = {
    "2324_to_2526": "2324 → 2526",
    "2526_to_2324": "2526 → 2324",
    "within_2324": "Within 2324",
    "within_2526": "Within 2526",
}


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


def summary_slide(prs, ranking, comparisons):
    slide = add_slide(prs, "Main findings")
    count = len(comparisons)
    wins = int(comparisons["delta_mae_g_m2"].lt(0).sum())
    delta = comparisons["delta_mae_g_m2"].median()
    top = ranking[ranking["dataset"].eq("YOLO available")].iloc[0]
    items = [
        ("Study design", "16 predictive models and 3 baselines at 7, 14, and 21 days. Yield is g/m² per harvest."),
        ("Best overall YOLO ranking", f"{top['model']} ranked first on average across "
         f"{int(top['settings'])} eligible season–lead settings."),
        ("Effect of adding roundness", f"MAE improved in {wins} of {count} matched comparisons. "
         f"The median change was {delta:+.2f} g/m²."),
    ]
    for i, (heading, body) in enumerate(items):
        top = 1.18 + 1.56 * i
        line(slide, heading, top, 23, True)
        line(slide, body, top + .46, 22, height=.85)
    line(slide, "2324 harvest mass and YOLO counts were halved using 2526 as the 1 m² reference.",
         6.32, 18)


def roundness_measurement_slide(prs, traits, associations):
    slide = add_slide(prs, "Canopy roundness and observed yield")
    line(slide, "Canopy roundness = 4π × mask area ÷ perimeter², averaged over plant masks in a plot.",
         1.04, 22)
    line(slide, "Roundness is dimensionless. A value closer to 1 indicates a more circular canopy mask.",
         1.68, 20)
    corr = associations[associations["dataset"].eq("Matched traits") &
                        associations["feature"].eq("roundness")]
    by_lead = corr.pivot(index="season", columns="horizon_days", values="pearson_r")
    rows = []
    for season, group in traits.groupby("season"):
        q1, median, q3 = group["roundness"].quantile([.25, .5, .75])
        rows.append((season, len(group), f"{median:.3f}", f"{q1:.3f}–{q3:.3f}",
                     *(f"{by_lead.loc[season, horizon]:+.2f}" for horizon in HORIZONS)))
    table(slide, ("Season", "Plot-scans", "Median", "Middle 50%", "7 d r", "14 d r", "21 d r"),
          rows, [1.1,1.7,1.5,2.5,1.65,1.65,1.65], 2.56, font=19)
    line(slide, "Pearson r relates scan-date roundness to measured yield at the future harvest.",
         4.35, 18)
    lead7 = by_lead.loc["2526", 7]
    line(slide, f"2526 had higher median roundness and a stronger 7-day association (r = {lead7:+.2f}).",
         5.13, 22, True, height=.85)
    line(slide, "Mask quality and camera angle can influence this association.", 6.10, 19)


def roundness_grid_slide(prs, paired):
    slide = add_slide(prs, "Roundness gains vary by season and lead")
    line(slide, "Each cell gives median ΔMAE and how many of the 16 models improved.", 1.03)
    p = paired.groupby(["scenario", "horizon_days"])["delta_mae_g_m2"].agg(
        change="median", wins=lambda values: values.lt(0).sum(),
    )
    rows = []
    for scenario, label in SCENARIOS.items():
        cells = []
        for h in HORIZONS:
            if (scenario, h) in p.index:
                result = p.loc[(scenario, h)]
                cells.append(f"{result['change']:+.2f}  ({int(result['wins'])}/16)")
            else:
                cells.append("—")
        rows.append((label, *cells))
    table(slide, ("Setting", "7 days", "14 days", "21 days"),
          rows, [3.05,2.95,2.95,2.95], 2.00)
    line(slide, "ΔMAE = YOLO + roundness minus YOLO alone. Negative values favor roundness.",
         4.98, 18)
    forward = p.loc[("2324_to_2526", 14)]
    line(slide, f"At 14 days, roundness helped {int(forward['wins'])}/16 models in 2324 → 2526 transfer.",
         5.70, 22, True)
    line(slide, "Within 2324 at 21 days had too few earlier harvest dates for an eligible fit.",
         6.47, 17)


def roundness_model_slide(prs, paired):
    slide = add_slide(prs, "With and without roundness on the same plots")
    line(slide, "Lag random forest trained on 2324 and evaluated on 2526.", 1.03)
    fixed = paired[paired["scenario"].eq("2324_to_2526") &
                   paired["model"].eq("Lag random forest")].sort_values("horizon_days")
    rows = [(f"{r.horizon_days} days", f"{r.yolo_mae_g_m2:.2f}", f"{r.roundness_mae_g_m2:.2f}",
             f"{r.delta_mae_g_m2:+.2f}", f"[{r.interval_low:+.2f}, {r.interval_high:+.2f}]", r.pairs)
            for r in fixed.itertuples(index=False)]
    table(slide, ("Lead", "YOLO alone", "YOLO + roundness", "ΔMAE", "95% interval", "Pairs"),
          rows, [1.25,2.0,2.75,1.4,2.95,1.5], 2.0, font=20)
    line(slide, "Errors in g/m². The interval uses 2,000 paired resamples of harvest dates.",
         4.40, 18)
    line(slide, "The observed 21-day improvement was 1.18 g/m². All three intervals include zero.",
         5.23, 22, True, height=.9)
    line(slide, "YOLO inputs, training seasons, and evaluation plots were identical in both fits.",
         6.29, 18)


def transfer_slide(prs, metrics):
    slide = add_slide(prs, "Yield forecasts across models")
    line(slide, "Train on 2324, test on 2526. All listed models use the same evaluation plots.",
         1.00, 21)
    test = metrics[metrics["dataset"].eq("YOLO available") & metrics["feature_set"].eq("YOLO") &
                   metrics["scenario"].eq("2324_to_2526")]
    scores = test.pivot(index="model", columns="horizon_days", values="mae_g_m2")
    models = ("Extra trees", "LSTM", "Lag ridge", "Lag random forest",
              "Random forest", "Transformer", "Train median")
    rows = [(name, *(f"{scores.loc[name, h]:.1f}" for h in HORIZONS)) for name in models]
    table(slide, ("Model", "7-day MAE", "14-day MAE", "21-day MAE"),
          rows, [4.25,2.55,2.55,2.55], 1.75, font=20, row_height=.51)
    best = scores.idxmin()
    line(slide, f"Lowest observed MAE in g/m²: {best[7]} at 7 days, {best[14]} at 14, "
         f"and {best[21]} at 21.", 6.03, 20, True)
    line(slide, "These rankings describe the transfer test. Model selection used rolling validation.",
         6.67, 17)


def holdout_slide(prs, deployment):
    slide = add_slide(prs, "Selected forecasts on the late-season test")
    line(slide, "Models were selected on earlier harvests and frozen for the February 9 and 16 scan dates.",
         1.01, 21, height=.75)
    names = {
        "Log ridge / current_immature": "Log ridge, current counts",
        "Ridge 20 / history": "Ridge, three-scan history",
        "Log ridge / history": "Log ridge, three-scan history",
    }
    rows = [(f"{r.horizon_days} days", names.get(r.model, r.model),
             f"{r.mae_g_m2:.1f} / {r.baseline_mae_g_m2:.1f}",
             f"{r.rmse_g_m2:.1f} / {r.baseline_rmse_g_m2:.1f}")
            for r in deployment.sort_values("horizon_days").itertuples(index=False)]
    table(slide, ("Lead", "Selected YOLO model", "MAE model / median", "RMSE model / median"),
          rows, [1.30,4.50,3.05,3.05], 2.05, font=19)
    line(slide, "All errors in g/m². Each lead covers 80 plot–harvest pairs on two harvest dates.",
         4.47, 18)
    line(slide, "The 21-day forecast had lower MAE. All three forecasts had lower RMSE.",
         5.28, 23, True)
    line(slide, "The results reflect the two late-season test dates per lead.", 6.23, 19)


def observed_slide(prs, predictions):
    slide = add_slide(prs, "Measured yield versus forecast yield")
    line(slide, "Mean yield per harvest date in g/m² on the late-2526 test.", 1.00, 21)
    columns = ["yield_g_m2", "prediction_g_m2", "baseline_g_m2"]
    daily = predictions.groupby(["horizon_days", "target_date"])[columns].mean()
    chart_data = CategoryChartData()
    chart_data.categories = [f"{h} d · {date:%b} {date.day}" for h, date in daily.index]
    for label, column in zip(("Measured yield", "YOLO forecast", "Median baseline"), columns):
        chart_data.add_series(label, daily[column].tolist())
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(.67), Inches(1.75),
                                   Inches(11.85), Inches(4.62), chart_data).chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False
    chart.legend.font.name = TYPEFACE
    chart.legend.font.size = Pt(15)
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = 240
    chart.value_axis.major_unit = 60
    chart.value_axis.tick_labels.font.name = TYPEFACE
    chart.value_axis.tick_labels.font.size = Pt(13)
    chart.category_axis.tick_labels.font.name = TYPEFACE
    chart.category_axis.tick_labels.font.size = Pt(15)
    plot = chart.plots[0]
    plot.has_data_labels = True
    plot.data_labels.position = XL_DATA_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.number_format = "0"
    plot.data_labels.font.name = TYPEFACE
    plot.data_labels.font.size = Pt(12)
    for series, color in zip(chart.series, (BLUE, ORANGE, GRAY)):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color
    line(slide, "The 7-day forecast tracked February 23 closely. It underpredicted February 16.",
         6.49, 20, True)


def build_slides(analysis, output):
    prs = Presentation()
    prs.slide_width = Inches(13 + 1 / 3)
    prs.slide_height = Inches(7.5)
    cover = prs.slides.add_slide(prs.slide_layouts[6])
    title = "Strawberry yield prediction from YOLO counts"
    prs.core_properties.title = title
    prs.core_properties.author = "Jing"
    textbox(cover, title, .65, 2.7, 12.0, .85, 36, centered=True)
    textbox(cover, "December 2, 2026", .65, 3.75, 12.0, .55, 21, centered=True)
    ranking = pd.read_csv(analysis / "rankings.csv")
    paired = pd.read_csv(analysis / "roundness_paired_intervals.csv")
    traits = pd.read_csv(analysis / "matched_trait_observations.csv", dtype={"season": str})
    associations = pd.read_csv(analysis / "yield_associations.csv", dtype={"season": str})
    metrics = pd.read_csv(analysis / "benchmark_metrics.csv")
    deployment = pd.read_csv(analysis / "deployment/metrics.csv")
    predictions = pd.read_csv(analysis / "deployment/holdout_predictions.csv", parse_dates=["target_date"])

    summary_slide(prs, ranking, paired)
    roundness_measurement_slide(prs, traits, associations)
    roundness_grid_slide(prs, paired)
    roundness_model_slide(prs, paired)
    transfer_slide(prs, metrics)
    holdout_slide(prs, deployment)
    observed_slide(prs, predictions)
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
