"""Build editable meeting slides from the benchmark results."""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

TYPEFACE = "Times New Roman"
BLUE = RGBColor.from_string("1C4059")
PALE_BLUE = RGBColor.from_string("E8F0F5")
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


def table(slide, headers, rows, widths, top):
    shape = slide.shapes.add_table(len(rows)+1, len(headers), Inches(.67), Inches(top),
                                   Inches(sum(widths)), Inches(.54 * (len(rows)+1)))
    t = shape.table
    for col, width in zip(t.columns, widths):
        col.width = Inches(width)
    for i, values in enumerate([headers, *rows]):
        for j, value in enumerate(values):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if i == 0 else PALE_BLUE if i % 2 else WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(value)
            run.font.name, run.font.size, run.font.bold = TYPEFACE, Pt(21), i == 0
            run.font.color.rgb = WHITE if i == 0 else BLUE


def build_slides(output, primary, ranks, deployment, matched):
    prs = Presentation()
    prs.slide_width = Inches(13 + 1 / 3)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    cover = prs.slides.add_slide(blank)
    results = prs.slides.add_slide(blank)
    ablation = prs.slides.add_slide(blank)
    title = "Strawberry yield prediction from YOLO counts"
    prs.core_properties.title = title
    prs.core_properties.author = "Jing"
    textbox(cover, title, .65, 2.7, 12.0, .85, 36, centered=True)
    textbox(cover, "December 2, 2026", .65, 3.75, 12.0, .55, 21, centered=True)

    textbox(results, "Main findings", .54, .20, 12, .65, 26, True)
    textbox(results, "Yield per harvest in g/m². 2324 values divided by two.", .58, .98, 12, .55)
    top = ranks[ranks["dataset"].eq("YOLO available")].iloc[0]
    textbox(results, f"{top['model']} ranked first across the historical YOLO-only comparisons.",
            .58, 1.56, 12, .55, bold=True)
    test = primary[primary["scenario"].eq("2324_to_2526")]
    rows = []
    for horizon, group in test.groupby("horizon_days"):
        record = group.loc[group["mae_g_m2"].idxmin()]
        median = group.loc[group["model"].eq("Train median"), "mae_g_m2"].iloc[0]
        rows.append((f"{horizon} days", record["model"], f"{record['mae_g_m2']:.1f}", f"{median:.1f}"))
    table(results, ("Lead", "Lowest observed MAE", "YOLO", "Median"),
          rows, [2.0,4.6,2.3,2.3], 2.47)
    textbox(results, "2324 → 2526 transfer. Errors are in g/m².", .58, 4.78, 12, .45, 18)
    better = deployment.loc[deployment["mae_g_m2"].lt(deployment["baseline_mae_g_m2"]), "horizon_days"]
    if len(better) == 1:
        takeaway = f"For the frozen late-season forecasts, only {better.iloc[0]}-day MAE beat the median."
    else:
        takeaway = f"Frozen late-season forecasts beat the median in {len(better)} of three leads."
    textbox(results, takeaway, .58, 5.60, 11.7, .73, 21)

    textbox(ablation, "Does roundness improve the forecast?", .54, .20, 12, .65, 26, True)
    textbox(ablation, "Lag random forest  ·  2324 → 2526  ·  Same test plots",
            .58, 1.05, 12, .6, 23)
    fixed = matched[matched["scenario"].eq("2324_to_2526") & matched["model"].eq("Lag random forest")]
    rows = [(f"{h} days", f"{a:.1f}", f"{b:.1f}", f"{b-a:+.1f}")
            for h, a, b in fixed[["horizon_days", "YOLO", "YOLO + roundness"]].itertuples(index=False)]
    table(ablation, ("Lead", "YOLO only", "YOLO + roundness", "ΔMAE"),
          rows, [2.05,2.8,3.65,2.7], 2.00)
    textbox(ablation, "MAE in g/m². Negative change favors roundness.", .58, 4.33, 12, .45, 18)
    wins = matched["delta"].lt(0).sum()
    textbox(ablation, f"Roundness improved {wins} of {len(matched)} paired comparisons across the full benchmark.",
            .58, 5.15, 11.8, .65, 22, True)
    textbox(ablation, f"Median change across all comparisons was {matched['delta'].median():+.2f} g/m².",
            .58, 5.86, 11.8, .55, 21)
    prs.save(output)
