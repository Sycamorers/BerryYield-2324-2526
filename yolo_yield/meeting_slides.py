"""Build editable meeting slides from the completed benchmark."""

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from .comparison_results import FixedResults, HORIZONS, OTHER_SPLITS, ROUNDNESS, YOLO

TYPEFACE = "Times New Roman"
BLACK = RGBColor.from_string("000000")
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
    run.font.color.rgb = BLACK
    return box


def line(slide, text, y, size=22, bold=False, height=.60):
    return textbox(slide, text, .60, y, 12.1, height, size, bold)


def table(slide, headers, rows, widths, top, *, font=21, row_height=.54, emphasis=None):
    values_by_row = [headers, *rows]
    shape = slide.shapes.add_table(len(values_by_row), len(headers), Inches(.68), Inches(top),
                                   Inches(sum(widths)), Inches(row_height * len(values_by_row)))
    t = shape.table
    t.first_row = False
    t.horz_banding = False
    for column, width in zip(t.columns, widths):
        column.width = Inches(width)
    for i, values in enumerate(values_by_row):
        t.rows[i].height = Inches(row_height)
        for j, value in enumerate(values):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE
            cell.margin_top = cell.margin_bottom = Inches(.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if i in (0, len(values_by_row) - 1):
                border = OxmlElement("a:lnB")
                border.set("w", "8500")
                fill = OxmlElement("a:solidFill")
                color = OxmlElement("a:srgbClr")
                color.set("val", "000000")
                fill.append(color)
                border.append(fill)
                cell._tc.get_or_add_tcPr().insert(0, border)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(value)
            run.font.name, run.font.size = TYPEFACE, Pt(font)
            run.font.bold = i == 0 or values[0] == emphasis
            run.font.color.rgb = BLACK


def add_slide(prs, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    line(slide, title, .22, 28, True)
    return slide


def roundness_slide(prs, results):
    slide = add_slide(prs, "Does roundness improve yield prediction?")
    line(slide, "Fixed validation set from the February 9 and 16 scans. Both fits use the same plots.",
         1.02, 21)
    leads = results.roundness_leads
    rows = [(f"{h} days", f"{off:.2f}", f"{on:.2f}", f"{delta:+.2f}")
            for h, off, on, delta in leads[["horizon_days", YOLO, ROUNDNESS, "delta_mae_g_m2"]]
            .itertuples(index=False, name=None)]
    table(slide, ("Lead", "YOLO without roundness", "YOLO with roundness", "ΔMAE"), rows,
          [1.45,4.08,4.08,2.30], 2.03, font=22)
    line(slide, f"{results.winner} validation MAE in g/m². Negative ΔMAE favors adding roundness.",
         4.58, 18)
    line(slide, "Adding roundness lowered validation MAE at all three lead times.", 5.51, 24, True)
    line(slide, "Each lead covers two harvest dates.", 6.36, 18)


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


def models_slide(prs, results):
    slide = add_slide(prs, "Validation errors by forecast lead")
    line(slide, "MAE in g/m². +R means YOLO with roundness.", .94, 19)
    values = results.validation_by_lead
    headers = ("Model", *(label for h in HORIZONS for label in (f"{h} d YOLO", f"{h} d +R")))
    rows = [(model, *(f"{value:.2f}" for value in scores))
            for model, scores in zip(values.index, values.to_numpy())]
    table(slide, headers, rows, [2.7, *([1.53] * 6)], 1.52, font=16.5, row_height=.335,
          emphasis=results.winner)
    line(slide, f"Proposed model: {results.winner} with YOLO counts and canopy roundness.",
         6.75, 19, True)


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
    data = results.roundness_by_split
    rows = [(label, *(f"{data.loc[(key, h), YOLO]:.2f} → {data.loc[(key, h), ROUNDNESS]:.2f}"
                      for h in HORIZONS)) for key, label in OTHER_SPLITS.items()]
    table(slide, ("Split", "7 days", "14 days", "21 days"),
          rows, [3.8,2.7,2.7,2.7], 2.03, font=19)
    line(slide, f"Each cell shows {results.winner} MAE in g/m², from YOLO only to YOLO + roundness.",
         4.54, 18)
    line(slide, "The January check uses a fixed block of scans. The two transfer checks swap seasons.",
         5.45, 19)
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
