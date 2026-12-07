"""Minimal, editable 16:9 presentation based on the latest meeting deck."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parents[1] / "previous meetings/Real-time automated strawberry yield prediction system_jing_260828.pptx"
OUT = HERE / "YOLO_Roundness_Expert_Update_20261125.pptx"
DATA = HERE / "roundness_comparison/paired_mae.csv"
INK = RGBColor(30, 35, 40)
MUTED = RGBColor(85, 94, 102)
RED = RGBColor(154, 52, 48)
LIGHT = RGBColor(226, 226, 226)


def txt(slide, x, y, w, h, content, size=22, bold=False, color=INK,
        font="Times New Roman", align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(.02)
    tf.margin_top = tf.margin_bottom = Inches(.01)
    p = tf.paragraphs[0]
    p.alignment = align
    p.text = content
    p.font.name = font; p.font.size = Pt(size); p.font.bold = bold; p.font.color.rgb = color
    return box


def line(slide, x1, y, x2, color=INK, thickness=.012):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x1), Inches(y), Inches(x2-x1), Inches(thickness))
    shape.fill.solid(); shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def slide_base(prs, heading, number):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
    txt(slide, .65, .35, 12, .52, heading, size=25, bold=True)
    line(slide, .65, .94, 12.68)
    txt(slide, .65, 7.13, 6.0, .18, "BerryYield  |  25 Nov 2026", size=9, color=MUTED)
    txt(slide, 12.15, 7.13, .5, .18, str(number), size=9, color=MUTED, align=PP_ALIGN.RIGHT)
    return slide


def metrics():
    frame = pd.read_csv(DATA)
    return {(r.scenario, r.horizon_days, r.model): r for r in frame.itertuples(index=False)}


def main():
    prs = Presentation(str(TEMPLATE))
    # Keep the latest deck's widescreen master and theme, replacing its content.
    for item in list(prs.slides._sldIdLst):
        prs.part.drop_rel(item.rId)
        prs.slides._sldIdLst.remove(item)
    assert round(prs.slide_width / prs.slide_height, 3) == round(16/9, 3)
    with ZipFile(TEMPLATE) as z:
        strawberry = BytesIO(z.read("ppt/media/image2.png"))
        uf = BytesIO(z.read("ppt/media/image4.png"))
        pal = BytesIO(z.read("ppt/media/image3.png"))
    m = metrics()

    # Slide 1: title, using the source deck's restrained strawberry and logos.
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
    s.shapes.add_picture(strawberry, Inches(10.65), Inches(.48), width=Inches(2.0))
    txt(s, .82, 1.72, 10.6, 1.32, "Does canopy roundness improve\nYOLO yield forecasts?", size=33, bold=True)
    line(s, .85, 3.28, 12.5)
    txt(s, .85, 3.66, 11.4, .5, "Paired ablation  |  2023–24 training → 2025–26 test", size=21)
    txt(s, .85, 4.35, 11.4, .42, "Outcome: retain the YOLO-only model", size=19, bold=True, color=RED)
    s.shapes.add_picture(uf, Inches(.83), Inches(5.88), width=Inches(2.6))
    s.shapes.add_picture(pal, Inches(3.73), Inches(5.82), width=Inches(1.16))
    txt(s, .85, 7.08, 6, .23, "BerryYield  |  25 Nov 2026", size=10, color=MUTED)

    # Slide 2: task and precise biological definition.
    s = slide_base(prs, "What changed in the model?", 2)
    txt(s, .85, 1.36, 4.8, .4, "YOLO only", size=25, bold=True)
    txt(s, 7.05, 1.36, 5.4, .4, "YOLO + roundness", size=25, bold=True)
    txt(s, .85, 2.07, 4.8, 1.05, "Flower · green · white · pink\nfruit counts", size=23)
    txt(s, 7.05, 2.07, 5.2, 1.1, "Same counts + mean canopy-mask\ncircularity", size=23)
    txt(s, .85, 3.43, 11.45, .78, "Roundness = 4π × canopy-mask area / perimeter²; averaged across plants.", size=20, bold=True)
    txt(s, .85, 4.38, 11.45, .5, "It describes the plant canopy outline, not berry shape.", size=20, color=RED)
    line(s, .85, 5.22, 12.28, color=LIGHT)
    txt(s, .85, 5.53, 11.45, .48, "Same plots and harvests · 7, 14 and 21 days ahead", size=19)
    txt(s, .85, 6.03, 11.45, .52, "2023–24 yield and counts ÷ 2 → g per 10 plants per harvest", size=19)

    # Slide 3: exact paired result table, all elements editable.
    s = slide_base(prs, "Paired errors on identical samples", 3)
    columns = [(.78, .72, "Lead"), (1.57, 2.18, "Model"), (3.89, 2.02, "Train CV\nY / Y+R"),
               (6.05, 2.15, "Held-out test\nY / Y+R"), (8.34, 1.17, "ΔMAE"), (9.67, 2.68, "95% CI")]
    for x, w, label in columns:
        txt(s, x, 1.35, w, .76, label, size=17, bold=True)
    line(s, .78, 2.13, 12.38, color=LIGHT)
    cases = [(7, "RF history", "7 d"), (14, "ExtraTrees current", "14 d"), (21, "Ridge history", "21 d*")]
    for i, (h, model, label) in enumerate(cases):
        y = 2.41 + 1.05*i
        val = m.get(("forward_2324", h, model))
        test = m[("transfer_2324_to_2526", h, model)]
        values = [label, model, "—" if val is None else f"{val.MAE_yolo:.1f} / {val.MAE_yolo_roundness:.1f}",
                  f"{test.MAE_yolo:.1f} / {test.MAE_yolo_roundness:.1f}",
                  f"{test.delta_roundness_minus_yolo_g:+.1f}",
                  f"[{test.bootstrap_95_low:+.1f}, {test.bootstrap_95_high:+.1f}]"]
        for (x, w, _), value in zip(columns, values):
            txt(s, x, y, w, .57, value, size=17, bold=(i<2 and x==8.34), color=RED if i<2 and x==8.34 else INK)
        line(s, .78, y+.83, 12.38, color=LIGHT)
    txt(s, .8, 5.72, 11.9, .42, "ΔMAE = with roundness − YOLO only (g/10 plants/harvest); negative is better.", size=14, color=MUTED)
    txt(s, .8, 6.20, 11.9, .42, "Train CV: 4 / 2 / 0 harvest dates at 7 / 14 / 21 days; *21-day Ridge is exploratory.", size=14, color=MUTED)
    txt(s, .8, 6.68, 11.9, .32, "Both 7- and 14-day confidence intervals include zero.", size=16, bold=True)

    # Slide 4: expert interpretation, preserving nuance.
    s = slide_base(prs, "What does roundness tell us?", 4)
    txt(s, .88, 1.48, 11.55, .65, "A small test gain is not a stable gain.", size=28, bold=True, color=RED)
    bullets = [
        "Training-season CV selected YOLO only at 7 and 14 days.",
        "Held-out gains were 1.3 and 1.9 g; date-cluster CIs crossed zero.",
        "Within 2025–26 updates, roundness slightly increased error.",
        "Mean roundness shifted from 0.247 to 0.346 (7-day samples).",
    ]
    for i, line_text in enumerate(bullets):
        txt(s, 1.02, 2.54 + i*.83, 11.3, .62, f"{i+1}.  {line_text}", size=21)
    txt(s, 1.02, 6.22, 11.3, .53, "Canopy shape remains biologically interesting; this image feature is not yet a reliable forecast input.", size=17, color=MUTED)

    # Slide 5: one actionable conclusion.
    s = slide_base(prs, "Decision and next test", 5)
    txt(s, .9, 1.46, 11.5, .72, "Keep YOLO flower / green / white / pink counts.", size=28, bold=True, color=RED)
    txt(s, .9, 2.67, 11.4, .48, "No roundness in the selected 7- or 14-day model.", size=22)
    txt(s, .9, 3.65, 11.4, .84, "Next: one new fully labeled season with fixed camera geometry\nand audited canopy segmentation.", size=22)
    txt(s, .9, 5.08, 10.3, .57, "Freeze the feature rule before evaluating that season.", size=20, bold=True)
    line(s, .9, 6.14, 12.38)
    txt(s, .9, 6.45, 7.5, .48, "Questions", size=21)
    s.shapes.add_picture(strawberry, Inches(10.65), Inches(5.82), width=Inches(1.67))

    prs.save(str(OUT))
    assert len(Presentation(str(OUT)).slides) == 5
    print(OUT)


if __name__ == "__main__":
    main()
