"""Package one template-formatted English Word report and one editable PPTX."""
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "2026-11-25_English_Report_and_PPT"
SOURCE_DECK = HERE / "YOLO_Roundness_Expert_Update_20261125.pptx"
WORD_SOURCE = HERE / "YOLO_Yield_and_Roundness_Report_20261125.docx"
DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"

# The source deck supplies a clean, editable 16:9 layout and project artwork.
# Each list follows the visible text boxes' existing order on that slide.
SLIDES = {
    1: [
        "YOLO strawberry yield forecasting",
        "and canopy roundness",
        "2023–24 development  →  2025–26 held-out test",
        "One future harvest · 7 / 14 / 21 days ahead",
        "BerryYield  |  25 Nov 2026",
    ],
    2: [
        "Data split and forecast task",
        "BerryYield  |  25 Nov 2026", "2",
        "Development: 2023–24", "Held out: 2025–26",
        "About 20 plants per plot;", "278 / 239 / 199 pairs",
        "About 10 plants per plot;", "264 / 264 / 320 pairs",
        "2023–24 counts and yield ×0.5 → g per 10 plants per harvest.",
        "Forecast one observed harvest 7, 14, or 21 days ahead (±2 days).",
        "Validation uses only labels harvested before the forecast origin.",
        "Eligible development origins: 4 / 2 / 0 for 7 / 14 / 21 days.",
    ],
    3: [
        "Selected cross-season yield results",
        "BerryYield  |  25 Nov 2026", "3",
        "Lead", "Selected model", "Dev CV", "MAE", "Held-out test", "MAE",
        "Median", "95% CI ΔMAE",
        "7 d", "RF history", "88.0", "75.2", "76.2", "[-9.2, 5.9]",
        "14 d", "ExtraTrees current", "55.4", "81.2", "89.9", "[-33.8, 8.7]",
        "21 d", "Train median", "—", "103.8", "103.8", "[0.0, 0.0]",
        "MAE in g/10 plants/harvest. ΔMAE = selected − median; negative is better.",
        "CV origins: 4 / 2 / 0. The 21-day median is the fixed fallback.",
        "7- and 14-day intervals cross zero; all selected R² values are negative.",
    ],
    4: [
        "Architecture and ablation design",
        "BerryYield  |  25 Nov 2026", "4",
        "Fixed tabular candidates, evaluated on matched samples.",
        "1.  Inputs: current FL/G/W/P, 3-image history, or changes.",
        "2.  Baselines plus Ridge, Huber, RF, ExtraTrees, and HGB.",
        "3.  Scaling fits training data only; predictions clip at zero.",
        "4.  Roundness gains of 1.3 / 1.9 g have intervals crossing zero.",
        "No RNN or Transformer here; canopy roundness stays out of the final input.",
    ],
    5: [
        "Conclusion and next experiment",
        "BerryYield  |  25 Nov 2026", "5",
        "A reproducible benchmark, not field-ready accuracy.",
        "7- and 14-day gains are uncertain; 21 days uses the median.",
        "Next: audit live plant counts and camera geometry;",
        "freeze QC and selection before one new test season.",
        "The report includes source, split, fit, and prediction audits.",
        "Questions",
    ],
}


def make_deck(destination: Path):
    with ZipFile(SOURCE_DECK) as source, ZipFile(destination, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            for number, replacement in SLIDES.items():
                if item.filename != f"ppt/slides/slide{number}.xml":
                    continue
                root = etree.fromstring(data)
                nodes = root.findall(f".//{{{DRAWING_NS}}}t")
                if len(nodes) != len(replacement):
                    raise ValueError(
                        f"Slide {number}: expected {len(replacement)} text runs, got {len(nodes)}"
                    )
                for node, value in zip(nodes, replacement):
                    node.text = value
                data = etree.tostring(root, encoding="UTF-8", xml_declaration=True)
                break
            target.writestr(item, data)
    with ZipFile(destination) as deck:
        assert all(
            f"ppt/slides/slide{number}.xml" in deck.namelist()
            for number in SLIDES
        )


def main():
    if not WORD_SOURCE.is_file() or not SOURCE_DECK.is_file():
        raise FileNotFoundError("Generate the English Word source and deck first")
    OUT.mkdir(exist_ok=True)
    existing = {p.name for p in OUT.iterdir()}
    allowed = {"BerryYield_Report_2026-11-25.docx",
               "BerryYield_Presentation_2026-11-25.pptx",
               "BerryYield_Report_2026-11-25.pdf"}
    if existing - allowed:
        raise ValueError(f"Unexpected files in delivery folder: {sorted(existing - allowed)}")
    from .build_word_in_reference_format import main as make_word
    make_word()
    report_out = OUT / "BerryYield_Report_2026-11-25.docx"
    deck_out = OUT / "BerryYield_Presentation_2026-11-25.pptx"
    make_deck(deck_out)
    legacy_pdf = OUT / "BerryYield_Report_2026-11-25.pdf"
    if legacy_pdf.exists():
        legacy_pdf.unlink()
    print(report_out)
    print(deck_out)


if __name__ == "__main__":
    main()
