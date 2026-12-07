"""Assemble the English combined report as office-friendly HTML.

Convert the resulting HTML with LibreOffice to DOCX and PDF for distribution.
"""
from __future__ import annotations

from pathlib import Path

import markdown

BASE = Path(__file__).resolve().parent
OUT = BASE / "YOLO_Yield_and_Roundness_Report_20261125.html"


def section(stem: str) -> str:
    raw = (BASE / f"{stem}.md").read_text(encoding="utf-8")
    first = raw.find("\n## 1.")
    if first < 0:
        raise ValueError(f"Numbered first section missing in {stem}")
    return markdown.markdown(raw[first:], extensions=["tables"])


def main():
    intro = """<div class="cover"><h1>YOLO Strawberry Yield Forecasting and
    Canopy Roundness Ablation</h1><p class="sub">2023–24 / 2025–26 cross season study ·
    25 November 2026</p><h2>Abstract</h2>
    <p>This report forecasts the weight of one future strawberry harvest from YOLO
    counts of flowers and green, white, and pink fruit. A matched ablation tests the
    additional value of plant canopy roundness. Both counts and yield for the
    approximately 20 plant plots in 2023–24 are halved to match the approximately
    10 plant plots in 2025–26. The target is grams per ten planted plants per
    observed harvest.</p>
    <p>Development season selection produced YOLO only models with held out 7 and
    14 day MAEs of 75.2 and 81.2 g. No eligible 21 day chronological validation
    existed, so the official 21 day result uses the median baseline (103.8 g).
    Adding roundness lowered held out MAE by about 1.3 and 1.9 g for the selected
    7 and 14 day architectures, but harvest date clustered intervals include zero
    and development validation did not select it.</p>
    <p><strong>Final input: YOLO flower, green, white, and pink counts;
    no canopy roundness.</strong> Roundness describes a segmented plant canopy
    outline, not berry shape.</p></div>"""
    body = (intro + '<h1>Part I. YOLO Yield Forecasting Benchmark</h1>' +
            section("YOLO_Only_Yield_Study_20261125") +
            '<h1>Part II. Matched Canopy Roundness Ablation</h1>' +
            section("YOLO_Roundness_Comparison_20261125"))
    css = """@page{size:A4;margin:18mm 17mm;}
    body{font-family:Arial,Helvetica,sans-serif;color:#24303a;font-size:10pt;line-height:1.45;}
    h1{font-size:19pt;color:#173b5e;}h2{font-size:14pt;color:#173b5e;border-bottom:1px solid #a9bbca;margin-top:20pt;}
    h3{font-size:11.5pt;color:#245177;}p{margin:6pt 0 9pt;}table{border-collapse:collapse;width:100%;font-size:8pt;margin:10pt 0 14pt;}
    th,td{border:1px solid #afbdc8;padding:4pt;}th{background:#e2ecf3;}tr:nth-child(even){background:#f6f8fa;}
    img{max-width:95%;height:auto;}.cover{page-break-after:always;padding-top:40mm;}
    .cover h1{font-size:22pt;}.sub{font-size:12pt;color:#526778;}"""
    page = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>YOLO Yield and Roundness Report</title><style>{css}</style></head><body>{body}</body></html>'
    OUT.write_text(page, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
