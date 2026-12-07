"""Place the English 11-25 study in Jing's 11-10 Weekly Report Word format."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "Jing-2026-1110-yield prediction new data.docx"
CONTENT = Path(__file__).resolve().parent / "YOLO_Yield_and_Roundness_Report_20261125.docx"
DELIVERY = ROOT / "2026-11-25_English_Report_and_PPT"
OUTPUT = DELIVERY / "BerryYield_Report_2026-11-25.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PR = "http://schemas.openxmlformats.org/package/2006/relationships"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
q = lambda name: f"{{{W}}}{name}"


def set_visible_text(element, value: str):
    nodes = list(element.iter(q("t")))
    if not nodes:
        raise ValueError("Template element has no text node")
    nodes[0].text = value
    for node in nodes[1:]:
        node.text = ""


def text_of(element) -> str:
    return "".join(node.text or "" for node in element.iter(q("t")))


def style_paragraph(paragraph, in_table=False, header=False):
    original = paragraph.find(q("pPr"))
    old_style = original.find(q("pStyle")) if original is not None else None
    old_name = old_style.get(q("val")) if old_style is not None else "TextBody"
    contents = text_of(paragraph).strip()
    caption = contents.startswith("Figure ")
    image = bool(paragraph.findall(f".//{{{A}}}blip"))
    heading = old_name in ("Heading1", "Heading2", "Heading3")
    style = ("TableHeading" if header else "TableContents") if in_table else (
        "Heading2" if old_name in ("Heading1", "Heading2") else
        "Heading3" if old_name == "Heading3" else "BodyText"
    )
    if original is not None:
        paragraph.remove(original)
    ppr = etree.Element(q("pPr"))
    pst = etree.SubElement(ppr, q("pStyle"))
    pst.set(q("val"), style)
    if image or caption:
        jc = etree.SubElement(ppr, q("jc"))
        jc.set(q("val"), "center")
    if old_name == "Heading1" and contents.startswith("Part II"):
        etree.SubElement(ppr, q("pageBreakBefore"))
    paragraph.insert(0, ppr)

    for run in paragraph.findall(f".//{q('r')}"):
        old = run.find(q("rPr"))
        was_bold = old is not None and old.find(q("b")) is not None
        was_italic = old is not None and old.find(q("i")) is not None
        if old is not None:
            run.remove(old)
        rpr = etree.Element(q("rPr"))
        fonts = etree.SubElement(rpr, q("rFonts"))
        for key in ("ascii", "hAnsi", "cs", "eastAsia"):
            fonts.set(q(key), "Times New Roman")
        if heading or header or was_bold:
            etree.SubElement(rpr, q("b"))
        if old_name in ("Heading1", "Heading2") and not in_table:
            underline = etree.SubElement(rpr, q("u"))
            underline.set(q("val"), "single")
        if caption or was_italic:
            etree.SubElement(rpr, q("i"))
        color = etree.SubElement(rpr, q("color"))
        color.set(q("val"), "FFFFFF" if header else "606060" if caption else "000000")
        size = etree.SubElement(rpr, q("sz"))
        size.set(q("val"), "18" if in_table or caption else "20" if heading else "22")
        run.insert(0, rpr)


def style_table(table):
    width = 9360  # 6.5 inches, matching the reference report's text width.
    props = table.find(q("tblPr"))
    if props is None:
        props = etree.Element(q("tblPr"))
        table.insert(0, props)
    tblw = props.find(q("tblW"))
    if tblw is None:
        tblw = etree.SubElement(props, q("tblW"))
    tblw.set(q("w"), str(width))
    tblw.set(q("type"), "dxa")
    for tag in ("tblBorders", "tblInd"):
        child = props.find(q(tag))
        if child is not None:
            props.remove(child)
    grid = table.find(q("tblGrid"))
    if grid is not None:
        columns = grid.findall(q("gridCol"))
        old = [int(c.get(q("w"), "1")) for c in columns]
        factor = width / max(sum(old), 1)
        for col, amount in zip(columns, old):
            col.set(q("w"), str(max(320, round(amount * factor))))
    else:
        factor = 1
    for ri, row in enumerate(table.findall(q("tr"))):
        if ri == 0:
            trpr = row.find(q("trPr"))
            if trpr is None:
                trpr = etree.Element(q("trPr"))
                row.insert(0, trpr)
            etree.SubElement(trpr, q("tblHeader"))
        for cell in row.findall(q("tc")):
            tcpr = cell.find(q("tcPr"))
            if tcpr is not None:
                for child in list(tcpr):
                    if etree.QName(child).localname in ("shd", "tcBorders"):
                        tcpr.remove(child)
                tcw = tcpr.find(q("tcW"))
                if tcw is not None and tcw.get(q("type")) == "dxa":
                    tcw.set(q("w"), str(max(320, round(int(tcw.get(q("w"), "1")) * factor))))
            for paragraph in cell.findall(q("p")):
                style_paragraph(paragraph, in_table=True, header=(ri == 0))


def fit_pictures(element):
    max_width = round(6.2 * 914400)
    for inline in element.findall(f".//{{{WP}}}inline"):
        extent = inline.find(f"{{{WP}}}extent")
        if extent is None:
            continue
        cx, cy = int(extent.get("cx")), int(extent.get("cy"))
        if cx <= max_width:
            continue
        factor = max_width / cx
        new_cx, new_cy = max_width, round(cy * factor)
        extent.set("cx", str(new_cx))
        extent.set("cy", str(new_cy))
        for shape_extent in inline.findall(f".//{{{A}}}xfrm/{{{A}}}ext"):
            shape_extent.set("cx", str(new_cx))
            shape_extent.set("cy", str(new_cy))


def update_cover(body):
    cover = {
        8: "Completed the YOLO-only strawberry yield forecasting study for the 2023–24 and 2025–26 seasons.",
        9: "Converted YOLO counts and harvest weights to ten-plant equivalents and audited the source records.",
        10: "Selected models by chronological development-season validation and tested the held-out season.",
        11: "Compared current, historical and change features across fixed regression models.",
        12: "Tested plant canopy roundness on the same samples as the YOLO-only models.",
        14: "Only two development harvest dates were eligible at 14 days and none at 21 days; test gains were uncertain.",
        16: "Collect a complete new season with actual live-plant counts and consistent imaging.",
        17: "Freeze image QC, feature definitions and model selection before evaluating that season.",
        19: "YOLO yield prediction: independent cross-season study and roundness ablation",
    }
    for index, value in cover.items():
        set_visible_text(body[index], value)
    rows = body[4].findall(q("tr"))
    entries = [
        "Real-time Automated Strawberry Yield Prediction System",
        "From: 11.10.2026    To: 11.25.2026",
        "Jing",
        "11.25.2026",
    ]
    for row, value in zip(rows, entries):
        set_visible_text(row.findall(q("tc"))[1], value)


def main():
    DELIVERY.mkdir(exist_ok=True)
    with ZipFile(TEMPLATE) as template, ZipFile(CONTENT) as content:
        reference_doc = etree.fromstring(template.read("word/document.xml"))
        reference_body = reference_doc.find(q("body"))
        update_cover(reference_body)
        # Keep the template's first page and its page-break heading at index 19.
        for child in list(reference_body)[20:-1]:
            reference_body.remove(child)

        source_doc = etree.fromstring(content.read("word/document.xml"))
        source_body = source_doc.find(q("body"))
        imported = [deepcopy(node) for node in list(source_body)[2:-1]]
        for node in imported:
            if node.tag == q("p"):
                style_paragraph(node)
                fit_pictures(node)
            elif node.tag == q("tbl"):
                style_table(node)
            reference_body.insert(len(reference_body)-1, node)

        # Add the new figures to the template package without changing its
        # laboratory header, page-number footer, styles, or section geometry.
        rels_path = "word/_rels/document.xml.rels"
        reference_rels = etree.fromstring(template.read(rels_path))
        source_rels = etree.fromstring(content.read(rels_path))
        added_media = {}
        old_to_new = {}
        next_id = 100
        for rel in source_rels.findall(f"{{{PR}}}Relationship"):
            if not rel.get("Type", "").endswith("/image"):
                continue
            old_id = rel.get("Id")
            old_path = "word/" + rel.get("Target")
            extension = Path(old_path).suffix
            new_id = f"rId{next_id}"
            new_name = f"report_20261125_{next_id}{extension}"
            next_id += 1
            added_media[f"word/media/{new_name}"] = content.read(old_path)
            item = etree.SubElement(reference_rels, f"{{{PR}}}Relationship")
            item.set("Id", new_id)
            item.set("Type", rel.get("Type"))
            item.set("Target", f"media/{new_name}")
            old_to_new[old_id] = new_id
        for node in imported:
            for blip in node.findall(f".//{{{A}}}blip"):
                old_id = blip.get(f"{{{R}}}embed")
                if old_id:
                    blip.set(f"{{{R}}}embed", old_to_new[old_id])
        if len(added_media) != 5:
            raise AssertionError(f"Expected five report figures, got {len(added_media)}")

        with ZipFile(OUTPUT, "w") as output:
            for item in template.infolist():
                data = template.read(item.filename)
                if item.filename == "word/document.xml":
                    data = etree.tostring(reference_doc, encoding="UTF-8", xml_declaration=True)
                elif item.filename == rels_path:
                    data = etree.tostring(reference_rels, encoding="UTF-8", xml_declaration=True)
                output.writestr(item, data)
            for name, data in added_media.items():
                output.writestr(name, data)
    with ZipFile(OUTPUT) as check:
        assert len([name for name in check.namelist() if name.startswith("word/media/")]) >= 29
    print(OUTPUT)


if __name__ == "__main__":
    main()
