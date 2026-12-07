"""Build portable English DOCX/PDF deliverables using LibreOffice."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

from lxml import etree

from . import build_combined_word, build_report, build_roundness_report

BASE = Path(__file__).resolve().parent
MAIN = "YOLO_Only_Yield_Study_20261125"
ROUND = "YOLO_Roundness_Comparison_20261125"
COMBINED = "YOLO_Yield_and_Roundness_Report_20261125"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
DRAW_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def convert(source: Path, outdir: Path, fmt: str, profile: Path, env: dict[str, str]) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    command = [
        "libreoffice", f"-env:UserInstallation={profile.as_uri()}",
        "--headless", "--convert-to",
        "docx:Office Open XML Text" if fmt == "docx" else "pdf",
        "--outdir", str(outdir), str(source),
    ]
    subprocess.run(command, check=True, env=env, capture_output=True, text=True)
    output = outdir / f"{source.stem}.{fmt}"
    if not output.is_file() or not output.stat().st_size:
        raise RuntimeError(f"LibreOffice did not create {output}")
    return output


def embed_linked_images(source: Path, destination: Path):
    """LibreOffice HTML import links images; package them into the DOCX."""
    with ZipFile(source) as original:
        rels_path = "word/_rels/document.xml.rels"
        doc_path = "word/document.xml"
        rels = etree.fromstring(original.read(rels_path))
        document = etree.fromstring(original.read(doc_path))
        additions = {}
        for relationship in rels.findall(f"{{{REL_NS}}}Relationship"):
            if relationship.get("Type", "").endswith("/image") and relationship.get("TargetMode") == "External":
                uri = relationship.get("Target")
                if not uri.startswith("file://"):
                    raise ValueError(f"Unexpected image URI: {uri}")
                from urllib.parse import unquote, urlparse
                image_path = Path(unquote(urlparse(uri).path))
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                rid = relationship.get("Id")
                name = f"image_{rid}{image_path.suffix}"
                additions[f"word/media/{name}"] = image_path.read_bytes()
                relationship.set("Target", f"media/{name}")
                del relationship.attrib["TargetMode"]
                for blip in document.findall(f".//{{{DRAW_NS}}}blip"):
                    key = f"{{{DOC_REL_NS}}}link"
                    if blip.get(key) == rid:
                        del blip.attrib[key]
                        blip.set(f"{{{DOC_REL_NS}}}embed", rid)
        if not additions:
            raise AssertionError("No report figures were found for embedding")
        with ZipFile(destination, "w") as packaged:
            for item in original.infolist():
                data = original.read(item.filename)
                if item.filename == rels_path:
                    data = etree.tostring(rels, xml_declaration=True, encoding="UTF-8")
                elif item.filename == doc_path:
                    data = etree.tostring(document, xml_declaration=True, encoding="UTF-8")
                packaged.writestr(item, data)
            for name, data in additions.items():
                packaged.writestr(name, data)
    with ZipFile(destination) as check:
        assert len([n for n in check.namelist() if n.startswith("word/media/")]) == len(additions)


def main():
    build_report.main()
    build_roundness_report.main()
    build_combined_word.main()
    with tempfile.TemporaryDirectory(prefix="berryyield_english_export_") as temp:
        folder = Path(temp)
        config = folder / "config"
        runtime = folder / "runtime"
        config.mkdir()
        runtime.mkdir()
        env = dict(os.environ, XDG_CONFIG_HOME=str(config), XDG_RUNTIME_DIR=str(runtime))
        for i, stem in enumerate((MAIN, ROUND, COMBINED)):
            docx = convert(BASE / f"{stem}.html", folder / "docx", "docx",
                           folder / f"profile_html_{i}", env)
            portable = folder / f"{stem}.docx"
            embed_linked_images(docx, portable)
            pdf = convert(portable, folder / "pdf", "pdf",
                          folder / f"profile_pdf_{i}", env)
            (BASE / f"{stem}.pdf").write_bytes(pdf.read_bytes())
            if stem == COMBINED:
                (BASE / f"{stem}.docx").write_bytes(portable.read_bytes())
            print(BASE / f"{stem}.pdf")
    print(BASE / f"{COMBINED}.docx")


if __name__ == "__main__":
    main()
