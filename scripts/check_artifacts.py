from pathlib import Path
import sys
import zipfile
import xml.etree.ElementTree as ET

import fitz
from PIL import Image, ImageDraw
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/audit/rendered"
DEST.mkdir(parents=True, exist_ok=True)


def audit_pdf(path):
    lengths = []
    thumbs = []
    with fitz.open(path) as document:
        for number, page in enumerate(document, 1):
            lengths.append(len(page.get_text().strip()))
            for block in page.get_text("blocks"):
                if block[6] != 0:
                    continue
                x0, y0, x1, y1 = block[:4]
                if x0 < 7 or y0 < 7 or x1 > page.rect.width - 7 or y1 > page.rect.height - 7:
                    raise ValueError(f"Text at page boundary in {path.name}, page {number}: {block[4][:55]}")
            resolution = 1.1 if page.rect.width > page.rect.height else 0.85
            raster = page.get_pixmap(matrix=fitz.Matrix(resolution, resolution), alpha=False)
            raster.save(DEST / f"{path.stem}-{number:02d}.png")
            thumb = Image.frombytes("RGB", (raster.width, raster.height), raster.samples)
            thumb.thumbnail((300, 220))
            thumbs.append(thumb)
    if not lengths or min(lengths) < 75:
        raise ValueError(f"Page with missing or insufficient text in {path.name}")
    columns = 3
    grid = Image.new("RGB", (columns * 320, ((len(thumbs) + columns - 1) // columns) * 247), "#e1e5dc")
    draw = ImageDraw.Draw(grid)
    for index, thumb in enumerate(thumbs):
        x, y = (index % columns) * 320, (index // columns) * 247
        grid.paste(thumb, (x + 10, y + 5))
        draw.text((x + 10, y + 225), f"{path.stem}  /  {index + 1}", fill="#23352b")
    grid.save(DEST / f"{path.stem}-contact.png")
    return len(lengths)


def audit_pptx(path, expected):
    deck = Presentation(path)
    if len(deck.slides) != expected:
        raise ValueError("PPTX and PDF slide counts differ")
    for index, slide in enumerate(deck.slides, 1):
        for shape in slide.shapes:
            if shape.left < 0 or shape.top < 0 or shape.left + shape.width > deck.slide_width or shape.top + shape.height > deck.slide_height:
                raise ValueError(f"Out-of-bounds PowerPoint object on slide {index}")
            if shape.has_text_frame and shape.text and not shape.text.strip():
                raise ValueError(f"Empty text box on slide {index}")


def audit_docx_page_fields(path):
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        footers = [name for name in archive.namelist()
                   if name.startswith("word/footer") and name.endswith(".xml")]
        settings = ET.fromstring(archive.read("word/settings.xml"))
        instructions = {
            node.text.strip()
            for name in footers
            for node in ET.fromstring(archive.read(name)).findall(".//w:instrText", namespace)
            if node.text
        }
        update_fields = settings.find("w:updateFields", namespace)
    missing = {"PAGE", "NUMPAGES"} - instructions
    if missing:
        raise ValueError(f"Missing dynamic DOCX page fields: {', '.join(sorted(missing))}")
    if update_fields is None or update_fields.get(f"{{{namespace['w']}}}val") != "true":
        raise ValueError("DOCX is not configured to refresh page fields when opened")
    return len(footers)


if __name__ == "__main__":
    docx = ROOT / "research/paper/GuardChat_Paper.docx"
    print(f"PASS {docx.name}: dynamic page fields in {audit_docx_page_fields(docx)} footer(s)")
    native = "--native" in sys.argv
    paper = ROOT / ("results/audit/office/paper-native.pdf" if native else "research/paper/GuardChat_Paper.pdf")
    slides = ROOT / ("results/audit/office/slides-native.pdf" if native else "presentation/GuardChat_Presentation.pdf")
    if native and not paper.exists():
        print("Native Word PDF is unavailable. Checking the independently generated paper PDF.")
        paper = ROOT / "research/paper/GuardChat_Paper.pdf"
    print(f"PASS {paper.name}: {audit_pdf(paper)} pages")
    count = audit_pdf(slides)
    audit_pptx(ROOT / "presentation/GuardChat_Presentation.pptx", count)
    print(f"PASS {slides.name}: {count} slides and compatible PPTX bounds")
    from hashlib import file_digest
    import json

    files = [ROOT / "notebooks/GuardChat_Research.ipynb", *sorted((ROOT / "research/paper").glob("*")),
             *sorted((ROOT / "presentation").glob("GuardChat_Presentation.*"))]
    manifest = {}
    for path in files:
        if path.is_file():
            with path.open("rb") as stream:
                manifest[path.relative_to(ROOT).as_posix()] = file_digest(stream, "sha256").hexdigest()
    (ROOT / "research/artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
