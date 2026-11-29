import io
import os
import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path

EXPORT_TYPES = {
    "md": "text/markdown",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}


def _timecode(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}:{seconds:02}"


def _markdown_literal(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()<>#+.!|])", r"\\\1", text)


def _body(job: dict) -> str:
    lines = [job["report_md"], "", "## Транскрипт", ""]
    for turn in job["transcript"]:
        start = _timecode(turn["start"])
        end = _timecode(turn["end"])
        speaker = _markdown_literal(turn["speaker"])
        text = _markdown_literal(" ".join(turn["text"].split()))
        lines.append(f"- **{speaker}** `{start}–{end}` {text}")
    return "\n".join(lines) + "\n"


class ReportBlocks(HTMLParser):
    """Collect report headings, paragraphs and table rows without loading resources."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.text = []
        self.kind = "p"

    def _flush(self):
        text = " ".join("".join(self.text).split())
        if text:
            self.blocks.append((self.kind, text))
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag in {"h1", "h2", "h3", "p", "li", "tr"}:
            self._flush()
            self.kind = tag
        if tag == "br":
            self.text.append(" ")

    def handle_endtag(self, tag):
        if tag in {"td", "th"}:
            self.text.append("   |   ")
        if tag == "tr" and self.text:
            self.text.pop()
        if tag == self.kind:
            self._flush()

    def handle_data(self, data):
        self.text.append(data)


def _blocks(body: str):
    from markdown import markdown

    parser = ReportBlocks()
    parser.feed(markdown(body, extensions=["tables"]))
    parser.close()
    parser._flush()
    return parser.blocks


def _docx(blocks) -> bytes:
    from docx import Document

    document = Document()
    for kind, text in blocks:
        if kind in {"h1", "h2", "h3"}:
            document.add_heading(text, level=int(kind[1]))
        else:
            document.add_paragraph(text, style="List Bullet" if kind == "li" else None)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _register_pdf_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "RecapRegular" in pdfmetrics.getRegisteredFontNames():
        return
    candidates = [
        (os.getenv("REPORT_PDF_FONT"), os.getenv("REPORT_PDF_BOLD_FONT")),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
    ]
    windows_fonts = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    candidates.append((windows_fonts / "arial.ttf", windows_fonts / "arialbd.ttf"))
    for regular, bold in candidates:
        if regular and Path(regular).is_file():
            pdfmetrics.registerFont(TTFont("RecapBold", str(bold) if bold and Path(bold).is_file() else str(regular)))
            pdfmetrics.registerFont(TTFont("RecapRegular", str(regular)))
            return
    from fastapi import HTTPException

    raise HTTPException(503, "Установите DejaVu Sans или задайте REPORT_PDF_FONT для экспорта PDF.")


def _pdf(blocks) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate

    _register_pdf_fonts()
    normal = ParagraphStyle("Body", fontName="RecapRegular", fontSize=10, leading=15, spaceAfter=5)
    styles = {
        "h1": ParagraphStyle("Title", parent=normal, fontName="RecapBold", fontSize=22, leading=28, spaceAfter=14),
        "h2": ParagraphStyle("Heading", parent=normal, fontName="RecapBold", fontSize=14, leading=19, spaceBefore=12, keepWithNext=True),
        "h3": ParagraphStyle("Subheading", parent=normal, fontName="RecapBold", keepWithNext=True),
    }
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, title="Recap Studio")
    paragraphs = [
        Paragraph(escape(f"• {text}" if kind == "li" else text), styles.get(kind, normal))
        for kind, text in blocks
    ]
    document.build(paragraphs)
    return buffer.getvalue()


def export_job(job: dict, fmt: str) -> bytes:
    body = _body(job)
    if fmt == "md":
        return body.encode("utf-8")
    blocks = _blocks(body)
    return _docx(blocks) if fmt == "docx" else _pdf(blocks)
