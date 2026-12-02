"""Vendored copy of the doc-style house_doc.py helpers, so the repo runs on its own."""
"""Neil's house style for Word documents, as python-docx helpers.

Import it from a build script:

    import sys; sys.path.insert(0, "/Users/thanapold/.claude/skills/doc-style/scripts")
    from house_doc import *
    doc = new_doc()
    title_block(doc, ["MGMTMSA 436 Fraud Analytics", "Homework 5"], "Thanapol Doungsaeng")
    h1(doc, "1. Where we are")
    para(doc, "Body text.")
    caption(doc, "Chart A1. FDR at 3% by number of variables")
    figure(doc, "chart.png")
    table(doc, ["Model", "FDR@3%"], [["LightGBM", "0.72"]])
    save(doc, "out/MGMTMSA 436_HW5_Thanapol Doungsaeng_V1.docx")  # writes the .docx and the PDF

Charts: make them with chart_figsize() so they are drawn at the size they print.
"""
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

FONT = "Times New Roman"
BODY_PT = 11
MARGIN_CM = 2.0
PAGE_W_IN, PAGE_H_IN = 8.5, 11.0
TEXT_W_IN = PAGE_W_IN - 2 * MARGIN_CM / 2.54  # 6.93 in
HEADER_GRAY = "E7E6E6"
COPY_BLUE = "EAF1FA"
PLACEHOLDER_RED = RGBColor(0xC0, 0x00, 0x00)
BLACK = RGBColor(0, 0, 0)


def _font(style_or_run, size=None, bold=None):
    f = style_or_run.font
    f.name = FONT
    f.color.rgb = BLACK
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    rpr = style_or_run.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(k), FONT)
    for k in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        fonts.attrib.pop(qn(k), None)  # theme fonts (Calibri) would override the named font


def _shade(cell, hex_fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


def _bottom_rule(paragraph):
    ppr = paragraph._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), "4")  # eighths of a point: 0.5 pt
    b.set(qn("w:space"), "1")
    b.set(qn("w:color"), "000000")
    bdr.append(b)
    ppr.append(bdr)


def _field(run, code):
    for kind, text in (("begin", None), (None, code), ("separate", None), (None, "1"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        elif text == code:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = f" {code} "
        else:
            el = OxmlElement("w:t")
            el.text = text
        run._r.append(el)


def new_doc(line_spacing=1.0, header_text=None):
    """US Letter, 2 cm margins, Times New Roman 11 pt black, footer 'Page X of Y'.
    line_spacing: 1.0 for reports and memos, 1.15 for homework with charts.
    header_text: only for reference documents that get revised, e.g. 'Survey guide | Last revised: 2026-11-11'."""
    doc = Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Inches(PAGE_W_IN), Inches(PAGE_H_IN)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(s, side, Cm(MARGIN_CM))
    s.header_distance = s.footer_distance = Cm(1.27)

    normal = doc.styles["Normal"]
    _font(normal, BODY_PT)
    pf = normal.paragraph_format
    pf.space_before, pf.space_after = Pt(0), Pt(4)
    pf.line_spacing = line_spacing
    pf.first_line_indent = None
    for name in ("Heading 1", "Heading 2", "Heading 3", "Caption", "List Bullet", "List Bullet 2", "List Number"):
        try:
            st = doc.styles[name]
        except KeyError:
            continue
        _font(st, BODY_PT, bold=name.startswith("Heading") or name == "Caption")
        st.font.italic = False
        st.paragraph_format.keep_with_next = name.startswith("Heading") or name == "Caption"
    doc.styles["Heading 1"].font.size = Pt(12)

    fp = s.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for part in ("Page ", "PAGE", " of ", "NUMPAGES"):
        r = fp.add_run()
        _font(r, 10)
        if part in ("PAGE", "NUMPAGES"):
            _field(r, part)
        else:
            r.text = part
    if header_text:
        hp = s.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _font(hp.add_run(header_text), 9)
    return doc


def title_block(doc, lines, name_line, size=None):
    """Centered bold lines, then the name line in regular weight. No cover page.
    Homework: lines=[course line, assignment], size 11. Reports and guides: size 13-14."""
    size = size or (BODY_PT if len(lines) >= 2 else 14)
    for i, text in enumerate(lines + [name_line]):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        _font(p.add_run(text), size if i < len(lines) else BODY_PT, bold=i < len(lines))
    doc.paragraphs[-1].paragraph_format.space_after = Pt(11)


def h1(doc, text):
    """Numbered, sentence case, thin full-width rule under it."""
    p = doc.add_heading(text, level=1)
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(8), Pt(4)
    _bottom_rule(p)
    return p


def h2(doc, text):
    p = doc.add_heading(text, level=2)
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(2)
    return p


def para(doc, text, lead=None, style=None):
    """A paragraph; lead= adds a bold run-in label like 'Method:'."""
    p = doc.add_paragraph(style=style)
    if lead:
        _font(p.add_run(lead + " "), bold=True)
    _font(p.add_run(text))
    return p


def bullet(doc, text, lead=None, level=1):
    return para(doc, text, lead, style="List Bullet" if level == 1 else "List Bullet 2")


def table(doc, header, rows, widths_in=None, body_pt=9.5):
    """Table Grid, bold gray header row, 9-10 pt body, left-aligned, full text width."""
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    for cell, text in zip(t.rows[0].cells, header):
        _shade(cell, HEADER_GRAY)
        cell.paragraphs[0].paragraph_format.keep_with_next = True
        _font(cell.paragraphs[0].add_run(str(text)), body_pt, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for cell, text in zip(cells, row):
            _font(cell.paragraphs[0].add_run(str(text)), body_pt)
    for r in t.rows:
        for i, cell in enumerate(r.cells):
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
            if widths_in:
                cell.width = Inches(widths_in[i])
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def caption(doc, text):
    """Bold caption ABOVE the figure, e.g. 'Chart A1. ...'. Keeps with the figure."""
    p = doc.add_paragraph(style="Caption")
    _font(p.add_run(text), BODY_PT, bold=True)
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(2)
    p.paragraph_format.keep_with_next = True
    return p


def chart_figsize(height_in=3.2, width_in=None):
    """figsize for matplotlib so the chart is drawn at the size it prints (full text width).
    Use with dpi=300 and the font sizes in SKILL.md. Never draw big and shrink."""
    return (width_in or round(TEXT_W_IN, 2), height_in)


def figure(doc, image_path, width_in=None):
    """Insert at full text width. If the image was not drawn at chart_figsize, its text shrinks; redo the chart."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    image_path = Path(image_path)
    try:  # flatten alpha: some PDF exporters tint transparent PNGs gray
        from PIL import Image
        im = Image.open(image_path)
        if im.mode in ("RGBA", "LA", "P"):
            flat = image_path.with_name(image_path.stem + "_rgb.png")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[-1])
            bg.save(flat, dpi=im.info.get("dpi", (300, 300)))
            image_path = flat
    except ImportError:
        pass
    p.add_run().add_picture(str(image_path), width=Inches(width_in or TEXT_W_IN))
    return p


def copy_box(doc, text):
    """One-cell light-blue box for text the reader pastes somewhere. Write placeholders as [like this]; they turn red."""
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    cell = t.rows[0].cells[0]
    _shade(cell, COPY_BLUE)
    p = cell.paragraphs[0]
    import re
    for part in re.split(r"(\[[^\]]+\])", text):
        if part:
            r = p.add_run(part)
            _font(r, 10)
            if part.startswith("["):
                r.font.color.rgb = PLACEHOLDER_RED
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


def save(doc, path, pdf=True):
    """Save the .docx and export a PDF with the same base name next to it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    if pdf:
        import shutil
        if not shutil.which("soffice"):
            print("LibreOffice (soffice) not found: wrote the .docx only. Open it in Word and save as PDF.")
            return path, path.with_suffix(".pdf")
        subprocess.run(["soffice", "--headless", "--convert-to",
                        'pdf:writer_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},'
                        '"ReduceImageResolution":{"type":"boolean","value":"false"}}', "--outdir", str(path.parent), str(path)],
                       check=True, capture_output=True, timeout=180)
    return path, path.with_suffix(".pdf")


def apply_chart_style(plt):
    """matplotlib rcParams that stay readable at full text width: smallest text 9 pt printed."""
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [FONT, "Times", "DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.8,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 400, "savefig.bbox": "tight", "figure.figsize": chart_figsize(),
    })
