from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
source = ROOT / "latest_response_filled_cn.md"
output = ROOT / "审稿意见逐条回复_最新补全版.docx"

def set_cell_shading(cell, fill):
    props = cell._tc.get_or_add_tcPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), fill)
    props.append(shade)

def set_run_font(run, name="Microsoft YaHei", size=10.5, bold=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)

def add_text_paragraph(doc, text, style=None, bold_prefix=None):
    paragraph = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        r1 = paragraph.add_run(bold_prefix)
        set_run_font(r1, bold=True)
        r2 = paragraph.add_run(text[len(bold_prefix):])
        set_run_font(r2)
    else:
        r = paragraph.add_run(text)
        set_run_font(r)
    return paragraph

doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = Inches(1)
section.bottom_margin = Inches(1)
section.left_margin = Inches(1)
section.right_margin = Inches(1)
section.header_distance = Inches(0.492)
section.footer_distance = Inches(0.492)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Microsoft YaHei"
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
normal.font.size = Pt(10.5)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15

for name, size, color, before, after in [
    ("Heading 1", 16, "2E74B5", 16, 6),
    ("Heading 2", 13, "2E74B5", 12, 5),
    ("Heading 3", 11.5, "1F4D78", 10, 4),
]:
    style = styles[name]
    style.font.name = "Microsoft YaHei"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor.from_string(color)
    style.font.bold = True
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)
    style.paragraph_format.keep_with_next = True

header = section.header.paragraphs[0]
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = header.add_run("审稿意见逐条回复")
set_run_font(hr, size=9, color="6B7280")
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = footer.add_run("最新补全版")
set_run_font(fr, size=9, color="6B7280")

lines = source.read_text(encoding="utf-8").splitlines()
for line in lines:
    stripped = line.strip()
    if not stripped:
        continue
    if stripped.startswith("# "):
        p = doc.add_paragraph(style="Title")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(stripped[2:].strip())
        set_run_font(r, size=18, bold=True, color="0B2545")
        p.paragraph_format.space_after = Pt(12)
    elif stripped.startswith("## "):
        p = doc.add_paragraph(stripped[3:].strip(), style="Heading 1")
        for r in p.runs:
            set_run_font(r, size=16, bold=True, color="2E74B5")
    elif stripped.startswith("### "):
        p = doc.add_paragraph(stripped[4:].strip(), style="Heading 2")
        for r in p.runs:
            set_run_font(r, size=13, bold=True, color="2E74B5")
    elif stripped.startswith(">"):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.right_indent = Inches(0.15)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(stripped.lstrip("> ").strip())
        set_run_font(r, size=10, color="5B6472")
        r.italic = True
    elif re.match(r"^\* ", stripped):
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(stripped[2:].strip())
        set_run_font(r)
    elif re.match(r"^\d+\. ", stripped):
        p = doc.add_paragraph(style="List Number")
        r = p.add_run(re.sub(r"^\d+\.\s+", "", stripped))
        set_run_font(r)
    else:
        p = doc.add_paragraph()
        # Preserve bold markers as readable text while applying light emphasis.
        parts = re.split(r"(\*\*.*?\*\*)", stripped)
        for part in parts:
            if not part:
                continue
            bold = part.startswith("**") and part.endswith("**")
            text = part[2:-2] if bold else part
            r = p.add_run(text)
            set_run_font(r, bold=bold)

doc.save(output)
print(output)
