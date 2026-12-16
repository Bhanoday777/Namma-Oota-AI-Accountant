"""Build a PDF or Word file for an answer: the reply, full tables, a chart, sources and data flags."""
from __future__ import annotations

import io
import re
import tempfile
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BRAND = "#1F4E79"
ACCENT = "#E07A1F"


def _plain(md: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", md)


def chart_png(chart: dict | None) -> bytes | None:
    if not chart or not chart.get("labels"):
        return None
    labels = chart["labels"]
    series = chart["series"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    kind = chart.get("kind", "bar")
    colors = [BRAND, ACCENT, "#7F7F7F"]
    if kind == "waterfall":
        vals = list(series.values())[0]
        run, bottoms, heights, cols = 0.0, [], [], []
        for i, v in enumerate(vals):
            if i == 0 or i == len(vals) - 1:
                bottoms.append(0); heights.append(v); cols.append(BRAND); run = v if i == 0 else run
            else:
                bottoms.append(run if v >= 0 else run + v); heights.append(abs(v)); cols.append("#2E8B57" if v >= 0 else "#C0392B"); run += v
        ax.bar(labels, [h / 1e5 for h in heights], bottom=[b / 1e5 for b in bottoms], color=cols)
        ax.set_ylabel("₹ lakh")
    elif kind == "barh":
        vals = list(series.values())[0]
        ax.barh(labels, [v / 1e5 for v in vals], color=BRAND)
        ax.set_xlabel("₹ lakh")
        ax.tick_params(axis="y", labelsize=7)
    else:
        n = len(series)
        width = 0.8 / n
        for k, (name, vals) in enumerate(series.items()):
            xs = [i + (k - (n - 1) / 2) * width for i in range(len(labels))]
            ax.bar(xs, [v / 1e5 for v in vals], width=width, label=name, color=colors[k % 3])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("₹ lakh")
        if n > 1:
            ax.legend(fontsize=8, frameon=False)
    ax.set_title(chart.get("title", ""), fontsize=10, color=BRAND, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y" if kind != "barh" else "x", alpha=0.25)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _font():
    """Register a TTF with the ₹ glyph if one is available."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import matplotlib as mpl
    import os
    base = os.path.join(os.path.dirname(mpl.__file__), "mpl-data", "fonts", "ttf")
    try:
        pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(base, "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(base, "DejaVuSans-Bold.ttf")))
        return "DejaVu", "DejaVu-Bold"
    except Exception:
        return "Helvetica", "Helvetica-Bold"


def build_pdf(question: str, answer_md: str, results: list) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    reg, bold = _font()
    H = ParagraphStyle("h", fontName=bold, fontSize=15, textColor=colors.HexColor(BRAND), spaceAfter=4)
    H2 = ParagraphStyle("h2", fontName=bold, fontSize=11, textColor=colors.HexColor(BRAND), spaceBefore=8, spaceAfter=4)
    P = ParagraphStyle("p", fontName=reg, fontSize=9, leading=12.5)
    S = ParagraphStyle("s", fontName=reg, fontSize=7.5, leading=10, textColor=colors.HexColor("#555555"))

    def para(md, style=P):
        t = md.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        t = re.sub(r"\*\*(.+?)\*\*", rf'<font name="{bold}">\1</font>', t)
        return Paragraph(t, style)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                            title="Namma Oota Kitchens – finance answer")
    el = [para("Namma Oota Kitchens · AI Accountant", H),
          para(f"Prepared {datetime.now():%d %b %Y, %H:%M} from the Sep–Nov 2026 data pack", S), Spacer(1, 6),
          para("Question", H2), para(question), para("Answer", H2)]
    for line in answer_md.split("\n"):
        if line.strip():
            el.append(para(line))
    for r in results:
        png = chart_png(r.chart)
        if png:
            el += [Spacer(1, 6), Image(io.BytesIO(png), width=175 * mm, height=87.5 * mm)]
        for cap, df in r.tables:
            el.append(para(cap, H2))
            data = [list(map(str, df.columns))] + [[str(v) for v in row] for row in df.values.tolist()]
            data = [[Paragraph(c.replace("&", "&amp;"), ParagraphStyle("c", fontName=reg, fontSize=7, leading=8.5)) for c in row] for row in data]
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FB")]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C8D1DC")),
                ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            el.append(t)
        if r.flags:
            el.append(para("Data flags", H2))
            el += [para("⚠ " + f, S) for f in r.flags]
        el.append(para("Where the numbers come from", H2))
        el += [para("• " + s, S) for s in r.sources]
    doc.build(el)
    return buf.getvalue()


def build_docx(question: str, answer_md: str, results: list) -> bytes:
    from docx import Document
    from docx.shared import Pt, RGBColor, Mm

    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Mm(16)
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10)
    h = doc.add_heading("Namma Oota Kitchens · AI Accountant", level=1)
    doc.add_paragraph(f"Prepared {datetime.now():%d %b %Y, %H:%M} from the Sep–Nov 2026 data pack").runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    doc.add_heading("Question", level=2)
    doc.add_paragraph(question)
    doc.add_heading("Answer", level=2)
    for line in answer_md.split("\n"):
        if not line.strip():
            continue
        p = doc.add_paragraph()
        for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", line)):
            run = p.add_run(part)
            run.bold = i % 2 == 1
    for r in results:
        png = chart_png(r.chart)
        if png:
            doc.add_picture(io.BytesIO(png), width=Mm(170))
        for cap, df in r.tables:
            doc.add_heading(cap, level=2)
            t = doc.add_table(rows=1, cols=len(df.columns))
            t.style = "Light Grid Accent 1"
            for i, c in enumerate(df.columns):
                t.rows[0].cells[i].text = str(c)
            for row in df.values.tolist():
                cells = t.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = str(v)
            for row in t.rows:
                for c in row.cells:
                    for p in c.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(8)
        if r.flags:
            doc.add_heading("Data flags", level=2)
            for f in r.flags:
                doc.add_paragraph(f, style="List Bullet")
        doc.add_heading("Where the numbers come from", level=2)
        for s in r.sources:
            doc.add_paragraph(s, style="List Bullet")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
