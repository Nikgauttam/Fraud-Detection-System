"""Convert INTERVIEW_PREP.md to a clean, well-formatted PDF."""
import re
from pathlib import Path
from fpdf import FPDF


# ── Unicode → latin-1 safe replacements ─────────────────────────────────────
REPLACEMENTS = {
    "—": "--", "–": "-",
    "’": "'",  "‘": "'",
    "“": '"',  "”": '"',
    "→": "->", "←": "<-",
    "•": "*",  "×": "x",
    "≠": "!=", "≥": ">=", "≤": "<=",
    "±": "+/-"," ": " ",
    "…": "...","é": "e", "è": "e",
    "▶": ">",  "✓": "OK",
}

def sanitize(text: str) -> str:
    for char, rep in REPLACEMENTS.items():
        text = text.replace(char, rep)
    try:
        text.encode("latin-1")
    except UnicodeEncodeError:
        text = text.encode("latin-1", errors="replace").decode("latin-1")
    return text

def strip_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*",     r"\1", text)
    text = re.sub(r"`(.+?)`",       r"\1", text)
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    return sanitize(text.strip())


# ── PDF class ────────────────────────────────────────────────────────────────
class Doc(FPDF):
    PAGE_W  = None   # set after add_page

    def header(self):
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(140, 140, 140)
        self.cell(0, 7, "Fraud Detection System -- Interview Preparation", align="R")
        self.ln(2)
        self.set_draw_color(200, 200, 200)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(160, 160, 160)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def usable_w(self):
        return self.w - self.l_margin - self.r_margin

    # ── Heading helpers ──────────────────────────────────────────────────────
    def h1(self, text):
        self.set_font("Helvetica", "B", 17)
        self.set_text_color(25, 80, 160)
        self.multi_cell(self.usable_w(), 9, sanitize(text))
        self.set_draw_color(25, 80, 160)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_draw_color(0, 0, 0)
        self.ln(5)

    def h2(self, text):
        self.ln(3)
        self.set_fill_color(25, 80, 160)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(255, 255, 255)
        self.cell(self.usable_w(), 8, "  " + sanitize(text), fill=True)
        self.ln(6)

    def h3(self, text):
        self.ln(2)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(25, 80, 160)
        self.multi_cell(self.usable_w(), 6.5, sanitize(text))
        self.ln(1)

    def paragraph(self, text):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 30, 30)
        self.set_x(self.l_margin)
        self.multi_cell(self.usable_w(), 6, sanitize(text))

    def bullet(self, text):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(30, 30, 30)
        bullet_w = 6
        text_w   = self.usable_w() - bullet_w - 3
        x0 = self.l_margin + 4
        y0 = self.get_y()
        self.set_xy(x0, y0)
        self.cell(bullet_w, 6, "-")
        self.set_xy(x0 + bullet_w, y0)
        self.multi_cell(text_w, 6, sanitize(text))

    def question(self, text):
        self.ln(2)
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(160, 30, 30)
        self.set_x(self.l_margin)
        self.multi_cell(self.usable_w(), 6.5, sanitize(text))

    def blockquote(self, lines):
        if not lines:
            return
        self.ln(1)
        x0  = self.l_margin
        w   = self.usable_w()
        # Blue left bar + light blue background
        row_h = 6
        total_h = len(lines) * row_h + 4
        y0 = self.get_y()
        self.set_fill_color(220, 235, 255)
        self.rect(x0 + 3, y0, w - 3, total_h, style="F")
        self.set_fill_color(25, 80, 160)
        self.rect(x0, y0, 3, total_h, style="F")
        for line in lines:
            clean_line = sanitize(strip_md(line.lstrip("> ").strip()))
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(25, 80, 160)
            self.set_xy(x0 + 6, self.get_y())
            self.multi_cell(w - 8, row_h, clean_line)
        self.ln(3)

    def code_block(self, lines):
        if not lines:
            return
        self.set_fill_color(245, 245, 245)
        w = self.usable_w()
        for line in lines:
            safe = sanitize(line)[:100]
            self.set_font("Courier", "", 7.5)
            self.set_text_color(50, 50, 50)
            self.set_x(self.l_margin)
            self.cell(w, 5.5, safe, fill=True)
            self.ln()
        self.ln(2)

    def table(self, rows):
        if not rows:
            return
        data_rows = [r for r in rows if not all(re.match(r"^[-: ]+$", c) for c in r)]
        if not data_rows:
            return
        n_cols = len(data_rows[0])
        col_w  = self.usable_w() / n_cols
        row_h  = 6.5

        for ri, row in enumerate(data_rows):
            is_hdr = (ri == 0)
            if is_hdr:
                self.set_fill_color(25, 80, 160)
                self.set_font("Helvetica", "B", 8)
                self.set_text_color(255, 255, 255)
            else:
                if ri % 2 == 0:
                    self.set_fill_color(245, 248, 255)
                else:
                    self.set_fill_color(255, 255, 255)
                self.set_font("Helvetica", "", 8)
                self.set_text_color(30, 30, 30)

            for ci, cell in enumerate(row[:n_cols]):
                self.cell(col_w, row_h, strip_md(cell)[:60], border=1, fill=True)
            # fill missing cells if row is short
            for _ in range(n_cols - len(row)):
                self.cell(col_w, row_h, "", border=1, fill=True)
            self.ln()
        self.ln(3)

    def hr(self):
        self.set_draw_color(190, 190, 190)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_draw_color(0, 0, 0)
        self.ln(4)


# ── Parser ────────────────────────────────────────────────────────────────────
def render(md_path: str, out_path: str):
    raw_lines = Path(md_path).read_text(encoding="utf-8").splitlines()

    pdf = Doc()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(18, 18, 18)
    pdf.add_page()

    in_code  = False
    in_quote = False
    in_table = False
    code_buf  = []
    quote_buf = []
    table_buf = []

    def flush():
        nonlocal code_buf, quote_buf, table_buf
        if code_buf:
            pdf.code_block(code_buf);  code_buf  = []
        if quote_buf:
            pdf.blockquote(quote_buf); quote_buf = []
        if table_buf:
            pdf.table(table_buf);      table_buf = []

    prev_blank = True

    for line in raw_lines:
        s = line.strip()

        # ── Code block ───────────────────────────────────────────────────
        if s.startswith("```"):
            if not in_code:
                flush()
                in_code = True
            else:
                in_code = False
                flush()
            continue
        if in_code:
            code_buf.append(line)
            continue

        # ── Blockquote ───────────────────────────────────────────────────
        if s.startswith("> "):
            if not in_quote:
                flush()
                in_quote = True
            quote_buf.append(s)
            continue
        if in_quote:
            in_quote = False
            pdf.blockquote(quote_buf); quote_buf = []

        # ── Table ────────────────────────────────────────────────────────
        if s.startswith("|"):
            in_table = True
            cells = [c.strip() for c in s.strip("|").split("|")]
            table_buf.append(cells)
            continue
        if in_table:
            in_table = False
            pdf.table(table_buf); table_buf = []

        # ── Blank line ───────────────────────────────────────────────────
        if not s:
            if not prev_blank:
                pdf.ln(2)
            prev_blank = True
            continue
        prev_blank = False

        # ── HR ───────────────────────────────────────────────────────────
        if re.match(r"^-{3,}$", s):
            pdf.hr()
            continue

        # ── H1 ───────────────────────────────────────────────────────────
        if s.startswith("# ") and not s.startswith("## "):
            flush()
            pdf.h1(strip_md(s[2:]))
            continue

        # ── H2 ───────────────────────────────────────────────────────────
        if s.startswith("## ") and not s.startswith("### "):
            flush()
            pdf.h2(strip_md(s[3:]))
            continue

        # ── H3 ───────────────────────────────────────────────────────────
        if s.startswith("### "):
            flush()
            pdf.h3(strip_md(s[4:]))
            continue

        # ── Bullet ───────────────────────────────────────────────────────
        if s.startswith("- ") or s.startswith("* "):
            pdf.bullet(strip_md(s[2:]))
            continue

        # ── Q label (bold red) ───────────────────────────────────────────
        if s.startswith("**Q:"):
            pdf.question(strip_md(s))
            continue

        # ── Normal paragraph ─────────────────────────────────────────────
        pdf.paragraph(strip_md(s))

    flush()

    pdf.output(out_path)
    size_kb = Path(out_path).stat().st_size // 1024
    print(f"PDF saved  ->  {out_path}  ({pdf.page_no()} pages, {size_kb} KB)")


if __name__ == "__main__":
    base = Path(__file__).parent
    render(
        str(base / "INTERVIEW_PREP.md"),
        str(base / "Fraud_Detection_Interview_Prep.pdf"),
    )
