"""
build_docx.py — the submission document
==============================================================================
Turns the assembled Markdown into a Word document in the format the School of
Computing expects, as extracted from an accepted thesis and recorded in
UNIVERSITY_FORMAT_NOTES.md.

WHY THIS IS NOT A PANDOC ONE-LINER
──────────────────────────────────
Pandoc converts the body well and cannot produce the front matter. That part
of the document is not Markdown with styling applied: it is seven pages with
their own layout, a four-line institutional header repeated on three of them,
signature blocks, and a numbering scheme that runs Roman through the front
matter and restarts at Arabic 1 at Chapter 1. Those are section-level
properties of a Word document and they have to be built as such.

So the front matter is constructed here, page by page, and the body is
converted from the assembled Markdown.

WHAT IT REFUSES TO DO
─────────────────────
It will not silently omit a figure. A referenced image that is not on disk
becomes a visible box in the document saying which script produces it, so a
missing figure is impossible to miss on a read-through and impossible to
print by accident.

It will not fill in the department, the degree, the advisor, or the date.
Those are five facts only the author has, and the script takes them as
arguments or leaves a marked blank.

WHAT WORD STILL HAS TO DO
─────────────────────────
The table of contents is inserted as a field, not as text. Word populates it
when the document is opened: select all and press F9, or right-click the
contents and choose Update Field. A table of contents written as text would
be wrong the moment a page reflowed.

USAGE
─────
    python thesis_figures/scripts/75_assemble_thesis.py --mode clean
    python scripts/build_docx.py --check
    python scripts/build_docx.py --build \\
        --department "Computer Science" \\
        --degree "Computer Science" \\
        --advisor "Name Here" \\
        --date "September 2026"

OUTPUT
──────
    Thesis Writing/build/THESIS.docx

DEPENDENCY
──────────
    pip install python-docx
"""

import io
import os
import re
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.path.basename(ROOT) == "thesis_figures":     # script may live either place
    ROOT = os.path.dirname(ROOT)
THESIS = os.path.join(ROOT, "Thesis Writing")

HEADER_LINES = [
    "Mekelle University",
    "Ethiopian Institute of Technology-Mekelle",
    "School of Computing",
    "{department} Department",
]
TITLE = ("Towards Offline Natural Language Generation for Under-Represented Languages: "
         "Corpus Construction, Staged Adaptation, and Deployment-Aware Evaluation "
         "of a Tigrinya Language Model")

AUTHOR = "Atsbaha Teweldemedhn"
PLACE = "Mekelle, Tigray, Ethiopia"

_missing = []


def die(msg):
    sys.exit(f"[fatal] {msg}")


def need(path, why):
    if not os.path.exists(path):
        die(f"missing input: {path}\n        needed for: {why}")
    return path


# ── raw XML helpers, for the things python-docx does not expose ─────────────

def _el(tag, **attrs):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), v)
    return e


def page_number_format(section, fmt, start=None):
    """Roman numerals through the front matter, Arabic from Chapter 1.

    python-docx has no API for this, so the sectPr is edited directly. `fmt`
    is a Word numbering format name such as "lowerRoman" or "decimal".
    """
    from docx.oxml.ns import qn
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = _el("w:pgNumType")
        sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))


def add_page_number_footer(section, align_center=True):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    p = section.footer.paragraphs[0]
    p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if align_center
                   else WD_ALIGN_PARAGRAPH.RIGHT)
    run = p.add_run()
    for tag, attrs, text in (("w:fldChar", {"w:fldCharType": "begin"}, None),
                             ("w:instrText", {"xml:space": "preserve"}, " PAGE "),
                             ("w:fldChar", {"w:fldCharType": "end"}, None)):
        e = _el(tag, **attrs)
        if text is not None:
            e.text = text
        run._r.append(e)


def add_toc_field(doc, levels="1-3"):
    """A real table-of-contents field. Word fills it in on open.

    Writing the contents as text would be wrong as soon as anything reflowed,
    and a thesis reflows every time a figure is inserted.
    """
    p = doc.add_paragraph()
    run = p.add_run()
    begin = _el("w:fldChar", **{"w:fldCharType": "begin"})
    instr = _el("w:instrText", **{"xml:space": "preserve"})
    instr.text = f' TOC \\o "{levels}" \\h \\z \\u '
    sep = _el("w:fldChar", **{"w:fldCharType": "separate"})
    placeholder = _el("w:t")
    placeholder.text = ("Right-click here and choose Update Field, or select "
                        "all and press F9.")
    end = _el("w:fldChar", **{"w:fldCharType": "end"})
    for e in (begin, instr, sep, placeholder, end):
        run._r.append(e)


# ── front matter, built page by page ───────────────────────────────────────

def centred(doc, text, bold=False, size=None, space_after=6):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    r.bold = bold
    if size:
        r.font.size = Pt(size)
    return p


def institutional_header(doc, department):
    for line in HEADER_LINES:
        centred(doc, line.format(department=department), bold=True, size=13,
                space_after=2)
    doc.add_paragraph()


def page_break(doc):
    from docx.enum.text import WD_BREAK
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def front_matter(doc, a):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    dept = a.department or "[DEPARTMENT]"
    degree = a.degree or "[DEGREE TITLE]"
    advisor = a.advisor or "[ADVISOR NAME]"
    date = a.date or "[DATE]"

    # ── page 1, title
    institutional_header(doc, dept)
    for _ in range(2):
        doc.add_paragraph()
    centred(doc, TITLE, bold=True, size=15, space_after=18)
    centred(doc, AUTHOR, size=13, space_after=24)
    centred(doc, "A Thesis Submitted to", size=11, space_after=2)
    centred(doc, "the School of Computing in Partial Fulfillment of the "
                 "Requirements for the Degree of", size=11, space_after=2)
    centred(doc, f"Master of Science in {degree}", size=11, space_after=36)
    for text in (PLACE, date):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_after = Pt(2)
        p.add_run(text)
    page_break(doc)

    # ── page 2, advisor
    institutional_header(doc, dept)
    centred(doc, TITLE, bold=True, size=14, space_after=18)
    centred(doc, AUTHOR, size=13, space_after=30)
    centred(doc, "Advisor", bold=True, size=12, space_after=8)
    centred(doc, f"{advisor}, Ph.D.", size=12, space_after=36)
    for text in (PLACE, date):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_after = Pt(2)
        p.add_run(text)
    page_break(doc)

    # ── page 3, approval
    institutional_header(doc, dept)
    centred(doc, TITLE, bold=True, size=14, space_after=18)
    centred(doc, AUTHOR, size=13, space_after=24)
    centred(doc, "Approved by:", bold=True, size=12, space_after=12)
    p = doc.add_paragraph()
    p.add_run("Examining Board:").bold = True
    for i in range(1, 5):
        q = doc.add_paragraph(f"{i}.  " + "_" * 46)
        q.paragraph_format.space_after = Pt(18)
    # The three pages above are unnumbered in the sample, so the caller
    # closes the section here and opens a new one for the Roman pages.


def front_matter_roman(doc, a):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    advisor = a.advisor or "[ADVISOR NAME]"
    date = a.date or "[DATE]"

    def signed(heading, body_lines):
        doc.add_heading(heading, level=1)
        for line in body_lines:
            doc.add_paragraph(line)
        doc.add_paragraph()
        doc.add_paragraph(AUTHOR)
        doc.add_paragraph("Signature:,")
        doc.add_paragraph(date)
        page_break(doc)

    signed("Dedication", [a.dedication or
                          "[The author writes this. One paragraph.]"])
    signed("Declaration", [
        f"I, the undersigned, hereby declare that this thesis is my original "
        f"work performed under the supervision of Dr. {advisor}, has not been "
        f"presented as a thesis for a degree program in any other university, "
        f"and every source of information used in the thesis has been "
        f"properly credited."])

    doc.add_heading("Certificate", level=1)
    doc.add_paragraph(
        f'This is to certify that Mr. {AUTHOR}, a Master\u2019s student at '
        f'Mekelle University, EiTM, School of Computing, has successfully '
        f'completed his master\u2019s thesis titled "{TITLE}". The thesis work '
        f'was carried out under my supervision and guidance, and to the best '
        f'of my knowledge, the research work is original, a result of the '
        f'candidate\u2019s own efforts. The thesis has been completed as per '
        f'the academic requirements and standards set forth by the '
        f'university. I declare that this thesis represents an independent '
        f'and valid contribution to the field of natural language processing '
        f'for low-resource languages.')
    doc.add_paragraph()
    for line in ("Supervisor,", f"{advisor}, (Ph.D.),",
                 "[RANK], School of Computing,", "Mekelle University,", date):
        doc.add_paragraph(line)
    page_break(doc)

    doc.add_heading("Acknowledgments", level=1)
    doc.add_paragraph(a.acknowledgments or
                      "[The author writes this. It is the one section nobody "
                      "else should draft.]")
    page_break(doc)

    doc.add_heading("Contents", level=1)
    add_toc_field(doc)
    page_break(doc)


# sections of the source front matter this script does NOT build itself, in
# the order UNIVERSITY_FORMAT_NOTES.md records from the accepted sample. The
# abstract is last, immediately before Chapter 1.
FRONT_SECTIONS = ["List of Abbreviations", "Notation",
                  "A note on terminology", "Abstract"]


def front_matter_lists(doc, a, md, figroot, width):
    """The parts of the front matter that live in the source, plus the two
    generated lists.

    The first version of this script cut everything between the Contents page
    and Chapter 1, which silently dropped the abstract, the abbreviations, the
    notation table and the terminology note. The abstract is the most-read
    page of a thesis and it was not in the document.
    """
    build = os.path.dirname(a.source) if a.source else \
        os.path.join(a.thesisdir, "build")

    for heading, fname in (("List of Figures", "LIST_OF_FIGURES.md"),
                           ("List of Tables", "LIST_OF_TABLES.md")):
        path = os.path.join(build, fname)
        doc.add_heading(heading, level=1)
        if os.path.exists(path):
            text = io.open(path, encoding="utf-8").read()
            # drop the file's own H1, the document supplies the heading
            text = re.sub(r"\A#\s+.*\n", "", text)
            # The build file carries a "Generated" column so the author can see
            # what is outstanding. That is working state and has no place in a
            # submitted list, so it is removed here rather than in the build
            # file, which stays useful.
            text = drop_column(text, "Generated")
            body(doc, text, figroot, width)
            note = doc.add_paragraph()
            nr = note.add_run("Page numbers are added in Word. Select this "
                              "list and use References, then Insert Table of "
                              "Figures, or type them after the final pagination.")
            nr.italic = True
            from docx.shared import Pt as _Pt
            nr.font.size = _Pt(9)
        else:
            missing_figure_box(
                doc, f"{heading}: {fname} was not found in {build}. "
                     f"Run 75_assemble_thesis.py to regenerate it")
        page_break(doc)

    # split the source front matter on its level-2 headings
    cut = md.find("\n# Chapter 1")
    front = md[:cut] if cut > 0 else md
    parts = re.split(r"\n##\s+", front)
    have = {}
    for chunk in parts[1:]:
        title, _, rest = chunk.partition("\n")
        have[title.strip()] = rest

    for name in FRONT_SECTIONS:
        if name not in have:
            continue
        doc.add_heading(name, level=1)
        body(doc, have[name], figroot, width)
        page_break(doc)


# ── the body, converted from the assembled Markdown ────────────────────────

IMG = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
IMAGE_EXT = (".png", ".pdf", ".jpg", ".jpeg", ".gif", ".bmp", ".emf", ".wmf")
HEAD = re.compile(r"^(#{1,4})\s+(.*)$")
BOLDPARA = re.compile(r"^\*\*(.+?)\*\*\s*$")
NOTGEN = re.compile(r"^>\s*\*\*\[(FIGURE|TABLE) ([^\]]+)\]\*\*")


def inline(par, text):
    """Bold, italic and code spans, since Markdown emphasis has to survive."""
    for chunk in re.split(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**"):
            par.add_run(chunk[2:-2]).bold = True
        elif chunk.startswith("*") and chunk.endswith("*"):
            par.add_run(chunk[1:-1]).italic = True
        elif chunk.startswith("`") and chunk.endswith("`"):
            r = par.add_run(chunk[1:-1])
            r.font.name = "Consolas"
        else:
            par.add_run(chunk)


def add_table(doc, rows):
    from docx.shared import Pt
    header, body = rows[0], rows[2:]
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        inline(cell.paragraphs[0], h)
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(9)
    for r in body:
        cells = t.add_row().cells
        for i, v in enumerate(r[:len(header)]):
            cells[i].text = ""
            inline(cells[i].paragraphs[0], v)
            for run in cells[i].paragraphs[0].runs:
                run.font.size = Pt(9)
    doc.add_paragraph()


def split_row(line):
    line = line.strip().strip("|")
    out, cur, i = [], "", 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur += "|"
            i += 2
            continue
        if line[i] == "|":
            out.append(cur.strip())
            cur = ""
            i += 1
            continue
        cur += line[i]
        i += 1
    out.append(cur.strip())
    return out



def drop_column(md_table, header_name):
    """Remove one column from a Markdown table by its header."""
    lines = md_table.split("\n")
    out, idx = [], None
    for line in lines:
        s = line.strip()
        if not s.startswith("|"):
            out.append(line)
            continue
        cells = split_row(line)
        if idx is None:
            if header_name in cells:
                idx = cells.index(header_name)
            else:
                out.append(line)
                continue
        if idx is not None and idx < len(cells):
            cells = cells[:idx] + cells[idx + 1:]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def missing_figure_box(doc, label, suffix=""):
    from docx.shared import Pt, RGBColor
    p = doc.add_paragraph()
    r = p.add_run(f"[{label}{suffix}]")
    r.bold = True
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(0xC5, 0x30, 0x30)
    _missing.append(label)


def body(doc, md, figroot, width_in):
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    lines = md.split("\n")
    i, in_fence = 0, False
    while i < len(lines):
        line = lines[i]
        s = line.strip()

        if s.startswith("```"):
            in_fence = not in_fence
            i += 1
            continue
        if in_fence:
            p = doc.add_paragraph(line)
            p.style = doc.styles["No Spacing"]
            for r in p.runs:
                r.font.name = "Consolas"
                r.font.size = Pt(8.5)
            i += 1
            continue

        if not s or s == "---":
            i += 1
            continue

        m = NOTGEN.match(s)
        if m:
            inner = m.group(2)
            num = inner.split(" NOT YET GENERATED")[0].strip()
            caption = inner.split(":", 1)[1].strip() if ":" in inner else ""
            missing_figure_box(
                doc, f"{m.group(1).title()} {num} is not in this document"
                     + (f": {caption}" if caption else ""),
                suffix=". Run the script that produces it, re-assemble, and "
                       "rebuild.")
            i += 1
            while i < len(lines) and lines[i].strip().startswith(">"):
                i += 1
            continue

        m = IMG.match(s)
        if m:
            alt, rel = m.group(1), m.group(2)
            path = rel
            if not os.path.isabs(path):
                # lstrip strips CHARACTERS, not a prefix, so it happens to work
                # on "../x" and would silently mangle a name beginning with a
                # dot. Strip the prefix explicitly instead.
                clean = rel
                while clean.startswith(("../", "./")):
                    clean = clean.split("/", 1)[1]
                path = os.path.normpath(os.path.join(figroot, clean))
                if not os.path.exists(path):
                    path = os.path.normpath(os.path.join(
                        figroot, rel.replace("../", "")))
            ext = os.path.splitext(path)[1].lower()
            if ext not in IMAGE_EXT:
                # a .md or .csv is a report, not a picture. python-docx raises
                # UnrecognizedImageError on one, which stops the whole build.
                missing_figure_box(
                    doc, f"{alt}: the source names {os.path.basename(rel)}, "
                         f"which is not an image. Render it first")
            elif os.path.exists(path):
                try:
                    doc.add_picture(path, width=Inches(width_in))
                    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                except Exception as e:
                    missing_figure_box(
                        doc, f"{alt}: {os.path.basename(path)} could not be "
                             f"read as an image ({type(e).__name__})")
            else:
                missing_figure_box(doc, f"{alt} is not on disk ({rel})",
                                   suffix=". Run the script that produces it")
            i += 1
            continue

        m = HEAD.match(s)
        if m:
            level = min(4, len(m.group(1)))
            doc.add_heading(re.sub(r"[*`]", "", m.group(2)), level=level)
            i += 1
            continue

        if s.startswith("|") and i + 1 < len(lines) and \
                re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            if len(rows) >= 3:
                add_table(doc, rows)
            continue

        if s.startswith(("- ", "* ")):
            p = doc.add_paragraph(style="List Bullet")
            inline(p, s[2:])
            i += 1
            continue
        if re.match(r"^\d+\.\s", s):
            p = doc.add_paragraph(style="List Number")
            inline(p, re.sub(r"^\d+\.\s", "", s))
            i += 1
            continue

        if s.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.4)
            inline(p, s.lstrip("> "))
            for r in p.runs:
                r.italic = True
            i += 1
            continue

        m = BOLDPARA.match(s)
        if m and m.group(1).startswith(("Figure ", "Table ")):
            # Word's built-in Caption style, so the author can cross-reference
            # these later. The numbers stay literal text rather than SEQ
            # fields, because SEQ would renumber them 1, 2, 3 and every
            # "Figure 3.2" in the prose refers to the chapter numbering.
            try:
                p = doc.add_paragraph(style="Caption")
            except KeyError:
                p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(m.group(1))
            r.bold = True
            r.font.size = Pt(9.5)
            i += 1
            continue

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        inline(p, s)
        i += 1


def main():
    p = argparse.ArgumentParser(description="Build the submission document.")
    p.add_argument("--check", action="store_true",
                   help="report what is present and missing, write nothing")
    p.add_argument("--build", action="store_true")
    p.add_argument("--source", default=None,
                   help="the clean build (default: build/THESIS_clean.md)")
    p.add_argument("--out", default=None)
    p.add_argument("--fig-root", dest="figroot", default=None)
    p.add_argument("--department", default=None)
    p.add_argument("--degree", default=None)
    p.add_argument("--advisor", default=None)
    p.add_argument("--date", default=None)
    p.add_argument("--no-front-matter", dest="nofront", action="store_true",
                   help="omit the title, advisor, approval, dedication, "
                        "declaration and certificate pages. Those are the "
                        "pages that carry institutional details, and a "
                        "reading copy is better without half-filled ones. "
                        "The abstract, the abbreviations, the notation table "
                        "and the two generated lists are kept.")
    p.add_argument("--dedication", default=None)
    p.add_argument("--acknowledgments", default=None)
    p.add_argument("--thesis-dir", dest="thesisdir", default=THESIS)
    p.add_argument("--width", type=float, default=6.0,
                   help="figure width in inches")
    a = p.parse_args()
    if not (a.check or a.build):
        p.error("pass --check or --build")

    src = a.source or os.path.join(a.thesisdir, "build", "THESIS_clean.md")
    a.source = src
    out = a.out or os.path.join(a.thesisdir, "build", "THESIS.docx")
    figroot = a.figroot or os.path.dirname(a.thesisdir)

    print("=" * 74)
    print(" SUBMISSION DOCUMENT" + ("  (check, nothing written)" if a.check
                                    else ""))
    print("=" * 74)
    print(f"  source   {src}")
    print(f"  figures  {figroot}")
    print(f"  output   {out}")

    if not os.path.exists(src):
        die(f"no clean build at {src}\n"
            f"        Run: python thesis_figures/scripts/75_assemble_thesis.py "
            f"--mode clean")
    md = io.open(src, encoding="utf-8").read()

    imgs = [m.groups() for m in
            (IMG.match(l.strip()) for l in md.split("\n")) if m]
    present = absent = notimage = 0
    for _, rel in imgs:
        if os.path.splitext(rel)[1].lower() not in IMAGE_EXT:
            notimage += 1
            continue
        cand = os.path.normpath(os.path.join(figroot, rel.replace("../", "")))
        if os.path.exists(cand):
            present += 1
        else:
            absent += 1
    notgen = len([l for l in md.split("\n") if NOTGEN.match(l.strip())])
    print(f"\n  images referenced : {len(imgs)}  on disk: {present}  "
          f"missing: {absent}"
          + (f"  not an image: {notimage}" if notimage else ""))
    print(f"  placeholders left in the source: {notgen}")

    fields = () if getattr(a, "nofront", False) else (
        ("department", a.department), ("degree", a.degree),
        ("advisor", a.advisor), ("date", a.date))
    if getattr(a, "nofront", False):
        print("  institutional pages omitted (--no-front-matter), so no "
              "department, degree,\n  advisor or date is required by this "
              "build")
    for field, value in fields:
        shown = value if value else "[NOT SUPPLIED, marked in the document]"
        print(f"  {field:<12} {shown}")

    if a.check:
        print("\n" + "=" * 74)
        print(" Run again with --build to write the document.")
        print("=" * 74)
        return 0

    try:
        from docx import Document
        from docx.shared import Inches, Pt
        from docx.enum.section import WD_SECTION
    except ImportError:
        die("python-docx is not installed.\n        pip install python-docx")

    doc = Document()
    for name, size in (("Normal", 11.5),):
        st = doc.styles[name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
    for sec in doc.sections:
        sec.left_margin = Inches(1.25)
        sec.right_margin = Inches(1.0)
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)

    # Section 1: title, advisor and approval pages. Unnumbered in the sample,
    # so this section gets no footer at all.
    if a.nofront:
        # A reading copy with no institutional pages still needs to say what
        # it is and who wrote it. One clean page, no blanks.
        for _ in range(6):
            doc.add_paragraph()
        centred(doc, TITLE, bold=True, size=15, space_after=18)
        centred(doc, AUTHOR, size=13, space_after=24)
        centred(doc, "Mekelle University", size=11, space_after=2)
        centred(doc, "Ethiopian Institute of Technology-Mekelle", size=11,
                space_after=2)
        centred(doc, "School of Computing", size=11, space_after=2)
    else:
        front_matter(doc, a)

    # Section 2: dedication through contents, lower-case Roman from i.
    roman = doc.add_section(WD_SECTION.NEW_PAGE)
    roman.left_margin = Inches(1.25)
    roman.right_margin = Inches(1.0)
    roman.footer.is_linked_to_previous = False
    page_number_format(roman, "lowerRoman", start=1)
    add_page_number_footer(roman)
    if not a.nofront:
        front_matter_roman(doc, a)
    else:
        # The Contents page lives inside front_matter_roman, so omitting the
        # institutional pages also removed the table-of-contents field and
        # left nothing for Word to update. Contents is navigation, not an
        # institutional page, so it is emitted here instead.
        doc.add_heading("Contents", level=1)
        add_toc_field(doc)
    front_matter_lists(doc, a, md, figroot, a.width)

    # Section 3: the body, Arabic from 1.
    body_section = doc.add_section(WD_SECTION.NEW_PAGE)
    body_section.left_margin = Inches(1.25)
    body_section.right_margin = Inches(1.0)
    body_section.footer.is_linked_to_previous = False
    page_number_format(body_section, "decimal", start=1)
    add_page_number_footer(body_section)

    # everything before Chapter 1 in the source is front matter this script
    # has already built, so it is dropped rather than printed twice
    cut = md.find("\n# Chapter 1")
    if cut < 0:
        cut = md.find("\n# ")
    body(doc, md[cut:] if cut > 0 else md, figroot, a.width)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    doc.save(out)

    print(f"\n  -> {out}")
    if _missing:
        print(f"\n  {len(_missing)} figure(s) or table(s) are marked in the "
              f"document as not present:")
        for m in _missing[:20]:
            print(f"    {m}")
        if len(_missing) > 20:
            print(f"    ... and {len(_missing) - 20} more")
        print("  Each appears in red in the document. None was silently "
              "omitted.")
    print("\n  IN WORD, BEFORE PRINTING:")
    print("    1. Select all and press F9 to build the table of contents.")
    n = 2
    if not getattr(a, "nofront", False):
        print(f"    {n}. Check the Certificate page. The sample thesis this "
              f"format")
        print("       came from names the wrong research topic on that page.")
        n += 1
    print(f"    {n}. Confirm the page numbering runs i, ii, iii through the "
          f"front")
    print("       matter and that Chapter 1 starts at Arabic 1.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
