"""
reclean_open_textbooks.py — SECOND-PASS paragraph-level clean of the open
                               textbook corpus, for NLLB EN→TIR translation.

Input:  F:\\...\\data\\clean\\open_textbooks_reconstructed\\{source}\\{subject}\\*.txt
Output: F:\\...\\data\\clean\\open_textbooks_reconstructed_v2\\{source}\\{subject}\\*.txt
        F:\\...\\data\\clean\\open_textbooks_reconstructed_v2\\clean_report_v2.txt

Script 53 did the first pass (boilerplate, LaTeX, end-matter, <40-char paras).
This pass works PARAGRAPH-BY-PARAGRAPH on that output and does two things.

1. NORMALISE — content-preserving repair, applied to every paragraph
   ────────────────────────────────────────────────────────────────
     • NBSP / thin / zero-width spaces → plain space; whitespace collapsed
     • stray ↵ ⏎ ⌐ pilcrow artifacts removed
     • leading wiki markup stripped         "* Foo" / ":Foo" / ";Foo"  → "Foo"
     • leading orphan punctuation stripped  "). Practitioners …"       → "Practitioners …"
     • trailing dangling opener stripped    "… interview room ("       → "… interview room"
     • inline URLs and bare URL path fragments removed
     • "An interactive H5P element has been excluded … view it online here:"
       prefix removed but any real prose AFTER it is kept
     • leading pedagogical label removed    "Learning Objectives State the …"
       (only unambiguous multi-word labels — never bare "Note"/"Answer",
        which would mangle the sentence that follows)

2. FILTER — each rule is a named function, True = drop the paragraph
   ─────────────────────────────────────────────────────────────────
     boilerplate/notice  surviving H5P/YouTube notices, "Return to X Search X",
                         image & photo credits, CC-licence blurbs, File:/Image:
                         markup, "shared under CC BY … remixed and/or curated by"
     ped. header         "Learning Objectives", "Key Takeaways", "Try It", …
     section heading     "3.5: Antibodies in Quantitation", "Chapter 4",
                         "7.3.4. The Proposed Theory", "Planet Earth/1h. …"
     all-caps header     "PHARMACEUTICAL ANALYSIS DATA TREATMENT"
     parenthetical       "(see Figure 3.2)", "(Image credit: … )"   [short only]
     citation-heavy      APA/Chicago bibliography entries, [1][2]-dominated paras
     latex residue       "\\begin{align*}", "\\[\\begin{array}" blocks 53 missed
     list-only           "1. photosynthesis 2. respiration 3. fermentation"
     exercise artifact   fill-in-the-blank "____", "Answer a: … Answer b: …"
     non-English         non-Latin script / accent density / function-word tests
     number-dominated    >60 % of non-space chars are digits/symbols/punctuation
     too short           < 60 characters after normalisation
     duplicate           exact repeat of an earlier paragraph in the same file

Design rules obeyed
───────────────────
  • paragraph level only (input is already \\n\\n separated) — never line level
  • when in doubt, KEEP — losing real content is worse than mild noise
  • Python stdlib only; no external libraries, no dictionary / spell-check
  • files in open_textbooks_reconstructed are opened READ-ONLY, never written

Usage
─────
  python reclean_open_textbooks.py --dry-run
  python reclean_open_textbooks.py
  python reclean_open_textbooks.py --skip-existing
  python reclean_open_textbooks.py --dry-run --limit 50
"""

import re
import sys
import argparse
from pathlib import Path
from collections import Counter, OrderedDict

# ── Paths ─────────────────────────────────────────────────────────────────────
IN_BASE  = Path(r"F:\Amharic - Tigrigna Project\data\clean\open_textbooks_reconstructed")
OUT_BASE = Path(r"F:\Amharic - Tigrigna Project\data\clean\open_textbooks_reconstructed_v2")
REPORT   = OUT_BASE / "clean_report_v2.txt"

MIN_PARA_CHARS = 60

# ══════════════════════════════════════════════════════════════════════════════
#  1. NORMALISATION
# ══════════════════════════════════════════════════════════════════════════════

_ODD_SPACE   = re.compile(r"[\u00a0\u2007\u202f\u200a\u2009\u2002\u2003\u200b\ufeff]")
_JUNK_GLYPH  = re.compile(r"[\u21b5\u23ce\u00b6\u2028\u2029]")      # ↵ ⏎ ¶
_WS          = re.compile(r"\s+")
_WIKI_PREFIX = re.compile(r"^(?:[*:;#]{1,4}|[-–—•]\s)\s*")
_LEAD_ORPHAN = re.compile(r"^[\s.,;:)\]}»…]+")
_TRAIL_OPEN  = re.compile(r"[\s([{«]+$")
_URL         = re.compile(r"https?://\S+|www\.[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\S*")
_URL_PATH    = re.compile(r"(?<![A-Za-z0-9])-?[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+/[A-Za-z0-9/_.\-]{4,}")

# "An interactive H5P element has been excluded … You can view it online here:"
# — remove the notice, KEEP whatever real prose follows it.
_NOTICE_PREFIX = re.compile(
    r"^.{0,200}?\b(?:has|have)\s+been\s+excluded\s+from\s+this\s+version[^:]{0,120}:\s*",
    re.I,
)

# ── pedagogical labels ───────────────────────────────────────────────────────
# STRIP list: unambiguous, multi-word — safe to remove from the front of a
# paragraph.  Bare words such as "Note", "Answer", "Exercise" are deliberately
# NOT here (stripping them mangles "Note that x = y" → "that x = y").
_PED_STRIP = [
    "by the end of this section, you will be able to",
    "by the end of this chapter, you will be able to",
    "by the end of this section you will be able to",
    "by the end of this module, you will be able to",
    "after completing this section, you should be able to",
    "after completing this chapter, you should be able to",
    "upon completion of this section, you should be able to",
    "upon completion of this chapter, you should be able to",
    "learning objectives", "learning objective", "learning outcomes",
    "chapter objectives", "section objectives", "module objectives",
    "key takeaways", "key takeaway", "key concepts", "key concept",
    "key terms", "key points", "key questions", "key ideas",
    "check your understanding", "critical thinking questions",
    "discussion questions", "questions for discussion", "review questions",
    "practice problems", "practice questions", "practice exercises",
    "everyday connection", "career connection", "link to learning",
    "real world application", "real-world application", "real world connection",
    "worked example", "worked examples", "section summary", "chapter summary",
    "chapter review", "section review", "concepts and summary", "chapter outline",
    "contributors and attributions", "media attributions", "text attributions",
    "licenses and attributions", "learning activities", "reflection questions",
    "problem solving strategy", "problem-solving strategy",
    "knowledge check", "concept check", "learning check", "self-assessment",
    "self assessment", "self-check", "think about it", "food for thought",
]
_PED_STRIP.sort(key=len, reverse=True)
_PED_STRIP_RE = re.compile(
    r"^(?:" + "|".join(re.escape(s) for s in _PED_STRIP) + r")\s*[:.\-–—]?\s+(?=[A-Z0-9“\"(])",
    re.IGNORECASE,
)
_PED_STRIP_ONLY = re.compile(
    r"^(?:" + "|".join(re.escape(s) for s in _PED_STRIP) + r")\s*[:.\-–—?]?\s*$",
    re.IGNORECASE,
)

# EXACT list: broader — a paragraph that is ONLY one of these is a dead header.
_PED_EXACT_EXTRA = [
    "objectives", "outcomes", "overview", "introduction", "conclusion", "summary",
    "in summary", "outline", "vocabulary", "glossary terms", "key words",
    "notes", "note", "tip", "tips", "warning", "caution", "important",
    "definition", "definitions", "solution", "solutions", "answer", "answers",
    "answer key", "exercise", "exercises", "practice", "activity", "activities",
    "applications", "resources", "additional resources", "further reading",
    "references", "attribution", "attributions", "contributors",
    "try it", "try this", "try it now", "your turn", "checkpoint",
    "test yourself", "quick check", "self check", "see also", "example",
    "examples", "case study", "video", "figure", "table", "image",
    "review", "recap", "takeaways", "goals", "purpose", "materials", "procedure",
]
_PED_EXACT = re.compile(
    r"^(?:" + "|".join(re.escape(s) for s in (_PED_STRIP + _PED_EXACT_EXTRA))
    + r")\s*[:.?!]?$",
    re.IGNORECASE,
)


def normalise(p):
    """Content-preserving repair. Returns (text, changed_bool)."""
    orig = p
    p = _ODD_SPACE.sub(" ", p)
    p = _JUNK_GLYPH.sub(" ", p)
    p = _WS.sub(" ", p).strip()
    p = _WIKI_PREFIX.sub("", p)
    p = _NOTICE_PREFIX.sub("", p)
    p = _URL.sub(" ", p)
    p = _URL_PATH.sub(" ", p)
    p = _LEAD_ORPHAN.sub("", p)
    p = _TRAIL_OPEN.sub("", p)
    p = _WS.sub(" ", p).strip()
    return p, (p != orig)


def strip_pedagogical_lead(p):
    """Remove a leading pedagogical label.  Returns (text, stripped_bool)."""
    if _PED_STRIP_ONLY.match(p):
        return "", True
    m = _PED_STRIP_RE.match(p)
    if not m:
        return p, False
    return p[m.end():].strip(), True


# ══════════════════════════════════════════════════════════════════════════════
#  2. FILTERS — each returns True when the paragraph should be DROPPED
# ══════════════════════════════════════════════════════════════════════════════

# ── A. surviving boilerplate / notices ───────────────────────────────────────
_NOTICE = [
    re.compile(r"(?:has|have)\s+been\s+excluded\s+from\s+this\s+version", re.I),
    re.compile(r"You can view (?:it|them) online here", re.I),
    re.compile(r"^Return to .{2,90}\bSearch\b", re.I),
    re.compile(r"^(?:File|Image|Media)\s*:\s*\S+\.(?:jpg|jpeg|png|gif|svg|ogg|ogv|webm|pdf)", re.I),
    re.compile(r"^\(?\s*Image (?:credit|source)\s*:", re.I),
    re.compile(r"^\(?\s*(?:Photo|Photograph|Illustration|Diagram) (?:by|credit|courtesy)\b", re.I),
    re.compile(r"via Wikimedia Commons", re.I),
    re.compile(r"is licensed under\b[^.]{0,60}\bauthored,\s*remixed,?\s*and/or curated by", re.I),
    re.compile(r"^This (?:page|chapter|book|text|section) (?:is|was) shared under", re.I),
    re.compile(r"^Printed and bound in the United", re.I),
    re.compile(r"^All rights reserved\b", re.I),
    re.compile(r"^Adapted (?:from|by)\b.{0,120}$", re.I),
    re.compile(r"^Sources?\s*:\s", re.I),
    re.compile(r"^Retrieved (?:from|on)\b", re.I),
    re.compile(r"^\[\d{1,3}\]\s*$"),
    re.compile(r"^CC LICEN[SC]ED CONTENT", re.I),
]
_LICENCE = re.compile(
    r"licen[sc]ed under (?:an?\s+)?(?:Creative Commons|CC[ \-]?BY)|"
    r"^CC[ \-]?BY[\w\-. ]*$|"
    r"^(?:This work is|Content is) (?:licensed|available) under",
    re.I,
)


def f_boilerplate_notice(p):
    for r in _NOTICE:
        if r.search(p):
            return True
    # short licence blurbs only — long paragraphs may legitimately DISCUSS licensing
    if len(p) < 400 and _LICENCE.search(p):
        return True
    return False


# ── B. pedagogical header standing alone ─────────────────────────────────────
def f_pedagogical_header(p):
    return bool(_PED_EXACT.match(p))


# ── C. numbered / named section headings ─────────────────────────────────────
# colon form is the LibreTexts section-title signature: "17.5: Theoretical …"
_HEAD_COLON = re.compile(r"^\d{1,3}(?:\.\d{1,3}){0,3}[A-Z]?\s*:\s*\S")
# multi-level dot form: "7.3.4. The Proposed Theory".  A SINGLE level ("4. Observe
# your map …") is an instruction, not a heading, so it is deliberately excluded.
_HEAD_DOT   = re.compile(r"^\d{1,3}(?:\.\d{1,3}){1,3}\.?\s+[A-Z(]")
_HEAD_NAMED = re.compile(
    r"^(?:Chapter|Unit|Module|Section|Part|Appendix|Lesson|Lab|Topic|Week|Slide|"
    r"Case Study|Video|Assignment|Quiz|Worksheet|Handout|Table|Figure|Box|Exhibit|"
    r"Exercise|Example|Problem|Question|Step|Objective|Outcome)"
    r"\s*[\dIVXA-Z]{0,6}\s*[:.\-–—]?\s*$",
    re.I,
)
_HEAD_EMPTY_NUM = re.compile(
    r"^(?:Exercise|Example|Problem|Figure|Table|Equation|Definition|Theorem|Box)\s*:\s*\S",
    re.I,
)
# wiki page path title: "Planet Earth/1h. Milankovitch cycles: …"
# (part after "/" must start with a digit or capital, so "and/or" cannot match)
_HEAD_PAGEPATH = re.compile(r"^[A-Z][A-Za-z0-9 ,'’&\-]{2,60}/[0-9A-Z]")
_SENT_END = re.compile(r"[.!?][\"'’”\)]?$")


def f_section_heading(p):
    if len(p) > 160:
        return False
    if _HEAD_NAMED.match(p):
        return True
    if _SENT_END.search(p):
        return False
    if _HEAD_COLON.match(p) or _HEAD_DOT.match(p):
        return True
    if _HEAD_EMPTY_NUM.match(p):
        return True
    if _HEAD_PAGEPATH.match(p) and len(p) < 120:
        return True
    return False


# ── D. ALL-CAPS header lines ─────────────────────────────────────────────────
def f_all_caps_header(p):
    if len(p) > 220:
        return False
    letters = [c for c in p if c.isalpha()]
    if len(letters) < 6:
        return False
    if any(c.islower() for c in letters):
        return False
    return sum(1 for c in letters if c.isupper()) >= 6


# ── E. parenthetical-only paragraphs ─────────────────────────────────────────
# only SHORT wrappers, or ones that are clearly a credit / cross-reference:
# a long parenthetical is usually a real aside with real content.
_PAREN_CREDIT = re.compile(
    r"^[(\[]\s*(?:credit|source|image|photo|photograph|adapted|modified|see |cf\.|"
    r"figure|fig\.|table|chart|graph|data from|courtesy)", re.I)
_PAREN_MAX = 120


def f_parenthetical_only(p):
    if len(p) < 2 or p[0] not in "([" or p[-1] not in ")]":
        return False
    inner = p[1:-1]
    if inner.count("(") != inner.count(")") or inner.count("[") != inner.count("]"):
        return False          # "(a) foo (b) bar" — not a single wrapper
    return len(p) <= _PAREN_MAX or bool(_PAREN_CREDIT.match(p))


# ── F. citation-dominated paragraphs ─────────────────────────────────────────
_BRACKET_REF = re.compile(r"\[\d{1,3}(?:[,–\-]\s*\d{1,3})*\]")
_PAREN_CITE  = re.compile(
    r"\([A-Z][A-Za-z’'\-]+(?:\s+(?:et al\.?|and|&)\s+[A-Z][A-Za-z’'\-]+)?,?\s+\d{4}[a-z]?\)")
_IBID        = re.compile(r"\b(?:ibid\.|op\.\s*cit\.|loc\.\s*cit\.)", re.I)
_BIB_AUTHOR  = re.compile(
    r"^\W{0,4}(?:\d{1,3}\.\s*)?[A-Z][A-Za-z’'\-]+,\s+"
    r"(?:[A-Z]\.|[A-Z][a-z]+)(?:[\s,&.][^.]{0,120})?")
_YEAR        = re.compile(r"\(?\b(?:1[6-9]\d{2}|20[0-4]\d)\b\)?")
_BIB_HINT    = re.compile(
    r"\b(?:doi\s*:|DOI\b|Retrieved\b|pp?\.\s*\d|Vol\.|vol\.\s*\d|no\.\s*\d|"
    r"Press\b|Journal\b|University Press|eds?\.|edited by|ISBN|Accessed\b|"
    r"\(Eds?\.\)|Review\b|Quarterly\b)", re.I)


def f_citation_heavy(p):
    if not p:
        return False
    marker_chars = sum(len(m.group(0)) for m in _BRACKET_REF.finditer(p))
    marker_chars += sum(len(m.group(0)) for m in _PAREN_CITE.finditer(p))
    if marker_chars / len(p) > 0.40:
        return True
    if len(p) < 160 and _IBID.search(p):
        return True
    # bibliography entry: "Surname, A. B. (2019). …" / "Surname, Given. 2012. “…”"
    if len(p) < 700 and _BIB_AUTHOR.match(p):
        head = p[:200]
        if _YEAR.search(head) and (_BIB_HINT.search(p) or re.search(r"[“\"].{5,}[”\"]", p)):
            return True
    return False


# ── G. LaTeX residue that survived the first pass ────────────────────────────
_LATEX = re.compile(r"\\(?:begin|end)\{|\\\\\[|\\,\\,|\\text\{|\\frac|\\mathrm|&=")


def f_latex_residue(p):
    return bool(_LATEX.search(p))


# ── H. list-only paragraphs (vocabulary lists, TOC fragments) ────────────────
_LIST_MARK = re.compile(r"(?:^|\s)(?:\d{1,2}|[a-hA-H])[.)]\s")
_LIST_OPEN = re.compile(r"^\(?(?:\d{1,2}|[a-hA-H])[.)]\s")
_LIST_MAX_ITEM = 30          # deliberately tight: MCQ options / real questions survive


def f_list_only(p):
    if not _LIST_OPEN.match(p):
        return False          # prose that merely CONTAINS a list is kept
    if "?" in p:
        return False          # a question with options is real content — keep
    marks = list(_LIST_MARK.finditer(p))
    if len(marks) < 3:
        return False
    segs = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(p)
        segs.append(p[m.end():end].strip())
    if not segs or max(len(s) for s in segs) >= 60:
        return False          # any long item means these are real sentences
    return (sum(len(s) for s in segs) / len(segs)) < _LIST_MAX_ITEM


# ── I. exercise artifacts (fill-in-the-blank, answer keys) ───────────────────
_BLANK   = re.compile(r"_{4,}")
_ANSWERS = re.compile(r"\bAnswers?\s+[a-hA-H]\s*[:.]")


def f_exercise_artifact(p):
    blanks = _BLANK.findall(p)
    if len(blanks) >= 2:
        return True
    if len(blanks) == 1 and len(p) < 200:
        return True
    if len(_ANSWERS.findall(p)) >= 2:
        return True
    return False


# ── J. non-English paragraphs ────────────────────────────────────────────────
_ACCENT_RANGE = re.compile(
    r"[\u00C0-\u00FF\u0100-\u024F\u0250-\u02AF\u02B0-\u02FF\u0300-\u036F\u1E00-\u1EFF]")
_NONLATIN = re.compile(
    r"[\u0400-\u04FF\u0530-\u058F\u0590-\u05FF\u0600-\u06FF\u0900-\u097F"
    r"\u1200-\u137F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")
_TOKEN = re.compile(r"[A-Za-z\u00C0-\u024F][A-Za-z\u00C0-\u024F'’\-]+")

_FOREIGN_FW = set("""
de la le les des du et est sont pour que qui dans une aux avec sur par ne pas plus ou
son ses cette nous vous ils elles mais comme tout tous ainsi chez sans leur
der die das den dem und ist nicht mit sich auf ein eine als auch von zu im nach
aus bei dass wird werden haben sein oder aber nur noch wie
el los las un una en por con para se su del al lo como pero sus este esta muy
il lo gli di che non si per sono nel della delle dal alla anche piu
os as em nao uma dos das pelo pela nos ser muito mais
van het een zij maar ook niet zijn voor deze
ad in ut cum quod sed quae esse enim autem
""".split())
_ENGLISH_FW = set("""
the of and to in is are was were that this these those it for as with on be by an or
from at not have has had but they their there which when what who will would can could
about into more other some such than then them two also may over only after
""".split())


def f_non_english(p):
    letters = [c for c in p if c.isalpha()]
    if len(letters) < 25:
        return False
    # 1. non-Latin script dominance
    if len(_NONLATIN.findall(p)) / len(letters) > 0.20:
        return True
    # 2. accented-Latin density (transliterations, glossed linguistics examples)
    if sum(1 for c in letters if _ACCENT_RANGE.match(c)) / len(letters) > 0.08:
        return True
    # 3. function-word signature (Spanish / French / German / Italian / Latin …)
    toks = [t.lower() for t in _TOKEN.findall(p)]
    if len(toks) >= 12:
        fw = sum(1 for t in toks if t in _FOREIGN_FW) / len(toks)
        en = sum(1 for t in toks if t in _ENGLISH_FW) / len(toks)
        if fw > 0.20 and en < 0.05:
            return True
    return False


# ── K. number / symbol dominated paragraphs ──────────────────────────────────
def f_number_dominated(p):
    ns = [c for c in p if not c.isspace()]
    if len(ns) < 20:
        return False
    return sum(1 for c in ns if not c.isalpha()) / len(ns) > 0.60


# ── L. too short ─────────────────────────────────────────────────────────────
def f_too_short(p):
    return len(p) < MIN_PARA_CHARS


# ── filter chain (order = attribution priority) ──────────────────────────────
FILTERS = OrderedDict([
    ("boilerplate/notice",   f_boilerplate_notice),
    ("ped. header",          f_pedagogical_header),
    ("section heading",      f_section_heading),
    ("all-caps header",      f_all_caps_header),
    ("parenthetical",        f_parenthetical_only),
    ("citation-heavy",       f_citation_heavy),
    ("latex residue",        f_latex_residue),
    ("list-only",            f_list_only),
    ("exercise artifact",    f_exercise_artifact),
    ("non-English",          f_non_english),
    ("number-dominated",     f_number_dominated),
    ("too short",            f_too_short),
])

REPORT_ORDER = [
    "too short", "ped. header", "non-English", "list-only", "citation-heavy",
    "number-dominated", "all-caps header", "parenthetical", "boilerplate/notice",
    "section heading", "latex residue", "exercise artifact", "duplicate",
]


# ══════════════════════════════════════════════════════════════════════════════
#  3. FILE PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(raw, stats):
    """raw text → list of kept paragraphs; `stats` is a Counter."""
    kept = []
    seen = set()
    for para in raw.split("\n\n"):
        if not para.strip():
            continue
        stats["paras_in"] += 1

        p, changed = normalise(para)
        if changed:
            stats["normalised"] += 1
        if not p:
            stats["drop:too short"] += 1
            continue

        p2, stripped = strip_pedagogical_lead(p)
        if stripped:
            if not p2:
                stats["drop:ped. header"] += 1
                continue
            stats["ped. label stripped"] += 1
            p = p2

        dropped = False
        for name, fn in FILTERS.items():
            if fn(p):
                stats["drop:" + name] += 1
                dropped = True
                break
        if dropped:
            continue

        key = p.lower()
        if key in seen:
            stats["drop:duplicate"] += 1
            continue
        seen.add(key)

        kept.append(p)
        stats["paras_out"] += 1
    return kept


def build_report(args, n_in, n_skipped, n_written, stats, out_sizes, per_source):
    pin, pout = stats["paras_in"], stats["paras_out"]
    pct = (100.0 * pout / pin) if pin else 0.0
    median_kb = 0.0
    if out_sizes:
        s = sorted(out_sizes)
        median_kb = s[len(s) // 2] / 1024.0

    L = []
    L.append("=" * 60)
    L.append(" open_textbooks second-pass cleaning report")
    L.append("=" * 60)
    if args.dry_run:
        L.append("*** DRY RUN — no files written ***")
    L.append(f"Input files           : {n_in:,}")
    L.append(f"Skipped               : {n_skipped:,}")
    L.append(f"Kept files            : {n_written:,}  "
             f"({100.0 * n_written / n_in if n_in else 0:.1f}%)")
    L.append(f"Total paragraphs in   : {pin:,}")
    L.append(f"Total paragraphs out  : {pout:,}  ({pct:.1f}%)")
    for name in REPORT_ORDER:
        L.append(f"  Dropped ({name})".ljust(34) + f": {stats['drop:' + name]:,}")
    L.append("")
    L.append(f"  Paragraphs repaired and kept (normalised) : {stats['normalised']:,}")
    L.append(f"  Pedagogical label stripped, rest kept     : {stats['ped. label stripped']:,}")
    L.append("")
    L.append(f"Total output chars    : {stats['out_chars']:,}")
    L.append(f"Median output file    : {median_kb:,.1f} KB")
    L.append("")
    L.append("Per source:")
    for s_name in sorted(k for k in per_source if k != "__subjects__"):
        c = per_source[s_name]
        L.append(f"  {s_name:<11}: files={c['files']:,}  in={c['in']:,}  out={c['out']:,}"
                 f"  ({100.0 * c['out'] / c['in'] if c['in'] else 0:.1f}%)")
    L.append("")
    L.append("Per subject:")
    subjects = per_source.get("__subjects__", {})
    for key in sorted(subjects):
        c = subjects[key]
        L.append(f"  {key:<28}: in={c['in']:,}  out={c['out']:,}"
                 f"  ({100.0 * c['out'] / c['in'] if c['in'] else 0:.1f}%)")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(
        description="Second-pass paragraph-level clean of the open textbook corpus")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute and print stats without writing any file")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip files already present in the output tree")
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N files (debugging)")
    args = ap.parse_args()

    if not IN_BASE.is_dir():
        sys.exit(f"Input folder not found: {IN_BASE}")

    files = sorted(f for f in IN_BASE.rglob("*.txt") if f.name != "clean_report.txt")
    if args.limit:
        files = files[:args.limit]

    stats = Counter()
    per_source = {"__subjects__": {}}
    out_sizes = []
    n_in = len(files)
    n_skipped = n_written = 0

    for i, src in enumerate(files, 1):
        rel = src.relative_to(IN_BASE)
        dst = OUT_BASE / rel
        source  = rel.parts[0] if len(rel.parts) > 1 else "(root)"
        subject = "/".join(rel.parts[:2]) if len(rel.parts) > 2 else source

        if args.skip_existing and dst.exists():
            n_skipped += 1
            continue

        try:
            raw = src.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"  ! unreadable {rel}: {e}")
            n_skipped += 1
            continue

        fstats = Counter()
        kept = clean_text(raw, fstats)
        stats.update(fstats)

        for bucket, key in ((per_source, source),
                            (per_source["__subjects__"], subject)):
            c = bucket.setdefault(key, Counter())
            c["in"]    += fstats["paras_in"]
            c["out"]   += fstats["paras_out"]
            c["files"] += 1

        if not kept:
            n_skipped += 1
            continue

        body = "\n\n".join(kept) + "\n"
        nbytes = len(body.encode("utf-8"))
        out_sizes.append(nbytes)
        stats["out_chars"] += len(body)

        if not args.dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(body, encoding="utf-8")
        n_written += 1

        if i % 200 == 0:
            print(f"  … {i}/{n_in} files", flush=True)

    text = build_report(args, n_in, n_skipped, n_written, stats, out_sizes, per_source)
    print(text)

    if not args.dry_run:
        OUT_BASE.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text + "\n", encoding="utf-8")
        print(f"\nReport written to {REPORT}")


if __name__ == "__main__":
    main()
