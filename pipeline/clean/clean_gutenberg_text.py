"""
Clean Project Gutenberg Plain-Text eBooks — v4
===============================================
Non-destructive: originals in Gutenberg\\ are never touched.
Cleaned versions go to Gutenberg_cleaned\\ (parallel subfolder tree).

NOTE on Gutenberg format: Gutenberg plain-text files separate EVERY line
(including consecutive prose lines in the same paragraph) with a blank
line (\\n\\n).  This means the file looks like double-spaced text.  All
cleaning logic is designed around this "one line per block" structure.

WHAT THIS SCRIPT STRIPS (in order):

  1. PG front/back boilerplate — everything before "*** START OF ***" and
     everything from "*** END OF ***" onward.

  2. Volunteer credit — "Produced by …" / "E-text prepared by …" that PG
     inserts as the very first content block after the START marker.

  3. Front-matter notes — pgdp.net / gutenberg.org URL blocks, "Note:
     Project Gutenberg also has an HTML version…" blocks, and
     [Transcriber's Note: …] blocks that appear at the top of the body
     (first 4 000 chars).

  4. TABLE OF CONTENTS — CONTENTS heading and all lines up to where body
     text begins, detected by disappearance of page-number references.
     Also catches LIST OF ILLUSTRATIONS / PLATES / MAPS sections.

  5. Back-matter cut — removes everything from the first occurrence of any
     of these headings (standalone line, last 40% of body):
       INDEX / GENERAL INDEX / INDEX OF …
       ADVERTISEMENTS / ADVERTISEMENT
       BY THE SAME AUTHOR / WORKS BY THE SAME AUTHOR / BOOKS BY THE AUTHOR
       BIBLIOGRAPHY / BIBLIOGRAPHICAL NOTE
       PUBLISHER'S NOTE (when in back-matter position)

  6. [Illustration: …] and similar visual-content placeholders (multi-line).

  7. Inline editorial tags —
       [Page N]            page-number markers
       [Sidenote: …]       marginal sidenotes (can span multiple lines)
       [Greek: …]          transliterated language blocks
       [Hebrew: …] / [Latin: …] / [Music: …] / [HW: …] / [TN: …]
       [Transcriber's Note: …] / [Editor's Note: …] mid-body instances

  8. Footnote definition blocks — runs of 2 + consecutive lines each
     starting with [N] (e.g. "[1] See chapter…"), which are footnote
     definitions placed after a chapter.

  9. Asterisk section separators — lines consisting only of * * * (in any
     spacing), removed entirely.

 10. ASCII table/border lines — lines where >55 % of non-whitespace chars
     are |  +  =  _  characters.

 11. Publisher price/binding lines — standalone lines like "_2s._",
     "Price 5 cents", "bound in cloth", which mark publisher ads.

 12. Non-English line-block runs — ≥ 8 consecutive blocks where every
     block has ≥ 3 % accented alphabetic characters (French, German, etc.).

Usage:
    python scripts/clean_gutenberg_text.py               # full run
    python scripts/clean_gutenberg_text.py --sample 25
    python scripts/clean_gutenberg_text.py --sample 25 --show-excerpts
"""

import re
import json
import argparse
import random
from pathlib import Path
from collections import Counter

ROOT    = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "Downloaded Datasets" / "English_Source_For_Translation" / "Gutenberg"
OUT_DIR = ROOT / "data" / "Downloaded Datasets" / "English_Source_For_Translation" / "Gutenberg_cleaned"
REPORT_PATH = OUT_DIR / "cleaning_report.jsonl"

SKIP_DIRS = {"_duplicates_already_in_subfolders"}

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: PG start/end markers
# ─────────────────────────────────────────────────────────────────────────────
START_PATTERNS = [
    ("modern",      re.compile(r'\*{3}\s*START OF THE PROJECT GUTENBERG EBOOK[^\n]*\*{3}', re.IGNORECASE)),
    ("legacy_star", re.compile(r'^\*{3}START\b',                                           re.IGNORECASE | re.MULTILINE)),
    ("legacy_text", re.compile(r'^START OF THE PROJECT GUTENBERG',                         re.IGNORECASE | re.MULTILINE)),
    ("small_print", re.compile(r'\*END\*THE SMALL PRINT',                                  re.IGNORECASE)),
]
END_PATTERNS = [
    ("modern",       re.compile(r'\*{3}\s*END OF THE PROJECT GUTENBERG EBOOK[^\n]*\*{3}', re.IGNORECASE)),
    ("legacy_lower", re.compile(r'^End of (?:the )?Project Gutenberg',                    re.IGNORECASE | re.MULTILINE)),
    ("legacy_upper", re.compile(r'^END OF THE PROJECT GUTENBERG',                         re.IGNORECASE | re.MULTILINE)),
]

def _find_marker(text, patterns):
    for tag, pat in patterns:
        m = pat.search(text)
        if m:
            return m.start(), m.end(), tag
    return -1, -1, "none"

def extract_body(text):
    start_pos, start_end, start_method = _find_marker(text, START_PATTERNS)
    if start_pos == -1:
        body, start_method, start_cut = text, "fallback_no_start", 0
    else:
        body, start_cut = text[start_end:], start_end
    end_pos, _, end_method = _find_marker(body, END_PATTERNS)
    if end_pos == -1:
        end_method, end_cut = "fallback_no_end", 0
    else:
        end_cut = len(body) - end_pos
        body = body[:end_pos]
    return body, start_method, end_method, start_cut, end_cut


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Volunteer credit ("Produced by …")
# ─────────────────────────────────────────────────────────────────────────────
_CREDIT_RE = re.compile(
    r'^(Produced by|E-text prepared by|Transcribed by|HTML version by)',
    re.IGNORECASE,
)

def strip_volunteer_credit(body):
    lines = body.split('\n')
    first = next((i for i, ln in enumerate(lines) if ln.strip()), -1)
    if first == -1 or not _CREDIT_RE.match(lines[first].strip()):
        return body, False
    end = first
    for i in range(first, len(lines)):
        if i > first and not lines[i].strip():
            break
        end = i
    del lines[first:end + 1]
    return '\n'.join(lines), True


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Front-matter notes (pgdp URLs, HTML file refs, Transcriber Notes)
#
# Many files begin with volunteer/editorial blocks that the basic credit
# stripper doesn't catch because they don't start with "Produced by":
#   • "Online Distributed Proofreading Team at http://www.pgdp.net …"
#   • "Note: Project Gutenberg also has an HTML version … See *.htm or *.zip"
#   • "[Transcriber's Note: … corrected …]"  (may span several blocks)
#
# Strategy: inspect the first FRONT_ZONE characters, split into double-newline
# blocks, and drop any block that contains one of the trigger strings.
# ─────────────────────────────────────────────────────────────────────────────
FRONT_ZONE = 4000

_FRONT_TRIGGERS = [
    re.compile(r'pgdp\.net',                                    re.IGNORECASE),
    re.compile(r'gutenberg\.org/dirs',                          re.IGNORECASE),
    re.compile(r'also\s+has\s+an\s+html\s+version',             re.IGNORECASE),
    re.compile(r'distributed\s+proofreading',                   re.IGNORECASE),
    re.compile(r'\.htm[l]?\b.*\bor\b|\bor\b.*\.htm[l]?\b',     re.IGNORECASE),
    re.compile(r'\[Transcriber',                                re.IGNORECASE),
    re.compile(r'\[Proofreader',                                re.IGNORECASE),
    re.compile(r'\[Editor',                                     re.IGNORECASE),
    re.compile(r'produced\s+from\s+(?:scanned\s+)?images',      re.IGNORECASE),
    re.compile(r'honor\s+of\s+distributed\s+proofreaders',      re.IGNORECASE),
    re.compile(r'uploaded\s+to\s+the\s+(?:PG|gutenberg)',       re.IGNORECASE),
]

def _is_front_continuation(block: str) -> bool:
    """
    True for blocks that are almost certainly NOT book content and are
    "bridging" fragments inside a note block (indented lines, short
    connector words, URL-only lines, .zip / .htm references).
    """
    s = block.strip()
    if not s:
        return True
    if len(s) <= 4:                          # "or", "and", "or."
        return True
    if re.match(r'^https?://', s):           # bare URL
        return True
    if re.search(r'\.zip\b|\.htm[l]?\b', s, re.IGNORECASE):
        return True
    if block.startswith('  ') or block.startswith('\t'):
        if len(s) < 80:                      # short indented continuation
            return True
    return False


def strip_front_notes(body):
    """
    Remove volunteer-credit continuation blocks and editorial note blocks
    (pgdp URLs, HTML-version notes, [Transcriber's Note:] etc.) that appear
    at the top of the body.  Uses trigger-then-bridge logic: once a trigger
    fires, adjacent continuation fragments are also removed.
    """
    zone  = body[:FRONT_ZONE]
    rest  = body[FRONT_ZONE:]
    parts = re.split(r'(\n{2,})', zone)

    block_seps = []
    for i in range(0, len(parts), 2):
        block_seps.append((parts[i], parts[i + 1] if i + 1 < len(parts) else ''))

    def is_trigger(block):
        return any(pat.search(block) for pat in _FRONT_TRIGGERS)

    result        = []
    total_removed = 0
    in_note       = False
    open_bracket  = False

    for block, sep in block_seps:
        # If we're inside an open [Transcriber…] bracket, consume until closed
        if open_bracket:
            total_removed += len(block) + len(sep)
            if ']' in block:
                open_bracket = False
            continue

        triggered = is_trigger(block)

        if triggered:
            in_note = True
            total_removed += len(block) + len(sep)
            opens  = block.count('[')
            closes = block.count(']')
            if opens > closes:
                open_bracket = True
        elif in_note and _is_front_continuation(block):
            # Bridge fragment inside a note — remove it
            total_removed += len(block) + len(sep)
        else:
            in_note = False
            result.append(block)
            result.append(sep)

    # If an open bracket extends into rest, consume until ']'
    if open_bracket:
        close = rest.find(']')
        if close != -1:
            total_removed += close + 1
            rest = rest[close + 1:]

    return ''.join(result) + rest, total_removed


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Table of Contents (page-number-density approach)
# ─────────────────────────────────────────────────────────────────────────────
_TOC_HEADING_RE = re.compile(
    r'(?m)^[ \t]*(?:TABLE\s+OF\s+)?(?:CONTENTS?|LIST\s+OF\s+'
    r'(?:ILLUSTRATIONS?|FIGURES?|PLATES?|MAPS?|TABLES?))[ \t]*$',
    re.IGNORECASE,
)
_PAGENUM_RE = re.compile(r'[\s.]{3,}\d{1,4}\s*$')
_TOC_INNER_HEADING_RE = re.compile(
    r'^\s*(?:PAGE|LIST\s+OF|PLATES?|FIGURES?)\s*$', re.IGNORECASE
)
BODY_RUN = 10


def _blocks(text):
    parts = re.split(r'(\n{2,})', text)
    i = 0
    while i < len(parts):
        block = parts[i]
        sep   = parts[i + 1] if i + 1 < len(parts) else ''
        yield block, sep
        i += 2


def strip_toc(body):
    total_removed = 0
    for _ in range(8):
        search_end = max(8000, len(body) // 5)
        m = _TOC_HEADING_RE.search(body[:search_end])
        if not m:
            break
        toc_start = m.start()
        rest      = body[m.end():]

        consecutive = 0
        body_start  = None
        pos         = 0

        for block, sep in _blocks(rest):
            s = block.strip()
            is_content = bool(s and re.search(r'[a-z]', s))
            has_pagenum = (bool(_PAGENUM_RE.search(s))
                           or bool(_TOC_INNER_HEADING_RE.match(s)))

            if is_content and not has_pagenum:
                if consecutive == 0:
                    body_start = pos
                consecutive += 1
                if consecutive >= BODY_RUN:
                    cut_end = m.end() + body_start
                    removed = cut_end - toc_start
                    body = body[:toc_start] + body[cut_end:]
                    total_removed += removed
                    break
            else:
                consecutive = 0
                body_start  = None

            pos += len(block) + len(sep)
        else:
            break

    return body, total_removed


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Back-matter cut (INDEX + ADVERTISEMENTS + BIBLIOGRAPHY etc.)
# ─────────────────────────────────────────────────────────────────────────────
_BACKMATTER_RE = re.compile(
    r'(?m)^[ \t]*('
    # Index variants
    r'(?:GENERAL\s+)?INDEX(?:\s+OF\s+[A-Z][A-Z\s]+)?'
    r'|(?:ALPHABETICAL\s+)?INDEX'
    # Advertisements / publisher material
    r'|ADVERTISEMENTS?'
    r'|PUBLISHER[\'S]*\s+(?:NOTE|ANNOUNCEMENT|CATALOG(?:UE)?)'
    # Works by the same author
    r'|(?:OTHER\s+)?(?:WORKS?|BOOKS?)\s+BY\s+(?:THE\s+)?(?:SAME\s+)?AUTHOR'
    r'|BY\s+THE\s+(?:SAME\s+)?AUTHOR'
    r'|(?:OTHER\s+)?PUBLICATIONS?\s+BY\s+THE\s+AUTHOR'
    # Bibliography
    r'|BIBLIOGRAPH(?:Y|ICAL\s+NOTE)'
    r'|(?:SELECT\s+)?BIBLIOGRAPHY'
    # Reference lists
    r'|REFERENCES?\s+(?:AND\s+NOTES?|LIST)'
    r')[ \t]*$',
    re.IGNORECASE,
)

def strip_back_matter(body):
    zone_start = int(len(body) * 0.60)
    m = _BACKMATTER_RE.search(body[zone_start:])
    if not m:
        return body, 0
    cut = zone_start + m.start()
    return body[:cut], len(body) - cut


# ─────────────────────────────────────────────────────────────────────────────
# Step 6: [Illustration: …] and similar visual-content placeholders
# ─────────────────────────────────────────────────────────────────────────────
_ILLUS_RE = re.compile(
    r'\[(?:Illustration|Figure|Fig\.|Photo|Image|Plate|Drawing|Map|Diagram|Chart)\b'
    r'[\s\S]*?\]',
    re.IGNORECASE,
)

def strip_illustrations(text):
    cleaned, n = _ILLUS_RE.subn('', text)
    return cleaned, n


# ─────────────────────────────────────────────────────────────────────────────
# Step 7: Inline editorial tags
#   [Page N]          page-number markers
#   [Sidenote: …]     marginal sidenotes (may span several lines)
#   [Greek: …]        transliterated language blocks
#   [Hebrew/Latin/Music/HW/TN/oe/ae: …]
#   [Transcriber's Note: …] mid-body instances
# ─────────────────────────────────────────────────────────────────────────────
_PAGE_MARKER_RE = re.compile(r'\[Page\s+[ivxlcdmIVXLCDM\d]+\]', re.IGNORECASE)

# Balanced-bracket removal for tags with potential multi-line content.
# [^\[]* avoids crossing into a different opening bracket.
_EDITORIAL_TAG_RE = re.compile(
    r'\[(?:'
    r'Sidenote'
    r'|Greek|Latin|Hebrew|Arabic|Sanskrit'
    r'|Music|HW|TN|oe|ae'
    r'|Transcriber(?:\'s)?\s+(?:Note|notes?)'
    r'|Proofreader(?:\'s)?\s+Note'
    r'|Editor(?:\'s)?\s+Note'
    r')[^\[]*?\]',
    re.IGNORECASE | re.DOTALL,
)

def strip_inline_tags(text):
    n = 0
    text, k = _PAGE_MARKER_RE.subn('', text);   n += k
    text, k = _EDITORIAL_TAG_RE.subn('', text); n += k
    return text, n


# ─────────────────────────────────────────────────────────────────────────────
# Step 8: Footnote definition blocks
#
# In Gutenberg double-spaced format, each footnote definition is its own
# double-newline-separated block starting with [N].  Runs of 2 + consecutive
# such blocks are footnote sections placed after chapters.  Inline references
# like "see [7]" appear mid-sentence (not at block start) and are unaffected.
# ─────────────────────────────────────────────────────────────────────────────
_FN_BLOCK_START_RE = re.compile(r'^[ \t]*\[\d{1,4}\]', re.MULTILINE)

def strip_footnote_defs(text):
    parts  = re.split(r'(\n{2,})', text)
    blocks = [parts[i] for i in range(0, len(parts), 2)]
    seps   = [parts[i] for i in range(1, len(parts), 2)]
    while len(seps) < len(blocks):
        seps.append('')

    is_fn = [bool(_FN_BLOCK_START_RE.match(b.strip())) and bool(b.strip())
             for b in blocks]

    result, removed = [], 0
    i = 0
    while i < len(blocks):
        if is_fn[i]:
            j = i
            while j < len(blocks) and is_fn[j]:
                j += 1
            if j - i >= 2:       # run of 2+ footnote blocks → remove
                removed += j - i
                i = j
                continue
        result.append(blocks[i])
        result.append(seps[i])
        i += 1

    return ''.join(result), removed


# ─────────────────────────────────────────────────────────────────────────────
# Step 9: Asterisk section separators  (* * *  or  *   *   *   *   *)
# ─────────────────────────────────────────────────────────────────────────────
_ASTERISK_SEP_RE = re.compile(
    r'^[ \t]*\*(?:[ \t]*\*){2,}[ \t]*$',
    re.MULTILINE,
)

def strip_asterisk_seps(text):
    cleaned, n = _ASTERISK_SEP_RE.subn('', text)
    return cleaned, n


# ─────────────────────────────────────────────────────────────────────────────
# Step 10: ASCII table / box-drawing lines
# ─────────────────────────────────────────────────────────────────────────────
_TABLE_CHARS = set('|+=_')

def _is_table_line(line):
    s = line.strip()
    if not s or len(s) < 6:
        return False
    non_ws = re.sub(r'\s', '', s)
    table_n = sum(1 for c in non_ws if c in _TABLE_CHARS)
    return table_n / len(non_ws) > 0.55

def strip_table_lines(text):
    lines = text.split('\n')
    kept, removed = [], 0
    for ln in lines:
        if _is_table_line(ln):
            removed += 1
        else:
            kept.append(ln)
    return '\n'.join(kept), removed


# ─────────────────────────────────────────────────────────────────────────────
# Step 11: Publisher price / binding lines
#
# Standalone lines like "_2s._", "Price 5 cents", "bound in cloth" mark
# publisher book-advertisement pages.  Strip only lines that EXACTLY match
# these patterns (not prose sentences that happen to mention a price).
# ─────────────────────────────────────────────────────────────────────────────
_PRICE_LINE_RE = re.compile(
    r'^[ \t]*(?:'
    r'_\d+[sd]\._[^\n]*'          # _2s._ each, bound in cloth
    r'|\d+[sd]\.\s*(?:each|net|cloth|paper)[^\n]*'
    r'|(?:Price|Priced)\s+\d+[^\n]{0,30}'  # Price 5 cents
    r'|bound\s+in\s+cloth[^\n]*'
    r'|paper\s+cover[^\n]*'
    r')[ \t]*$',
    re.MULTILINE | re.IGNORECASE,
)

def strip_price_lines(text):
    cleaned, n = _PRICE_LINE_RE.subn('', text)
    return cleaned, n


# ─────────────────────────────────────────────────────────────────────────────
# Step 12: Non-English line-block runs
# ─────────────────────────────────────────────────────────────────────────────
_ACCENTED_RE   = re.compile(
    r'[àâäèéêëîïôùûüçœæÀÂÄÈÉÊËÎÏÔÙÛÜÇŒÆ'
    r'ğşıöüÖÜİĞŞñÑãõÃÕáíóúÁÍÓÚýÝ'
    r'ďěňřšťžĎĚŇŘŠŤŽąćęłńśźżĄĆĘŁŃŚŹŻåøÅØäöÄÖ]'
)
_ASCII_ALPHA_RE = re.compile(r'[a-zA-Z]')
FOREIGN_RUN    = 8
FOREIGN_THRESH = 0.03

def _accent_ratio(s):
    acc   = len(_ACCENTED_RE.findall(s))
    alp   = len(_ASCII_ALPHA_RE.findall(s))
    total = acc + alp
    return acc / total if total >= 12 else 0.0

def strip_foreign_blocks(text):
    parts  = re.split(r'(\n{2,})', text)
    blocks = [parts[i] for i in range(0, len(parts), 2)]
    seps   = [parts[i] for i in range(1, len(parts), 2)]
    while len(seps) < len(blocks):
        seps.append('')

    ratios  = [_accent_ratio(b) for b in blocks]
    n       = len(blocks)
    foreign = [False] * n

    for i in range(n - FOREIGN_RUN + 1):
        window = ratios[i:i + FOREIGN_RUN]
        if all(r >= FOREIGN_THRESH for r in window):
            for j in range(i, i + FOREIGN_RUN):
                foreign[j] = True

    result, removed = [], 0
    for i, (block, sep) in enumerate(zip(blocks, seps)):
        if foreign[i] and block.strip():
            removed += 1
        else:
            result.append(block)
            result.append(sep)
    return ''.join(result), removed


# ─────────────────────────────────────────────────────────────────────────────
# Quality diagnostics
# ─────────────────────────────────────────────────────────────────────────────
SHORT_WORD_WHITELIST = {
    "a","i","is","it","in","on","at","to","of","or","an","as","if",
    "be","we","he","do","no","so","up","us","my","am","by","go","me",
    "ex","ok","vs","re","ad","id","hi","oh","um","ah","yo",
    "the","and","for","you","not","but","are","was","his","her","its",
    "our","out","who","how","why","one","two","may","can","all","any",
    "new","use","yes","had","has","him","did","say","get","now","see",
    "own","old","man","men","day","way","too","she","they","then","said",
    "into","this","that","with","from","been","have","will","were","more",
    "also","over","such","even","most","upon","back","them","make","like",
    "time","when","than","only","very","much","well","know","just","some",
    "what","your","came","life","made","long","come","part","down","each",
    "must","both","hand","here","last","same","off","yet","nor",
}
_WORD_RE = re.compile(r'[A-Za-z]+')

def corruption_score(text):
    words = _WORD_RE.findall(text)
    if not words:
        return 0.0, 0
    short      = [w for w in words if 1 <= len(w) <= 3]
    suspicious = [w for w in short if w.lower() not in SHORT_WORD_WHITELIST]
    return len(suspicious) / len(words), len(words)

def english_ratio(text):
    non_ws = re.sub(r'\s', '', text)
    if not non_ws:
        return 0.0
    ascii_alpha = sum(1 for c in non_ws if c.isalpha() and ord(c) < 128)
    return ascii_alpha / len(non_ws)

def repeated_short_lines(text, max_chars=80):
    lines     = text.splitlines()
    total     = max(len(lines), 1)
    threshold = max(4, total // 100)
    counts    = Counter(ln.strip() for ln in lines if 0 < len(ln.strip()) <= max_chars)
    return [(ln, cnt) for ln, cnt in counts.most_common(20) if cnt >= threshold][:10]


# ─────────────────────────────────────────────────────────────────────────────
# Per-file pipeline
# ─────────────────────────────────────────────────────────────────────────────
def clean_file(path, rel_path):
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return {"file": str(rel_path), "error": str(e)}

    original_len = len(raw)

    body, start_method, end_method, start_cut, end_cut = extract_body(raw)
    body, credit_stripped          = strip_volunteer_credit(body)
    body, front_notes_removed      = strip_front_notes(body)
    body, toc_chars_removed        = strip_toc(body)
    body, backmatter_chars_removed = strip_back_matter(body)
    body, illus_removed            = strip_illustrations(body)
    body, inline_tags_removed      = strip_inline_tags(body)
    body, footnote_defs_removed    = strip_footnote_defs(body)
    body, asterisk_seps_removed    = strip_asterisk_seps(body)
    body, table_lines_removed      = strip_table_lines(body)
    body, price_lines_removed      = strip_price_lines(body)
    body, foreign_blocks_removed   = strip_foreign_blocks(body)

    # Normalise: collapse excessive blank lines
    body = re.sub(r'\n{5,}', '\n\n\n\n', body)

    cscore, word_count  = corruption_score(body)
    eratio              = english_ratio(body)
    rep_lines           = repeated_short_lines(body)
    pct_removed         = 100.0 * (1.0 - len(body) / max(original_len, 1))
    suspicious_overtrim = len(body) < 2000

    out_path = OUT_DIR / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(body, encoding="utf-8")

    return {
        "file":                      str(rel_path),
        "original_chars":            original_len,
        "cleaned_chars":             len(body),
        "pct_removed":               round(pct_removed, 1),
        "start_method":              start_method,
        "end_method":                end_method,
        "volunteer_credit_stripped": credit_stripped,
        "front_notes_removed":       front_notes_removed,
        "toc_chars_removed":         toc_chars_removed,
        "backmatter_chars_removed":  backmatter_chars_removed,
        "illustrations_removed":     illus_removed,
        "inline_tags_removed":       inline_tags_removed,
        "footnote_defs_removed":     footnote_defs_removed,
        "asterisk_seps_removed":     asterisk_seps_removed,
        "table_lines_removed":       table_lines_removed,
        "price_lines_removed":       price_lines_removed,
        "foreign_blocks_removed":    foreign_blocks_removed,
        "word_count":                word_count,
        "corruption_score":          round(cscore, 5),
        "english_ratio":             round(eratio, 4),
        "repeated_short_lines":      rep_lines,
        "suspicious_overtrim":       suspicious_overtrim,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sample selection
# ─────────────────────────────────────────────────────────────────────────────
def pick_sample(n, seed=42):
    rng      = random.Random(seed)
    subfolders = [d for d in sorted(SRC_DIR.iterdir())
                  if d.is_dir() and d.name not in SKIP_DIRS]
    buckets  = [sorted(sf.glob("*.txt")) for sf in subfolders if list(sf.glob("*.txt"))]
    selected = []
    i = 0
    while len(selected) < n and any(b for b in buckets):
        b = buckets[i % len(buckets)]
        if b:
            chosen = rng.choice(b)
            b.remove(chosen)
            selected.append(chosen)
        i += 1
    return selected

def show_excerpt(label, text, chars=500):
    snippet = text[:chars].rstrip()
    print(f"\n{'─'*60}\n  {label}\n{'─'*60}")
    print(snippet)
    if len(text) > chars:
        print(f"  ... [{len(text):,} chars total]")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample",        type=int, metavar="N")
    parser.add_argument("--show-excerpts", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.sample:
        files = pick_sample(args.sample)
        print(f"Sample mode: {len(files)} files\n")
    else:
        files = [p for p in sorted(SRC_DIR.rglob("*.txt"))
                 if p.relative_to(SRC_DIR).parts[0] not in SKIP_DIRS]
        print(f"Full run: {len(files)} files\n")

    reports = []
    for path in files:
        rel = path.relative_to(SRC_DIR)
        print(f"Cleaning {rel} ...")
        if args.show_excerpts and args.sample:
            raw = path.read_text(encoding="utf-8", errors="replace")
            show_excerpt("BEFORE (first 500 chars)", raw)
        report = clean_file(path, rel)
        reports.append(report)
        if args.show_excerpts and args.sample:
            cleaned = (OUT_DIR / rel).read_text(encoding="utf-8", errors="replace")
            show_excerpt("AFTER (first 500 chars)", cleaned)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        for r in reports:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{'='*70}")
    print(f"{len(reports)} files cleaned.  Report: {REPORT_PATH}")
    print(f"{'='*70}\n")

    overtrimmed = [r for r in reports if r.get("suspicious_overtrim")]
    if overtrimmed:
        print("!!! OUTPUT < 2,000 chars — check these files !!!")
        for r in overtrimmed:
            print(f"  {r.get('cleaned_chars',0):,} chars   {r['file']}")
        print()

    print("=== Top 10 corruption_score ===")
    for r in sorted(reports, key=lambda x: -x.get("corruption_score", 0))[:10]:
        print(f"  {r.get('corruption_score',0):.4f}   {r['file']}")

    low_en = [r for r in reports if r.get("english_ratio", 1.0) < 0.60]
    if low_en:
        print("\n=== Low english_ratio (<0.60) ===")
        for r in sorted(low_en, key=lambda x: x.get("english_ratio", 1.0)):
            print(f"  {r.get('english_ratio',0):.3f}   {r['file']}")

    print("\n=== Cleaning step summary ===")
    def _sum(key):
        return sum(r.get(key, 0) for r in reports)
    def _cnt(key):
        return sum(1 for r in reports if r.get(key, 0) > 0)

    steps = [
        ("Front notes removed",        "front_notes_removed"),
        ("TOC stripped",               "toc_chars_removed"),
        ("Back-matter cut",            "backmatter_chars_removed"),
        ("Illustrations removed",      "illustrations_removed"),
        ("Inline tags removed",        "inline_tags_removed"),
        ("Footnote defs removed",      "footnote_defs_removed"),
        ("Asterisk seps removed",      "asterisk_seps_removed"),
        ("ASCII table lines removed",  "table_lines_removed"),
        ("Price lines removed",        "price_lines_removed"),
        ("Foreign blocks removed",     "foreign_blocks_removed"),
    ]
    for label, key in steps:
        total = _sum(key)
        files_n = _cnt(key)
        unit = "chars" if "chars" in key or "notes" in key else "items"
        print(f"  {label:<30} {files_n:5} files   {total:>8,} {unit}")

    total_orig  = sum(r.get("original_chars", 0) for r in reports)
    total_clean = sum(r.get("cleaned_chars",  0) for r in reports)
    if total_orig:
        print(f"\nTotal: {total_orig/1e6:.1f} MB → {total_clean/1e6:.1f} MB "
              f"({100*(1-total_clean/total_orig):.1f}% removed)")


if __name__ == "__main__":
    main()
