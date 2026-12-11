"""
clean_open_textbooks.py — Clean LibreTexts + Wikibooks open textbook .txt files
                              for NLLB translation.

Input:  F:\...\data\raw\open_textbooks\{libretexts,wikibooks}\{subject}\*.txt
Output: F:\...\data\clean\open_textbooks_reconstructed\{source}\{subject}\*.txt
        (paragraphs separated by \\n\\n, same format as Gutenberg_reconstructed)
        F:\...\data\clean\open_textbooks_reconstructed\clean_report.txt

What is removed
───────────────
  LibreTexts boilerplate    : standard mission/license/contact block in every file
  OERI/ASCCC block          : secondary boilerplate in some CA community-college books
  H5P notice                : "The original version of this chapter contained H5P..."
  Figure caption labels     : lines starting with "Figure \\(\\PageIndex{" etc.
  Lone photo/image credits  : "Photo by X, CC-BY"  / "Image by X"
  Wikimedia attributions    : "X, via Wikimedia Commons"
  Standalone CC licenses    : "CC BY-NC 4.0" on its own line
  Standalone URLs           : https://... on its own line
  Lone punctuation          : lines that are only ., ,, :, ;, —, –
  LaTeX math expressions    : \\(...\\) and \\[...\\]
  PageIndex references      : \\(\\PageIndex{N}\\) kept inline → removed
  Wikibooks TOC entries     : # /Section Name/ lines
  Glossary table headers    : LibreTexts glossary-builder artifact
  End-matter sections       : Back Matter, References, Bibliography, Index, Glossary
                              (detected in last 25 % of file)
  COPYEDIT markers          : stray editorial artifact

What is reconstructed
─────────────────────
  Inline term fragments rejoined : bold/link text isolated during HTML→text scraping
  Markdown headers cleaned       : ## Title → Title

Originals are NEVER modified.
"""

import re
import sys
import argparse
from pathlib import Path
from collections import Counter

# ── Paths ─────────────────────────────────────────────────────────────────────
IN_BASE  = Path(r"F:\Amharic - Tigrigna Project\data\raw\open_textbooks")
OUT_BASE = Path(r"F:\Amharic - Tigrigna Project\data\clean\open_textbooks_reconstructed")

# ── Boilerplate phrases (any line containing one → drop the line) ─────────────
_BOILERPLATE_PHRASES = [
    "This text is disseminated via the Open Education Resource",
    "LibreTexts mission is to bring together students",
    "freely available for reading, printing, and",
    "LibreTexts is the adaptable, user-friendly non-profit",
    "LibreTexts libraries are Powered by",
    "NICE CXone Expert",
    "Department of Education Open Textbook Pilot",
    "California Education Learning Lab",
    "UC Davis Office of the Provost",
    "California State University Affordable Learning Solutions",
    "National Science Foundation under Grant No.",
    "Any opinions, findings, and conclusions or recommendations expressed in this material",
    "Have questions or comments? For information about adoptions",
    "info@LibreTexts.org",
    "visit our main website at",
    "The LibreTexts name, logo, and book covers are trademarked",
    "This text was compiled on",
    "Back Matter/Detailed Licensing",
    "Instructors can adopt existing LibreTexts texts or Remix",
    "powerful integration of advanced features and new technologies",
    # OERI / ASCCC block
    "An Open Educational Resource Supported by the Academic Senate",
    "Open Educational Resources Initiative (OERI)",
    "funded by the California legislature in trailer bill language",
    "oeri@asccc.org",
    "OERI facilitates and coordinates the curation",
    "OERI supports local OER implementation efforts",
    "information in this resource is intended solely for use by the user",
    "Academic Senate for California Community Colleges",
    "One Capitol Mall, Suite 230",
    "Sacramento, CA 95814",
    "A detailed breakdown of this resource's licensing can be found in",
    "Please bring all such errors and changes to the attention",
    "Author contact:",
    "Cover Image:",
    # LibreTexts detailed licensing table header items
    "TitlePage",
    "InfoPage",
    "ProgramPage",
    # Glossary-builder template artifact
    "Words (or words that have the same definition)",
    "The definition is case sensitive",
    "(Optional) Image to display with the definition",
    "(Optional) Caption for Image",
    "(Optional) External or Internal Link",
    "(Optional) Source for Definition",
    "Glossary Entries",
    "(Eg.",
    "Sample Word",
    "Sample Definition",
    # H5P interactive content notice
    "The original version of this chapter contained H5P content",
    "You may want to remove or replace this element",
    # CALI / external resource links (common in law/social-science books)
    "CALI Lesson",
]
BOILERPLATE_RE = re.compile(
    "|".join(re.escape(p) for p in _BOILERPLATE_PHRASES)
)

# ── Figure caption start lines ─────────────────────────────────────────────────
# Matches the label line of a figure block; we drop this line
FIGURE_LABEL_RE = re.compile(
    r"^Figure\s*"
    r"(?:"
    r"\\\(\\?PageIndex\{[^}]*\}\\?\\\)"   # \(\PageIndex{N}\)
    r"|\d+[a-zA-Z]?[.:]"                  # 1., 1a., 1:
    r"|\([A-Z0-9]+\)"                     # (A), (1)
    r"|[A-Z]:"                            # A:
    r"|\\\("                              # bare \(
    r")",
    re.IGNORECASE,
)

# ── CC license on its own line ────────────────────────────────────────────────
CC_LINE_RE = re.compile(
    r"^CC[\s\-]BY(?:[\s\-](?:NC|SA|ND))*(?:[\s\-]\d+\.\d+)?\s*$",
    re.IGNORECASE,
)

# ── CC license 4.0 style (e.g. "CC BY-NC 4.0") ───────────────────────────────
CC_FULL_LINE_RE = re.compile(
    r"^(?:Undeclared|CC[\s\-]BY[\s\-\w.]*)\s*$",
    re.IGNORECASE,
)

# ── Standalone URL ─────────────────────────────────────────────────────────────
URL_LINE_RE = re.compile(r"^\s*https?://\S+\s*$")

# ── Photo / image credit ──────────────────────────────────────────────────────
PHOTO_CREDIT_RE = re.compile(
    r"^(?:Photo|Photos|Image|Images|Illustration)s?\s+by\s+\w",
    re.IGNORECASE,
)

# ── Wikimedia attribution ─────────────────────────────────────────────────────
WIKIMEDIA_RE = re.compile(
    r"via\s+Wikimedia\s+Commons|Public\s+[Dd]omain,?\s+via",
    re.IGNORECASE,
)

# ── Lone punctuation (entire line is punctuation / dashes / parens) ────────────
LONE_PUNCT_RE = re.compile(r"^[\s.,;:\-–—()\[\]!]+$")

# ── DOI / ISBN / ISSN line ────────────────────────────────────────────────────
DOI_RE = re.compile(r"^(?:DOI|ISBN|ISSN)\s*:", re.IGNORECASE)

# ── Wikibooks TOC entry  # /Section/ ──────────────────────────────────────────
WB_TOC_RE = re.compile(r"^#\s+/.*/$")

# ── Wikibooks markdown header  ## Title ───────────────────────────────────────
WB_HEADER_RE = re.compile(r"^#{1,6}\s+")

# ── LaTeX inline math  \(...\) ────────────────────────────────────────────────
LATEX_INLINE_RE = re.compile(r"\\\(.*?\\\)", re.DOTALL)

# ── LaTeX block math  \[...\] ────────────────────────────────────────────────
LATEX_BLOCK_RE = re.compile(r"\\\[.*?\\\]", re.DOTALL)

# ── Superscript / subscript artefacts   CO\(_2\)  or  H\(^+\) ───────────────
LATEX_SUPER_RE = re.compile(r"\\\([_^][^)]{0,10}\\\)")

# ── End-matter section headers ────────────────────────────────────────────────
END_MATTER_HEADERS = re.compile(
    r"^(?:References?|Bibliography|Bibliograph[iy]|Works Cited|"
    r"Back Matter|Index|Glossary(?:\s+Entries)?|Detailed Licensing|"
    r"Example and Directions)\s*$",
    re.IGNORECASE,
)

# ── Chapter licensing table: "N.N: Title" / "—" / "CC BY-*" triples ──────────
# Detected as a block at the end of LibreTexts files
CHAPTER_REF_RE = re.compile(
    r"^\d+(?:\.\d+)*\s*[:.]\s+[A-Z]|^(?:Front|Back) Matter\s*$",
    re.IGNORECASE,
)

# ── COPYEDIT marker ───────────────────────────────────────────────────────────
COPYEDIT_RE = re.compile(r"^COPYEDIT[:.]?\s*$", re.IGNORECASE)

# ── Minimum paragraph length to keep (chars) ─────────────────────────────────
MIN_PARA_CHARS = 40


# ─────────────────────────────────────────────────────────────────────────────
# Line-level predicate: True → drop this line
# ─────────────────────────────────────────────────────────────────────────────
def should_drop_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False  # blank lines handled separately
    if BOILERPLATE_RE.search(s):
        return True
    if FIGURE_LABEL_RE.match(s):
        return True
    if CC_LINE_RE.match(s) or CC_FULL_LINE_RE.match(s):
        return True
    if URL_LINE_RE.match(s):
        return True
    if PHOTO_CREDIT_RE.match(s):
        return True
    if WIKIMEDIA_RE.search(s):
        return True
    if LONE_PUNCT_RE.match(s):
        return True
    if DOI_RE.match(s):
        return True
    if WB_TOC_RE.match(s):
        return True
    if COPYEDIT_RE.match(s):
        return True
    # Wikibooks table rows  (| cell |,  ! header !,  {| table |})
    if s.startswith("|") or s.startswith("!") or s.startswith("{|"):
        return True
    # "Image by X" credits (photo credit variant)
    if re.match(r"^Image\s+by\s+\w", s, re.IGNORECASE):
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Inline cleaning applied to kept lines
# ─────────────────────────────────────────────────────────────────────────────
def clean_inline(line: str) -> str:
    # Strip Wikibooks markdown header markers
    line = WB_HEADER_RE.sub("", line)
    # Remove subscript/superscript artefacts first (shorter pattern)
    line = LATEX_SUPER_RE.sub("", line)
    # Remove LaTeX block math
    line = LATEX_BLOCK_RE.sub("", line)
    # Remove LaTeX inline math
    line = LATEX_INLINE_RE.sub("", line)
    # Remove trailing/leading whitespace left by removal
    line = re.sub(r"\s{2,}", " ", line).strip()
    return line


# ─────────────────────────────────────────────────────────────────────────────
# End-matter detection
#
# Two passes:
#   1. Forward scan in last 25 %: find EARLIEST standard end-matter header.
#   2. Forward scan in last 30 %: detect chapter licensing table pattern
#      (≥2 consecutive triples of chapter-ref / em-dash / CC-license).
#
# Returns the earliest cutoff found; len(lines) if nothing detected.
# ─────────────────────────────────────────────────────────────────────────────
def find_end_matter_cutoff(lines: list[str]) -> int:
    n = len(lines)
    earliest = n

    # Pass 1: standard end-matter headers in last 25 %
    thresh25 = max(0, int(n * 0.75))
    for i in range(thresh25, n):
        if END_MATTER_HEADERS.match(lines[i].strip()):
            earliest = i
            break

    # Pass 2: chapter licensing table in last 30 %
    # Pattern: CHAPTER_REF_RE line / (optional blanks) / "—" / (optional blanks) / CC-license line
    thresh30 = max(0, int(n * 0.70))
    consecutive = 0
    seq_start = n          # position of FIRST match in current consecutive run
    j = thresh30
    while j < n:
        s = lines[j].strip()
        if CHAPTER_REF_RE.match(s):
            # Peek forward for — then CC
            k = j + 1
            while k < n and not lines[k].strip():
                k += 1
            if k < n and lines[k].strip() in ("—", "–", "-"):
                m = k + 1
                while m < n and not lines[m].strip():
                    m += 1
                if m < n and re.match(r"^(?:CC|Undeclared)", lines[m].strip(), re.IGNORECASE):
                    if consecutive == 0:
                        seq_start = j   # remember where this run started
                    consecutive += 1
                    if consecutive >= 2:
                        earliest = min(earliest, seq_start)
                        break
                    j = m + 1
                    continue
        # No match or peek failed — reset
        consecutive = 0
        seq_start = n
        j += 1

    return earliest


# ─────────────────────────────────────────────────────────────────────────────
# Paragraph reconstruction: join fragmented inline terms back into prose
#
# LibreTexts scraping often produces:
#   "Many bacteria form mutualistic relationships."
#   "Anabaena"                    ← bold/link, isolated
#   "is a genus that can be found in"
#   "Azolla"                      ← bold/link, isolated
#   ", fixing nitrogen."
#
# We rejoin these into a single clean sentence.
# ─────────────────────────────────────────────────────────────────────────────
def reconstruct_block(lines: list[str]) -> list[str]:
    """Join a list of lines (no blank lines) into reconstructed paragraphs."""
    result: list[str] = []
    buf = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not buf:
            buf = line
            continue

        prev_last = buf[-1] if buf else ""

        # Punctuation continuation — no space before comma/colon/semicolon
        if line[0] in ",;:":
            buf += line
            continue

        # Period following inline fragment (e.g. standalone ".")
        if line == ".":
            buf += "."
            continue

        # Lowercase start → always a continuation
        if line[0].islower():
            buf = buf + " " + line
            continue

        # Short fragment (≤ 4 words) AND previous doesn't end a sentence
        is_short = len(line.split()) <= 4
        prev_ends_sentence = prev_last in ".!?"
        if is_short and not prev_ends_sentence:
            buf = buf + " " + line
            continue

        # New paragraph: flush buf, start fresh
        result.append(buf)
        buf = line

    if buf:
        result.append(buf)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main per-file cleaning pipeline
# ─────────────────────────────────────────────────────────────────────────────
def clean_file(text: str) -> tuple[str | None, dict]:
    stats: dict = Counter()
    lines = text.splitlines()

    # ── Phase 1: End-matter cutoff ────────────────────────────────────────
    cutoff = find_end_matter_cutoff(lines)
    if cutoff < len(lines):
        stats["end_matter_lines"] = len(lines) - cutoff
        lines = lines[:cutoff]

    # ── Phase 2: Line-level filtering ─────────────────────────────────────
    filtered: list[str] = []
    for line in lines:
        if should_drop_line(line):
            stats["dropped_lines"] += 1
        else:
            cleaned = clean_inline(line)
            filtered.append(cleaned)

    # ── Phase 3: Reconstruct paragraphs from blank-line-separated blocks ──
    paragraphs: list[str] = []
    current_block: list[str] = []

    def flush_block():
        if current_block:
            reconstructed = reconstruct_block(current_block)
            for para in reconstructed:
                para = para.strip()
                if len(para) >= MIN_PARA_CHARS:
                    paragraphs.append(para)
                else:
                    stats["dropped_short_paras"] += 1

    for line in filtered:
        if line.strip() == "":
            flush_block()
            current_block = []
        else:
            current_block.append(line)
    flush_block()

    stats["kept_paragraphs"] = len(paragraphs)

    if not paragraphs:
        return None, stats

    return "\n\n".join(paragraphs), stats


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Clean open textbooks for NLLB translation")
    parser.add_argument("--input-dir",  type=Path, default=IN_BASE)
    parser.add_argument("--output-dir", type=Path, default=OUT_BASE)
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute stats without writing files")
    args = parser.parse_args()

    in_dir  = args.input_dir
    out_dir = args.output_dir

    if not in_dir.exists():
        print(f"[ERROR] input dir not found: {in_dir}", file=sys.stderr)
        sys.exit(1)

    txt_files = sorted(in_dir.rglob("*.txt"))
    print(f"Found {len(txt_files):,} files in {in_dir}")

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    total = kept = skipped_empty = 0
    total_in_chars = total_out_chars = 0
    all_stats: Counter = Counter()
    per_source: dict[str, Counter] = {}
    skip_log: list[str] = []

    for src in txt_files:
        total += 1
        try:
            raw = src.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"[WARN] cannot read {src.name}: {e}")
            continue

        if not raw.strip():
            skipped_empty += 1
            continue

        # Determine source tag (libretexts / wikibooks) and subject
        try:
            rel = src.relative_to(in_dir)
            source  = rel.parts[0]          # e.g. "libretexts"
            subject = rel.parts[1] if len(rel.parts) > 2 else "unknown"
        except ValueError:
            source = subject = "unknown"

        total_in_chars += len(raw)
        cleaned, stats = clean_file(raw)
        all_stats.update(stats)
        per_source.setdefault(source, Counter()).update(stats)

        if cleaned is None:
            skipped_empty += 1
            skip_log.append(f"SKIP\t{source}/{subject}/{src.name}")
            continue

        kept += 1
        total_out_chars += len(cleaned)

        if not args.dry_run:
            try:
                rel_out = src.relative_to(in_dir)
            except ValueError:
                rel_out = Path(src.name)
            out_path = out_dir / rel_out
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(cleaned, encoding="utf-8")

    # ── Report ──────────────────────────────────────────────────────────────
    reduction = (1 - total_out_chars / max(total_in_chars, 1)) * 100
    lines = [
        "=" * 60,
        " open_textbooks cleaning report",
        "=" * 60,
        f"Input files           : {total:,}",
        f"Skipped (empty/short) : {skipped_empty:,}",
        f"Kept files            : {kept:,}  ({kept/total*100:.1f}%)",
        f"Input chars           : {total_in_chars:,}",
        f"Output chars          : {total_out_chars:,}  (-{reduction:.1f}%)",
        "",
        "Aggregate stats:",
        f"  Dropped lines       : {all_stats['dropped_lines']:,}",
        f"  End-matter lines    : {all_stats.get('end_matter_lines', 0):,}",
        f"  Short para dropped  : {all_stats['dropped_short_paras']:,}",
        f"  Kept paragraphs     : {all_stats['kept_paragraphs']:,}",
        "",
        "Per source:",
    ]
    for src_name, cnt in sorted(per_source.items()):
        lines.append(f"  {src_name}: dropped_lines={cnt['dropped_lines']}  "
                     f"kept_paras={cnt['kept_paragraphs']}")
    lines += ["", "Skipped files:"] + skip_log
    report = "\n".join(lines)
    print(report)

    if not args.dry_run:
        report_path = out_dir / "clean_report.txt"
        report_path.write_text(report, encoding="utf-8")
        print(f"\nOutput -> {out_dir}")
        print(f"Report -> {report_path}")


if __name__ == "__main__":
    main()
