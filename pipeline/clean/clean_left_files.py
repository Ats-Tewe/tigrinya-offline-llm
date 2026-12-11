"""
Clean OCR output for all .txt files in data/extracted/left_files/.

Removes / fixes:
  - Page markers   : --- Page N --- (including [blank or unreadable])
  - TOC leaders    : lines with dot-leaders, repeated digits, arrows
  - Leading artifacts : | or = at line start (column-break OCR noise)
  - Trailing artifacts: =, ~, #, - at line end (OCR end-of-line noise)
  - Repetitive Ethiopic garbage: same char 3+ times in a row
  - Long garbled tokens: single "word" with 15+ Ethiopic chars
  - Table/statistical rows: starts with '=', or mostly 1-2 char tokens
  - OCR garbage lines: pipe/slash/percent clusters, ISBN
  - Very short fragments: fewer than 5 Ethiopic chars after all cleaning

Output: data/extracted/left_files/cleaned/<stem>_clean.txt
"""

import re
import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

INPUT_DIR  = Path("data/extracted/left_files")
OUTPUT_DIR = INPUT_DIR / "cleaned"

# ── Ethiopic helpers ──────────────────────────────────────────────────────────

def is_ethiopic(c: str) -> bool:
    """True for any character in an Ethiopic Unicode block (letters + punctuation)."""
    cp = ord(c)
    return (
        0x1200 <= cp <= 0x137F or
        0x1380 <= cp <= 0x139F or
        0x2D80 <= cp <= 0x2DDF or
        0xAB00 <= cp <= 0xAB2F
    )

def is_ethiopic_letter(c: str) -> bool:
    """True only for Ethiopic syllable/letter characters (not punctuation/digits)."""
    cp = ord(c)
    return (
        0x1200 <= cp <= 0x135F or   # Ethiopic core syllabary (letters only)
        0x1380 <= cp <= 0x139F or   # Ethiopic Supplement
        0x2D80 <= cp <= 0x2DDF or   # Ethiopic Extended
        0xAB00 <= cp <= 0xAB2F      # Ethiopic Extended-A
    )

def ethiopic_count(text: str) -> int:
    """Count all Ethiopic characters including punctuation."""
    return sum(1 for c in text if is_ethiopic(c))

def ethiopic_letter_count(text: str) -> int:
    """Count only Ethiopic letter/syllable characters (not punctuation)."""
    return sum(1 for c in text if is_ethiopic_letter(c))

def ethiopic_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    return sum(1 for c in non_ws if is_ethiopic(c)) / len(non_ws)

# ── Step 1: pre-clean the raw line ───────────────────────────────────────────

# Leading OCR column-break noise characters (includes # and +)
_LEAD_STRIP = re.compile(r'^[\|\.\=\~\"\'\#\+\s]+')
# Trailing OCR line-end noise
_TRAIL_STRIP = re.compile(r'[\|\=\~\#\+\-]+\s*$')

_EQUALS_SEPARATOR = re.compile(r'\s+=\s+')        # space=space → paragraph break artifact
_TRAILING_EQ_JUNK = re.compile(r'\s*=[!?\'\"\]\)\s,\.]*$')  # trailing =! =? =' =] etc.

def pre_clean(line: str) -> str:
    """Strip leading/trailing OCR artifacts; normalize common in-line artifacts."""
    line = _LEAD_STRIP.sub('', line)
    line = _TRAIL_STRIP.sub('', line)
    # Any remaining | means table column break — discard everything from there
    if '|' in line:
        line = line[:line.index('|')]
    # Any remaining # mid-line means footnote reference / noise — discard from there
    if '#' in line:
        line = line[:line.index('#')]
    # Trailing '=' optionally followed by punctuation/quote noise (=! =? =' =] etc.)
    line = _TRAILING_EQ_JUNK.sub('', line)
    # ' = ' (space-equals-space) is an OCR artifact for a paragraph break in many
    # Ethiopian printed books — remove it so it doesn't linger in training text
    line = _EQUALS_SEPARATOR.sub(' ', line)
    return line.strip()

# ── Step 2: remove-decision functions ────────────────────────────────────────

PAGE_MARKER = re.compile(r'^---\s*Page\s+\d+')

TOC_PATTERN = re.compile(
    r'[.›»]{5,}'      # five+ dot/arrow leaders
    r'|\d{5,}'        # five+ consecutive digits (fill characters)
    r'|[5]{4,}'       # four+ repeated 5s
    r'|[»›]{3,}'      # three+ arrow characters
    r'|\.{4,}\s*\d+\s*$'  # dot-leaders before a page number
)

NOISE_CHARS = set('|/%\\^&*<>{}[]@#$+')

# Ethiopic Unicode range for repeated-char regex
_ETH_RANGE = r'[ሀ-፿ᎀ-᎟ⶀ-⷟꬀-꬯]'
_REPEAT_ETH = re.compile(rf'({_ETH_RANGE})\1{{2,}}')  # same char 3+ in a row

def is_page_marker(line: str) -> bool:
    return bool(PAGE_MARKER.match(line))

def is_toc_garbage(line: str) -> bool:
    return bool(TOC_PATTERN.search(line))

def is_ocr_garbage(line: str) -> bool:
    """Structural OCR garbage: noise character clusters, ISBN, low Ethiopic ratio."""
    noise = sum(1 for c in line if c in NOISE_CHARS)
    if noise > 2:
        return True
    if re.search(r'\d{3}[-]\d{1,5}[-]\d{1,7}[-]\d{1,7}[-]\d', line):
        return True
    if re.search(r'(.)\1{6,}', line):       # any char repeated 7+ times
        return True
    if re.search(r'={2,}', line):           # 2+ consecutive = signs (table rule / garbage)
        return True
    # '=' immediately adjacent to digit or bracket: bibliography/table artifact
    if re.search(r'=[\d\]\[\)\(\/]|[\d\]\[\)\(]+=', line):
        return True
    stripped = line.strip()
    if len(stripped) > 15 and ethiopic_ratio(stripped) < 0.25:
        return True
    return False

def is_repetitive_ethiopic(line: str) -> bool:
    """Same Ethiopic character appearing 3+ times consecutively → garbage."""
    return bool(_REPEAT_ETH.search(line))

def has_long_garbage_token(line: str) -> bool:
    """
    A single whitespace-separated token with 15+ Ethiopic characters is
    almost certainly an OCR garble (real Amharic/Tigrinya words top out
    around 12 characters including all suffixes).
    """
    for token in line.split():
        eth_in_token = sum(1 for c in token if is_ethiopic(c))
        if eth_in_token > 14:
            return True
    return False

def is_table_row(line: str) -> bool:
    """
    Detect OCR'd table or statistical-data rows:
      - Starts with '=' (table separator)
      - Most tokens are 1-2 chars (table cells)
      - Many numeric tokens mixed with 1-char Ethiopic tokens
    """
    stripped = line.strip()
    if stripped.startswith('='):
        return True
    tokens = stripped.split()
    if len(tokens) >= 4:
        short = sum(1 for t in tokens if len(t) <= 2)
        if short / len(tokens) > 0.55:
            return True
    # Statistical table rows: high proportion of digit tokens
    if len(tokens) >= 3:
        digit_toks = sum(1 for t in tokens if re.fullmatch(r'[\d,\.%\-]+', t))
        if digit_toks / len(tokens) > 0.45:
            return True
    return False

def is_too_short(line: str) -> bool:
    """Fewer than 5 Ethiopic *letter* characters (punctuation-only lines don't count)."""
    return ethiopic_letter_count(line.strip()) < 5

FOOTNOTE_PREFIX = re.compile(r'^[!:፡\*\s]+["""\']*\s*')

def strip_footnote_prefix(line: str):
    """Strip footnote marker; return cleaned text or None if result too short."""
    cleaned = FOOTNOTE_PREFIX.sub('', line.strip())
    return cleaned if ethiopic_letter_count(cleaned) >= 5 else None

# ── Step 3: categorised line processor ───────────────────────────────────────

def process_line(raw: str):
    """
    Returns:
      None  — skip this line entirely
      ""    — blank line (paragraph separator)
      str   — cleaned line to include
    """
    stripped = raw.strip()
    if not stripped:
        return ""

    # Apply pre-cleaning (strip leading/trailing artifacts) first
    cleaned = pre_clean(stripped)
    if not cleaned:
        return None

    # Page markers (including [blank or unreadable] variants)
    if is_page_marker(cleaned):
        return None

    # TOC lines with dot-leaders
    if is_toc_garbage(cleaned):
        return None

    # Structural OCR garbage (noise char clusters, ISBN, low Ethiopic ratio)
    if is_ocr_garbage(cleaned):
        return None

    # Repetitive Ethiopic characters (ቋቋቋ, ጅጅጅ…)
    if is_repetitive_ethiopic(cleaned):
        return None

    # Long garbled token (15+ Ethiopic chars with no space)
    if has_long_garbage_token(cleaned):
        return None

    # Table / statistical data rows
    if is_table_row(cleaned):
        return None

    # Minimum content
    if is_too_short(cleaned):
        return None

    # Footnote prefix → strip marker, keep content
    if re.match(r'^[!:፡\*]', cleaned):
        result = strip_footnote_prefix(cleaned)
        return result  # None → caller skips

    return cleaned

# ── Per-file cleaning ─────────────────────────────────────────────────────────

def clean_file(input_path: Path, output_path: Path):
    lines = input_path.read_text(encoding="utf-8").splitlines()

    output_lines = []
    stats = {
        "kept": 0,
        "removed_page": 0,
        "removed_toc": 0,
        "removed_garbage": 0,
        "removed_repetitive": 0,
        "removed_long_token": 0,
        "removed_table": 0,
        "removed_short": 0,
    }
    prev_blank = False

    for raw in lines:
        stripped = raw.strip()

        if not stripped:
            if not prev_blank and output_lines:
                output_lines.append("")
                prev_blank = True
            continue

        cleaned = pre_clean(stripped)
        if not cleaned:
            stats["removed_short"] += 1
            continue

        if is_page_marker(cleaned):
            stats["removed_page"] += 1
            continue

        if is_toc_garbage(cleaned):
            stats["removed_toc"] += 1
            continue

        if is_ocr_garbage(cleaned):
            stats["removed_garbage"] += 1
            continue

        if is_repetitive_ethiopic(cleaned):
            stats["removed_repetitive"] += 1
            continue

        if has_long_garbage_token(cleaned):
            stats["removed_long_token"] += 1
            continue

        if is_table_row(cleaned):
            stats["removed_table"] += 1
            continue

        if is_too_short(cleaned):
            stats["removed_short"] += 1
            continue

        if re.match(r'^[!:፡\*]', cleaned):
            result = strip_footnote_prefix(cleaned)
            if result is None:
                stats["removed_short"] += 1
                continue
            cleaned = result

        output_lines.append(cleaned)
        prev_blank = False
        stats["kept"] += 1

    # Remove leading/trailing blank lines
    while output_lines and output_lines[0] == "":
        output_lines.pop(0)
    while output_lines and output_lines[-1] == "":
        output_lines.pop()

    output_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    return stats, len(lines)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(INPUT_DIR.glob("*.txt"))
    if not txt_files:
        print(f"[ERROR] No .txt files found in {INPUT_DIR}")
        return

    print("=" * 65)
    print("  OCR Batch Cleaner v2 — Left Files")
    print("=" * 65)

    grand_kept = grand_removed = 0

    for input_path in txt_files:
        output_path = OUTPUT_DIR / (input_path.stem + "_clean.txt")
        stats, total_lines = clean_file(input_path, output_path)

        total_removed = sum(v for k, v in stats.items() if k.startswith("removed"))
        grand_kept    += stats["kept"]
        grand_removed += total_removed
        size_kb = output_path.stat().st_size // 1024

        print(f"\n  {input_path.name}")
        print(f"    Input lines           : {total_lines}")
        print(f"    Kept                  : {stats['kept']}")
        print(f"    Removed (total)       : {total_removed}")
        print(f"      - Page markers      : {stats['removed_page']}")
        print(f"      - TOC garbage       : {stats['removed_toc']}")
        print(f"      - OCR garbage       : {stats['removed_garbage']}")
        print(f"      - Repetitive chars  : {stats['removed_repetitive']}")
        print(f"      - Long garbled word : {stats['removed_long_token']}")
        print(f"      - Table rows        : {stats['removed_table']}")
        print(f"      - Too short         : {stats['removed_short']}")
        print(f"    Output                : {output_path.name}  ({size_kb} KB)")

    print(f"\n{'='*65}")
    print(f"  Total kept    : {grand_kept} lines")
    print(f"  Total removed : {grand_removed} lines")
    print(f"  Output folder : {OUTPUT_DIR}/")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
