import re
import os
import unicodedata
from collections import Counter

# ── Ethiopic Unicode Detection ───────────────────────────────────────────────
def is_ethiopic(ch):
    cp = ord(ch)
    return (0x1200 <= cp <= 0x139F) or (0x2D80 <= cp <= 0x2DDF) or (0xAB00 <= cp <= 0xAB2F)

def has_ethiopic(text):
    return any(is_ethiopic(c) for c in text)

def ethiopic_ratio(text):
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(1 for c in chars if is_ethiopic(c)) / len(chars)

# ── Constants ────────────────────────────────────────────────────────────────
SENTENCE_END = re.compile(r'[።፤?!？！]\s*$')

STRUCTURAL_KEYWORDS = (
    'ምዕራፍ', 'ክፍል', 'ይዘቶች', 'ማውጫ', 'የይዘት ማውጫ',
    'አጭር መግለጫ', 'ረቂቅ', 'ማጠቃለያ', 'አባሪ', 'ተጨማሪ',
    'ምንጮች', 'ማጣቀሻዎች', 'ማስታወሻ', 'ድምዳሜ', 'መደምደሚያ',
    'ደራሲ', 'ጸሐፊ', 'አርትዖት', 'ዲጀስት', 'Digest', 'DIGEST',
    'Abstract', 'Introduction', 'Conclusion', 'References',
)

SOCIAL_PATTERN = re.compile(
    r'^(ያጋሩ|ይከተሉን|ይምዝገቡ|ልገሳ|Subscribe|Follow|Like|Share|'
    r'Twitter|Facebook|YouTube|Telegram|WhatsApp|Instagram|TikTok)\b',
    re.IGNORECASE
)

URL_PATTERN = re.compile(
    r'https?://\S+|www\.\S+|doi\.org\S*|bit\.ly\S*|zenodo\.\S+|'
    r'[a-zA-Z0-9._%+-]+\.(org|com|net|edu|gov)/\S*',
    re.IGNORECASE
)

EMAIL_PATTERN = re.compile(r'\b[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}\b')

HASHTAG_PATTERN = re.compile(r'#\w+')

FOOTNOTE_PATTERN = re.compile(
    r'[¹²³⁰-⁹]|\[\d+\]|\(\d+\)'
)

SEPARATOR_PATTERN = re.compile(r'^[\-_=*#·•.\s\|~]+$')

PUNCT_ONLY_PATTERN = re.compile(r'^[\s\.,;:\-–—\*\#\=_\[\]\(\)\{\}！？፣፤።!?]+$')

# ── Line Classifiers ─────────────────────────────────────────────────────────
def is_standalone_number(line):
    """Line contains only digits with optional brackets/dashes/spaces."""
    return bool(re.search(r'\d', line) and re.fullmatch(r'[\s\[\]\(\)\-–—\d]+', line))

def is_toc_entry(line):
    """Line is a Table of Contents entry in any known form."""
    # Form 1: contains 3+ dots (dot leader)
    if re.search(r'\.{3,}', line):
        return True
    # Form 2: 4+ repeated dashes or underscores (dash leader)
    if re.search(r'[-_]{4,}', line):
        return True
    # Form 3: Ethiopic text immediately fused with trailing digits
    if re.search(r'[ሀ-᎟]\d+\s*$', line) and not SENTENCE_END.search(line):
        return True
    # Form 4: line ends with a short number (1-3 digits = page number) after Ethiopic content
    m = re.search(r'\s(\d{1,3})\s*$', line)
    if m and not SENTENCE_END.search(line):
        without_num = line[:m.start()].strip()
        if len(without_num.split()) <= 10 and not SENTENCE_END.search(without_num):
            return True
    return False

def is_structural_header(line):
    """Line is a standalone chapter/section/subsection header."""
    if SENTENCE_END.search(line):
        return False
    if len(line.split()) > 12:
        return False
    for kw in STRUCTURAL_KEYWORDS:
        if line.startswith(kw):
            return True
    # Numbered section: 1. / 1.2 / 2.3.1 followed by short label
    if re.match(r'^\d+(\.\d+)*\.?\s+\S', line) and len(line.split()) <= 8:
        return True
    return False

def is_separator_line(line):
    """Line is a pure visual separator with no content."""
    return bool(SEPARATOR_PATTERN.fullmatch(line) or PUNCT_ONLY_PATTERN.fullmatch(line))

def is_social_boilerplate(line):
    """Line is a social media artifact or call-to-action."""
    if SOCIAL_PATTERN.match(line) and not SENTENCE_END.search(line):
        return True
    if HASHTAG_PATTERN.fullmatch(line.strip()):
        return True
    return False

def is_citation_entry(line):
    """Line is a bibliography or reference list entry."""
    if SENTENCE_END.search(line) or len(line.split()) > 20:
        return False
    # Author, Year pattern
    if re.match(r'.{3,30}[፣,]\s*\d{4}', line) and len(line.split()) <= 15:
        return True
    return False

def is_metadata_line(line, idx, total):
    """Heuristic: metadata in front matter or back matter."""
    if SENTENCE_END.search(line) or idx > 50:
        return False
    if EMAIL_PATTERN.search(line):
        return True
    if not has_ethiopic(line):
        return True
    # Very short label lines in first 30 lines (author, institution, etc.)
    if idx < 30 and len(line) < 40 and not SENTENCE_END.search(line):
        for kw in ('ደራሲ', 'ጸሐፊ', 'አርትዖት', 'ዋቢ', 'ቦታ', 'ዩኒቨርሲቲ', 'ዓ.ም', 'ዓ/ም'):
            if line.strip() == kw or line.strip().startswith(kw + ' ') or line.strip().startswith(kw + '፣'):
                return True
    return False

# ── Inline Noise Cleaner ─────────────────────────────────────────────────────
def clean_inline(line):
    """Remove inline noise (URLs, emails, hashtags, footnote markers) from a line."""
    line = URL_PATTERN.sub('', line)
    line = EMAIL_PATTERN.sub('', line)
    line = HASHTAG_PATTERN.sub('', line)
    line = FOOTNOTE_PATTERN.sub('', line)
    # Smart quotes → straight
    line = re.sub(r'["""]', '"', line)
    line = re.sub(r"[''']", "'", line)
    # Em/en dashes → hyphen
    line = re.sub(r'[—–]', '-', line)
    # Collapse multiple spaces
    line = re.sub(r'[ \t]+', ' ', line).strip()
    return line

# ── Main Pipeline ────────────────────────────────────────────────────────────
def clean_corpus(input_file, output_file):
    if not os.path.exists(input_file):
        print(f"ERROR: File not found:\n  {input_file}")
        return

    print(f"Loading: {input_file}")
    with open(input_file, 'r', encoding='utf-8-sig') as f:
        raw = f.read()

    # Step 4 (early): Unicode normalization
    text = unicodedata.normalize('NFC', raw)
    text = re.sub(r'[​‌‍­﻿ ]', '', text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')

    raw_lines = text.split('\n')
    total = len(raw_lines)

    # Detect running headers/footers: lines that repeat 3+ times, short, no sentence end
    counts = Counter(l.strip() for l in raw_lines if l.strip())
    running_hf = {
        l for l, n in counts.items()
        if n >= 3 and not SENTENCE_END.search(l) and 1 < len(l.split()) <= 10
    }

    print(f"Total input lines : {sum(1 for l in raw_lines if l.strip())}")
    print(f"Running artifacts : {len(running_hf)} patterns detected")

    # ── Pass 1: Line-level noise removal ─────────────────────────────────────
    pass1 = []
    removed = 0
    for idx, line in enumerate(raw_lines):
        line = line.strip()

        if not line:
            pass1.append('')
            continue

        # Running headers/footers
        if line in running_hf:
            removed += 1
            continue

        # Category D: standalone numbers
        if is_standalone_number(line):
            removed += 1
            continue

        # Category G: no Ethiopic at all
        if not has_ethiopic(line):
            removed += 1
            continue

        # Category A: document metadata (front/back matter)
        if is_metadata_line(line, idx, total):
            removed += 1
            continue

        # Category B: TOC entries
        if is_toc_entry(line):
            removed += 1
            continue

        # Category C: standalone structural headers
        if is_structural_header(line):
            removed += 1
            continue

        # Category H: separator/artifact lines
        if is_separator_line(line):
            removed += 1
            continue

        # Category J: social media boilerplate
        if is_social_boilerplate(line):
            removed += 1
            continue

        # Category I: citation/bibliography entries
        if is_citation_entry(line):
            removed += 1
            continue

        # Category M: near-empty lines (too short to be content)
        if len(line) < 4:
            removed += 1
            continue

        # Clean inline noise (URLs, emails, hashtags, footnote markers)
        cleaned = clean_inline(line)
        if not cleaned or not has_ethiopic(cleaned):
            removed += 1
            continue

        pass1.append(cleaned)

    print(f"Pass 1 complete  : removed {removed} noise lines")

    # ── Pass 2: Sentence reconstruction ──────────────────────────────────────
    pass2 = []
    i = 0
    joins = 0
    while i < len(pass1):
        line = pass1[i]

        if not line:
            pass2.append('')
            i += 1
            continue

        join_count = 0
        while (not SENTENCE_END.search(line) and
               i + 1 < len(pass1) and
               join_count < 15):
            nxt = pass1[i + 1]
            if not nxt:
                # Blank line = paragraph boundary, do not join across it
                break
            line = line.rstrip() + ' ' + nxt.lstrip()
            i += 1
            join_count += 1
            joins += 1

        pass2.append(line)
        i += 1

    print(f"Pass 2 complete  : joined {joins} broken line fragments")

    # ── Pass 3: Deduplication ────────────────────────────────────────────────
    seen = set()
    pass3 = []
    dupes = 0
    for line in pass2:
        if not line:
            pass3.append('')
            continue
        if line in seen:
            dupes += 1
            continue
        seen.add(line)
        pass3.append(line)

    print(f"Pass 3 complete  : removed {dupes} duplicate lines")

    # ── Pass 4: Quality filter ────────────────────────────────────────────────
    pass4 = []
    filtered = 0
    for line in pass3:
        if not line:
            pass4.append('')
            continue
        if not has_ethiopic(line):
            filtered += 1
            continue
        if is_standalone_number(line):
            filtered += 1
            continue
        if len(line) < 20 and not SENTENCE_END.search(line):
            filtered += 1
            continue
        pass4.append(line)

    print(f"Pass 4 complete  : filtered {filtered} low-quality fragments")

    # ── Final: Collapse blank lines, clean edges ──────────────────────────────
    final = []
    blank_streak = 0
    for line in pass4:
        if not line:
            blank_streak += 1
            if blank_streak == 1:
                final.append('')
        else:
            blank_streak = 0
            final.append(line)

    while final and not final[0]:
        final.pop(0)
    while final and not final[-1]:
        final.pop()

    result = '\n'.join(final) + '\n'

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(result)

    out_count = sum(1 for l in final if l)
    in_count  = sum(1 for l in raw_lines if l.strip())

    print(f"\n{'='*55}")
    print(f"  Input  lines   : {in_count}")
    print(f"  Output lines   : {out_count}")
    print(f"  Total removed  : {in_count - out_count} ({100*(in_count-out_count)/max(in_count,1):.1f}%)")
    print(f"  Output file    : {output_file}")
    print(f"{'='*55}")


# ── Run ──────────────────────────────────────────────────────────────────────
# Set INPUT_DIR to the folder containing your .txt files.
# Cleaned files are saved in a subfolder called "cleaned" inside that folder.

INPUT_DIR = r"f:\Amharic - Tigrigna Project\GoogleOCR"

def run_all(input_dir):
    txt_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith('.txt')
    ]

    if not txt_files:
        print(f"No .txt files found in: {input_dir}")
        return

    output_dir = os.path.join(input_dir, "cleaned")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Found {len(txt_files)} .txt file(s) in: {input_dir}")
    print(f"Cleaned files will be saved to: {output_dir}\n")

    for idx, filename in enumerate(txt_files, 1):
        input_path  = os.path.join(input_dir, filename)
        output_name = "Cleaned_" + filename
        output_path = os.path.join(output_dir, output_name)

        print(f"\n[{idx}/{len(txt_files)}] {filename}")
        print("-" * 55)
        clean_corpus(input_path, output_path)

    print(f"\nAll done. {len(txt_files)} file(s) processed.")

run_all(INPUT_DIR)
