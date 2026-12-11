"""
Clean Wikipedia_s2_training_ready.jsonl

Applies fixes and filters identified in the quality audit:

  FIX  (modify in place, not rejected):
    1. Strip duplicated article-title prefix at record start

  REJECT (drop record entirely):
    2. Contains 'መደብ:' (Wikipedia category tag boilerplate)
    3. Amharic text — ≥2 Amharic morphological markers
    4. Bare place-name lists — Ethiopic comma density > 4%
    5. Markup artifacts — {{ }}, &nbsp;, Cyrillic script, image filenames
    6. High Latin-word ratio > 8% of characters
    7. Non-encyclopedic source files (school greeting, pamphlet, etc.)
    8. Numeric-heavy records — digit ratio > 12%
    9. Mixed-language: Amharic sentence injected into Tigrinya record
"""

import re
import json
from pathlib import Path

INPUT  = (Path(__file__).parent.parent
          / "data" / "cleaned" / "final" / "tigrinya"
          / "Wikipedia_s2" / "Wikipedia_s2_training_ready.jsonl")

OUTPUT = INPUT.parent / "Wikipedia_s2_training_ready_clean.jsonl"

# ── Amharic morphological markers ──────────────────────────────────────────
AMHARIC_RE = re.compile(
    r'ነው[።\s]|ናቸው|ይሆናል|ያህል\s|ሲሆን[ና\s]|ይባላሉ|ተሸልሟ|ይጀምራ|ሆኗ|ሲቆጠ|ይቻላ|ናቸ|ሆኖም\s|ያህ|ነበሩ[።\s]|ነበር[።\s]|ይሆን\s|ናቸ'
)

# ── Non-encyclopedic source names (exact stems) ─────────────────────────────
NON_ENC_SOURCES = {
    "Cleaned_ርሑስ ቀውዒ! ርሑስ ምጅምር ትምህርቲ!",
    "Cleaned_ውላደይ ኣብ ቅድሚ-ትምህርቲ ምዝራብ እንተ",
}

# ── Cyrillic block ──────────────────────────────────────────────────────────
CYRILLIC_RE  = re.compile(r'[Ѐ-ӿ]')
IMAGE_FILE_RE = re.compile(r'\w[\w\s\-]*\.(jpg|svg|png|JPG|PNG|jpeg)\b')
TEMPLATE_RE  = re.compile(r'\{\{|\}\}')
HTML_ENT_RE  = re.compile(r'&(?:nbsp|amp|lt|gt|quot);')
LATIN_WORD_RE = re.compile(r'\b[A-Za-z]{4,}\b')


def amharic_marker_count(text: str) -> int:
    return len(AMHARIC_RE.findall(text))


def ethiopic_comma_density(text: str) -> float:
    return text.count('፥') / max(len(text), 1)


def latin_char_ratio(text: str) -> float:
    latin_chars = sum(len(m.group()) for m in LATIN_WORD_RE.finditer(text))
    return latin_chars / max(len(text), 1)


def digit_ratio(text: str) -> float:
    digits = sum(1 for c in text if c.isdigit())
    return digits / max(len(text), 1)


def strip_duplicate_title(text: str) -> str:
    """If the first ~80 chars appear again immediately after, strip the first copy."""
    stripped = text.strip()
    for prefix_len in range(20, 90):
        if len(stripped) < prefix_len * 2:
            break
        prefix = stripped[:prefix_len]
        if stripped[prefix_len:prefix_len + len(prefix)].startswith(prefix):
            return stripped[prefix_len:].lstrip()
    return stripped


def classify(text: str, source: str) -> tuple[str, str]:
    """
    Returns ('keep'|'reject', reason).
    'keep' means the (possibly fixed) text should be written.
    """
    stem = source.split(":", 1)[-1] if ":" in source else source

    # 1. Non-encyclopedic source
    if stem in NON_ENC_SOURCES:
        return "reject", "non-encyclopedic source"

    # 2. Category boilerplate
    if "መደብ:" in text:
        return "reject", "Wikipedia category tag (መደብ:)"

    # 3. Amharic text
    if amharic_marker_count(text) >= 2:
        return "reject", "Amharic text"

    # 4. Bare place-name list
    if ethiopic_comma_density(text) > 0.04:
        return "reject", f"place-name list (comma density {ethiopic_comma_density(text):.3f})"

    # 5. Markup artifacts
    if HTML_ENT_RE.search(text):
        return "reject", "HTML entity artifact"
    if TEMPLATE_RE.search(text):
        return "reject", "unexpanded wiki template"
    if CYRILLIC_RE.search(text):
        return "reject", "Cyrillic characters (image filename)"
    if IMAGE_FILE_RE.search(text):
        return "reject", "image filename in text"

    # 6. Latin-heavy (foreign language intrusion)
    lr = latin_char_ratio(text)
    if lr > 0.08:
        return "reject", f"Latin-word ratio {lr:.2f}"

    # 7. Numeric-heavy
    dr = digit_ratio(text)
    if dr > 0.12:
        return "reject", f"digit ratio {dr:.2f}"

    return "keep", ""


def main():
    records = []
    with open(INPUT, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total      = len(records)
    kept       = 0
    rejected   = 0
    fixed      = 0
    reject_log: dict[str, int] = {}

    with open(OUTPUT, "w", encoding="utf-8") as out:
        for rec in records:
            text   = rec["text"]
            source = rec.get("source", "")

            decision, reason = classify(text, source)

            if decision == "reject":
                rejected += 1
                reject_log[reason] = reject_log.get(reason, 0) + 1
                continue

            # Apply fix: strip duplicated title prefix
            fixed_text = strip_duplicate_title(text)
            if fixed_text != text:
                text = fixed_text
                fixed += 1

            out.write(json.dumps(
                {"text": text, "source": source,
                 "long_token_count": rec.get("long_token_count", 0)},
                ensure_ascii=False
            ) + "\n")
            kept += 1

    print(f"\nWikipedia_s2 cleaning complete")
    print(f"  Input records  : {total:,}")
    print(f"  Kept           : {kept:,}")
    print(f"  Rejected       : {rejected:,}  ({rejected/total*100:.1f}%)")
    print(f"  Title-prefix fixed (kept): {fixed:,}")
    print(f"\nRejection breakdown:")
    for reason, count in sorted(reject_log.items(), key=lambda x: -x[1]):
        print(f"    {count:3d}  {reason}")
    print(f"\nOutput: {OUTPUT}")


if __name__ == "__main__":
    main()
