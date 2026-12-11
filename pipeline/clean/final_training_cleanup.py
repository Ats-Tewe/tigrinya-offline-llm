"""
Final Training-Readiness Cleanup (v4)
========================================
Handles three problems found by direct inspection of real documents:

  1. Messy/inconsistent TOC entries (not always clean dot-leaders —
     sometimes multiple entries merged onto one line)
  2. Bibliography/citation sections — often multi-language (English,
     French, Dutch, Italian, Spanish, German), packed with URLs,
     DOIs, and emails. Fine for an academic report, but pollutes a
     Tigrigna training corpus.
  3. Scattered URLs/emails/DOIs embedded in otherwise-good body text.

APPROACH: Rather than ad-hoc single-pattern rules, each paragraph
block is SCORED on multiple signals. High-scoring blocks (citation/
reference-like) are removed; everything else is kept untouched.
This generalizes across all 34 documents instead of needing
per-document special-casing.

Run AFTER remove_toc_blocks.py (v3):
    python scripts/final_training_cleanup.py
"""

import os
import re

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_v3")
OUTPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_FINAL")
os.makedirs(OUTPUT_DIR, exist_ok=True)

URL_RE = re.compile(r'https?://\S+')
EMAIL_RE = re.compile(r'\b[\w\.-]+@[\w\.-]+\.\w+\b')
DOI_RE = re.compile(r'\b10\.\d{4,9}/\S+\b')
YEAR_PAREN_RE = re.compile(r'\(\s*(19|20)\d{2}\s*\)')
CITATION_YEAR_RE = re.compile(r'\b(19|20)\d{2}[.,]')  # "2021." "2021,"

# Messy digest/TOC entry pattern — catches merged multi-entry lines too:
# repeated "word N." or "digest N" markers close together on one line
DIGEST_MARKER_RE = re.compile(r'(?:ዳይጀስት|digest)\s*\d+', re.IGNORECASE)


def ethiopic_ratio(text):
    total = len(text.replace(' ', '').replace('\n', ''))
    if total == 0:
        return 0.0
    ethiopic = len(re.findall(r'[\u1200-\u137F]', text))
    return ethiopic / total


def strip_urls_emails_dois(text):
    text = URL_RE.sub('', text)
    text = EMAIL_RE.sub('', text)
    text = DOI_RE.sub('', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text


def score_as_reference_block(block):
    """Higher score = more likely to be citation/reference/TOC clutter,
    not real body content. Combines several independent signals."""
    if not block.strip():
        return 0

    score = 0
    length = len(block)

    url_count = len(URL_RE.findall(block))
    email_count = len(EMAIL_RE.findall(block))
    doi_count = len(DOI_RE.findall(block))
    year_paren_count = len(YEAR_PAREN_RE.findall(block))
    citation_year_count = len(CITATION_YEAR_RE.findall(block))
    digest_marker_count = len(DIGEST_MARKER_RE.findall(block))
    eth_ratio = ethiopic_ratio(block)

    # Signal 1: URLs/emails/DOIs are a very strong reference-section signal
    if url_count >= 1:
        score += 3 * url_count
    if email_count >= 1:
        score += 3
    if doi_count >= 1:
        score += 3

    # Signal 2: dense repeated "(YEAR)" citation patterns
    if year_paren_count >= 2:
        score += 2 * year_paren_count
    if citation_year_count >= 3:
        score += citation_year_count

    # Signal 3: multiple TOC/digest markers crammed into one block
    if digest_marker_count >= 2:
        score += 3 * digest_marker_count

    # Signal 4: low Ethiopic ratio in a long block = likely foreign-language
    # citation text or reference list, not real Tigrigna prose
    if length > 100 and eth_ratio < 0.4:
        score += 4

    # Normalize roughly by block length so short blocks aren't over-penalized
    normalized = score / max(1, length / 200)

    return normalized


REFERENCE_SCORE_THRESHOLD = 2.5


def clean_document(text):
    text = strip_urls_emails_dois(text)

    blocks = text.split('\n\n')
    kept_blocks = []
    removed_count = 0

    for block in blocks:
        score = score_as_reference_block(block)
        if score >= REFERENCE_SCORE_THRESHOLD:
            removed_count += 1
            continue
        kept_blocks.append(block)

    cleaned = '\n\n'.join(kept_blocks)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()

    return cleaned, removed_count


def main():
    print("=" * 70)
    print("FINAL TRAINING-READINESS CLEANUP")
    print("=" * 70)

    txt_files = [f for f in os.listdir(INPUT_DIR)
                 if f.endswith('.txt') and not f.startswith('_')]

    for filename in sorted(txt_files):
        filepath = os.path.join(INPUT_DIR, filename)
        with open(filepath, encoding='utf-8') as f:
            text = f.read()

        original_len = len(text)
        cleaned, removed_blocks = clean_document(text)
        new_len = len(cleaned)

        out_path = os.path.join(OUTPUT_DIR, filename)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(cleaned)

        pct = 100 * (original_len - new_len) / original_len if original_len else 0
        print(f"  {filename:55s}  {original_len:>9,} -> {new_len:>9,} chars "
              f"(-{pct:.1f}%)  removed {removed_blocks} reference/TOC blocks")

    print(f"\nDone. Final training-ready files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
