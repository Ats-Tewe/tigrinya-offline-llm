"""
Script 19a: Extract Educational Textbook PDFs to Plain Text (Stage A)
=====================================================================
STAGE A of a two-stage pipeline. This script does PDF extraction ONLY
-- no GPU, no ML models loaded at all -- and exits cleanly when done.
Stage B (translate_educational_books_stage_b.py) then runs as a completely
FRESH process to do the translation, guaranteeing clean memory
regardless of anything this extraction stage used.

WHY SPLIT: the original single-script version silently crashed with no
traceback specifically when loading NLLB+LaBSE immediately after PDF
extraction (837 chunks from a 177-page PDF via pdfplumber) in the same
process. Every other translation script in this project loads models
FIRST, then processes data -- this is the one exception, and splitting
into two separate OS processes removes the ambiguity entirely: Stage B
starts with guaranteed-clean memory, regardless of what Stage A did.

Applies the same textbook-specific cleaning proven on Chilot Laws:
  - Cross-book paragraph-level deduplication (repeated page headers/
    footers, shared front-matter across books in the same series)
  - Numeric/table garbage detection (data tables, charts, captions
    that don't survive PDF extraction as usable prose)
  - Scanned-page self-diagnosis (flags pages with very low Latin-
    letter density rather than assuming all PDFs have real text)

Requires pdfplumber:
    pip install pdfplumber

Output:
  data/raw/books/Educational_Books_extracted/{grade}_{subject}.jsonl
    (per-book raw extracted English, for its own independent use)
  data/raw/books/Educational_Books_extracted/_pending_translation.jsonl
    (the combined, deduplicated, chunked queue Stage B will translate)

Usage:
    python scripts/extract_educational_books_stage_a.py --grade "Grade 9"
    python scripts/extract_educational_books_stage_a.py --all
"""

import sys
import re
import json
import hashlib
import argparse
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).parent.parent
BOOKS_DIR = ROOT / "data" / "raw" / "books" / "Educational Books"
RAW_OUTPUT_DIR = ROOT / "data" / "raw" / "books" / "Educational_Books_extracted"
RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PENDING_FILE = RAW_OUTPUT_DIR / "_pending_translation.jsonl"
EXCLUDED_JSONL = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Educational_Books_synthetic" / "excluded_table_garbage.jsonl"
EXCLUDED_JSONL.parent.mkdir(parents=True, exist_ok=True)

LATIN_RE = re.compile(r"[A-Za-z]")

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def is_numeric_table_garbage(text: str, threshold: float = 0.15, min_length: int = 80) -> bool:
    """Same detector proven on Chilot Laws volume 10."""
    stripped = text.strip()
    non_space = stripped.replace(" ", "")
    if len(non_space) < min_length:
        return False
    digit_count = sum(1 for c in non_space if c.isdigit())
    symbol_count = sum(1 for c in non_space if c in "|[]{}=~^_<>()/\\.")
    total = len(non_space)
    return (digit_count + symbol_count) / total >= threshold


FRONTMATTER_MARKERS = [
    "isbn", "ministry of education", "phd", "ph.d", " ma ", "msc",
    "copyright", "all rights reserved", "proclamation no",
    "published by", "first published", "editor:", "editors:",
    "writers:", "illustrator:", "price:", "university",
]


def is_frontmatter_or_metadata(text: str, min_markers: int = 3, max_period_density: float = 0.003) -> bool:
    """Catches book front-matter/back-matter (cover pages, publisher
    credits, ISBN/copyright notices) -- confirmed present via direct
    inspection of real dry-run output: the first few chunks of every
    textbook are the cover page, editor/writer credit list, and legal
    copyright notice, NOT real subject-matter prose. NLLB translated
    these ACCURATELY (LaBSE scores 0.90-0.97) -- the quality problem
    wasn't the translation, it was translating non-content metadata
    that isn't useful training data regardless of translation fidelity.

    Two signals, either sufficient on its own:
      1. Multiple front-matter marker phrases in one paragraph (ISBN,
         'Ministry of Education', credential titles, 'Copyright', etc.)
         -- confirmed via direct testing to correctly flag all three
         real front-matter examples found, while never flagging real
         biology prose (which doesn't naturally combine these terms).
      2. Very low sentence-ending punctuation density for the paragraph
         length -- front-matter is often a list of names/credentials/
         labels with little or no real sentence structure, unlike
         genuine prose which reliably has periods every 100-200 chars.
    """
    lower = text.lower()
    marker_count = sum(1 for m in FRONTMATTER_MARKERS if m in lower)
    period_count = text.count(".") + text.count("!") + text.count("?")
    period_density = period_count / max(len(text), 1)
    return marker_count >= min_markers or (marker_count >= 1 and period_density < max_period_density)


def reflow_paragraphs(text: str):
    raw_paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = []
    for para in raw_paragraphs:
        joined = re.sub(r'\s+', ' ', para).strip()
        if joined:
            paragraphs.append(joined)
    return paragraphs


def chunk_long_text_english(text, min_chars=CHUNK_MIN_CHARS, max_chars=CHUNK_MAX_CHARS):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) > max_chars and current:
            if len(current) >= min_chars:
                chunks.append(current.strip())
            current = sent
        else:
            current = (current + " " + sent).strip()
    if len(current) >= min_chars:
        chunks.append(current.strip())
    return chunks


def get_book_paths(grade_filter=None):
    books = []
    if not BOOKS_DIR.exists():
        print(f"[ERROR] Books directory not found: {BOOKS_DIR}")
        return books
    for grade_dir in sorted(BOOKS_DIR.iterdir()):
        if not grade_dir.is_dir():
            continue
        if grade_filter and grade_dir.name != grade_filter:
            continue
        for pdf_path in sorted(grade_dir.glob("*.pdf")):
            books.append((grade_dir.name, pdf_path))
    return books


def is_likely_scanned_page(text: str, min_latin_ratio: float = 0.3) -> bool:
    stripped = text.strip()
    if len(stripped) < 20:
        return True
    non_space = stripped.replace(" ", "")
    latin_count = len(LATIN_RE.findall(stripped))
    return (latin_count / len(non_space)) < min_latin_ratio if non_space else True


def extract_pdf_text(pdf_path: Path):
    import pdfplumber
    page_texts = []
    scanned_count = 0
    total_pages = 0
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            total_pages = len(pdf.pages)
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if is_likely_scanned_page(page_text):
                    scanned_count += 1
                    continue
                page_texts.append(page_text)
    except Exception as e:
        print(f"  [WARN] Failed to open/read {pdf_path.name}: {e}")
        return "", 0, 0
    return "\n\n".join(page_texts), total_pages, scanned_count


def main():
    parser = argparse.ArgumentParser(description="Extract educational textbook PDFs (Stage A -- no GPU needed)")
    parser.add_argument("--grade", default=None, help="Only process one grade folder, e.g. 'Grade 9'")
    parser.add_argument("--all", action="store_true", help="Process every grade")
    args = parser.parse_args()

    if not args.grade and not args.all:
        print('Specify --grade "Grade N" or --all')
        sys.exit(1)

    books = get_book_paths(grade_filter=args.grade)
    print(f"Found {len(books)} textbook PDFs" + (f" in {args.grade}" if args.grade else ""))
    if not books:
        return

    seen_paragraph_hashes = set()
    excluded_count = 0
    total_chunks_written = 0

    # Fresh pending-translation file each run of Stage A (Stage B tracks
    # its own progress separately via already-translated hashes, so
    # re-running Stage A is safe and won't cause Stage B to redo work).
    with open(PENDING_FILE, "w", encoding="utf-8") as pending_file:
        for grade, pdf_path in books:
            subject = pdf_path.stem
            print(f"\nExtracting: {grade} / {pdf_path.name}")
            full_text, total_pages, scanned_count = extract_pdf_text(pdf_path)

            if total_pages == 0:
                print(f"  [SKIP] Could not read PDF")
                continue

            print(f"  {total_pages} pages, {scanned_count} flagged as likely-scanned/unusable "
                  f"({total_pages - scanned_count} usable)")

            if not full_text.strip():
                print(f"  [SKIP] No usable text extracted at all -- likely a scanned-image PDF")
                continue

            source_tag = f"educational_books:{grade}:{subject}"
            raw_path = RAW_OUTPUT_DIR / f"{grade.replace(' ', '_')}_{subject}.jsonl"

            paragraphs = reflow_paragraphs(full_text)
            surviving = []
            frontmatter_excluded = 0
            for para in paragraphs:
                if is_numeric_table_garbage(para):
                    excluded_count += 1
                    append_jsonl(EXCLUDED_JSONL, {
                        "reason": "numeric_table_garbage", "source": source_tag, "text": para,
                    })
                    continue
                if is_frontmatter_or_metadata(para):
                    excluded_count += 1
                    frontmatter_excluded += 1
                    append_jsonl(EXCLUDED_JSONL, {
                        "reason": "frontmatter_or_metadata", "source": source_tag, "text": para,
                    })
                    continue
                h = content_hash(para)
                if h in seen_paragraph_hashes:
                    excluded_count += 1
                    continue
                seen_paragraph_hashes.add(h)
                surviving.append(para)

            combined = "\n\n".join(surviving)
            chunks = chunk_long_text_english(combined)

            with open(raw_path, "w", encoding="utf-8") as f:
                for chunk in chunks:
                    record = {
                        "text": chunk, "source": source_tag,
                        "grade": grade, "subject": subject, "scraped_at": now_iso(),
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    pending_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_chunks_written += 1

            print(f"  -> {len(chunks)} chunks extracted ({frontmatter_excluded} front-matter/metadata paragraphs excluded)")

    print(f"\nDone.")
    print(f"  Total chunks ready for translation: {total_chunks_written:,}")
    print(f"  Cross-book duplicate/junk paragraphs excluded: {excluded_count:,}")
    print(f"  Pending-translation queue: {PENDING_FILE}")
    print(f"\nNext step: run Stage B in a FRESH terminal/process:")
    print(f"  python scripts\\translate_educational_books_stage_b.py --dry-run")


if __name__ == "__main__":
    main()
