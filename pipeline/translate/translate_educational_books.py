"""
Script 19: Ethiopian Educational Textbooks -> Synthetic Tigrinya
=====================================================================
Extracts English text from Ethiopian Grade 9-12 curriculum textbook
PDFs (Biology, Citizenship, Economics, Geography, History, Agriculture)
and translates to synthetic Tigrinya using the same NLLB + LaBSE
round-trip verification pipeline proven in `clean_left_files`/17/36.

LANGUAGE PAIR NOTE: this is English -> Tigrinya directly (eng_Latn ->
tir_Ethi), NOT via Amharic like `clean_left_files`/17. English is one of
NLLB's best-resourced languages, so this pairing should generally
translate at least as well as, and plausibly better than, the
Amharic-sourced synthetic data elsewhere in this project -- worth
noting explicitly in your methodology.

CITABLE METHODOLOGY REFERENCES (verify these resolve before citing --
not independently re-confirmed in this session):
  - NLLB: Costa-jussa et al. 2022, "No Language Left Behind: Scaling
    Human-Centered Machine Translation". https://arxiv.org/abs/2207.04672
  - LaBSE: Feng et al. 2022, "Language-agnostic BERT Sentence
    Embedding". https://arxiv.org/abs/2007.01852

PDF EXTRACTION HONESTY: cannot be independently verified as real
digital text (vs. scanned images) before running this -- the script
self-diagnoses this on first run: any page whose extracted text has
very low Latin-letter density is flagged as "likely scanned" and
skipped (logged, not silently dropped), rather than assumed.

TEXTBOOK-SPECIFIC CLEANING:
  - Cross-book paragraph-level deduplication (same proven two-stage
    design as the Chilot Laws pipeline) -- textbooks very commonly
    repeat a page header/footer (book title, chapter name) on EVERY
    page, and may share a common "Ministry of Education" front-matter
    across multiple books in the same curriculum series.
  - Numeric/table garbage detection (same detector proven on Chilot
    Laws volume 10) -- textbooks contain data tables, charts, and
    figure captions that don't survive PDF extraction as usable prose.

TWO outputs, same distinction as `clean_left_files`:
  1. RAW extracted English text (genuinely useful on its own) --
     data/raw/books/Educational_Books_extracted/{grade}_{subject}.jsonl
  2. SYNTHETIC Tigrinya translations, clearly tagged --
     data/cleaned/final/tigrinya/Educational_Books_synthetic/translated.jsonl
     (quarantine.jsonl for unverified translations, kept not deleted;
     excluded_table_garbage.jsonl for audit of excluded content)

Requires a GPU (loads NLLB + LaBSE) and pdfplumber:
    pip install pdfplumber

Usage:
    python scripts/translate_educational_books.py --dry-run
    python scripts/translate_educational_books.py --grade "Grade 9"
    python scripts/translate_educational_books.py --all
"""

import io
import sys
import re
import json
import hashlib
import argparse
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).parent.parent
BOOKS_DIR = ROOT / "data" / "raw" / "books" / "Educational Books"
RAW_OUTPUT_DIR = ROOT / "data" / "raw" / "books" / "Educational_Books_extracted"
SYNTHETIC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Educational_Books_synthetic"
RAW_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

TRANSLATED_JSONL = SYNTHETIC_DIR / "translated.jsonl"
QUARANTINE_JSONL = SYNTHETIC_DIR / "quarantine.jsonl"
EXCLUDED_JSONL = SYNTHETIC_DIR / "excluded_table_garbage.jsonl"

ETHIOPIC_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f\u2d80-\u2ddf\uab01-\uab2f]")
LATIN_RE = re.compile(r"[A-Za-z]")

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500
MIN_ROUNDTRIP_SIMILARITY = 0.55  # identical threshold to `clean_left_files`/17/36


# ─── Shared helpers ────────────────────────────────────────────────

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


def is_repetitive(text: str, threshold: float = 0.25) -> bool:
    """Same 5-gram check used throughout this project."""
    words = text.split()
    if len(words) < 10:
        return False
    five_grams = [" ".join(words[i:i + 5]) for i in range(len(words) - 5)]
    if not five_grams:
        return False
    counts = Counter(five_grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return (repeated / len(five_grams)) > threshold


def is_numeric_table_garbage(text: str, threshold: float = 0.15, min_length: int = 80) -> bool:
    """Same detector proven on Chilot Laws volume 10 -- catches
    scrambled table/chart content that doesn't survive PDF extraction
    as usable prose. min_length guards short legitimate content
    (e.g. 'Figure 3.2' captions, page numbers) from false-positiving."""
    stripped = text.strip()
    non_space = stripped.replace(" ", "")
    if len(non_space) < min_length:
        return False
    digit_count = sum(1 for c in non_space if c.isdigit())
    symbol_count = sum(1 for c in non_space if c in "|[]{}=~^_<>()/\\.")
    total = len(non_space)
    return (digit_count + symbol_count) / total >= threshold


def has_encoding_corruption(text: str) -> bool:
    """Same check as `clean_left_files`/17/18 -- U+FFFD replacement characters
    from malformed source bytes."""
    return '\ufffd' in text


PUNCT_CHARS = ".,;:!?'\"()-/*+=[]{}<>&@#" + chr(0x25) + chr(0x24) + \
    chr(0x2013) + chr(0x2014) + \
    chr(0x1361) + chr(0x1362) + chr(0x1363) + chr(0x1364) + chr(0x1365) + chr(0x1366) + chr(0x1367)
ALLOWED_CHARS_RE = re.compile(
    r'[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2FA-Za-z0-9\s'
    + re.escape(PUNCT_CHARS) + r']'
)


def has_foreign_script_contamination(text: str):
    """Same check as `clean_left_files`/17/36 -- catches NLLB hallucinating
    characters from an unrelated script into otherwise-Tigrinya text.
    Confirmed as a real, recurring failure mode across multiple
    independent sources in this project."""
    stripped = ALLOWED_CHARS_RE.sub('', text)
    return len(stripped) > 0, stripped


def reflow_paragraphs(text: str):
    """Same paragraph-reflow logic proven on Chilot Laws -- collapses
    PDF hard-wrapped lines into flowing text per paragraph."""
    raw_paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = []
    for para in raw_paragraphs:
        joined = re.sub(r'\s+', ' ', para).strip()
        if joined:
            paragraphs.append(joined)
    return paragraphs


def chunk_long_text_english(text, min_chars=CHUNK_MIN_CHARS, max_chars=CHUNK_MAX_CHARS):
    """Same chunker design as elsewhere in this project, but split on
    ENGLISH sentence-ending punctuation (the source text here is
    English, unlike `clean_left_files`/17/36 which chunk Ge'ez-script source)."""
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


# ─── PDF extraction ────────────────────────────────────────────────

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
    """Flags pages whose extracted text has very low Latin-letter
    density -- likely a scanned image page with no real text layer,
    rather than assumed. Logged, not silently skipped."""
    stripped = text.strip()
    if len(stripped) < 20:
        return True  # essentially empty extraction -- treat as scanned/unusable
    non_space = stripped.replace(" ", "")
    latin_count = len(LATIN_RE.findall(stripped))
    return (latin_count / len(non_space)) < min_latin_ratio if non_space else True


def extract_pdf_text(pdf_path: Path):
    """Returns (full_text, total_pages, scanned_page_count).
    full_text is the concatenation of all non-scanned pages, each
    page's text separated by a blank line (paragraph boundary)."""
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

    full_text = "\n\n".join(page_texts)
    return full_text, total_pages, scanned_count


# ─── Translation + verification (mirrors `clean_left_files`/36's pipeline) ───

def load_model(model_size="1.3B"):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import torch
    model_map = {
        "600M": "facebook/nllb-200-distilled-600M",
        "1.3B": "facebook/nllb-200-distilled-1.3B",
        "3.3B": "facebook/nllb-200-3.3B",
    }
    model_name = model_map.get(model_size, model_map["1.3B"])
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model loaded on {device}.")
    return model, tokenizer, device


def translate_batch(model, tokenizer, device, texts, src_lang="eng_Latn", tgt_lang="tir_Ethi", num_beams=1):
    import torch
    tokenizer.src_lang = src_lang
    inputs = tokenizer(texts, return_tensors="pt", truncation=True,
                       max_length=256, padding=True).to(device)
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, forced_bos_token_id=tgt_id,
            max_new_tokens=256, max_length=None,
            num_beams=num_beams, no_repeat_ngram_size=3,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def load_labse_model():
    from sentence_transformers import SentenceTransformer
    print("Loading LaBSE semantic similarity model...")
    labse = SentenceTransformer("sentence-transformers/LaBSE")
    print("LaBSE loaded.")
    return labse


def semantic_similarity(labse_model, text_a, text_b):
    import numpy as np
    embeddings = labse_model.encode([text_a, text_b], normalize_embeddings=True)
    return float(np.dot(embeddings[0], embeddings[1]))


def verify_roundtrip(model, tokenizer, device, labse_model, original_english, translated_tigrinya):
    """Translates the Tigrinya back to ENGLISH (not Amharic, since the
    source here is English) and compares against the true original."""
    back_translated = translate_batch(
        model, tokenizer, device, [translated_tigrinya],
        src_lang="tir_Ethi", tgt_lang="eng_Latn")[0]
    similarity = semantic_similarity(labse_model, original_english, back_translated)
    return similarity >= MIN_ROUNDTRIP_SIMILARITY, similarity


def salvage_chunk_sentence_by_sentence(model, tokenizer, device, labse_model, original_chunk):
    """Same rescue logic as elsewhere -- English sentence splitting."""
    sentences = re.split(r'(?<=[.!?])\s+', original_chunk)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if len(sentences) <= 1:
        return None, 0, len(sentences)
    kept_sentences = []
    for sent in sentences:
        translated = translate_batch(model, tokenizer, device, [sent])[0]
        is_trustworthy, _ = verify_roundtrip(model, tokenizer, device, labse_model, sent, translated)
        contaminated, _ = has_foreign_script_contamination(translated)
        if is_trustworthy and not contaminated:
            kept_sentences.append(translated)
    if not kept_sentences:
        return None, 0, len(sentences)
    return " ".join(kept_sentences), len(kept_sentences), len(sentences)


# ─── Orchestration ────────────────────────────────────────────────

def collect_and_dedupe_chunks(books, dry_run_limit=None):
    """Extracts, reflows, deduplicates (paragraph-level, ACROSS ALL
    books -- catches shared front-matter/headers), and filters junk.
    Returns list of (chunk_text, grade, subject, source_pdf_name)."""
    seen_paragraph_hashes = set()
    excluded_count = 0
    all_chunks = []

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

        raw_record = {
            "grade": grade,
            "subject": subject,
            "source": f"educational_books:{grade}:{subject}",
            "text": clean_text(full_text)[:5000],  # preview only in raw log; full text chunked below
            "total_pages": total_pages,
            "scanned_pages_skipped": scanned_count,
            "scraped_at": now_iso(),
        }
        raw_path = RAW_OUTPUT_DIR / f"{grade.replace(' ', '_')}_{subject}.jsonl"

        paragraphs = reflow_paragraphs(full_text)
        surviving = []
        for para in paragraphs:
            if is_numeric_table_garbage(para):
                excluded_count += 1
                append_jsonl(EXCLUDED_JSONL, {
                    "reason": "numeric_table_garbage", "source": raw_record["source"], "text": para,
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

        # Save full raw extracted text (post-dedup, post-junk-filter) for this book
        with open(raw_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps({
                    "text": chunk, "source": raw_record["source"],
                    "grade": grade, "subject": subject, "scraped_at": now_iso(),
                }, ensure_ascii=False) + "\n")

        for chunk in chunks:
            all_chunks.append((chunk, grade, subject, pdf_path.name))

        if dry_run_limit and len(all_chunks) >= dry_run_limit:
            break

    print(f"\nCollected {len(all_chunks):,} total chunks across all books processed so far")
    print(f"Cross-book duplicate/junk paragraphs excluded: {excluded_count}")
    final_chunks = all_chunks[:dry_run_limit] if dry_run_limit else all_chunks
    if dry_run_limit:
        print(f"DRY RUN: limiting translation to the first {len(final_chunks)} chunks")
    return final_chunks


def translate_chunks(chunks, model, tokenizer, device, labse_model):
    total_accepted = 0
    total_quarantined = 0

    for i, (chunk, grade, subject, pdf_name) in enumerate(chunks, 1):
        translated = translate_batch(model, tokenizer, device, [chunk])[0]
        is_trustworthy, similarity = verify_roundtrip(model, tokenizer, device, labse_model, chunk, translated)
        contaminated, bad_chars = has_foreign_script_contamination(translated)

        source_tag = f"educational_books:{grade}:{subject}"

        if is_trustworthy and not contaminated:
            record = {
                "text": translated,
                "source": f"synthetic:nllb_educational_books:{source_tag}",
                "english_original": chunk,
                "roundtrip_similarity": round(similarity, 3),
            }
            append_jsonl(TRANSLATED_JSONL, record)
            total_accepted += 1
            status = f"accepted ({similarity:.2f})"
        else:
            salvaged, kept, total = salvage_chunk_sentence_by_sentence(
                model, tokenizer, device, labse_model, chunk)
            if salvaged and kept > 0:
                record = {
                    "text": salvaged,
                    "source": f"synthetic:nllb_educational_books_salvaged:{source_tag}",
                    "english_original": chunk,
                    "salvage_kept_sentences": kept,
                    "salvage_total_sentences": total,
                }
                append_jsonl(TRANSLATED_JSONL, record)
                total_accepted += 1
                status = f"salvaged ({kept}/{total} sentences)"
            else:
                append_jsonl(QUARANTINE_JSONL, {
                    "english_original": chunk,
                    "tigrinya_translation": translated,
                    "similarity": round(similarity, 3),
                    "foreign_script_contamination": contaminated,
                    "contaminating_characters": bad_chars if contaminated else None,
                    "source": source_tag,
                })
                total_quarantined += 1
                status = "quarantined"

        print(f"  [{i}/{len(chunks)}] {subject} ({grade}) -- {status}")

    return total_accepted, total_quarantined


def main():
    parser = argparse.ArgumentParser(description="Translate Ethiopian educational textbooks to synthetic Tigrinya")
    parser.add_argument("--dry-run", action="store_true", help="Process only 3 chunks total, for a quick end-to-end check")
    parser.add_argument("--grade", default=None, help="Only process one grade folder, e.g. 'Grade 9'")
    parser.add_argument("--all", action="store_true", help="Process everything (required if not --dry-run and no --grade)")
    parser.add_argument("--model", choices=["600M", "1.3B", "3.3B"], default="1.3B")
    args = parser.parse_args()

    if not args.dry_run and not args.grade and not args.all:
        print("Specify --dry-run, --grade \"Grade N\", or --all")
        sys.exit(1)

    books = get_book_paths(grade_filter=args.grade)
    print(f"Found {len(books)} textbook PDFs" + (f" in {args.grade}" if args.grade else ""))
    if not books:
        return

    dry_run_limit = 3 if args.dry_run else None
    chunks = collect_and_dedupe_chunks(books, dry_run_limit=dry_run_limit)

    if not chunks:
        print("No usable chunks extracted. Nothing to translate.")
        return

    print("\nLoading translation model (this needs your GPU)...")
    model, tokenizer, device = load_model(args.model)
    labse_model = load_labse_model()

    accepted, quarantined = translate_chunks(chunks, model, tokenizer, device, labse_model)

    print(f"\nDone.")
    print(f"  Chunks translated and accepted: {accepted}")
    print(f"  Chunks quarantined: {quarantined}")
    print(f"  Raw extracted output: {RAW_OUTPUT_DIR}")
    print(f"  Translated output: {TRANSLATED_JSONL}")
    print(f"  Quarantine: {QUARANTINE_JSONL}")
    print(f"  Excluded (table garbage/dupes): {EXCLUDED_JSONL}")


if __name__ == "__main__":
    main()
