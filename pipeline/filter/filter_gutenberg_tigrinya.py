"""
filter_gutenberg_tigrinya.py — quality-filter gutenberg_tigrinya for CPT
=============================================================================
gutenberg_tigrinya has 490 books averaging ~315 K chars each (154 M chars total).

OUTPUT DESIGN — one record per book (not one per chunk)
────────────────────────────────────────────────────────
`run_cpt`'s `ChunkedTextDataset` concatenates records with EOS separators and
windows them into max_seq_len blocks. Pre-chunking 490 books into ~100,000 pieces
would insert ~100,000 EOS tokens into continuous prose, teaching the model to stop
every 375 tokens. There is no VRAM reason to pre-chunk; document length is
irrelevant to the dataset — it windows everything.

The correct approach: chunk at ~1500 chars for *filtering* (so we can discard
bad paragraphs without discarding the whole book), then rejoin the surviving
chunks into one text per book. Each book gets one EOS and spans ~56 continuous
windows — the right granularity for long-range modelling.

FILTERS (applied at chunk granularity, rejoined per book)
─────────────────────────────────────────────────────────
 • too_short        — chunk < MIN_CHARS after strip
 • low_ethiopic     — letter-only Ethiopic share < MIN_ETHIOPIC
 • repetition       — any sentence appears ≥ MAX_SENTENCE_REP times in a chunk
 • amharic_drift    — chunk token in AMHARIC_ONLY set from script 55
 • duplicate_chunk  — exact MD5 match against previously seen chunks
                      (catches Project Gutenberg boilerplate — licence text,
                      transcriber notes — repeated across books; measured at
                      10,342 duplicate paragraphs / 10,487 total instances
                      across the 490-book corpus)

WHY NOT BOOK-LEVEL MINHASH
────────────────────────────
Book-level Jaccard over word 5-gram shingles was tested across 12 sampled books:
max pairwise similarity was 0.0005 against a threshold of 0.80. 490 distinct
books are nowhere near similar enough for MinHash to trigger. The boilerplate
that actually recurs is a tiny fraction of each book — invisible at book level
but caught immediately by per-chunk exact hashing.

ORTHOGRAPHIC VARIANT REPORT (never filtered, thesis artefact)
─────────────────────────────────────────────────────────────
In Ge'ez script, words are short in characters (syllabary). A 3-char prefix
groups agglutinative forms of the same root. The detector counts sentences
where ≥ 3 distinct words share the same 3-char prefix within any 5-word window.
At this calibration: 0.28% of sentences flagged. Report rates for the thesis,
do not filter on them.

Original file is NEVER modified. Output is a new file.

Usage
─────
    python scripts/filter_gutenberg_tigrinya.py --diagnostic
    python scripts/filter_gutenberg_tigrinya.py --run
"""

import os
import re
import sys
import json
import hashlib
import argparse
import unicodedata
import importlib.util
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_SRC = os.path.join(ROOT, "data", "consolidated", "ALL_TRAINING_READY",
                           "tigrinya", "gutenberg_tigrinya", "gutenberg_tigrinya.jsonl")
DEFAULT_OUT = os.path.join(ROOT, "data", "consolidated", "ALL_TRAINING_READY",
                           "tigrinya", "gutenberg_tigrinya", "gutenberg_tigrinya_FILTERED.jsonl")

CHUNK_CHARS        = 1500   # chunk size for filtering only — rejoined before output
CHUNK_LOOKBACK     = 200    # chars to look back for a sentence boundary
MIN_CHARS          = 120    # minimum chunk length after strip
MIN_ETHIOPIC       = 0.65   # letter-only Ethiopic share (same logic as script 67)
MAX_SENTENCE_REP   = 3      # sentences repeated ≥ this many times → repetition chunk
LOW_RETENTION_WARN = 0.80   # warn if a kept book retains < 80% of its raw chunks
                            # measured retention: p1=82%, median=97% — 80% catches genuine outliers

# Orthographic variant detector (syllabary-calibrated, coworker 2026-08-10)
ORTHO_PREFIX_LEN   = 3      # 5-char prefix too long for short Ge'ez syllabary words
ORTHO_MIN_WORD_LEN = 3      # discard punctuation/particles
ORTHO_MIN_VARIANTS = 3      # ≥3 distinct words sharing the prefix → flag
ORTHO_WINDOW       = 5      # sliding window size in words

_ETH_FS      = unicodedata.lookup("ETHIOPIC FULL STOP")   # U+1362
_ETH_LETTER  = re.compile(r"[ሀ-፿ᎀ-᎟]")
_LAT_LETTER  = re.compile(r"[A-Za-z]")
_SENT_SPLIT  = re.compile(r"(?<=[" + re.escape(_ETH_FS) + r"?!])\s+")


# ─── helpers ──────────────────────────────────────────────────────────────────

def ethiopic_ratio_letters(text: str) -> float:
    e = len(_ETH_LETTER.findall(text))
    l = len(_LAT_LETTER.findall(text))
    if e + l == 0:
        return 0.0
    return e / (e + l)


def chunk_text(text: str, target: int = CHUNK_CHARS, lookback: int = CHUNK_LOOKBACK):
    """Split text into ~target-char chunks, sentence-boundary aligned."""
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + target, n)
        if end < n:
            window = text[max(start, end - lookback):end]
            best = None
            for pat in (_ETH_FS, "!", "?", "\n\n"):
                idx = window.rfind(pat)
                if idx != -1 and (best is None or idx > best):
                    best = idx
            if best is not None:
                offset = max(start, end - lookback) + best + 1
                if offset > start + MIN_CHARS:
                    end = offset
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks


def has_repetition(text: str, threshold: int = MAX_SENTENCE_REP) -> bool:
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if len(s.strip()) > 20]
    return any(v >= threshold for v in Counter(sents).values())


def ortho_variant_sentences(text: str,
                             prefix_len: int = ORTHO_PREFIX_LEN,
                             min_word_len: int = ORTHO_MIN_WORD_LEN,
                             min_variants: int = ORTHO_MIN_VARIANTS,
                             window: int = ORTHO_WINDOW) -> list:
    """Return sentences with ≥min_variants distinct words sharing a prefix within
    any window-wide span. Calibrated for Ge'ez syllabary (3-char prefix)."""
    flagged = []
    for sent in _SENT_SPLIT.split(text):
        words = [w for w in re.split(r"\s+", sent.strip()) if len(w) >= min_word_len]
        found = False
        for i in range(max(1, len(words) - window + 1)):
            group = words[i:i + window]
            prefix_groups: dict[str, set] = {}
            for w in group:
                p = w[:prefix_len]
                prefix_groups.setdefault(p, set()).add(w)
            if any(len(ds) >= min_variants for ds in prefix_groups.values()):
                found = True
                break
        if found:
            flagged.append(sent[:100])
    return flagged


def chunk_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_amharic_drift(gen_script_path: str) -> set:
    spec = importlib.util.spec_from_file_location("gen55", gen_script_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return getattr(m, "AMHARIC_ONLY", set())


# ─── main processing ──────────────────────────────────────────────────────────

def run(args):
    drift = load_amharic_drift(args.gen_script)
    print(f"[init] Amharic-drift tokens: {len(drift):,}")

    books = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    books.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    total_chars_in = sum(len(b.get("text", "")) for b in books)
    print(f"[read] {len(books):,} books, {total_chars_in / 1e6:.1f} M chars total")

    books.sort(key=lambda b: b.get("id", ""))   # deterministic order → reproducible dedup
    print(f"[sort] books sorted by id; dedup output is reproducible")

    seen_chunk_hashes: set = set()   # exact dedup across all chunks from all books

    kept_books       = []
    rej              = Counter()
    ortho_total      = 0   # books with ≥1 flagged sentence
    ortho_sents      = 0   # total flagged sentences across all kept books
    low_retain_count = 0   # books that kept < LOW_RETENTION_WARN of their chunks

    for book_idx, book in enumerate(books):
        text = (book.get("text") or "").strip()
        bid  = book.get("id") or f"book_{book_idx}"
        subj = book.get("subject") or ""

        if not text:
            rej["empty_book"] += 1
            continue

        # Step 1: chunk → filter → deduplicate → collect surviving chunks
        raw_chunks  = chunk_text(text)
        good_chunks = []
        chunk_rej   = Counter()

        for chunk in raw_chunks:
            if len(chunk) < MIN_CHARS:
                chunk_rej["too_short"] += 1
                continue
            er = ethiopic_ratio_letters(chunk)
            if er < MIN_ETHIOPIC:
                chunk_rej["low_ethiopic"] += 1
                continue
            if has_repetition(chunk):
                chunk_rej["repetition"] += 1
                continue
            if set(chunk.split()) & drift:
                chunk_rej["amharic_drift"] += 1
                continue
            h = chunk_hash(chunk)
            if h in seen_chunk_hashes:
                chunk_rej["duplicate_chunk"] += 1
                continue
            seen_chunk_hashes.add(h)
            good_chunks.append(chunk)

        if not good_chunks:
            rej["all_chunks_rejected"] += 1
            continue

        for reason, n in chunk_rej.items():
            rej[f"chunk:{reason}"] += n

        # Step 2: rejoin deduplicated surviving chunks into one book text
        filtered_text = "\n\n".join(good_chunks)

        # Step 3: orthographic variant report (never filter on this)
        flagged = ortho_variant_sentences(filtered_text)
        if flagged:
            ortho_total += 1
            ortho_sents += len(flagged)

        er_full = ethiopic_ratio_letters(filtered_text)
        retention = len(good_chunks) / max(1, len(raw_chunks))
        kept_books.append({
            "text":           filtered_text,
            "source":         "gutenberg_tigrinya",
            "subject":        subj,
            "book_id":        bid,
            "chunks_kept":    len(good_chunks),
            "chunks_total":   len(raw_chunks),
            "ethiopic_ratio": round(er_full, 4),
        })
        if retention < LOW_RETENTION_WARN:
            low_retain_count += 1
            print(f"  [WARN] low retention: {bid!r}  "
                  f"{len(good_chunks)}/{len(raw_chunks)} chunks kept "
                  f"({100 * retention:.1f}%) — check this book")

        if (book_idx + 1) % 50 == 0:
            print(f"  [{book_idx+1}/{len(books)}] kept: {len(kept_books):,}  "
                  f"dup_chunks: {rej.get('chunk:duplicate_chunk', 0):,}")

    chars_out = sum(len(b["text"]) for b in kept_books)

    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"  books in    : {len(books):,}")
    print(f"  books kept  : {len(kept_books):,}  "
          f"({100 * len(kept_books) / max(1, len(books)):.1f}%)")
    print(f"  chars kept  : {chars_out / 1e6:.2f} M  "
          f"(~{chars_out / 4e6:.2f} M tokens at 4 chars/tok)")
    print(f"  low-retention books (< {LOW_RETENTION_WARN:.0%} chunks kept) : "
          f"{low_retain_count:,}  — review any WARN lines above")
    print(f"  rejected (chunk-level):")
    for reason, n in rej.most_common():
        print(f"    {reason:<32}{n:>8,}")
    print(f"\n  ORTHOGRAPHIC VARIANTS (not filtered — thesis artefact):")
    print(f"    books with ≥1 flagged sentence : {ortho_total:,}  "
          f"({100 * ortho_total / max(1, len(kept_books)):.1f}% of kept)")
    print(f"    total flagged sentences        : {ortho_sents:,}")
    if kept_books:
        total_sents = sum(len(_SENT_SPLIT.split(b["text"])) for b in kept_books)
        print(f"    total sentences              : {total_sents:,}")
        print(f"    sentence-level variant rate  : "
              f"{100 * ortho_sents / max(1, total_sents):.2f}%")
    print("  → Record this rate in the thesis as the known residual defect of this source.")

    if not args.diagnostic:
        with open(args.out, "w", encoding="utf-8") as f:
            for b in kept_books:
                f.write(json.dumps(b, ensure_ascii=False) + "\n")
        print(f"\n[out]   {args.out}")
    else:
        print("\n[diagnostic] no files written")


def main():
    p = argparse.ArgumentParser(description="Filter gutenberg_tigrinya for CPT")
    p.add_argument("--src", default=DEFAULT_SRC)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--gen-script", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "sft", "generate_sft.py"))
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not (args.diagnostic or args.run):
        p.error("pass --diagnostic first, then --run")
    if os.path.abspath(args.src) == os.path.abspath(args.out):
        sys.exit("refusing to overwrite source file")
    for path in (args.src, args.gen_script):
        if not os.path.exists(path):
            sys.exit(f"missing input: {path}")
    run(args)


if __name__ == "__main__":
    main()
