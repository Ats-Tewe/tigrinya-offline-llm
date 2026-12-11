"""
Script 40: Clean Tigray Genocide NLLB Corpus for Training
==========================================================
Filters garbage from tigray_genocide_training_ready.jsonl produced by
script 39. Also incorporates the native Tigrinya text file
(merrha_godena_dnat_tigrinya.txt) that lives alongside the translations.

Why each filter exists:
  1. OCR garbage source  — the english_original was OCR noise from scanned
     PDFs (long random lowercase strings like "csceeeesceessscseesescsc...").
     NLLB then produced either Latin-ish output or hallucinated Ethiopic
     nonsense. Even when roundtrip LaBSE passed (e.g. garbage→garbage scores
     0.66–0.96), the Tigrinya text is meaningless.

  2. Low Ethiopic ratio  — text field has < MIN_ETHIOPIC_RATIO Ethiopic
     characters. Covers: English bibliography entries, data tables that NLLB
     returned mostly unchanged, and mixed abbreviation lists with negligible
     Tigrinya content.

  3. Latin OCR noise in text — even when the english_original was partly real
     English, NLLB sometimes carried OCR noise through into the Tigrinya
     output. A token > OCR_TOKEN_LENGTH chars of pure lowercase Latin is a
     clear signal.

  4. UPPERCASE noise — long UPPERCASE Latin sequences embedded in text signal
     OCR table artifacts (e.g. "CECECEECECE...").

  5. Too short — text < MIN_TEXT_LENGTH chars after stripping is unlikely to be
     a meaningful training example.

  6. Exact duplicate — normalize whitespace then hash; keep first occurrence.

Inputs:
  data/cleaned/final/tigrinya/TigrayGenocide_synthetic/tigray_genocide_training_ready.jsonl
  data/cleaned/final/tigrinya/TigrayGenocide_synthetic/merrha_godena_dnat_tigrinya.txt

Output:
  data/cleaned/final/tigrinya/TigrayGenocide_synthetic/tigray_genocide_clean.jsonl

Usage:
  python scripts/clean_tigray_genocide_corpus.py [--dry-run]
"""

import io
import sys
import re
import json
import hashlib
import argparse
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).parent.parent
SYNTH_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "TigrayGenocide_synthetic"
INPUT_JSONL   = SYNTH_DIR / "tigray_genocide_training_ready.jsonl"
NATIVE_TXT    = SYNTH_DIR / "merrha_godena_dnat_tigrinya.txt"
OUTPUT_JSONL  = SYNTH_DIR / "tigray_genocide_clean.jsonl"
REJECTED_JSONL = SYNTH_DIR / "tigray_genocide_rejected.jsonl"

MIN_ETHIOPIC_RATIO = 0.35   # fraction of non-space chars that must be Ethiopic
MIN_TEXT_LENGTH    = 20      # minimum characters after stripping
OCR_TOKEN_LENGTH   = 20      # lowercase-only token longer than this → OCR noise
UPPERCASE_RUN      = 15      # consecutive uppercase Latin chars → OCR garbage

ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟ⶀ-⷟꬀-꬯]")


# ── Quality tests ─────────────────────────────────────────────────────────────

def ethiopic_ratio(text: str) -> float:
    non_space = re.sub(r"\s", "", text)
    if not non_space:
        return 0.0
    return len(ETHIOPIC_RE.findall(non_space)) / len(non_space)


def has_ocr_token(text: str) -> bool:
    """Return True if text contains a token that looks like OCR random noise.

    OCR noise from scanned PDFs produces strings like 'csceeeesceesessscse...'
    — long runs of only lowercase letters with no vowel/consonant pattern. We
    flag any whitespace-delimited token that is entirely lowercase [a-z] and
    longer than OCR_TOKEN_LENGTH.  Real English words are almost always shorter
    than 20 characters; the noise tokens are typically 30–100+ chars.
    """
    for token in text.split():
        if len(token) > OCR_TOKEN_LENGTH and re.fullmatch(r"[a-z]+", token):
            return True
    return False


def has_uppercase_noise(text: str) -> bool:
    """Return True if text contains a run of UPPERCASE_RUN+ consecutive uppercase Latin chars."""
    return bool(re.search(rf"[A-Z]{{{UPPERCASE_RUN},}}", text))


def text_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def normalize_text(text: str) -> str:
    """Collapse internal whitespace runs; strip."""
    return re.sub(r"\s+", " ", text).strip()


# ── JSONL processing ──────────────────────────────────────────────────────────

def process_jsonl(dry_run: bool):
    stats = dict(
        total=0,
        rej_ocr_src=0,
        rej_low_ethiopic=0,
        rej_latin_noise=0,
        rej_uppercase=0,
        rej_too_short=0,
        rej_duplicate=0,
        accepted=0,
    )
    seen = set()
    accepted_records = []
    rejected_records = []

    with open(INPUT_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["total"] += 1
            rec = json.loads(line)
            text = rec.get("text", "")
            eng  = rec.get("english_original", "")
            src  = rec.get("source", "")

            reject_reason = None

            if has_ocr_token(eng):
                stats["rej_ocr_src"] += 1
                reject_reason = "ocr_garbage_source"

            elif ethiopic_ratio(text) < MIN_ETHIOPIC_RATIO:
                stats["rej_low_ethiopic"] += 1
                reject_reason = f"low_ethiopic_ratio({ethiopic_ratio(text):.2f})"

            elif has_ocr_token(text):
                stats["rej_latin_noise"] += 1
                reject_reason = "latin_ocr_noise_in_text"

            elif has_uppercase_noise(text):
                stats["rej_uppercase"] += 1
                reject_reason = "uppercase_noise_in_text"

            elif len(text.strip()) < MIN_TEXT_LENGTH:
                stats["rej_too_short"] += 1
                reject_reason = "too_short"

            else:
                h = text_hash(text)
                if h in seen:
                    stats["rej_duplicate"] += 1
                    reject_reason = "duplicate"
                else:
                    seen.add(h)

            if reject_reason:
                rejected_records.append({
                    "text": text,
                    "english_original": eng,
                    "source": src,
                    "reject_reason": reject_reason,
                })
            else:
                stats["accepted"] += 1
                accepted_records.append({
                    "text": normalize_text(text),
                    "source": src,
                })

    return accepted_records, rejected_records, stats, seen


# ── Native Tigrinya text ──────────────────────────────────────────────────────

NATIVE_CHUNK_TARGET = 400   # target chars per chunk (break at line boundary)
NATIVE_CHUNK_MAX    = 700   # hard max chars per chunk before forced break


def chunk_native_lines(content: str) -> list:
    """Group single-newline lines into training-sized chunks.

    The native file has no blank lines (just \\n between lines). We accumulate
    lines until the chunk hits NATIVE_CHUNK_TARGET chars, then emit the chunk
    and start a new one. Short or empty lines (chapter titles, page numbers)
    are skipped if they are the only content in a chunk.
    """
    lines = content.split("\n")
    chunks = []
    current_lines = []
    current_len = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if current_len + len(stripped) > NATIVE_CHUNK_MAX and current_lines:
            chunk_text = " ".join(current_lines)
            chunks.append(chunk_text)
            current_lines = [stripped]
            current_len = len(stripped)
        else:
            current_lines.append(stripped)
            current_len += len(stripped)

            if current_len >= NATIVE_CHUNK_TARGET:
                chunk_text = " ".join(current_lines)
                chunks.append(chunk_text)
                current_lines = []
                current_len = 0

    if current_lines:
        chunks.append(" ".join(current_lines))

    return chunks


def process_native_txt(seen: set):
    if not NATIVE_TXT.exists():
        print(f"[WARN] {NATIVE_TXT.name} not found — skipping native text.")
        return [], 0, 0

    content = NATIVE_TXT.read_text(encoding="utf-8")
    chunks = chunk_native_lines(content)

    added   = 0
    skipped = 0
    records = []

    for chunk in chunks:
        text = normalize_text(chunk)

        if len(text) < MIN_TEXT_LENGTH:
            skipped += 1
            continue
        if ethiopic_ratio(text) < MIN_ETHIOPIC_RATIO:
            skipped += 1
            continue

        h = text_hash(text)
        if h in seen:
            skipped += 1
            continue
        seen.add(h)

        records.append({
            "text": text,
            "source": "native:tigrinya:merrha_godena_dnat",
        })
        added += 1

    return records, added, skipped


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Clean Tigray Genocide NLLB translations for training"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats but do not write output files",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Tigray Genocide Corpus Cleaner (Script 40)")
    print("=" * 60)
    print(f"  Input JSONL  : {INPUT_JSONL.name}")
    print(f"  Native TXT   : {NATIVE_TXT.name}")
    print(f"  Output JSONL : {OUTPUT_JSONL.name}")
    print(f"  Dry run      : {args.dry_run}")
    print()

    if not INPUT_JSONL.exists():
        print(f"[ERROR] {INPUT_JSONL} not found.")
        print("  Run script 39 first: python scripts\\translate_tigray_genocide_reports.py")
        sys.exit(1)

    # ── Process translations ───────────────────────────────────────────────
    accepted, rejected, stats, seen = process_jsonl(args.dry_run)

    total_rej = sum(v for k, v in stats.items() if k.startswith("rej_"))

    print("NLLB Translation Filtering")
    print(f"  Total input                  : {stats['total']:>7,}")
    print(f"  Rejected — OCR garbage src   : {stats['rej_ocr_src']:>7,}  (english_original was OCR noise)")
    print(f"  Rejected — low Ethiopic      : {stats['rej_low_ethiopic']:>7,}  (<{MIN_ETHIOPIC_RATIO:.0%} Ethiopic in text)")
    print(f"  Rejected — Latin noise text  : {stats['rej_latin_noise']:>7,}  (OCR noise token in Tigrinya output)")
    print(f"  Rejected — UPPERCASE noise   : {stats['rej_uppercase']:>7,}  ({UPPERCASE_RUN}+ consecutive UPPERCASE chars)")
    print(f"  Rejected — too short         : {stats['rej_too_short']:>7,}  (<{MIN_TEXT_LENGTH} chars)")
    print(f"  Rejected — duplicate         : {stats['rej_duplicate']:>7,}")
    print(f"  ─────────────────────────────────")
    print(f"  Total rejected               : {total_rej:>7,}  ({total_rej/stats['total']:.1%} of input)")
    print(f"  Accepted from translations   : {stats['accepted']:>7,}")
    print()

    # ── Process native Tigrinya ────────────────────────────────────────────
    native_records, native_added, native_skipped = process_native_txt(seen)
    print(f"Native Tigrinya Text ({NATIVE_TXT.name})")
    print(f"  Paragraphs accepted  : {native_added:>6,}")
    print(f"  Paragraphs skipped   : {native_skipped:>6,}  (too short / low Ethiopic / duplicate)")
    print()

    all_records = accepted + native_records
    print(f"Final corpus: {len(all_records):,} records  "
          f"({stats['accepted']:,} translations + {native_added:,} native)")
    print()

    if args.dry_run:
        print("[DRY RUN] No files written.")
        return

    # ── Write outputs ──────────────────────────────────────────────────────
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Written: {OUTPUT_JSONL.name}")

    with open(REJECTED_JSONL, "w", encoding="utf-8") as f:
        for rec in rejected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Written: {REJECTED_JSONL.name}  ({len(rejected):,} rejected records for inspection)")
    print()
    print("Done.")


if __name__ == "__main__":
    main()
