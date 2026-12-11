"""
Clean New_Hadas_Eritrea raw OCR txt files and append to the existing
haddas_ertra_ocr_training_ready.jsonl.

Boilerplate removed:
  - Issue header line  (መበል N ዓመት ቁ.N ...)
  - Running page headers (ሓዳስ ኤርትራ ... ቁ.N ... ገጽ N)
  - Page navigation lines (ገጽ 2 ገጽ 3 ...)
  - Article teaser lines  (title ... title ...)
  - Slogans (ዓወት ንሓፋሽ, ዘልኣለማዊ ክብርን)
  - Standalone "ሓዳስ ኤርትራ" label lines

Cleaning pipeline per file:
  1. Strip boilerplate lines
  2. Group remaining lines into blank-line-separated blocks
  3. Chunk each block at Ge'ez sentence boundaries (150-500 chars)
  4. Filter by Ethiopic density >= 50%
  5. Deduplicate by MD5 against existing JSONL + within batch

Output schema matches existing JSONL:
  {"text": ..., "source": "shabait_haddas_ertra_ocr:<filename>",
   "date": "YYYY-MM-DD", "quality_caveat": "ocr_extracted_paragraph_order_not_guaranteed"}
"""

import re
import json
import hashlib
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent
INPUT_DIR  = ROOT / "data" / "raw" / "websites" / "New_Hadas_Eritrea"
JSONL_PATH = (
    ROOT / "data" / "cleaned" / "final" / "tigrinya"
    / "Haddas_Ertra_OCR" / "haddas_ertra_ocr_training_ready.jsonl"
)

SOURCE_PREFIX  = "shabait_haddas_ertra_ocr"
QUALITY_CAVEAT = "ocr_extracted_paragraph_order_not_guaranteed"
CHUNK_MIN = 150
CHUNK_MAX = 500

ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟]")

# ── Boilerplate patterns ────────────────────────────────────────────────────
HEADER_RE      = re.compile(r"^\s*መበል\s+\d+\s+ዓመት")
RUNNING_HDR_RE = re.compile(r"ሓዳስ\s+ኤርትራ.*?ቁ\.\s*\d+")
PAGE_NAV_RE    = re.compile(r"^(?:\s*ገጽ\s+\d+\s*)+$")
TEASER_RE      = re.compile(r"(?:\.{3}|…){2,}")
SLOGAN_RE      = re.compile(r"ዓወት\s+ንሓፋሽ|ዘልኣለማዊ\s+ክብርን\s+ዝኽርን")


def is_boilerplate(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if s == "ሓዳስ ኤርትራ":
        return True
    return bool(
        HEADER_RE.match(s)
        or RUNNING_HDR_RE.search(s)
        or PAGE_NAV_RE.match(s)
        or TEASER_RE.search(s)
        or SLOGAN_RE.search(s)
    )


def is_mostly_ethiopic(text: str, min_ratio: float = 0.50) -> bool:
    eth = len(ETHIOPIC_RE.findall(text))
    non_space = len(re.sub(r"\s", "", text))
    return non_space > 0 and (eth / non_space) >= min_ratio


def content_hash(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()


def chunk_block(text: str) -> list[str]:
    """Split a joined block at Ge'ez sentence boundaries into 150-500 char chunks."""
    parts = re.split(r"(?<=[።!?፧])\s*", text)
    chunks, buf = [], ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        trial = (buf + " " + p).strip() if buf else p
        if len(trial) > CHUNK_MAX and buf:
            if len(buf) >= CHUNK_MIN:
                chunks.append(buf)
            buf = p
        else:
            buf = trial
    if len(buf) >= CHUNK_MIN:
        chunks.append(buf)
    return chunks


def parse_date(stem: str) -> str:
    """haddas_eritra_22082025 → '2025-08-22'"""
    m = re.search(r"_(\d{2})(\d{2})(\d{4})$", stem)
    if m:
        d, mo, y = m.groups()
        return f"{y}-{mo}-{d}"
    return ""


def process_file(txt_path: Path, seen: set, writer) -> dict:
    stats = {"written": 0, "deduped": 0, "filtered": 0}

    date_str = parse_date(txt_path.stem)
    source   = f"{SOURCE_PREFIX}:{txt_path.name}"

    try:
        raw = txt_path.read_text(encoding="utf-8")
    except Exception as e:
        print(f"  [WARN] Cannot read {txt_path.name}: {e}")
        return stats

    # 1. Group lines into blank-separated blocks, skipping boilerplate lines
    blocks: list[str] = []
    current: list[str] = []
    for line in raw.splitlines():
        if is_boilerplate(line):
            if current:
                blocks.append(" ".join(current))
                current = []
        elif line.strip():
            current.append(line.strip())
        else:
            if current:
                blocks.append(" ".join(current))
                current = []
    if current:
        blocks.append(" ".join(current))

    # 2. Chunk, filter, dedup, write
    for block in blocks:
        block = re.sub(r"\s+", " ", block).strip()
        if not is_mostly_ethiopic(block):
            stats["filtered"] += 1
            continue

        for chunk in chunk_block(block):
            chunk = re.sub(r"\s+", " ", chunk).strip()
            if len(chunk) < CHUNK_MIN:
                stats["filtered"] += 1
                continue
            if not is_mostly_ethiopic(chunk):
                stats["filtered"] += 1
                continue

            h = content_hash(chunk)
            if h in seen:
                stats["deduped"] += 1
                continue
            seen.add(h)

            writer.write(json.dumps(
                {"text": chunk, "source": source,
                 "date": date_str, "quality_caveat": QUALITY_CAVEAT},
                ensure_ascii=False
            ) + "\n")
            stats["written"] += 1

    return stats


def load_existing_hashes() -> set:
    seen = set()
    if not JSONL_PATH.exists():
        return seen
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    seen.add(content_hash(json.loads(line)["text"]))
                except Exception:
                    pass
    return seen


def main():
    parser = argparse.ArgumentParser(
        description="Clean and append New_Hadas_Eritrea txt files to training JSONL"
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Report stats without writing")
    args = parser.parse_args()

    txt_files = sorted(INPUT_DIR.glob("*.txt"))
    if not txt_files:
        print(f"[ERROR] No .txt files in {INPUT_DIR}")
        return
    print(f"Found {len(txt_files)} new txt files")

    print(f"Loading existing hashes from {JSONL_PATH.name} ...")
    seen = load_existing_hashes()
    print(f"  {len(seen):,} unique hashes loaded")

    if args.dry_run:
        print("\n[DRY RUN — no writes]\n")
        grand_total = 0
        for tf in txt_files:
            tmp = set(seen)
            class _Null:
                def write(self, _): pass
            s = process_file(tf, tmp, _Null())
            grand_total += s["written"]
            print(f"  {tf.name}: +{s['written']:4d} | {s['deduped']:4d} deduped | {s['filtered']:4d} filtered")
        print(f"\nWould append {grand_total:,} new records")
        return

    total_written = 0
    with open(JSONL_PATH, "a", encoding="utf-8") as out:
        for tf in txt_files:
            s = process_file(tf, seen, out)
            total_written += s["written"]
            print(f"  {tf.name}: +{s['written']:4d} | {s['deduped']:4d} deduped | {s['filtered']:4d} filtered")

    print(f"\nAppended {total_written:,} new records to {JSONL_PATH}")

    # Final record count
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        total = sum(1 for ln in f if ln.strip())
    print(f"Total records in JSONL now: {total:,}")


if __name__ == "__main__":
    main()
