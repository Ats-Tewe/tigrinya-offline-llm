"""
`split_for_manual_cleaning`: Split Tigrinya TXT Files Into LLM-Sized Chunks
==========================================================
Splits files from AI_Corpus_Editor/INPUT/ into small chunks that can be
pasted directly into any LLM (no file upload needed — avoids truncation).

Each chunk file is self-contained: it includes the cleaning prompt at the
top so the user just copies the whole file and pastes it into the LLM.

Output: AI_Corpus_Editor/CHUNKS/{filename_stem}/
  chunk_001_of_008.txt   ← paste this into LLM
  chunk_002_of_008.txt
  ...

After the LLM returns cleaned text, save it as:
  chunk_001_of_008_DONE.txt  (same folder)

Then run script 42 to merge all DONE files into OUTPUT/.

Usage:
  python scripts/split_for_manual_cleaning.py              # all INPUT files
  python scripts/split_for_manual_cleaning.py --file "Cleaned_foo.txt"
  python scripts/split_for_manual_cleaning.py --chars 4000
"""

import re
import sys
import argparse
from pathlib import Path

ROOT       = Path(__file__).parent.parent
INPUT_DIR  = ROOT / "AI_Corpus_Editor" / "INPUT"
CHUNKS_DIR = ROOT / "AI_Corpus_Editor" / "CHUNKS"

TARGET_CHARS = 4000   # target characters per chunk
MAX_CHARS    = 6000   # hard max — forces a break even mid-paragraph


PROMPT_TEMPLATE = """\
══════════════════════════════════════════════════════════════════
 {chunk_label}
 FILE  : {filename}
 SAVE  : After the LLM responds, save its output as:
         {done_name}   (in the same folder as this file)
══════════════════════════════════════════════════════════════════

You are cleaning Tigrinya text for an LLM training corpus.
{chunk_context}
────────────────────────────────────────────────────────────────
PASS 1 — OCR GARBAGE REMOVAL (always apply)
────────────────────────────────────────────────────────────────
REMOVE completely:
  • Lines starting with "# Source:" — pipeline metadata, not content
  • Page headers / page footers (book or series title repeating between pages)
  • Standalone page numbers ("፩", "ገፅ 5", "12" alone on a line)
  • Isolated garbage lines: lines containing ONLY symbols, digits, or random
    Latin characters with no readable Tigrinya word — e.g. "ፍ6ቧዉ ርፎ ዝሃ ሮርጃዉ ፲"
  • Long sequences of pure random lowercase Latin (e.g. "csceeeesceesesssc...")

FIX (only when you are confident):
  ✓ Broken words: "ወ ልደ" → "ወልደ"
  ✓ Merged words: "ናብቲዓዲ" → "ናብቲ ዓዲ"
  ✓ Repeated spaces → single space
  ✓ Line broken mid-sentence → join the line
  ✓ Isolated replacement characters (□, ▪) → remove

DO NOT:
  ✗ Rewrite, paraphrase, or improve the text
  ✗ Remove intentional repetition — religious texts, poetry, and songs
    repeat lines on purpose; only remove OCR double-scanned duplicates
  ✗ Change Tigrinya vocabulary
  ✗ Fix anything you are not certain about — leave it unchanged

────────────────────────────────────────────────────────────────
PASS 2 — LANGUAGE FILTER (always apply)
────────────────────────────────────────────────────────────────
REMOVE entire paragraphs primarily written in Amharic, English, or Arabic.

KEEP:
  • All Tigrinya text (even if it contains loan words or mixed script numbers)
  • Proper names, place names, organization names
  • Numbers, dates, legal codes embedded in Tigrinya sentences
  • Biblical or Quranic references used in a Tigrinya context
  • Short foreign-language quotes embedded WITHIN a Tigrinya paragraph
    → keep the whole paragraph, including the quote

ALSO REMOVE:
  • Lines containing ONLY repeated symbols: ####, %%%%,$$$$, @@@@
  • Lines of only dashes or underscores used as visual dividers
  • Lines of only repeated punctuation with no meaningful text

DO NOT translate, summarize, explain, or add any comment about removed text.

────────────────────────────────────────────────────────────────
OUTPUT RULES — READ CAREFULLY
────────────────────────────────────────────────────────────────
• Output ONLY the cleaned Tigrinya text.
• No markdown. No bold. No bullet points. No headers.
• No explanations, comments, or labels of any kind.
• No code blocks (no triple backticks).
• Preserve blank lines that separate paragraphs.
• Preserve headings, verse numbers, chapter numbers exactly as they appear.
• If you are uncertain about any correction, leave the original unchanged.

══════════════════ TEXT TO CLEAN BEGINS BELOW ══════════════════

{text_content}"""


def detect_separator(text: str) -> str:
    """Return the paragraph separator used in this file."""
    if "\n\n" in text:
        return "\n\n"
    return "\n"


def split_text(text: str, target: int, max_size: int) -> list:
    """Split text into chunks respecting paragraph boundaries."""
    sep = detect_separator(text)
    units = [u for u in text.split(sep) if u.strip()]

    chunks = []
    current_units = []
    current_len = 0

    for unit in units:
        unit_len = len(unit)

        # If a single unit exceeds max_size, split it on sentence boundaries
        if unit_len > max_size:
            # Flush anything we've accumulated first
            if current_units:
                chunks.append(sep.join(current_units))
                current_units = []
                current_len = 0
            # Break the giant unit on sentence-ending punctuation
            sentences = re.split(r"(?<=[።፡?!])\s+", unit)
            sub_units = []
            sub_len = 0
            for s in sentences:
                if sub_len + len(s) > max_size and sub_units:
                    chunks.append(" ".join(sub_units))
                    sub_units = [s]
                    sub_len = len(s)
                else:
                    sub_units.append(s)
                    sub_len += len(s)
                    if sub_len >= target:
                        chunks.append(" ".join(sub_units))
                        sub_units = []
                        sub_len = 0
            if sub_units:
                current_units = sub_units
                current_len = sub_len
            continue

        # Force flush if adding this unit would exceed max_size
        if current_len + unit_len > max_size and current_units:
            chunks.append(sep.join(current_units))
            current_units = []
            current_len = 0

        current_units.append(unit)
        current_len += unit_len

        # Flush when we've hit the target
        if current_len >= target:
            chunks.append(sep.join(current_units))
            current_units = []
            current_len = 0

    if current_units:
        chunks.append(sep.join(current_units))

    return chunks


def process_file(txt_path: Path, target: int, max_size: int, overwrite: bool = False):
    """Split one file and write self-contained chunk files."""
    text = txt_path.read_text(encoding="utf-8")
    chunks = split_text(text, target, max_size)
    total = len(chunks)

    out_dir = CHUNKS_DIR / txt_path.stem
    if out_dir.exists() and not overwrite:
        existing = list(out_dir.glob("chunk_*_of_*.txt"))
        if existing:
            print(f"  [SKIP] {txt_path.name} — already split ({len(existing)} chunks). "
                  "Use --overwrite to re-split.")
            return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    for i, chunk_text in enumerate(chunks, start=1):
        chunk_num  = f"{i:03d}"
        total_str  = f"{total:03d}"
        chunk_label = f"CHUNK {i} of {total}"
        chunk_file  = f"chunk_{chunk_num}_of_{total_str}.txt"
        done_file   = f"chunk_{chunk_num}_of_{total_str}_DONE.txt"

        if i == 1 and total == 1:
            chunk_context = "(This is the complete file — single chunk.)\n"
        elif i == 1:
            chunk_context = (
                f"(This chunk may end mid-sentence. That is normal — "
                f"there are {total} chunks total.)\n"
            )
        elif i == total:
            chunk_context = (
                "(This is the LAST chunk. It may begin mid-sentence. That is normal.)\n"
            )
        else:
            chunk_context = (
                f"(This is chunk {i} of {total}. It may begin or end "
                "mid-sentence. That is normal.)\n"
            )

        content = PROMPT_TEMPLATE.format(
            chunk_label=chunk_label,
            filename=txt_path.name,
            done_name=done_file,
            chunk_context=chunk_context,
            text_content=chunk_text,
        )

        (out_dir / chunk_file).write_text(content, encoding="utf-8")

    print(f"  {txt_path.name}")
    print(f"    → {total} chunk(s) in: CHUNKS/{out_dir.name}/")
    print(f"    → {len(text):,} chars split into chunks of ~{target:,} chars each")
    return total


def main():
    parser = argparse.ArgumentParser(
        description="Split Tigrinya TXT files into LLM-sized chunks"
    )
    parser.add_argument(
        "--file", metavar="FILENAME",
        help="Process only this filename (from INPUT/). Omit to process all."
    )
    parser.add_argument(
        "--chars", type=int, default=TARGET_CHARS,
        help=f"Target characters per chunk (default: {TARGET_CHARS})"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-split files that were already split"
    )
    args = parser.parse_args()

    max_size = max(args.chars + 2000, int(args.chars * 1.5))

    if args.file:
        path = INPUT_DIR / args.file
        if not path.exists():
            print(f"[ERROR] File not found: {path}")
            sys.exit(1)
        files = [path]
    else:
        files = sorted(INPUT_DIR.glob("*.txt"))
        if not files:
            print(f"[ERROR] No .txt files found in {INPUT_DIR}")
            sys.exit(1)

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nSplitting {len(files)} file(s) — target {args.chars:,} chars/chunk")
    print("=" * 60)

    total_chunks = 0
    for f in files:
        total_chunks += process_file(f, args.chars, max_size, args.overwrite)

    print("=" * 60)
    print(f"Total chunks created: {total_chunks}")
    print(f"Chunks folder: {CHUNKS_DIR}")
    print()
    print("NEXT STEPS:")
    print("  1. Open CHUNKS/<filename>/ and process each chunk_*_of_*.txt")
    print("  2. Copy the whole file content, paste into your LLM")
    print("  3. Save the LLM output as chunk_*_of_*_DONE.txt (same folder)")
    print("  4. When all chunks are DONE, run:")
    print("       python scripts/merge_cleaned_chunks.py")


if __name__ == "__main__":
    main()
