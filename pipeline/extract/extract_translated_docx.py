"""
Extract, Clean, and Convert Translated Tigrigna Word Documents
==================================================================
Reads EVERY paragraph of EVERY .docx file in data/Tigrigna_Translated/,
applies careful quality checks, cleans Unicode, and saves as .txt files.

This does a complete, thorough pass over all 36 documents:
  1. Extract all paragraph text from each .docx (via python-docx)
  2. Apply NFC Unicode normalization (same discipline as our other Ge'ez text)
  3. Check Ethiopic content ratio per document (flag anything that looks
     like translation failed or produced mostly-English/empty output)
  4. Remove OCR/translation artifacts (repeated chars, stray symbols)
  5. Save clean .txt files + a detailed per-file quality report

Requirements: pip install python-docx

Run:
    python scripts/extract_translated_docx.py
"""

import os
import re
import unicodedata
import json

try:
    from docx import Document
except ImportError:
    print("ERROR: python-docx not installed. Run: pip install python-docx")
    exit(1)

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "Tigrigna_Translated")
OUTPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated")
REPORT_FILE = os.path.join(OUTPUT_DIR, "_extraction_report.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def clean_ethiopic_text(text):
    """Same discipline as our other Ge'ez script cleaning."""
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad]', '', text)
    text = re.sub(r'፡+', '፡', text)
    text = re.sub(r'።+', '።', text)
    text = re.sub(r'፣+', '፣', text)
    text = re.sub(r'([ሀ-ፚ])\1{4,}', r'\1', text)  # collapse 5+ repeated chars
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def analyze_text(text):
    """Compute quality metrics for a document's extracted text."""
    total_chars = len(text.replace(' ', '').replace('\n', ''))
    ethiopic_chars = len(re.findall(r'[\u1200-\u137F]', text))
    latin_chars = len(re.findall(r'[a-zA-Z]', text))
    replacement_chars = text.count('\ufffd')

    ethiopic_ratio = (ethiopic_chars / total_chars) if total_chars else 0
    latin_ratio = (latin_chars / total_chars) if total_chars else 0

    return {
        "total_chars": total_chars,
        "ethiopic_chars": ethiopic_chars,
        "ethiopic_ratio": round(ethiopic_ratio, 3),
        "latin_chars": latin_chars,
        "latin_ratio": round(latin_ratio, 3),
        "replacement_chars": replacement_chars,
    }


def extract_docx_full_text(filepath):
    """Read EVERY paragraph, EVERY table cell, from a .docx file."""
    doc = Document(filepath)
    parts = []

    # All body paragraphs, in order
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    # All table content too (some translated reports may use tables)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)

    return "\n\n".join(parts)


def main():
    print("=" * 70)
    print("EXTRACTING & CLEANING TRANSLATED TIGRIGNA DOCUMENTS")
    print("=" * 70)

    all_files = [f for f in os.listdir(INPUT_DIR)
                 if f.endswith(".docx") and not f.startswith("~$")]

    print(f"\nFound {len(all_files)} documents to process "
          f"(excluded Word lock/temp files)\n")

    report = []

    for i, filename in enumerate(sorted(all_files), 1):
        filepath = os.path.join(INPUT_DIR, filename)
        print(f"[{i}/{len(all_files)}] {filename}")

        try:
            raw_text = extract_docx_full_text(filepath)
            cleaned_text = clean_ethiopic_text(raw_text)
            metrics = analyze_text(cleaned_text)

            # Flag documents that look problematic
            flags = []
            if metrics["total_chars"] < 200:
                flags.append("VERY_SHORT")
            if metrics["ethiopic_ratio"] < 0.5:
                flags.append("LOW_ETHIOPIC_RATIO")
            if metrics["replacement_chars"] > 10:
                flags.append("HAS_CORRUPTION")

            # Save cleaned text
            out_name = os.path.splitext(filename)[0] + ".txt"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(cleaned_text)

            entry = {
                "source_file": filename,
                "output_file": out_name,
                "status": "ok",
                "flags": flags,
                **metrics,
            }
            report.append(entry)

            flag_str = f" [FLAGS: {', '.join(flags)}]" if flags else ""
            print(f"    -> {metrics['total_chars']:,} chars, "
                  f"{metrics['ethiopic_ratio']*100:.1f}% Ethiopic{flag_str}")

        except Exception as e:
            print(f"    ERROR: {e}")
            report.append({
                "source_file": filename,
                "status": "error",
                "error": str(e),
            })

    # Save detailed report
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Summary
    ok_count = sum(1 for r in report if r["status"] == "ok")
    error_count = sum(1 for r in report if r["status"] == "error")
    flagged = [r for r in report if r.get("flags")]
    total_chars = sum(r.get("total_chars", 0) for r in report if r["status"] == "ok")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Processed successfully: {ok_count}/{len(all_files)}")
    print(f"  Errors: {error_count}")
    print(f"  Flagged for review: {len(flagged)}")
    print(f"  Total Tigrigna characters extracted: {total_chars:,}")
    print(f"\n  Clean .txt files saved to: {OUTPUT_DIR}")
    print(f"  Full report saved to: {REPORT_FILE}")

    if flagged:
        print(f"\n  --- Files flagged for review ---")
        for r in flagged:
            print(f"    {r['source_file']}: {', '.join(r['flags'])} "
                  f"({r.get('total_chars', 0):,} chars, "
                  f"{r.get('ethiopic_ratio', 0)*100:.1f}% Ethiopic)")


if __name__ == "__main__":
    main()
