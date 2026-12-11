"""
Validates all PDFs in data/raw/books/ and categorizes them as:
  OK_TEXT     — readable, has extractable text (good for PyMuPDF or Google Docs)
  OK_SCANNED  — readable but image-only pages (needs OCR / Google Docs)
  CORRUPTED   — file is damaged, cannot be opened
  PROTECTED   — password-protected, cannot be read
  EMPTY       — opens fine but has zero pages or zero content
  TOO_SMALL   — file is suspiciously tiny (likely incomplete download, < 5 KB)

Output: logs/pdf_validation_report.json  +  logs/pdf_validation_summary.txt
Run time: ~5-10 minutes for 4,000 PDFs.
"""

import json
import sys
import io
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

try:
    import fitz  # PyMuPDF
except ImportError:
    print("[ERROR] PyMuPDF not installed. Run: pip install pymupdf")
    sys.exit(1)

BOOKS_DIR = Path("data/raw/books")
REPORT_JSON = Path("logs/pdf_validation_report.json")
REPORT_TXT  = Path("logs/pdf_validation_summary.txt")

MIN_SIZE_BYTES = 5 * 1024        # 5 KB minimum — smaller = likely broken download
MIN_TEXT_CHARS = 20              # pages with fewer chars than this = image page


def classify_pdf(path: Path) -> tuple[str, str]:
    """
    Returns (status, detail) where status is one of:
    OK_TEXT, OK_SCANNED, CORRUPTED, PROTECTED, EMPTY, TOO_SMALL
    """
    # Check file size first
    try:
        size = path.stat().st_size
    except Exception as e:
        return "CORRUPTED", f"Cannot stat file: {e}"

    if size < MIN_SIZE_BYTES:
        return "TOO_SMALL", f"{size} bytes (likely incomplete download)"

    # Try to open with PyMuPDF
    try:
        doc = fitz.open(str(path))
    except Exception as e:
        err = str(e).lower()
        if "password" in err or "encrypted" in err:
            return "PROTECTED", "Password-protected"
        return "CORRUPTED", str(e)[:120]

    try:
        if doc.is_encrypted:
            doc.close()
            return "PROTECTED", "Encrypted PDF"

        page_count = len(doc)
        if page_count == 0:
            doc.close()
            return "EMPTY", "Zero pages"

        # Sample up to 5 pages to check for text vs image
        sample_pages = min(5, page_count)
        text_chars = 0
        image_pages = 0

        for i in range(sample_pages):
            try:
                page = doc[i]
                text = page.get_text("text")
                chars = len(text.strip())
                text_chars += chars
                if chars < MIN_TEXT_CHARS:
                    image_pages += 1
            except Exception:
                image_pages += 1

        doc.close()

        if text_chars == 0 or image_pages == sample_pages:
            return "OK_SCANNED", f"{page_count} pages, image-only (needs OCR)"

        if image_pages > sample_pages // 2:
            return "OK_SCANNED", f"{page_count} pages, mixed text+images"

        return "OK_TEXT", f"{page_count} pages, {text_chars} chars sampled"

    except Exception as e:
        try:
            doc.close()
        except Exception:
            pass
        return "CORRUPTED", str(e)[:120]


def main():
    print("=" * 65)
    print("  PDF Validation Scan — data/raw/books/")
    print("=" * 65)

    all_pdfs = [
        f for f in BOOKS_DIR.rglob("*")
        if f.is_file()
        and f.suffix.lower() == ".pdf"
        and not f.name.startswith(".")
        and "_duplicates_backup" not in f.parts
    ]

    total = len(all_pdfs)
    print(f"\nFound {total} PDFs. Validating...\n")

    results: list[dict] = []
    counts: dict[str, int] = {
        "OK_TEXT": 0, "OK_SCANNED": 0,
        "CORRUPTED": 0, "PROTECTED": 0,
        "EMPTY": 0, "TOO_SMALL": 0
    }

    start = time.time()

    for i, pdf in enumerate(all_pdfs):
        if (i + 1) % 500 == 0 or i == 0 or i + 1 == total:
            elapsed = time.time() - start
            pct = (i + 1) / total * 100
            eta = (elapsed / (i + 1)) * (total - i - 1) if i > 0 else 0
            print(f"  [{i+1:5d}/{total}]  {pct:5.1f}%  elapsed {elapsed/60:.1f}m  eta {eta/60:.1f}m")

        status, detail = classify_pdf(pdf)
        counts[status] = counts.get(status, 0) + 1

        results.append({
            "file": str(pdf.relative_to(BOOKS_DIR)),
            "folder": pdf.relative_to(BOOKS_DIR).parts[0],
            "status": status,
            "detail": detail,
            "size_kb": round(pdf.stat().st_size / 1024, 1) if pdf.exists() else 0
        })

    elapsed_total = time.time() - start

    # Save JSON report
    report = {
        "summary": counts,
        "total": total,
        "scan_time_minutes": round(elapsed_total / 60, 1),
        "files": results
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Save human-readable summary of problem files
    problem_statuses = {"CORRUPTED", "PROTECTED", "EMPTY", "TOO_SMALL"}
    lines = []
    lines.append("PDF VALIDATION REPORT")
    lines.append("=" * 65)
    for status, count in counts.items():
        lines.append(f"  {status:<15} {count:5d}")
    lines.append(f"  {'TOTAL':<15} {total:5d}")
    lines.append("=" * 65)
    lines.append("\nPROBLEM FILES (cannot be converted):")
    lines.append("-" * 65)

    for r in results:
        if r["status"] in problem_statuses:
            lines.append(f"[{r['status']}]  {r['file']}")
            lines.append(f"         {r['detail']}")

    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Print summary
    print(f"\n{'='*65}")
    print(f"  VALIDATION COMPLETE ({elapsed_total/60:.1f} minutes)")
    print(f"{'='*65}")
    print(f"  OK_TEXT     (extractable text)  : {counts['OK_TEXT']:5d}  ← PyMuPDF works")
    print(f"  OK_SCANNED  (image pages, OCR)  : {counts['OK_SCANNED']:5d}  ← Google Docs / Tesseract")
    print(f"  CORRUPTED   (damaged files)     : {counts['CORRUPTED']:5d}  ← skip these")
    print(f"  PROTECTED   (password-locked)   : {counts['PROTECTED']:5d}  ← skip these")
    print(f"  EMPTY       (no content)        : {counts['EMPTY']:5d}  ← skip these")
    print(f"  TOO_SMALL   (incomplete DL)     : {counts['TOO_SMALL']:5d}  ← skip these")
    print(f"{'='*65}")
    print(f"  Full report : {REPORT_JSON}")
    print(f"  Problem list: {REPORT_TXT}")
    print(f"\n  PDFs ready for conversion: {counts['OK_TEXT'] + counts['OK_SCANNED']:,}")
    print(f"  PDFs to skip (broken)    : {counts['CORRUPTED'] + counts['PROTECTED'] + counts['EMPTY'] + counts['TOO_SMALL']:,}")


if __name__ == "__main__":
    main()
