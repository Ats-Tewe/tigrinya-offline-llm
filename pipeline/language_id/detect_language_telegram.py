"""
Detects the language (Amharic vs Tigrinya) of PDFs in 03_Telegram_Mixed/
and moves them to the correct folder.

Method 1 — OK_TEXT PDFs: extract text sample → langdetect → am or ti
Method 2 — OK_SCANNED PDFs: filename keyword heuristics

Confidence thresholds:
  >= 0.80  → move to 01_Amharic/Various/ or 02_Tigrinya/Various/
  <  0.80  → stay in 03_Telegram_Mixed/ (manual review)

Output: logs/language_detection_report.json
Run with DRY_RUN = True first to preview, then set to False to move files.
"""

import json
import shutil
import sys
import io
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

try:
    import fitz
except ImportError:
    print("[ERROR] PyMuPDF not installed. Run: pip install pymupdf"); sys.exit(1)

try:
    from langdetect import detect_langs, LangDetectException
except ImportError:
    print("[ERROR] langdetect not installed. Run: pip install langdetect"); sys.exit(1)

BOOKS_DIR      = Path("data/raw/books")
TELEGRAM_DIR   = BOOKS_DIR / "03_Telegram_Mixed"
AMHARIC_DIR    = BOOKS_DIR / "01_Amharic" / "Various"
TIGRINYA_DIR   = BOOKS_DIR / "02_Tigrinya" / "Various"
VALIDATION_RPT = Path("logs/pdf_validation_report.json")
OUTPUT_REPORT  = Path("logs/language_detection_report.json")

CONFIDENCE_THRESHOLD = 0.80   # below this → keep in Mixed
TEXT_SAMPLE_CHARS    = 3000   # chars to sample from each PDF for detection

# ─── SET TO False TO ACTUALLY MOVE FILES ────────────────────────────────────
DRY_RUN = False
# ────────────────────────────────────────────────────────────────────────────

# ── Tigrinya filename keyword indicators ─────────────────────────────────────
# These are words/patterns that appear almost exclusively in Tigrinya filenames
TIGRINYA_FILENAME_KEYWORDS = [
    "ትግርኛ", "ትግር", "ትግ",           # "Tigrinya" in Ge'ez
    "ዛንታ", "ዕላል", "ሕወሓት",          # common Tigrinya narrative/political words
    "ኤርትራ", "ኤርትራዊ",               # Eritrea (Tigrinya context)
    "ብሕቲ", "ብቑዕ", "ብዛዕባ",          # Tigrinya prepositions/phrases
    "ምኹሕ", "ምቁር", "ምዕቡል",         # Tigrinya adjective patterns
    "ዘርኣ", "ወዲ", "ጓል",              # Tigrinya family terms
    "ሃቡ", "ሃዎ", "ሃሳብ",              # Tigrinya verb/noun patterns
    "ኣብ ", "ካብ ", "ናብ ",            # Tigrinya prepositions (with space)
    "ኣብ_", "ካብ_", "ናብ_",
    "ብ_", "ን_",                      # Tigrinya short prepositions
    "ክፋል", "ክፍሊ",                   # "part/chapter" — common in both but check context
    "ጸሎት", "ጸዋዒ",                   # Tigrinya prayer/call words
    "ምህርቲ", "ምህሮ",                  # Tigrinya education terms
    "ሕቶ", "መልሲ",                    # Q&A in Tigrinya
    "ወፍሪ", "ዕዮ",                    # work/campaign — Tigrinya common
    "ፈደረሽን", "ፈደራል",               # federation — Eritrean context
]

# Amharic filename keyword indicators
AMHARIC_FILENAME_KEYWORDS = [
    "አማርኛ",                          # "Amharic" explicitly
    "ኢትዮጵያ", "ኢትዮፕያ",              # Ethiopia
    "የ",                              # Amharic genitive prefix
    "አዲስ አበባ", "አዲስ",               # Addis Ababa
    "ትምህርት",                         # education in Amharic
    "ሚኒስቴር",                        # ministry — Amharic government term
    "ብሔር", "ብሄር",                   # ethnicity — Amharic political term
    "ፌደራል", "ፌዴራል",                # federal — Amharic spelling
    "አስተዳደር",                       # administration — Amharic
    "ጠቅላይ", "ጠቅላላ",                 # general/prime — Amharic
    "ህዝባዊ", "ህዝብ",                  # people — common Amharic
    "ሀሳብ", "ሀቀኛ",                   # idea/true — Amharic (ሀ variant)
    "ወልቃይት", "ወሎ", "ጎንደር",          # Amharic region names
    "አብዮት",                          # revolution — Amharic
    "@",                              # Telegram channel tags (mostly Amharic channels)
]


def score_filename(filename: str) -> tuple[str, float]:
    """
    Returns ('am', confidence), ('ti', confidence), or ('unknown', 0.0)
    based on keyword matching in the filename.
    """
    name = filename.lower()
    am_hits = sum(1 for kw in AMHARIC_FILENAME_KEYWORDS if kw in filename)
    ti_hits = sum(1 for kw in TIGRINYA_FILENAME_KEYWORDS if kw in filename)

    total = am_hits + ti_hits
    if total == 0:
        return "unknown", 0.0

    if ti_hits > am_hits:
        conf = ti_hits / total
        return "ti", min(conf + 0.1, 1.0)   # slight boost for explicit match
    elif am_hits > ti_hits:
        conf = am_hits / total
        return "am", min(conf + 0.1, 1.0)
    else:
        return "unknown", 0.4   # tied — uncertain


def detect_from_text(pdf_path: Path) -> tuple[str, float]:
    """Extract text sample from PDF and detect language."""
    try:
        doc = fitz.open(str(pdf_path))
        text = ""
        for i in range(min(8, len(doc))):
            text += doc[i].get_text("text")
            if len(text) >= TEXT_SAMPLE_CHARS:
                break
        doc.close()

        text = text.strip()
        if len(text) < 50:
            return "unknown", 0.0

        results = detect_langs(text[:TEXT_SAMPLE_CHARS])
        for r in results:
            if r.lang in ("am", "ti"):
                return r.lang, round(r.prob, 3)

        # If neither am nor ti detected, return top result
        if results:
            top = results[0]
            return top.lang, round(top.prob, 3)

        return "unknown", 0.0

    except Exception:
        return "unknown", 0.0


def safe_move(src: Path, dst_dir: Path) -> Path:
    """Move src into dst_dir, handling filename conflicts."""
    dst = dst_dir / src.name
    if dst.exists():
        stem, suffix, n = src.stem, src.suffix, 2
        while dst.exists():
            dst = dst_dir / f"{stem}_{n}{suffix}"
            n += 1

    if DRY_RUN:
        return dst

    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return dst


def main():
    mode = "DRY RUN" if DRY_RUN else "LIVE"
    print("=" * 65)
    print(f"  Telegram Language Detection — {mode}")
    print("=" * 65)

    if not VALIDATION_RPT.exists():
        print("[ERROR] Run 13b and 13d scripts first."); return

    with open(VALIDATION_RPT, "r", encoding="utf-8") as f:
        val = json.load(f)

    # Build status map for Telegram files only
    status_map = {
        r["file"]: r["status"]
        for r in val["files"]
        if r["folder"] == "03_Telegram_Mixed"
    }

    all_telegram = [
        f for f in TELEGRAM_DIR.rglob("*")
        if f.is_file() and f.suffix.lower() == ".pdf" and not f.name.startswith(".")
    ]

    total = len(all_telegram)
    print(f"\nFound {total} PDFs in 03_Telegram_Mixed/\n")

    results = []
    counts = {"am_moved": 0, "ti_moved": 0, "stayed": 0, "skipped": 0}
    start = time.time()

    for i, pdf in enumerate(all_telegram):
        if (i + 1) % 200 == 0 or i == 0 or i + 1 == total:
            elapsed = time.time() - start
            pct = (i + 1) / total * 100
            print(f"  [{i+1:4d}/{total}]  {pct:.1f}%  elapsed {elapsed/60:.1f}m")

        rel = str(pdf.relative_to(BOOKS_DIR))
        status = status_map.get(rel, "UNKNOWN")

        # Skip broken files
        if status in ("CORRUPTED", "PROTECTED", "EMPTY", "TOO_SMALL"):
            results.append({"file": pdf.name, "method": "skip", "lang": "skip",
                            "confidence": 0, "action": "skipped"})
            counts["skipped"] += 1
            continue

        # Method 1: text extraction for readable PDFs
        lang, conf = "unknown", 0.0
        method = "filename"

        if status == "OK_TEXT":
            lang, conf = detect_from_text(pdf)
            method = "text"

        # Method 2: filename heuristics (used when text fails or for scanned)
        if lang == "unknown" or conf < CONFIDENCE_THRESHOLD:
            fn_lang, fn_conf = score_filename(pdf.name)
            if fn_conf > conf:
                lang, conf = fn_lang, fn_conf
                method = "filename" if status != "OK_TEXT" else "text+filename"

        # Decide action
        if lang == "am" and conf >= CONFIDENCE_THRESHOLD:
            dst = safe_move(pdf, AMHARIC_DIR)
            action = f"→ 01_Amharic/Various/"
            counts["am_moved"] += 1
        elif lang == "ti" and conf >= CONFIDENCE_THRESHOLD:
            dst = safe_move(pdf, TIGRINYA_DIR)
            action = f"→ 02_Tigrinya/Various/"
            counts["ti_moved"] += 1
        else:
            action = "stayed in 03_Telegram_Mixed/"
            counts["stayed"] += 1

        results.append({
            "file": pdf.name,
            "method": method,
            "lang": lang,
            "confidence": conf,
            "action": action
        })

    elapsed_total = time.time() - start

    # Save report
    report = {
        "summary": counts,
        "total": total,
        "time_minutes": round(elapsed_total / 60, 1),
        "threshold_used": CONFIDENCE_THRESHOLD,
        "files": results
    }
    OUTPUT_REPORT.parent.mkdir(exist_ok=True)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*65}")
    print(f"  RESULTS ({mode})")
    print(f"{'='*65}")
    print(f"  Moved to 01_Amharic/Various/   : {counts['am_moved']:4d}")
    print(f"  Moved to 02_Tigrinya/Various/  : {counts['ti_moved']:4d}")
    print(f"  Stayed in 03_Telegram_Mixed/   : {counts['stayed']:4d}  (low confidence)")
    print(f"  Skipped (broken files)         : {counts['skipped']:4d}")
    print(f"  Time                           : {elapsed_total/60:.1f} minutes")
    print(f"  Report saved to                : {OUTPUT_REPORT}")
    if DRY_RUN:
        print(f"""
  ┌─ TO APPLY ───────────────────────────────────────────────┐
  │  Set  DRY_RUN = False  and run again to move the files.  │
  └──────────────────────────────────────────────────────────┘""")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
