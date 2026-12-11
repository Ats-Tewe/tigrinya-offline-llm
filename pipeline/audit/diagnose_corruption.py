"""
Diagnostic: identify the EXACT character causing the visible '�'-style
corruption, since it may not be the literal U+FFFD codepoint our
cleaning scripts check for.

Usage:
    python scripts/diagnose_corruption.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
RAW_FILE = ROOT / "data" / "raw" / "websites" / "eripm_tigrinya" / "articles.jsonl"

with open(RAW_FILE, encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        try:
            article = json.loads(line)
        except Exception:
            continue
        text = article.get("text", "")
        for j, ch in enumerate(text):
            # Flag anything outside normal printable ranges: Ethiopic,
            # Latin, digits, common punctuation/whitespace
            code = ord(ch)
            is_ethiopic = 0x1200 <= code <= 0x137F or 0x1380 <= code <= 0x139F
            is_latin = 0x0041 <= code <= 0x007A
            is_digit = 0x0030 <= code <= 0x0039
            is_common = ch in " .,;:!?'\"()-/*+=[]{}<>&@#%$\u2013\u2014\u1361\u1362\u1363\u1364\u1365\u1366\u1367\n\t"
            if not (is_ethiopic or is_latin or is_digit or is_common):
                context = text[max(0, j-15):j+15]
                print(f"Article {i}: char={ch!r} U+{code:04X} context=...{context}...")
