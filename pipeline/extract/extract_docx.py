#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 17b: Extract text from .docx files in data/raw/docx/
Outputs one .txt per document to data/extracted/docx/
"""
import sys, io, re
from pathlib import Path
from docx import Document
from docx.opc.exceptions import PackageNotFoundError

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

INPUT_DIR  = Path("data/raw/docx")
OUTPUT_DIR = Path("data/extracted/docx")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_ETH = re.compile(r'[ሀ-፟፠-፿ⶀ-⷟ꬁ-ꬮ]')

def eth_density(text):
    ns = [c for c in text if not c.isspace()]
    return len(_ETH.findall(text)) / len(ns) if ns else 0.0

def extract_docx(path):
    try:
        doc = Document(str(path))
    except PackageNotFoundError:
        return None, "corrupt/unreadable"
    except Exception as e:
        return None, str(e)

    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    # Also extract from tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                text = cell.text.strip()
                if text and text not in paragraphs:
                    paragraphs.append(text)

    return "\n".join(paragraphs), None

files = sorted(INPUT_DIR.glob("*.docx"))
print(f"Found {len(files)} .docx files\n")
print(f"{'STATUS':<8} {'LINES':>6} {'ETH':>5}  FILE")
print("-" * 80)

extracted = skipped = 0

for f in files:
    out_path = OUTPUT_DIR / (f.stem + ".txt")
    text, error = extract_docx(f)

    if error or not text:
        print(f"{'SKIP':<8} {'—':>6} {'—':>5}  {f.name}  [{error or 'no text'}]")
        skipped += 1
        continue

    lines = [l for l in text.splitlines() if l.strip()]
    eth   = eth_density(text)

    out_path.write_text(text, encoding="utf-8")
    print(f"{'OK':<8} {len(lines):>6} {eth:>5.2f}  {f.name}")
    extracted += 1

print(f"\n{'='*80}")
print(f"  Extracted : {extracted}")
print(f"  Skipped   : {skipped}")
print(f"  Output    : {OUTPUT_DIR}")
print(f"{'='*80}")
