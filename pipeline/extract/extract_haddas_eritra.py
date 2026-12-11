#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/extract_haddas_eritra.py

Extract Tigrinya text from haddas_eritra_09072026.docx (magazine/newspaper
format with 199 text boxes, multiple columns and boxes per page).

Strategy:
  1. Parse document.xml with lxml (recover mode for robustness)
  2. For each text box, extract its vertical position (EMU) from the
     Word drawing anchor so boxes can be sorted top→bottom (reading order)
  3. Also collect main-body paragraphs that are outside any text box
  4. Clean the combined text (strip short noise lines, page markers, etc.)
  5. Save to data/cleaned/final/tigrinya/Haddas_Eritra/haddas_eritra_09072026.txt

Usage:
    python scripts\extract_haddas_eritra.py
    python scripts\extract_haddas_eritra.py --out my_output.txt
"""

import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT  = Path(r"F:\Amharic - Tigrigna Project")
DOCX  = ROOT / "data/haddas_eritra_09072026.docx"
OUT   = ROOT / "data/cleaned/final/tigrinya/Haddas_Eritra/haddas_eritra_09072026.txt"

# XML namespaces
W   = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP  = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
MC  = "http://schemas.openxmlformats.org/markup-compatibility/2006"

# Noise patterns to strip
_SHORT_LINE   = re.compile(r"^\s*.{0,6}\s*$")          # very short lines
_PAGE_NUM     = re.compile(r"^\s*\d{1,4}\s*$")          # standalone page numbers
_REPEATED_CHR = re.compile(r"^([^\w])\1{3,}$")          # repeated punctuation lines


def _para_text(para_elem) -> str:
    """Join all <w:t> text runs inside a paragraph element."""
    parts = []
    for t in para_elem.iter(f"{{{W}}}t"):
        if t.text:
            parts.append(t.text)
    return "".join(parts).strip()


def _box_vertical_pos(anchor_elem) -> int:
    """
    Extract the vertical EMU position of a text box from its <wp:anchor>.
    Returns a large number (end of document) if position can't be found.
    """
    # Try <wp:positionV><wp:posOffset>
    for posV in anchor_elem.iter(f"{{{WP}}}positionV"):
        for offset in posV:
            if offset.text and offset.text.strip().lstrip("-").isdigit():
                return int(offset.text.strip())
    return 10_000_000_000   # unknown → sort to end


def extract(docx_path: Path) -> str:
    from lxml import etree

    with zipfile.ZipFile(docx_path) as z:
        xml_bytes = z.read("word/document.xml")

    parser = etree.XMLParser(recover=True, huge_tree=True)
    root   = etree.fromstring(xml_bytes, parser)
    body   = root.find(f"{{{W}}}body")

    # ── Collect text boxes with their vertical position ───────────────────────
    # Each <w:drawing><wp:anchor> wraps a text box (<w:txbxContent>)
    boxes: list[tuple[int, str]] = []   # (vert_pos_emu, text)

    for anchor in body.iter(f"{{{WP}}}anchor"):
        txbx_texts = []
        for txbx in anchor.iter(f"{{{W}}}txbxContent"):
            for para in txbx.iter(f"{{{W}}}p"):
                t = _para_text(para)
                if t:
                    txbx_texts.append(t)
        if txbx_texts:
            vert = _box_vertical_pos(anchor)
            boxes.append((vert, "\n".join(txbx_texts)))

    # Sort boxes top → bottom (reading order)
    boxes.sort(key=lambda x: x[0])

    # ── Collect inline (non-textbox) body paragraphs ──────────────────────────
    # These are <w:p> elements that are direct children of <w:body>
    # (not inside a drawing/text box)
    inline_paras: list[str] = []
    for child in body:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag == "p":
            # Skip if this paragraph is inside a drawing (already captured above)
            if child.find(f".//{{{W}}}txbxContent") is None and \
               child.find(f".//{{{WP}}}anchor") is None:
                t = _para_text(child)
                if t:
                    inline_paras.append(t)
        elif tag == "tbl":
            # Extract table cell text
            for cell_para in child.iter(f"{{{W}}}p"):
                t = _para_text(cell_para)
                if t:
                    inline_paras.append(t)

    # ── Combine: inline paras first, then sorted text boxes ──────────────────
    all_lines: list[str] = []
    for line in inline_paras:
        all_lines.append(line)
    for _, box_text in boxes:
        all_lines.extend(box_text.splitlines())

    return "\n".join(all_lines)


def clean(text: str) -> str:
    """Remove noise lines: very short lines, page numbers, repeated chars."""
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _PAGE_NUM.match(line):
            continue
        if _REPEATED_CHR.match(line):
            continue
        if len(line) < 5:
            continue
        lines.append(line)
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    print(f"Reading  : {DOCX.name}  ({DOCX.stat().st_size/1024:.0f} KB)")

    raw   = extract(DOCX)
    text  = clean(raw)
    lines = text.splitlines()

    print(f"Extracted: {len(lines):,} lines")

    # Sample — first 10 non-empty lines
    print("\nSample (first 10 lines):")
    for ln in lines[:10]:
        print(f"  {ln[:100]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
