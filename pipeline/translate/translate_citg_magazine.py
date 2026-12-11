#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/translate_citg_magazine.py

Special-case handler for CITG-Tsinta-Magazine-Volume-1-English-Version.docx
which fails python-docx parsing due to an oversized XML attribute (embedded image).

Uses lxml with recover=True to extract text despite the malformed XML,
then translates English → Tigrinya with NLLB-200.

Usage:
    python scripts\\translate_citg_magazine.py --dry-run
    python scripts\\translate_citg_magazine.py
"""

import argparse
import io
import logging
import os
import re
import sys
import time
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TORCH_DISTRIBUTED_DISABLE_INIT", "1")
warnings.filterwarnings("ignore", message=".*Redirects.*")
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT     = Path(r"F:\Amharic - Tigrigna Project")
DOCX     = ROOT / "data/Translated/CITG-Tsinta-Magazine-Volume-1-English-Version.docx"
OUT_TXT  = ROOT / "data/cleaned/final/tigrinya/English_Documents_synthetic/Translated_CITG-Tsinta-Magazine-Volume-1-English-Version.txt"
OUT_TSV  = ROOT / "data/parallel/EN_TI_Documents.tsv"
CKPT     = ROOT / "data/cleaned/final/tigrinya/English_Documents_synthetic/.ckpt_CITG.json"

MODEL_ID = "facebook/nllb-200-distilled-1.3B"
SRC_LANG = "eng_Latn"
TGT_LANG = "tir_Ethi"
BATCH    = 32


# ── Text cleaning patterns (same as script 31) ─────────────────────────────────
_CITATION   = re.compile(r'\[\d+(?:[,\-–]\d+)*\]')
_URL        = re.compile(r'https?://\S+|www\.\S+|doi:\S+', re.I)
_FIG_CAP    = re.compile(r'^(?:Figure|Fig\.|Table|Box|Map|Chart|Annex|Appendix)\s*\d+', re.I)
_SECTION_NO = re.compile(r'^\d+(?:\.\d+)*\.?\s+')
_PAGE_NO    = re.compile(r'^\s*\d{1,4}\s*$')

_ABBREVS = re.compile(
    r'\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|i\.e|e\.g|U\.S|U\.K|St|Vol|No|pp|Fig|Eq)\.',
    re.I
)

def clean_text(t: str) -> str:
    t = _CITATION.sub('', t)
    t = _URL.sub('', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def split_sentences(text: str) -> list[str]:
    placeholder = text
    for m in _ABBREVS.finditer(text):
        placeholder = placeholder.replace(m.group(), m.group().replace('.', '\x00'))
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Zሀ-፿])', placeholder)
    return [p.replace('\x00', '.').strip() for p in parts if p.strip()]

def is_useful(t: str) -> bool:
    if _FIG_CAP.match(t) or _PAGE_NO.match(t) or _SECTION_NO.match(t):
        return False
    return len(t) >= 20


# ── Extract text using lxml recover mode ───────────────────────────────────────

def extract_text_lxml(docx_path: Path) -> list[str]:
    from lxml import etree

    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

    with zipfile.ZipFile(docx_path) as z:
        xml_bytes = z.read("word/document.xml")

    parser = etree.XMLParser(recover=True, huge_tree=True)
    root   = etree.fromstring(xml_bytes, parser)

    sentences = []
    for para in root.iter(f"{{{W}}}p"):
        parts = [t.text or "" for t in para.iter(f"{{{W}}}t")]
        raw = " ".join(parts).strip()
        raw = clean_text(raw)
        if not raw or not is_useful(raw):
            continue
        for sent in split_sentences(raw):
            if is_useful(sent):
                sentences.append(sent)

    return sentences


# ── Checkpoint helpers ─────────────────────────────────────────────────────────

def load_ckpt() -> list[str]:
    import json
    if CKPT.exists():
        return json.loads(CKPT.read_text(encoding="utf-8")).get("done", [])
    return []

def save_ckpt(done: list[str]) -> None:
    import json
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    CKPT.write_text(json.dumps({"done": done}, ensure_ascii=False), encoding="utf-8")


# ── Main ───────────────────────────────────────────────────────────────────────

def main(dry_run: bool) -> None:
    print(f"Extracting text from {DOCX.name} using lxml recover mode …")
    sentences = extract_text_lxml(DOCX)
    print(f"Extracted {len(sentences):,} sentences\n")

    if dry_run:
        print("Sample sentences (first 10):")
        for s in sentences[:10]:
            print(f"  {s[:120]}")
        print("\n[DRY RUN] — no translation, no files written.")
        return

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    # Resume from checkpoint
    done_trans = load_ckpt()
    done_n     = len(done_trans)
    pending    = sentences[done_n:]

    if done_n:
        print(f"Resuming: {done_n:,} / {len(sentences):,} already done")
    else:
        print(f"Translating {len(sentences):,} sentences …")

    if pending:
        device    = "cuda" if torch.cuda.is_available() else "cpu"
        dtype     = torch.float16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
        model.eval()
        tgt_id = tokenizer.convert_tokens_to_ids(TGT_LANG)

        if device == "cuda":
            mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
            print(f"GPU: {torch.cuda.get_device_name(0)}  ({mb:,.0f} MB)")

        def translate_batch(texts):
            inp = tokenizer(texts, return_tensors="pt", padding=True,
                            truncation=True, max_length=512).to(device)
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    forced_bos_token_id=tgt_id,
                    max_new_tokens=256,
                    max_length=None,
                    num_beams=1,
                    no_repeat_ngram_size=3,
                )
            return tokenizer.batch_decode(out, skip_special_tokens=True)

        t0 = time.time()
        for b in range(0, len(pending), BATCH):
            chunk  = pending[b : b + BATCH]
            result = translate_batch(chunk)
            done_trans.extend(result)
            save_ckpt(done_trans)
            n_done = done_n + min(b + BATCH, len(pending))
            print(f"  {n_done:,} / {len(sentences):,} sentences translated …")

        elapsed = time.time() - t0
        print(f"\nTranslation complete: {elapsed/60:.1f} min\n")

    # Write output files
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TXT.write_text("\n".join(done_trans) + "\n", encoding="utf-8")
    print(f"Tigrinya output → {OUT_TXT}  ({len(done_trans):,} lines)")

    # Append to combined TSV (create if missing)
    if OUT_TSV.exists():
        existing = OUT_TSV.read_text(encoding="utf-8")
        header   = "english\ttigrinya\n"
        new_rows = "\n".join(f"{s}\t{t}" for s, t in zip(sentences, done_trans)) + "\n"
        # Avoid duplicating rows if run twice
        if "CITG-Tsinta" not in existing:
            OUT_TSV.write_text(existing.rstrip("\n") + "\n" + new_rows, encoding="utf-8")
    else:
        OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
        rows = ["english\ttigrinya"] + [f"{s}\t{t}" for s, t in zip(sentences, done_trans)]
        OUT_TSV.write_text("\n".join(rows) + "\n", encoding="utf-8")

    print(f"Appended to TSV  → {OUT_TSV}")

    # Clean up checkpoint
    CKPT.unlink(missing_ok=True)
    print("\nDone.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    main(args.dry_run)
