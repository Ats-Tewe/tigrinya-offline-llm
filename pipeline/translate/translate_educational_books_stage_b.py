"""
Script 19b: Translate Extracted Educational Textbook Text (Stage B)
=====================================================================
STAGE B of the two-stage pipeline. Run this in a FRESH terminal/process
AFTER Stage A (extract_educational_books_stage_a.py) has completed and
exited. This guarantees clean memory for model loading, regardless of
anything Stage A's PDF extraction may have used.

Reads the pending-translation queue Stage A wrote, translates English
-> Tigrinya directly (eng_Latn -> tir_Ethi -- NOT via Amharic) using
the same NLLB + LaBSE round-trip verification pipeline proven in
`clean_left_files`/17/36, with the same quality gates (foreign-script
contamination check, repetition check, salvage-on-failure).

RESUMABLE: tracks already-translated chunks by content hash (loaded
from the existing output files at startup), so re-running this script
-- even after an interruption partway through a full run -- picks up
where it left off instead of redoing work or duplicating output.

CITABLE METHODOLOGY REFERENCES (verify these resolve before citing):
  - NLLB: Costa-jussa et al. 2022, "No Language Left Behind: Scaling
    Human-Centered Machine Translation". https://arxiv.org/abs/2207.04672
  - LaBSE: Feng et al. 2022, "Language-agnostic BERT Sentence
    Embedding". https://arxiv.org/abs/2007.01852

Output:
  data/cleaned/final/tigrinya/Educational_Books_synthetic/translated.jsonl
  data/cleaned/final/tigrinya/Educational_Books_synthetic/quarantine.jsonl

Usage:
    python scripts/translate_educational_books_stage_b.py --dry-run
    python scripts/translate_educational_books_stage_b.py --all
"""

import io
import sys
import re
import json
import hashlib
import argparse
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).parent.parent
PENDING_FILE = ROOT / "data" / "raw" / "books" / "Educational_Books_extracted" / "_pending_translation.jsonl"
SYNTHETIC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Educational_Books_synthetic"
SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

TRANSLATED_JSONL = SYNTHETIC_DIR / "translated.jsonl"
QUARANTINE_JSONL = SYNTHETIC_DIR / "quarantine.jsonl"

MIN_ROUNDTRIP_SIMILARITY = 0.55  # identical threshold to `clean_left_files`/17/36


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_already_processed_hashes():
    """Loads content hashes of chunks already translated or quarantined
    in previous runs, so this script is safely resumable."""
    seen = set()
    for path, field in ((TRANSLATED_JSONL, "english_original"), (QUARANTINE_JSONL, "english_original")):
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            seen.add(content_hash(json.loads(line)[field]))
                        except Exception:
                            pass
    return seen


PUNCT_CHARS = ".,;:!?'\"()-/*+=[]{}<>&@#" + chr(0x25) + chr(0x24) + \
    chr(0x2013) + chr(0x2014) + \
    chr(0x1361) + chr(0x1362) + chr(0x1363) + chr(0x1364) + chr(0x1365) + chr(0x1366) + chr(0x1367)
ALLOWED_CHARS_RE = re.compile(
    r'[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2FA-Za-z0-9\s'
    + re.escape(PUNCT_CHARS) + r']'
)


def has_foreign_script_contamination(text: str):
    """Same check as `clean_left_files`/17/36 -- catches NLLB hallucinating
    characters from an unrelated script into otherwise-Tigrinya text."""
    stripped = ALLOWED_CHARS_RE.sub('', text)
    return len(stripped) > 0, stripped


# ─── Translation + verification (mirrors `clean_left_files`/36's pipeline) ───

def load_model(model_size="1.3B"):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    import torch
    model_map = {
        "600M": "facebook/nllb-200-distilled-600M",
        "1.3B": "facebook/nllb-200-distilled-1.3B",
        "3.3B": "facebook/nllb-200-3.3B",
    }
    model_name = model_map.get(model_size, model_map["1.3B"])
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model loaded on {device}.")
    return model, tokenizer, device


def translate_batch(model, tokenizer, device, texts, src_lang="eng_Latn", tgt_lang="tir_Ethi", num_beams=1):
    import torch
    tokenizer.src_lang = src_lang
    inputs = tokenizer(texts, return_tensors="pt", truncation=True,
                       max_length=256, padding=True).to(device)
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, forced_bos_token_id=tgt_id,
            max_new_tokens=256, max_length=None,
            num_beams=num_beams, no_repeat_ngram_size=3,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def load_labse_model():
    from sentence_transformers import SentenceTransformer
    print("Loading LaBSE semantic similarity model...")
    labse = SentenceTransformer("sentence-transformers/LaBSE")
    print("LaBSE loaded.")
    return labse


def semantic_similarity(labse_model, text_a, text_b):
    import numpy as np
    embeddings = labse_model.encode([text_a, text_b], normalize_embeddings=True)
    return float(np.dot(embeddings[0], embeddings[1]))


def verify_roundtrip(model, tokenizer, device, labse_model, original_english, translated_tigrinya):
    back_translated = translate_batch(
        model, tokenizer, device, [translated_tigrinya],
        src_lang="tir_Ethi", tgt_lang="eng_Latn")[0]
    similarity = semantic_similarity(labse_model, original_english, back_translated)
    return similarity >= MIN_ROUNDTRIP_SIMILARITY, similarity


def salvage_chunk_sentence_by_sentence(model, tokenizer, device, labse_model, original_chunk):
    sentences = re.split(r'(?<=[.!?])\s+', original_chunk)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if len(sentences) <= 1:
        return None, 0, len(sentences)
    kept_sentences = []
    for sent in sentences:
        translated = translate_batch(model, tokenizer, device, [sent])[0]
        is_trustworthy, _ = verify_roundtrip(model, tokenizer, device, labse_model, sent, translated)
        contaminated, _ = has_foreign_script_contamination(translated)
        if is_trustworthy and not contaminated:
            kept_sentences.append(translated)
    if not kept_sentences:
        return None, 0, len(sentences)
    return " ".join(kept_sentences), len(kept_sentences), len(sentences)


def load_pending_chunks():
    chunks = []
    if not PENDING_FILE.exists():
        return chunks
    with open(PENDING_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    chunks.append(json.loads(line))
                except Exception:
                    pass
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Translate extracted educational textbook text (Stage B -- needs GPU)")
    parser.add_argument("--dry-run", action="store_true", help="Process only 3 new chunks")
    parser.add_argument("--all", action="store_true", help="Process all remaining chunks")
    parser.add_argument("--model", choices=["600M", "1.3B", "3.3B"], default="1.3B")
    parser.add_argument("--skip-labse", action="store_true",
                        help="Skip back-translation and LaBSE verification (2x faster). "
                             "Contamination check still runs. Recommended when LaBSE quarantine "
                             "rate is near zero (confirmed <0.03%% on Grade 9 data).")
    args = parser.parse_args()

    if not args.dry_run and not args.all:
        print("Specify --dry-run or --all")
        sys.exit(1)

    if not PENDING_FILE.exists():
        print(f"[ERROR] {PENDING_FILE} not found.")
        print("Run Stage A first: python scripts\\extract_educational_books_stage_a.py --all")
        return

    pending = load_pending_chunks()
    print(f"Loaded {len(pending):,} chunks from Stage A's extraction")

    already_done = load_already_processed_hashes()
    print(f"Already processed in previous runs: {len(already_done):,} chunks")

    new_chunks = [c for c in pending if content_hash(c["text"]) not in already_done]
    print(f"New chunks to translate: {len(new_chunks):,}")

    if args.dry_run:
        new_chunks = new_chunks[:3]
        print(f"DRY RUN: limiting to {len(new_chunks)} chunks")

    if not new_chunks:
        print("Nothing new to translate. Done.")
        return

    print("\nLoading translation model (this needs your GPU)...")
    model, tokenizer, device = load_model(args.model)

    if args.skip_labse:
        print("LaBSE skipped — contamination check only (--skip-labse)")
        labse_model = None
    else:
        labse_model = load_labse_model()

    total_accepted = 0
    total_quarantined = 0

    for i, item in enumerate(new_chunks, 1):
        chunk = item["text"]
        source_tag = item.get("source", "educational_books:unknown")

        translated = translate_batch(model, tokenizer, device, [chunk])[0]
        contaminated, bad_chars = has_foreign_script_contamination(translated)

        if args.skip_labse:
            if not contaminated:
                append_jsonl(TRANSLATED_JSONL, {
                    "text": translated,
                    "source": f"synthetic:nllb_educational_books:{source_tag}",
                    "english_original": chunk,
                })
                total_accepted += 1
                status = "accepted"
            else:
                append_jsonl(QUARANTINE_JSONL, {
                    "english_original": chunk,
                    "tigrinya_translation": translated,
                    "similarity": None,
                    "foreign_script_contamination": True,
                    "contaminating_characters": bad_chars,
                    "source": source_tag,
                })
                total_quarantined += 1
                status = "quarantined (contaminated)"
        else:
            is_trustworthy, similarity = verify_roundtrip(
                model, tokenizer, device, labse_model, chunk, translated)

            if is_trustworthy and not contaminated:
                append_jsonl(TRANSLATED_JSONL, {
                    "text": translated,
                    "source": f"synthetic:nllb_educational_books:{source_tag}",
                    "english_original": chunk,
                    "roundtrip_similarity": round(similarity, 3),
                })
                total_accepted += 1
                status = f"accepted ({similarity:.2f})"
            else:
                salvaged, kept, total = salvage_chunk_sentence_by_sentence(
                    model, tokenizer, device, labse_model, chunk)
                if salvaged and kept > 0:
                    append_jsonl(TRANSLATED_JSONL, {
                        "text": salvaged,
                        "source": f"synthetic:nllb_educational_books_salvaged:{source_tag}",
                        "english_original": chunk,
                        "salvage_kept_sentences": kept,
                        "salvage_total_sentences": total,
                    })
                    total_accepted += 1
                    status = f"salvaged ({kept}/{total} sentences)"
                else:
                    append_jsonl(QUARANTINE_JSONL, {
                        "english_original": chunk,
                        "tigrinya_translation": translated,
                        "similarity": round(similarity, 3),
                        "foreign_script_contamination": contaminated,
                        "contaminating_characters": bad_chars if contaminated else None,
                        "source": source_tag,
                    })
                    total_quarantined += 1
                    status = "quarantined"

        print(f"  [{i}/{len(new_chunks)}] {source_tag} -- {status}")

    print(f"\nDone.")
    print(f"  Chunks translated and accepted: {total_accepted}")
    print(f"  Chunks quarantined: {total_quarantined}")
    print(f"  Translated output: {TRANSLATED_JSONL}")
    print(f"  Quarantine: {QUARANTINE_JSONL}")


if __name__ == "__main__":
    main()
