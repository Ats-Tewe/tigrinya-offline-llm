"""
translate_tigray_genocide_reports.py

Extracts text from Tigray Genocide report PDFs and translates them
to Tigrinya using NLLB-200, with LaBSE roundtrip quality verification.

Sources:
  - Executive Summaries (text-layer PDFs): extracted with pdfplumber
  - Detailed Reports (scanned PDFs): OCR with pytesseract
  - Word (.docx) file: extracted with python-docx
  - Tigrinya PDF (መርሓ ጐደና ድናት.pdf): OCR with Tesseract tir, saved directly

Quality pipeline (same architecture as Scripts 17, 19b, 36):
  English → NLLB (eng→tir) → Tigrinya
  Tigrinya → NLLB (tir→eng) → Back-English
  LaBSE cosine(English, Back-English) → roundtrip_score
  score ≥ 0.55 → *_tigrinya.jsonl (training)
  score <  0.55 → *_quarantine.jsonl (excluded)

Output:
  data/cleaned/final/tigrinya/TigrayGenocide_synthetic/
  data/parallel/EN_TI_Tigray_Genocide.tsv
"""

import os, sys, re, json, time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
INPUT_DIR   = ROOT / "New Tigray Genocide Books"
WORD_DIR    = INPUT_DIR / "word versions"
OUT_DIR     = ROOT / "data/cleaned/final/tigrinya/TigrayGenocide_synthetic"
TSV_FILE    = ROOT / "data/parallel/EN_TI_Tigray_Genocide.tsv"
CKPT_FILE   = OUT_DIR / ".checkpoint.json"
TESSERACT   = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

OUT_DIR.mkdir(parents=True, exist_ok=True)
TSV_FILE.parent.mkdir(parents=True, exist_ok=True)

# ── config ─────────────────────────────────────────────────────────────────────
NLLB_MODEL   = "facebook/nllb-200-distilled-1.3B"
LABSE_MODEL  = "sentence-transformers/LaBSE"
SRC_LANG     = "eng_Latn"
TGT_LANG     = "tir_Ethi"
BATCH_SIZE   = 16          # NLLB sentences per GPU call (was 6; 16 safe for 8 GB VRAM)
MAX_NEW_TOKENS = 256
OCR_WORKERS  = min(4, os.cpu_count() or 4)   # parallel Tesseract threads

MIN_ROUNDTRIP_SIMILARITY = 0.55   # LaBSE cosine threshold (same as Scripts 17/19b/36)
MIN_CHARS    = 60    # minimum sentence length to keep
MAX_CHARS    = 500   # maximum sentence length to translate
TEXT_LAYER_THRESHOLD = 500  # chars from first 2 pages → text-layer PDF

# ── English text cleaning ──────────────────────────────────────────────────────
_PAGE_NUM   = re.compile(r"^\s*\d{1,4}\s*$")
_PAGE_X_OF  = re.compile(r"(?i)^\s*page\s+\d+\s+of\s+\d+\s*$")
_FIGURE_CAP = re.compile(r"(?i)^\s*(figure|fig\.|table|box|map|annex|appendix)\s*[\d\.]+")
_CITE_REF   = re.compile(r"\[\s*\d+[\d\s,\-]*\]")
_URL        = re.compile(r"https?://\S+|www\.\S+")
_TABLE_ROW  = re.compile(r"(\d[\s,\.]+){4,}")
_LEADERS    = re.compile(r"[\.]{4,}|_{4,}|[-]{4,}|={4,}")
_SOFT_HYPH  = re.compile(r"-\n\s*")
_SPLITTER   = re.compile(r"(?<=[\.?!])\s+(?=[A-Z])")


def is_noise_line(s: str) -> bool:
    if not s:
        return True
    if _PAGE_NUM.match(s):
        return True
    if _PAGE_X_OF.match(s):
        return True
    if _FIGURE_CAP.match(s):
        return True
    if _TABLE_ROW.search(s):
        return True
    if _LEADERS.search(s):
        return True
    if len(s) < 15 and s.isupper():
        return True
    latin = sum(1 for c in s if c.isascii() and c.isalpha())
    if latin == 0 and len(s) > 5:
        return True
    return False


def clean_english_text(raw: str) -> list[str]:
    """Returns deduplicated list of clean English sentences."""
    raw = _SOFT_HYPH.sub("-", raw)

    # pdfplumber gives single-newline-separated lines.
    # Join word-wrapped continuation lines into paragraphs:
    # break when buffer ends with terminal punct AND next line starts uppercase.
    lines = raw.splitlines()
    kept = []
    for line in lines:
        s = line.strip()
        cl = _CITE_REF.sub("", _URL.sub("", s))
        cl = " ".join(cl.split()).strip()
        if not is_noise_line(s) and len(cl) >= 20:
            kept.append(cl)

    joined_paras = []
    buf = ""
    for line in kept:
        if not buf:
            buf = line
            continue
        ends_sent = buf.rstrip().endswith((".", "?", "!", ":", ";"))
        starts_new = line and line[0].isupper()
        if ends_sent and starts_new:
            joined_paras.append(buf.strip())
            buf = line
        else:
            buf = buf + " " + line
    if buf:
        joined_paras.append(buf.strip())

    sentences = []
    for para in joined_paras:
        for sent in _SPLITTER.split(para):
            sent = sent.strip()[:MAX_CHARS]
            if len(sent) >= MIN_CHARS:
                sentences.append(sent)

    seen = set()
    unique = []
    for s in sentences:
        key = re.sub(r"\s+", " ", s.lower())
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


# ── PDF / DOCX extraction ──────────────────────────────────────────────────────
def has_text_layer(pdf_path: Path) -> bool:
    import pdfplumber
    with pdfplumber.open(pdf_path) as pdf:
        sample = ""
        for page in pdf.pages[:2]:
            sample += (page.extract_text() or "")
    return len(sample.strip()) > TEXT_LAYER_THRESHOLD


def extract_pdfplumber(pdf_path: Path) -> str:
    import pdfplumber
    texts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                texts.append(t)
    return "\n".join(texts)


def extract_tesseract_pdf(pdf_path: Path, lang: str = "eng") -> str:
    import pytesseract
    from pdf2image import convert_from_path
    from concurrent.futures import ThreadPoolExecutor, as_completed
    pytesseract.pytesseract.tesseract_cmd = TESSERACT
    print(f"    OCR with Tesseract ({lang}, {OCR_WORKERS} parallel threads)...")
    pages = convert_from_path(str(pdf_path), dpi=200)
    total = len(pages)
    texts = [None] * total
    done  = [0]

    def _ocr(args):
        i, img = args
        return i, pytesseract.image_to_string(img, lang=lang)

    with ThreadPoolExecutor(max_workers=OCR_WORKERS) as ex:
        futures = {ex.submit(_ocr, (i, img)): i for i, img in enumerate(pages)}
        for fut in as_completed(futures):
            i, text = fut.result()
            texts[i] = text
            done[0] += 1
            if done[0] % 20 == 0 or done[0] == total:
                print(f"      OCR {done[0]}/{total} pages done...")

    return "\n".join(t or "" for t in texts)


def extract_docx(docx_path: Path) -> str:
    from docx import Document
    doc = Document(str(docx_path))
    parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n".join(parts)


# ── model loading ──────────────────────────────────────────────────────────────
def load_translator():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    print(f"\nLoading NLLB-200 ({NLLB_MODEL})...")
    tok = AutoTokenizer.from_pretrained(NLLB_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL, torch_dtype=torch.float16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    print(f"  NLLB on {device}")
    return tok, model, device


def load_labse():
    from sentence_transformers import SentenceTransformer
    print(f"Loading LaBSE ({LABSE_MODEL})...")
    labse = SentenceTransformer(LABSE_MODEL)
    print("  LaBSE ready.")
    return labse


# ── translation helpers ────────────────────────────────────────────────────────
def _translate_batch_lang(sentences: list[str], tok, model, device,
                          src: str, tgt: str) -> list[str]:
    import torch
    tok.src_lang = src
    tgt_id = tok.convert_tokens_to_ids(tgt)
    results = []
    for i in range(0, len(sentences), BATCH_SIZE):
        batch = sentences[i:i + BATCH_SIZE]
        inputs = tok(batch, return_tensors="pt", padding=True,
                     truncation=True, max_length=512).to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                forced_bos_token_id=tgt_id,
                num_beams=1,
                no_repeat_ngram_size=3,
                max_new_tokens=MAX_NEW_TOKENS,
                max_length=None,
            )
        results.extend(tok.batch_decode(out, skip_special_tokens=True))
    return results


def translate_to_tigrinya(sentences: list[str], tok, model, device) -> list[str]:
    return _translate_batch_lang(sentences, tok, model, device, SRC_LANG, TGT_LANG)


def back_translate_to_english(tigrinya: list[str], tok, model, device) -> list[str]:
    return _translate_batch_lang(tigrinya, tok, model, device, TGT_LANG, SRC_LANG)


# ── LaBSE quality scoring ──────────────────────────────────────────────────────
def semantic_similarity(labse, text_a: str, text_b: str) -> float:
    """LaBSE cosine similarity (embeddings are L2-normalised, so dot = cosine)."""
    import torch
    embs = labse.encode([text_a, text_b], convert_to_tensor=True,
                        normalize_embeddings=True)
    return float(torch.nn.functional.cosine_similarity(
        embs[0].unsqueeze(0), embs[1].unsqueeze(0)
    ).item())


def batch_labse_scores(labse, originals: list, back_translated: list) -> list:
    """Encode all originals + back-translated in ONE LaBSE call instead of N calls.
    10-50x faster than calling semantic_similarity() in a loop."""
    import torch
    all_texts = originals + back_translated
    all_embs  = labse.encode(
        all_texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        batch_size=256,
        show_progress_bar=False,
    )
    emb1 = all_embs[:len(originals)]
    emb2 = all_embs[len(originals):]
    return torch.nn.functional.cosine_similarity(emb1, emb2).tolist()


# ── checkpoint ─────────────────────────────────────────────────────────────────
def load_checkpoint() -> dict:
    if CKPT_FILE.exists():
        return json.loads(CKPT_FILE.read_text(encoding="utf-8"))
    return {}


def save_checkpoint(ckpt: dict):
    CKPT_FILE.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2),
                         encoding="utf-8")


# ── TSV helper ─────────────────────────────────────────────────────────────────
def append_tsv(pairs: list[tuple[str, str]]):
    write_header = not TSV_FILE.exists()
    with open(TSV_FILE, "a", encoding="utf-8") as f:
        if write_header:
            f.write("english\ttigrinya\n")
        for en, ti in pairs:
            f.write(f"{en}\t{ti}\n")


# ── per-file processing ────────────────────────────────────────────────────────
def process_english_file(
    stem: str,
    raw_text: str,
    tok, model, device,
    labse,
    source_label: str,
) -> int:
    out_jsonl       = OUT_DIR / f"{stem}_tigrinya.jsonl"
    quarantine_jsonl = OUT_DIR / f"{stem}_quarantine.jsonl"

    sentences = clean_english_text(raw_text)
    print(f"    Sentences after cleaning : {len(sentences)}")
    if not sentences:
        print("    No sentences — skipping.")
        return 0

    # ── forward translation: English → Tigrinya ────────────────────────────────
    print(f"    Translating {len(sentences)} sentences (eng→tir)...")
    t0 = time.time()
    tigrinya_list = translate_to_tigrinya(sentences, tok, model, device)
    print(f"    Forward done in {time.time()-t0:.1f}s")

    # ── back-translation: Tigrinya → English (for roundtrip score) ────────────
    print(f"    Back-translating {len(tigrinya_list)} sentences (tir→eng)...")
    t0 = time.time()
    back_english_list = back_translate_to_english(tigrinya_list, tok, model, device)
    print(f"    Back-translation done in {time.time()-t0:.1f}s")

    # ── LaBSE scoring and split ────────────────────────────────────────────────
    accepted   = []
    quarantined = []
    pairs       = []

    # Filter out empty translations before scoring
    valid = [(en, ti.strip(), back_en)
             for en, ti, back_en in zip(sentences, tigrinya_list, back_english_list)
             if ti.strip()]

    if valid:
        valid_en, valid_ti, valid_back = zip(*valid)
        print(f"    LaBSE batch scoring {len(valid)} pairs...")
        t0 = time.time()
        scores = batch_labse_scores(labse, list(valid_en), list(valid_back))
        print(f"    LaBSE done in {time.time()-t0:.1f}s")
    else:
        valid_en, valid_ti, valid_back, scores = [], [], [], []

    for en, ti, back_en, score in zip(valid_en, valid_ti, valid_back, scores):
        rec = {
            "text": ti,
            "english_original": en,
            "back_translated_english": back_en,
            "roundtrip_score": round(score, 4),
            "source": f"synthetic:nllb_tigray_genocide:{source_label}",
        }
        if score >= MIN_ROUNDTRIP_SIMILARITY:
            accepted.append(rec)
            pairs.append((en, ti))
        else:
            quarantined.append(rec)

    # ── write outputs ──────────────────────────────────────────────────────────
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in accepted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(quarantine_jsonl, "w", encoding="utf-8") as f:
        for rec in quarantined:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    append_tsv(pairs)

    pct = len(accepted) / max(len(sentences), 1) * 100
    print(f"    Accepted : {len(accepted)} ({pct:.1f}%)  → {out_jsonl.name}")
    print(f"    Quarantine: {len(quarantined)}           → {quarantine_jsonl.name}")
    return len(accepted)


def process_tigrinya_file(pdf_path: Path) -> int:
    """OCR the Tigrinya PDF and save directly to corpus (no translation)."""
    print(f"\n{'='*70}")
    print(f"  Tigrinya PDF: {pdf_path.name}")
    print(f"{'='*70}")

    out_txt = OUT_DIR / "merrha_godena_dnat_tigrinya.txt"
    if out_txt.exists():
        print("  Already extracted — skipping.")
        return 0

    raw = extract_tesseract_pdf(pdf_path, lang="tir")
    if not raw.strip():
        print("  Tesseract tir failed — trying amh...")
        raw = extract_tesseract_pdf(pdf_path, lang="amh")

    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if len(line) < 20:
            continue
        eth = sum(1 for c in line if "ሀ" <= c <= "፿" or "ᎀ" <= c <= "᎟")
        if eth / max(len(line), 1) >= 0.40:
            lines.append(line)

    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved {len(lines)} lines → {out_txt.name}")
    return len(lines)


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    ckpt = load_checkpoint()
    total_accepted = 0
    total_quarantined = 0

    pdf_files  = sorted(INPUT_DIR.glob("*.pdf"))
    docx_files = [f for f in sorted(WORD_DIR.glob("*.docx"))
                  if not f.name.startswith("~$")]

    tigrinya_pdfs = []
    english_pdfs  = []
    for p in pdf_files:
        eth_in_name = sum(1 for c in p.name if "ሀ" <= c <= "፿")
        if eth_in_name > 2:
            tigrinya_pdfs.append(p)
        else:
            english_pdfs.append(p)

    print(f"\nFound:")
    print(f"  {len(english_pdfs)} English PDFs")
    print(f"  {len(tigrinya_pdfs)} Tigrinya PDFs")
    print(f"  {len(docx_files)} Word files")

    # ── Tigrinya PDFs first — no translation or LaBSE needed ──────────────────
    for p in tigrinya_pdfs:
        process_tigrinya_file(p)

    # ── load NLLB + LaBSE ─────────────────────────────────────────────────────
    tok, model, device = load_translator()
    labse = load_labse()

    # ── process .docx files ───────────────────────────────────────────────────
    for docx_path in docx_files:
        stem = docx_path.stem.strip()
        source_label = re.sub(r"[^\w\-]", "_", stem[:60]).strip("_")

        print(f"\n{'='*70}")
        print(f"  DOCX: {docx_path.name[:70]}")
        print(f"{'='*70}")

        if stem in ckpt:
            n = ckpt[stem]["accepted"]
            print(f"  Already done ({n} accepted) — skipping.")
            total_accepted += n
            total_quarantined += ckpt[stem].get("quarantined", 0)
            continue

        raw = extract_docx(docx_path)
        print(f"  Extracted {len(raw):,} chars from .docx")

        n = process_english_file(stem, raw, tok, model, device, labse, source_label)
        q = _count_quarantined(OUT_DIR / f"{stem}_quarantine.jsonl")
        ckpt[stem] = {"accepted": n, "quarantined": q}
        save_checkpoint(ckpt)
        total_accepted += n
        total_quarantined += q

    # ── process English PDFs ───────────────────────────────────────────────────
    for pdf_path in english_pdfs:
        stem = pdf_path.stem.strip()
        source_label = re.sub(r"[^\w\-]", "_", stem[:60]).strip("_")

        matching_docx = [d for d in docx_files if pdf_path.stem[:30] in d.stem]
        if matching_docx:
            print(f"\nSkipping PDF (have .docx version): {stem[:70]}")
            continue

        print(f"\n{'='*70}")
        is_text = has_text_layer(pdf_path)
        mode = "text-layer" if is_text else "Tesseract OCR"
        print(f"  PDF [{mode}]: {pdf_path.name[:65]}")
        print(f"{'='*70}")

        if stem in ckpt:
            n = ckpt[stem]["accepted"]
            print(f"  Already done ({n} accepted) — skipping.")
            total_accepted += n
            total_quarantined += ckpt[stem].get("quarantined", 0)
            continue

        if is_text:
            raw = extract_pdfplumber(pdf_path)
        else:
            raw = extract_tesseract_pdf(pdf_path, lang="eng")

        print(f"  Extracted {len(raw):,} chars")

        n = process_english_file(stem, raw, tok, model, device, labse, source_label)
        q = _count_quarantined(OUT_DIR / f"{stem}_quarantine.jsonl")
        ckpt[stem] = {"accepted": n, "quarantined": q}
        save_checkpoint(ckpt)
        total_accepted += n
        total_quarantined += q

    # ── merge all accepted into one training-ready JSONL ──────────────────────
    print(f"\n{'='*70}")
    print(f"Merging accepted records into single training JSONL...")
    merged_path = OUT_DIR / "tigray_genocide_training_ready.jsonl"
    all_records = []
    seen = set()
    for jf in sorted(OUT_DIR.glob("*_tigrinya.jsonl")):
        with open(jf, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                key = obj["text"][:80]
                if key not in seen:
                    seen.add(key)
                    all_records.append(obj)

    with open(merged_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n{'='*70}")
    print(f"COMPLETE")
    print(f"  Accepted (training)  : {total_accepted}")
    print(f"  Quarantined (excluded): {total_quarantined}")
    pct = total_accepted / max(total_accepted + total_quarantined, 1) * 100
    print(f"  Acceptance rate      : {pct:.1f}%")
    print(f"  Training JSONL       : {merged_path}")
    print(f"  Parallel TSV         : {TSV_FILE}")
    print(f"{'='*70}")


def _count_quarantined(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for _ in open(path, encoding="utf-8"))


if __name__ == "__main__":
    main()
